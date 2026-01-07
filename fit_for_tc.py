import os
import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# ==========================================
# 1. ODE Model & Simulation Functions
# ==========================================

def odesys(t, y, ka, kd, kcat, E_conc):
    """
    ODE System for: Duplex + E <-> DE -> Product + E
    States y: [Duplex, DE, Product]
    """
    Duplex = y[0]
    DE = y[1]
    # Product = y[2] # Not used in rate calculation but tracked
    
    # Differential equations
    # dDuplex/dt = -ka * [Duplex] * [E] + kd * [DE]
    dDuplex = -ka * Duplex * E_conc + kd * DE
    
    # dDE/dt = ka * [Duplex] * [E] - (kd + kcat) * [DE]
    dDE = ka * Duplex * E_conc - (kd + kcat) * DE
    
    # dProduct/dt = kcat * [DE]
    dProduct = kcat * DE
    
    return [dDuplex, dDE, dProduct]

def simulate_cdf(tmax, params, E_conc):
    """
    Simulates the system and returns time points and the fraction of Product (CDF).
    """
    ka, kd, kcat = params
    
    # Initial conditions: [Duplex=1, DE=0, Product=0]
    y0 = [1.0, 0.0, 0.0]
    
    # Time points for evaluation (500 points like in MATLAB)
    t_eval = np.linspace(0, tmax, 500)
    
    sol = solve_ivp(
        fun=lambda t, y: odesys(t, y, ka, kd, kcat, E_conc),
        t_span=(0, tmax),
        y0=y0,
        t_eval=t_eval,
        method='RK45', # Equivalent to ode45
        rtol=1e-6, atol=1e-8
    )
    
    # Return time and Product fraction (3rd state, index 2)
    return sol.t, sol.y[2, :]

# ==========================================
# 2. Loss Functions
# ==========================================

def multi_dataset_loss(params, t_data_all, E_conc_all):
    """
    Calculates residuals across all datasets for least_squares optimization.
    """
    all_residuals = []
    
    for i in range(len(t_data_all)):
        tdata = t_data_all[i]
        Econc = E_conc_all[i]
        
        # 1. Simulate Model CDF
        # Simulate slightly longer than max data time (1.5x) to ensure coverage
        tmax = np.max(tdata) * 1.5
        t_model, Dfrac_model = simulate_cdf(tmax, params, Econc)
        
        # 2. Interpolate Model to Experimental Time Points
        # Sort data for proper comparison
        tdata_sorted = np.sort(tdata)
        
        # np.interp handles linear interpolation
        D_model_interp = np.interp(tdata_sorted, t_model, Dfrac_model)
        
        # 3. Experimental CDF
        n = len(tdata)
        ecdf = np.arange(1, n + 1) / n
        
        # 4. Calculate Residuals
        res = D_model_interp - ecdf
        
        # Weighting: Divide by sqrt(N) as per your MATLAB script
        res = res / np.sqrt(n)
        
        all_residuals.append(res)
        
    return np.concatenate(all_residuals) if all_residuals else np.array([])

def sum_squared_error(params, t_data_all, E_conc_all):
    """
    Wrapper for Random Search (returns scalar Sum of Squared Errors).
    """
    residuals = multi_dataset_loss(params, t_data_all, E_conc_all)
    return np.sum(residuals**2)

# ==========================================
# 3. Main Execution Block
# ==========================================

if __name__ == "__main__":
    # Setup save directory
    script_name = os.path.basename(__file__)
    foldername_save = os.path.splitext(script_name)[0]
    os.makedirs(foldername_save, exist_ok=True)

    # ---------------------------------------------------------
    # LOAD DATA SECTION
    # ---------------------------------------------------------
    t_data_all = []   # List of 1D numpy arrays (dwell times)
    E_conc_all = []   # List of Enzyme concentrations (floats)
    
    # !!! USER ACTION REQUIRED !!!
    # Please load your .mat files or data here and populate the lists above.
    # Example format:
    # t_data_all.append(np.array([0.1, 0.2, 0.5, ...]))
    # E_conc_all.append(0.055) 
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # STAGE 1: Random Search (Global Optimization)
    # ---------------------------------------------------------
    print("Starting Random Search...")
    
    # Parameters: [ka, kd, kcat]
    # Bounds defined in MATLAB script
    lb = np.array([1e-1, 1e-2, 1e1])
    ub = np.array([1e1,  1e-1, 1e2])
    
    num_trials = 500
    best_error = np.inf
    best_starting_point = None
    
    # Note: For very heavy computations, consider using joblib for parallelization
    for i in range(num_trials):
        # Generate random params within bounds
        random_params = lb + np.random.rand(len(lb)) * (ub - lb)
        
        try:
            current_error = sum_squared_error(random_params, t_data_all, E_conc_all)
            
            if current_error < best_error:
                best_error = current_error
                best_starting_point = random_params
        except Exception:
            continue

    print("Best Initial Parameters Found from Random Search:")
    print(f"ka   = {best_starting_point[0]:.4f}")
    print(f"kd   = {best_starting_point[1]:.4f}")
    print(f"kcat = {best_starting_point[2]:.4f}")
    print(f"SSE  = {best_error:.4f}")

    # ---------------------------------------------------------
    # STAGE 2: Local Optimization (Least Squares)
    # ---------------------------------------------------------
    print("\nStarting Non-linear Least Squares Fit...")
    
    res_opt = least_squares(
        fun=multi_dataset_loss,
        x0=best_starting_point,
        bounds=(lb, ub),
        args=(t_data_all, E_conc_all),
        method='trf', # Trust Region Reflective handles bounds well
        verbose=1,
        max_nfev=10000
    )
    
    ka_fit, kd_fit, kcat_fit = res_opt.x
    
    print("-" * 30)
    print("Final Fitted Parameters:")
    print(f"ka   = {ka_fit:.4f}")
    print(f"kd   = {kd_fit:.4f}")
    print(f"kcat = {kcat_fit:.4f}")
    print("-" * 30)

    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    unique_E = sorted(list(set(E_conc_all)))
    
    # Create 3x2 grid (adjust as needed if you have more conditions)
    fig, axes = plt.subplots(3, 2, figsize=(10, 12), constrained_layout=True)
    axes_flat = axes.flatten()
    
    # Loop through unique Enzyme concentrations
    for i, E_val in enumerate(unique_E):
        if i >= len(axes_flat): break # Avoid index error if more than 6 conditions
        
        ax = axes_flat[i]
        
        # Find indices matching this E_val
        indices = [idx for idx, val in enumerate(E_conc_all) if np.isclose(val, E_val)]
        
        # Plot Raw Data
        max_t = 0
        for idx in indices:
            tdata = t_data_all[idx]
            if len(tdata) > max_t: max_t = np.max(tdata)
            
            tdata_sorted = np.sort(tdata)
            ecdf = np.arange(1, len(tdata) + 1) / len(tdata)
            ax.plot(tdata_sorted, ecdf, 'o-', markersize=3, alpha=0.6, label='Data')
            
        # Plot Fit
        t_model, Dfrac_model = simulate_cdf(max_t, res_opt.x, E_val)
        ax.plot(t_model, Dfrac_model, 'r--', linewidth=2, label='Fit')
        
        ax.set_title(f'[E] = {E_val*1000:.3g} nM')
        ax.set_xlabel('t (s)')
        ax.set_ylabel('CDF')
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(loc='lower right')

    # Add Parameter Text to the last subplot or figure
    # We use the last subplot for the summary fit curve as in MATLAB
    last_ax = axes_flat[-1]
    last_ax.clear()
    last_ax.set_title("Global Fit Summary")
    
    # Plot all fit curves in one plot
    for E_val in unique_E:
        t_model, Dfrac_model = simulate_cdf(1000, res_opt.x, E_val)
        last_ax.plot(t_model, Dfrac_model, '-', linewidth=2, label=f'[E]={E_val*1000:.0f}')
    
    last_ax.legend(loc='lower right')
    last_ax.grid(True)
    last_ax.set_xlabel('t (s)')
    last_ax.set_ylabel('CDF')
    
    # Add Text Annotation
    param_text = (
        f"$k_a = {ka_fit:.3f}$\n"
        f"$k_d = {kd_fit:.3f}$\n"
        f"$k_{{cat}} = {kcat_fit:.3f}$"
    )
    # Position text roughly in the middle-left of the last plot
    last_ax.text(0.05, 0.7, param_text, transform=last_ax.transAxes, 
                 fontsize=12, verticalalignment='top')

    # Save Figure
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    figname = os.path.join(foldername_save, f"fig1_{timestamp}.png")
    plt.savefig(figname, dpi=300)
    print(f"Figure saved to: {figname}")
    
    plt.show()