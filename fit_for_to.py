import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from joblib import Parallel, delayed
import time

# ==========================================
# 1. ODE Model & Simulation Functions
# ==========================================

def odesys(t, y, k1, ka, kd, kcat, kon, RNA, Enz):
    """
    ODE System defining the reaction kinetics.
    States: [DNA, DNA', DNA'', DNA''/Enz, DNA'/Enz, DR]
    """
    DNA    = y[0]
    DNAp   = y[1]  # DNA'
    DNApp  = y[2]  # DNA''
    DEpp   = y[3]  # DNA''/Enzyme
    DEp    = y[4]  # DNA'/Enzyme
    # DR   = y[5]  # Product (Implicitly calculated or tracked if needed)
    
    # Differential equations
    dDNA   = -k1 * DNA * RNA + kcat * DEp
    
    dDNAp  = (k1 * DNA * RNA 
              - k1 * DNAp * RNA 
              - kon * DNAp 
              - ka * DNAp * Enz + kd * DEp 
              + kcat * DEpp)
              
    dDNApp =  k1 * DNAp * RNA - ka * DNApp * Enz + kd * DEpp
    
    dDEpp  =  ka * DNApp * Enz - (kd + kcat) * DEpp
    
    dDEp   =  ka * DNAp * Enz - (kd + kcat + kon) * DEp
    
    dDR    =  kon * DNAp + kon * DEp
    
    return [dDNA, dDNAp, dDNApp, dDEpp, dDEp, dDR]

def simulate_cdf(tmax, params, Econc, Rconc):
    """
    Simulates the system and returns time points and the fraction of product (DR).
    """
    k1, ka, kd, kcat, kon = params
    
    # Initial conditions: [DNA, DNA', DNA'', DNA''/Enz, DNA'/Enz, DR]
    y0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    # Solve ODE
    # Using 'RK45' which is similar to MATLAB's ode45
    # t_eval allows us to specify the points we want returned (linspace equivalent)
    t_eval = np.linspace(0, tmax, 500)
    
    sol = solve_ivp(
        fun=lambda t, y: odesys(t, y, k1, ka, kd, kcat, kon, Rconc, Econc),
        t_span=(0, tmax),
        y0=y0,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-6, atol=1e-8
    )
    
    return sol.t, sol.y[5, :] # Return time and DR (6th state index 5)

# ==========================================
# 2. Loss Functions
# ==========================================

def calculate_single_loss(params, tdata, Econc, Rconc):
    """
    Calculates residuals for a single dataset.
    """
    if len(tdata) == 0:
        return np.array([])
        
    tmax = np.max(tdata) * 1.5
    t_model, Dfrac = simulate_cdf(tmax, params, Econc, Rconc)
    
    # Interpolate model output to experimental time points
    # Sort data for ECDF calculation
    tdata_sorted = np.sort(tdata)
    
    # Linear interpolation (extrapolate handled by numpy interp implicitly flat)
    D_model_interp = np.interp(tdata_sorted, t_model, Dfrac)
    
    # Experimental CDF
    n = len(tdata)
    ecdf = np.arange(1, n + 1) / n
    
    # Calculate residuals weighted by sqrt(N)
    res = D_model_interp - ecdf
    res = res / np.sqrt(n)
    
    return res

def multi_dataset_loss(params, t_data_all, E_conc_all, R_conc_all):
    """
    Concatenates residuals from all datasets.
    """
    all_residuals = []
    
    for i in range(len(t_data_all)):
        res = calculate_single_loss(params, t_data_all[i], E_conc_all[i], R_conc_all[i])
        all_residuals.append(res)
        
    return np.concatenate(all_residuals) if all_residuals else np.array([])

def sum_squared_error(params, t_data_all, E_conc_all, R_conc_all):
    """
    Wrapper for random search (returns scalar SSE).
    """
    residuals = multi_dataset_loss(params, t_data_all, E_conc_all, R_conc_all)
    return np.sum(residuals**2)

# ==========================================
# 3. Main Execution Block
# ==========================================

if __name__ == "__main__":
    
    # ---------------------------------------------------------
    # DATA PREPARATION SECTION
    # NOTE: User must populate these lists with their data.
    # ---------------------------------------------------------
    t_data_all = []   # List of numpy arrays containing dwell times
    E_conc_all = []   # List of Enzyme concentrations (float)
    R_conc_all = []   # List of RNA concentrations (float)
    
 

    # ---------------------------------------------------------
    # OPTIMIZATION SETTINGS
    # ---------------------------------------------------------
    # Params: k1, ka, kd, kcat, kon
    original_lb = np.array([0.1, 1.0, 0.1, 1.0, 0.1])
    original_ub = np.array([100.0, 5.0, 1.0, 20.0, 100.0])
    
    num_trials = 1000
    max_rounds = 5
    shrink_ratio = 0.5
    
    best_error = np.inf
    best_params = None
    all_history = [] # Stores [round, error, *params]

    # ---------------------------------------------------------
    # STAGE 1: Adaptive Random Search
    # ---------------------------------------------------------
    print("Starting Adaptive Random Search...")
    
    for rnd in range(1, max_rounds + 1):
        print(f"\n===== Round {rnd}/{max_rounds} =====")
        
        # Update bounds
        if best_params is None:
            lb_now = original_lb
            ub_now = original_ub
        else:
            lb_now = np.maximum(original_lb, best_params * (1 - shrink_ratio))
            ub_now = np.minimum(original_ub, best_params * (1 + shrink_ratio))
            
        print(f"Current Lower Bounds: {lb_now}")
        print(f"Current Upper Bounds: {ub_now}")
        
        # Generate random parameter sets
        # shape: (num_trials, num_params)
        random_params_batch = np.random.uniform(lb_now, ub_now, size=(num_trials, len(lb_now)))
        
        # Run parallel evaluation
        # n_jobs=-1 uses all available cores
        results = Parallel(n_jobs=-1)(
            delayed(sum_squared_error)(p, t_data_all, E_conc_all, R_conc_all) 
            for p in random_params_batch
        )
        
        errors = np.array(results)
        
        # Find best in this round
        min_idx = np.argmin(errors)
        round_best_error = errors[min_idx]
        round_best_params = random_params_batch[min_idx]
        
        print(f"Round Best Error: {round_best_error:.4f}")
        
        # Update global best
        if round_best_error < best_error:
            best_error = round_best_error
            best_params = round_best_params
            print(">>> New Global Best Found!")
            
        all_history.append([rnd, round_best_error] + list(round_best_params))

    # ---------------------------------------------------------
    # STAGE 2: Final Local Optimization (Least Squares)
    # ---------------------------------------------------------
    print("\n>>> Running final local optimization (Trust Region Reflective)...")
    
    # Scipy least_squares requires bounds as ([lows], [highs])
    res_opt = least_squares(
        fun=multi_dataset_loss,
        x0=best_params,
        bounds=(original_lb, original_ub),
        args=(t_data_all, E_conc_all, R_conc_all),
        method='trf',  # Trust Region Reflective (handles bounds well)
        verbose=1,
        max_nfev=10000
    )
    
    final_params = res_opt.x
    k1_fit, ka_fit, kd_fit, kcat_fit, kon_fit = final_params
    
    print("\nFinal Fitted Parameters:")
    print(f"k1   = {k1_fit:.4f}")
    print(f"ka   = {ka_fit:.4f}")
    print(f"kd   = {kd_fit:.4f}")
    print(f"kcat = {kcat_fit:.4f}")
    print(f"kon  = {kon_fit:.4f}")
    print(f"Final Cost: {res_opt.cost:.4f}")

    # ---------------------------------------------------------
    # PLOTTING RESULTS
    # ---------------------------------------------------------
    # Identify unique conditions for grid plotting
    unique_R = sorted(list(set(R_conc_all)))
    unique_E = sorted(list(set(E_conc_all)))
    
    nrows = len(unique_R)
    ncols = len(unique_E)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), constrained_layout=True)
    if nrows == 1 and ncols == 1: axes = np.array([[axes]])
    elif nrows == 1: axes = axes[np.newaxis, :]
    elif ncols == 1: axes = axes[:, np.newaxis]
    
    plotted_panels = 0
    
    for r_idx, r_val in enumerate(unique_R):
        for e_idx, e_val in enumerate(unique_E):
            ax = axes[r_idx, e_idx]
            
            # Find matching dataset index
            match_indices = [i for i, (e, r) in enumerate(zip(E_conc_all, R_conc_all)) 
                             if np.isclose(e, e_val) and np.isclose(r, r_val)]
            
            if not match_indices:
                ax.axis('off')
                continue
                
            idx = match_indices[0]
            tdata = t_data_all[idx]
            tdata_sorted = np.sort(tdata)
            ecdf = np.arange(1, len(tdata) + 1) / len(tdata)
            
            # Simulate using final parameters
            tmax = np.max(tdata) * 1.2
            t_model, Dfrac_model = simulate_cdf(tmax, final_params, e_val, r_val)
            
            # Plot
            ax.plot(tdata_sorted, ecdf, 'o-', markersize=3, label='Data', alpha=0.6)
            ax.plot(t_model, Dfrac_model, 'r-', linewidth=2, label='Fit')
            
            ax.set_title(f'[RNA]={r_val*1e3:.0f} nM, [E]={e_val*1e3:.0f} nM')
            ax.set_ylim([0, 1.05])
            ax.grid(True, alpha=0.3)
            
            if r_idx == nrows - 1: ax.set_xlabel('t (s)')
            if e_idx == 0: ax.set_ylabel('CDF')
            
            plotted_panels += 1

    # Add parameter text to the figure or a specific subplot
    plt.figure(figsize=(4, 3))
    plt.axis('off')
    param_text = (
        f"$k_1 = {k1_fit:.3f}$\n"
        f"$k_a = {ka_fit:.3f}$\n"
        f"$k_d = {kd_fit:.3f}$\n"
        f"$k_{{cat}} = {kcat_fit:.3f}$\n"
        f"$k_{{on}} = {kon_fit:.3f}$"
    )
    plt.text(0.1, 0.5, param_text, fontsize=14, va='center')
    plt.title("Fitted Parameters")
    
    plt.show()