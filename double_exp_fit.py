"""
Kinetic Analysis Script for Double-Exponential Dwell Time Fitting
-----------------------------------------------------------------
Description:
    This script performs double-exponential fitting on cumulative distribution 
    functions (CDFs) of dwell time data. It utilizes bootstrapping to estimate 
    the mean and standard deviation of the weighted time constant (tau).

Dependencies:
    - numpy
    - scipy

Author: [Your Name/Lab Name]
Date: 2024
License: MIT
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, Optional

def double_exp_cdf_model(t: np.ndarray, A1: float, tau1: float, tau2: float) -> np.ndarray:
    """
    Double-exponential Cumulative Distribution Function (CDF) model.
    
    Formula:
        F(t) = A1 * (1 - exp(-t/tau1)) + (1 - A1) * (1 - exp(-t/tau2))
    
    Args:
        t (np.ndarray): Array of time points.
        A1 (float): Weight of the first component (0 < A1 < 1).
        tau1 (float): Time constant of the first component.
        tau2 (float): Time constant of the second component.
        
    Returns:
        np.ndarray: Calculated CDF values.
    """
    # Note: Although A2 is not an explicit argument, it is implicitly (1 - A1)
    return A1 * (1 - np.exp(-t / tau1)) + (1 - A1) * (1 - np.exp(-t / tau2))

def single_fit_tau(t_array: np.ndarray) -> float:
    """
    Performs a double-exponential fit on a single data sample.
    
    Args:
        t_array (np.ndarray): 1D array of dwell times.
        
    Returns:
        float: Weighted average time constant (A1*tau1 + A2*tau2).
               Returns NaN if the fit fails.
    """
    # 1. Calculate Empirical CDF (ECDF)
    t_sorted = np.sort(t_array)
    n = len(t_sorted)
    # y-axis: Cumulative probability (1/N, 2/N, ..., 1)
    y_emp = np.arange(1, n + 1) / n
    
    # 2. Initial Guess
    mean_t = np.mean(t_sorted)
    # p0 = [A1, tau1, tau2]
    p0 = [0.5, mean_t / 2, mean_t * 2]
    
    # 3. Parameter Bounds
    # Format: ([low_A1, low_tau1, low_tau2], [high_A1, high_tau1, high_tau2])
    bounds = ([0.01, 1.0, 1.0], [0.99, 1000.0, 5000.0])

    try:
        # Non-linear least squares optimization
        popt, _ = curve_fit(double_exp_cdf_model, t_sorted, y_emp, p0=p0, bounds=bounds, maxfev=10000)
        
        A1, tau1, tau2 = popt
        A2 = 1.0 - A1
        
        # Calculate weighted tau
        tau_weighted = A1 * tau1 + A2 * tau2
        return tau_weighted
        
    except (RuntimeError, ValueError):
        # Return NaN if fit does not converge
        return np.nan

def fit_double_exp_weighted_bootstrap(t_array: np.ndarray, n_boot: int = 100) -> Tuple[float, float]:
    """
    Performs double-exponential weighted fitting with bootstrap error estimation.
    
    Args:
        t_array (np.ndarray): Original dwell time data (list or numpy array).
        n_boot (int): Number of bootstrap resampling iterations (default: 100).
        
    Returns:
        Tuple[float, float]: 
            - tau_mean: Mean of the bootstrapped weighted tau values.
            - tau_std: Standard deviation of the bootstrapped values.
    """
    # Data preprocessing
    data = np.array(t_array, dtype=float)
    # Filter NaN, Inf, and non-positive values
    data = data[np.isfinite(data) & (data > 0)]
    
    if len(data) == 0:
        return np.nan, np.nan

    tau_boot_list = []
    
    # Bootstrap loop
    for _ in range(n_boot):
        # Resample with replacement
        sample = np.random.choice(data, size=len(data), replace=True)
        
        tau = single_fit_tau(sample)
        
        if not np.isnan(tau):
            tau_boot_list.append(tau)
            
    tau_boot_arr = np.array(tau_boot_list)
    
    if len(tau_boot_arr) == 0:
        return np.nan, np.nan
        
    # Calculate statistics
    tau_mean = np.mean(tau_boot_arr)
    tau_std = np.std(tau_boot_arr, ddof=1) # ddof=1 for sample standard deviation
    
    return tau_mean, tau_std

# ==========================================
# Example Usage (Main Block)
# ==========================================
if __name__ == "__main__":
    # Generate synthetic data for demonstration
    # Mixture: 30% fast (tau=10s), 70% slow (tau=100s)
    np.random.seed(42)
    data_fast = np.random.exponential(scale=10, size=300)
    data_slow = np.random.exponential(scale=100, size=700)
    dummy_data = np.concatenate([data_fast, data_slow])
    
    print(f"Running analysis on {len(dummy_data)} synthetic data points...")
    
    mu, sigma = fit_double_exp_weighted_bootstrap(dummy_data, n_boot=100)
    
    print("-" * 40)
    print(f"Estimated Weighted Tau: {mu:.4f} s")
    print(f"Bootstrap Std Dev:      {sigma:.4f} s")
    print("-" * 40)