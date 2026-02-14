import time
import numpy as np
import mpmath
import coul90lib  # Your compiled Fortran module

def benchmark():
    print("="*60)
    print("COULOMB FUNCTION BENCHMARK: Fortran (COUL90) vs Mpmath")
    print("="*60)

    # -------------------------------------------------------------------------
    # 1. SETUP TEST PARAMETERS
    # -------------------------------------------------------------------------
    # Physics case: Continuum electron (E > 0) in attractive field
    # E = 0.5 a.u., Z = 1 (Hydrogen-like) -> k ~ 1.0
    # eta = -Z/k ~ -1.0
    # rho = k*r ~ 10.0 (Far from nucleus)
    
    x_val = 10.0
    eta_val = -1.0
    L_val = 0.0
    L_range = 0      # Only calculate for L=0
    kfn = 0          # 0 = Coulomb functions
    ifail = 0        # Initial error flag

    # -------------------------------------------------------------------------
    # 2. ACCURACY TEST
    # -------------------------------------------------------------------------
    print("\n--- 1. ACCURACY CHECK ---")
    
    # A. Calculate Ground Truth using Mpmath (50 decimal precision)
    mpmath.mp.dps = 50
    start_mp = time.time()
    F_mp = float(mpmath.coulombf(L_val, eta_val, x_val))
    G_mp = float(mpmath.coulombg(L_val, eta_val, x_val))
    dt_mp_single = time.time() - start_mp

    # B. Calculate using Fortran COUL90
    # Note: Based on your docstring, these are INPUT arrays that get modified in-place.
    # We allocate size 1 arrays because L_range=0 (just one state).
    fc = np.zeros(101, dtype=np.float64)
    gc = np.zeros(101, dtype=np.float64)
    fcp = np.zeros(101, dtype=np.float64)
    gcp = np.zeros(101, dtype=np.float64)

    # Call signature based on your docstring:
    # coul90(x, eta, xlmin, lrange, fc, gc, fcp, gcp, kfn, ifail)
    coul90lib.coul90(x_val, eta_val, L_val, L_range, fc, gc, fcp, gcp, kfn, ifail)
    
    F_for = fc[0]
    G_for = gc[0]

    # C. Compare
    err_F = abs(F_for - F_mp)
    err_G = abs(G_for - G_mp)

    print(f"Parameters: rho={x_val}, eta={eta_val}, L={L_val}")
    print("-" * 40)
    print(f"{'Func':<5} {'Mpmath (Exact)':<20} {'Fortran (COUL90)':<20} {'Diff':<10}")
    print("-" * 40)
    print(f"F     {F_mp:<20.12f} {F_for:<20.12f} {err_F:.2e}")
    print(f"G     {G_mp:<20.12f} {G_for:<20.12f} {err_G:.2e}")
    print("-" * 40)

    if err_F < 1e-12 and err_G < 1e-12:
        print("✅ ACCURACY PASSED: Fortran matches Mpmath to high precision.")
    else:
        print("❌ ACCURACY WARNING: Discrepancy detected.")

    # -------------------------------------------------------------------------
    # 3. SPEED TEST
    # -------------------------------------------------------------------------
    print("\n--- 2. SPEED BENCHMARK ---")
    
    N_runs = 10000  # Number of evaluations
    
    # A. Benchmark Fortran
    print(f"Running {N_runs} iterations for Fortran...")
    start_for = time.time()
    
    # We loop in Python, but the math happens in compiled Fortran
    for i in range(N_runs):
        coul90lib.coul90(x_val, eta_val, L_val, L_range, fc, gc, fcp, gcp, kfn, ifail)
        
    end_for = time.time()
    time_fortran = end_for - start_for
    fps_fortran = N_runs / time_fortran

    # B. Benchmark Mpmath (Estimate)
    # Mpmath is too slow to run 10,000 times in a test script. 
    # We measure 100 times and extrapolate.
    N_mp_runs = 100
    print(f"Running {N_mp_runs} iterations for Mpmath (extrapolating)...")
    
    # Lower precision to standard double (15 dps) to be "fair" to standard float math
    # otherwise mpmath is unfairly slow doing 50 dps.
    mpmath.mp.dps = 15 
    
    start_mp_bench = time.time()
    for i in range(N_mp_runs):
        _ = float(mpmath.coulombf(L_val, eta_val, x_val))
        _ = float(mpmath.coulombg(L_val, eta_val, x_val))
    end_mp_bench = time.time()
    
    time_mp_extrapolated = (end_mp_bench - start_mp_bench) * (N_runs / N_mp_runs)
    fps_mp = N_runs / time_mp_extrapolated

    # -------------------------------------------------------------------------
    # 4. RESULTS
    # -------------------------------------------------------------------------
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    print(f"Fortran Time ({N_runs} runs): {time_fortran:.6f} sec")
    print(f"Mpmath Time  ({N_runs} runs): {time_mp_extrapolated:.6f} sec (extrapolated)")
    print("-" * 60)
    print(f"Speedup Factor: {time_mp_extrapolated / time_fortran:.1f}x FASTER")
    print("="*60)

if __name__ == "__main__":
    benchmark()