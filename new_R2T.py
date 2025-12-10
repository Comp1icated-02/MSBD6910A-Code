import duckdb
import numpy as np
import math
import matplotlib.pyplot as plt
import time
import copy

# ==========================================
# HELPER: TRIMMED MEAN
# ==========================================
def calculate_trimmed_mean(values, trim_count=2):
    """
    Sorts the list of values (errors or times).
    Removes the smallest 'trim_count' items (best) 
    and the largest 'trim_count' items (worst).
    Returns the average of the remaining items.
    """
    if len(values) <= 2 * trim_count:
        # Not enough data to trim, return simple mean
        return np.mean(values)
        
    sorted_values = sorted(values)
    # Slice the list to exclude first N and last N
    trimmed_values = sorted_values[trim_count : -trim_count]
    return np.mean(trimmed_values)

# ==========================================
# 1. CORE R2T ALGORITHM IMPLEMENTATION
# ==========================================

def solve_lp_analytical(contributions, tau):
    """
    Computes Q(I, tau). Equivalent to summing contributions clipped at tau.
    """
    if tau == 0: return 0.0
    clipped_contributions = np.minimum(contributions, tau)
    return clipped_contributions.sum()

def run_r2t(contributions, epsilon=0.8, beta=0.1, gs_q=1_000_000.0):
    """
    Executes the Race-to-the-Top mechanism.
    """
    log_gsq = math.log2(gs_q) if gs_q > 1 else 1.0
    
    # 1. Define Tau Candidates
    max_power = int(math.ceil(math.log2(gs_q)))
    taus = [2**j for j in range(max_power + 1)]
    
    winner_noisy_val = -float('inf')
    debug_results = []
    
    for tau in taus:
        # Step A: Compute Truncated Answer
        q_i_tau = solve_lp_analytical(contributions, tau)
        
        # Step B: Add Noise
        scale = (log_gsq * tau) / epsilon
        noise = np.random.laplace(0, scale)
        
        # Step C: Subtract Penalty
        penalty_factor = math.log(log_gsq / beta) if log_gsq > beta else 1.0
        penalty = log_gsq * penalty_factor * (tau / epsilon)
        
        # Calculate Noisy Estimate
        q_tilde_tau = q_i_tau + noise - penalty
        
        # Step D: Track the maximum
        if q_tilde_tau > winner_noisy_val:
            winner_noisy_val = q_tilde_tau
            
        debug_results.append({
            'tau': tau,
            'q_tau': q_i_tau,
            'q_tilde': q_tilde_tau
        })

    final_output = max(winner_noisy_val, 0)
    return final_output, debug_results

# ==========================================
# 2. DATA LOADING (DUCKDB)
# ==========================================

def load_data():
    print("Initializing DuckDB and loading data...")
    con = duckdb.connect(database=':memory:')
    
    files = {'customer': 'customer.tbl', 'orders': 'orders.tbl', 'lineitem': 'lineitem.tbl'}
    
    # Define columns including dummy for trailing pipe
    customer_cols = {
        'C_CUSTKEY': 'INTEGER', 'C_NAME': 'VARCHAR', 'C_ADDRESS': 'VARCHAR',
        'C_NATIONKEY': 'INTEGER', 'C_PHONE': 'VARCHAR', 'C_ACCTBAL': 'DOUBLE',
        'C_MKTSEGMENT': 'VARCHAR', 'C_COMMENT': 'VARCHAR', 'dummy': 'VARCHAR'
    }
    orders_cols = {
        'O_ORDERKEY': 'INTEGER', 'O_CUSTKEY': 'INTEGER', 'O_ORDERSTATUS': 'VARCHAR',
        'O_TOTALPRICE': 'DOUBLE', 'O_ORDERDATE': 'DATE', 'O_ORDERPRIORITY': 'VARCHAR',
        'O_CLERK': 'VARCHAR', 'O_SHIPPRIORITY': 'INTEGER', 'O_COMMENT': 'VARCHAR',
        'dummy': 'VARCHAR'
    }
    lineitem_cols = {
        'L_ORDERKEY': 'INTEGER', 'L_PARTKEY': 'INTEGER', 'L_SUPPKEY': 'INTEGER',
        'L_LINENUMBER': 'INTEGER', 'L_QUANTITY': 'DOUBLE', 'L_EXTENDEDPRICE': 'DOUBLE',
        'L_DISCOUNT': 'DOUBLE', 'L_TAX': 'DOUBLE', 'L_RETURNFLAG': 'VARCHAR',
        'L_LINESTATUS': 'VARCHAR', 'L_SHIPDATE': 'DATE', 'L_COMMITDATE': 'DATE',
        'L_RECEIPTDATE': 'DATE', 'L_SHIPINSTRUCT': 'VARCHAR', 'L_SHIPMODE': 'VARCHAR',
        'L_COMMENT': 'VARCHAR', 'dummy': 'VARCHAR'
    }

    try:
        print("Loading Customer...")
        con.execute(f"CREATE TABLE customer AS SELECT C_CUSTKEY, C_MKTSEGMENT FROM read_csv('{files['customer']}', delim='|', header=False, columns={customer_cols})")
        print("Loading Orders...")
        con.execute(f"CREATE TABLE orders AS SELECT O_ORDERKEY, O_CUSTKEY, O_ORDERDATE FROM read_csv('{files['orders']}', delim='|', header=False, columns={orders_cols})")
        print("Loading Lineitem...")
        con.execute(f"CREATE TABLE lineitem AS SELECT L_ORDERKEY, L_EXTENDEDPRICE, L_DISCOUNT, L_SHIPDATE FROM read_csv('{files['lineitem']}', delim='|', header=False, columns={lineitem_cols})")
    except Exception as e:
        print(f"\nCRITICAL ERROR loading files: {e}")
        return None, None
    
    
    print("Executing Query Join...")
    query = """
        SELECT SUM(l.L_EXTENDEDPRICE * (1 - l.L_DISCOUNT)) as revenue
        FROM customer c
        JOIN orders o ON c.C_CUSTKEY = o.O_CUSTKEY
        JOIN lineitem l ON o.O_ORDERKEY = l.L_ORDERKEY
        WHERE c.C_MKTSEGMENT = 'BUILDING'
          AND o.O_ORDERDATE < DATE '1995-03-15'
          AND l.L_SHIPDATE > DATE '1995-03-15'
        GROUP BY c.C_CUSTKEY
    """
    
    df_res = con.execute(query).fetchdf()
    contributions = df_res['revenue'].to_numpy()
    true_answer = contributions.sum()
    con.close()
    print(f"Data Loaded Successfully. True Sum: {true_answer:,.2f}. Contributors: {len(contributions)}")
    print(f"Max single contribution: {np.max(contributions):,.2f}")
    return contributions, true_answer

    

# ==========================================
# 3. EXPERIMENT REPRODUCTION SUITE
# ==========================================

def experiment_figure_1_concept(contributions, true_answer):
    """
    Reproduces Figure 1 (Algorithm Concept). Single Run.
    """
    print("\n[Exp 1] Generating Figure 1 (Algorithm Concept)...")
    final_res, debug_data = run_r2t(contributions, epsilon=0.8, beta=0.1, gs_q=1e6)
    
    taus = [r['tau'] for r in debug_data]
    q_vals = [r['q_tau'] for r in debug_data]
    tilde_vals = [max(r['q_tilde'], 0) for r in debug_data]
    
    plt.figure(figsize=(10, 6))
    plt.axhline(y=true_answer, color='grey', linestyle='--', label='True Answer Q(I)')
    plt.scatter(taus, q_vals, edgecolor='blue', facecolors='none', s=80, label='Truncated Q(I, tau)')
    plt.scatter(taus, tilde_vals, color='red', s=80, alpha=0.6, label='Noisy Score Q~(I, tau)')
    plt.axhline(y=final_res, color='purple', linestyle=':', linewidth=2, label='R2T Result')
    plt.xscale('log', base=2)
    plt.xlabel(r'$\tau$ (Log Scale)')
    plt.ylabel('Query Output')
    plt.title('Replication of Figure 1: R2T Mechanism Concept')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('exp_fig1_concept.png')
    plt.close()
    print("-> Saved 'exp_fig1_concept.png'")

def experiment_table_5_utility(contributions, true_answer):
    """
    Reproduces Table 5.
    UPDATED: Runs 10 times, removes best 2 and worst 2.
    """
    print("\n[Exp 2] Reproducing Table 5 (Utility Statistics)...")
    runs = 10
    trim = 2
    print(f"Running {runs} iterations (removing best {trim}/worst {trim})...")
    
    errors = []
    times = []
    
    for _ in range(runs):
        start = time.time()
        res, _ = run_r2t(contributions, epsilon=0.8, beta=0.1, gs_q=1e6)
        dur = time.time() - start
        
        rel_err = abs(res - true_answer) / true_answer if true_answer > 0 else 0
        errors.append(rel_err)
        times.append(dur)
        
    # Apply Trimmed Mean
    avg_error = calculate_trimmed_mean(errors, trim_count=trim)
    avg_time = calculate_trimmed_mean(times, trim_count=trim)
    
    print("-" * 40)
    print(f"Table 5 Replication Results (Trimmed Mean):")
    print(f"Average Relative Error: {avg_error:.4%}")
    print(f"Average Runtime:        {avg_time:.5f} sec")
    print("-" * 40)
    return avg_error

def experiment_figure_7_scalability(contributions, true_answer):
    """
    Reproduces Figure 7 (Scalability).
    UPDATED: Runs 10 times per scale, removes best 2 and worst 2.
    """
    print("\n[Exp 3] Reproducing Figure 7 (Scalability)...")
    scales = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0] 
    avg_errors_per_scale = []
    
    runs = 100
    trim = 20
    
    for s in scales:
        if s < 1.0:
            size = int(len(contributions) * s)
            current_data = contributions[:size]
        else:
            current_data = np.tile(contributions, int(s))
            
        current_true = current_data.sum()
        curr_errors = []
        
        for _ in range(runs):
            res, _ = run_r2t(current_data, epsilon=0.8, beta=0.1, gs_q=1e6)
            err = abs(res - current_true) / current_true if current_true > 0 else 0
            curr_errors.append(err)
            
        # Use Trimmed Mean
        avg_err = calculate_trimmed_mean(curr_errors, trim_count=trim)
        avg_errors_per_scale.append(avg_err)
        print(f"  Scale {s}x: Avg Error = {avg_err:.4%}")

    plt.figure(figsize=(10, 6))
    plt.plot(scales, avg_errors_per_scale, marker='o', linestyle='-', color='green', label='R2T Error')
    plt.xscale('log', base=2)
    plt.yscale('linear') 
    plt.ylim(0, max(avg_errors_per_scale)*1.2 + 0.01)
    plt.xlabel('Data Scale Factor')
    plt.ylabel('Relative Error')
    plt.title('Replication of Figure 7: Scalability (Trimmed Mean)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('exp_fig7_scalability.png')
    plt.close()
    print("-> Saved 'exp_fig7_scalability.png'")

def experiment_figure_8_sensitivity(contributions, true_answer):
    """
    Reproduces Figure 8 (Sensitivity).
    UPDATED: Runs 10 times per GS_Q, removes best 2 and worst 2.
    """
    print("\n[Exp 4] Reproducing Figure 8 (Dependency on GS_Q)...")
    gsq_values = [10**6, 10**7, 10**8, 10**9, 10**10, 10**11]
    avg_errors = []
    
    runs = 100
    trim = 20
    
    for g in gsq_values:
        curr_errors = []
        for _ in range(runs):
            res, _ = run_r2t(contributions, epsilon=0.8, beta=0.1, gs_q=float(g))
            err = abs(res - true_answer) / true_answer if true_answer > 0 else 0
            curr_errors.append(err)
        
        # Use Trimmed Mean (Critical for this experiment to remove outliers!)
        avg_e = calculate_trimmed_mean(curr_errors, trim_count=trim)
        avg_errors.append(avg_e)
        print(f"  GS_Q = 10^{int(math.log10(g))}: Avg Error = {avg_e:.4%}")
        
    plt.figure(figsize=(10, 6))
    plt.plot(gsq_values, avg_errors, marker='s', linestyle='-', color='blue', label='R2T Error')
    plt.xscale('log', base=10)
    plt.xlabel(r'Global Sensitivity Bound ($GS_Q$)')
    plt.ylabel('Relative Error')
    plt.title('Replication of Figure 8: Robustness to $GS_Q$ (Trimmed Mean)')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    plt.savefig('exp_fig8_gsq_dependency.png')
    plt.close()
    print("-> Saved 'exp_fig8_gsq_dependency.png'")

def experiment_parameters_analysis(contributions, true_answer):
    """
    Analyzes the impact of Epsilon and Beta on relative error.
    """
    print("\n[Exp 5] Analyzing Parameters (Epsilon & Beta)...")
    runs = 10
    trim = 2
    
    # --- PART A: Varying Epsilon (Privacy Budget) ---
    # We fix beta = 0.1, GS_Q = 10^6
    eps_values = [0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0]
    eps_errors = []
    
    print("A. Testing Epsilon values...")
    for e in eps_values:
        curr_errors = []
        for _ in range(runs):
            res, _ = run_r2t(contributions, epsilon=float(e), beta=0.1, gs_q=1e6)
            err = abs(res - true_answer) / true_answer if true_answer > 0 else 0
            curr_errors.append(err)
        
        avg_err = calculate_trimmed_mean(curr_errors, trim)
        eps_errors.append(avg_err)
        print(f"  Epsilon = {e:<4}: Avg Error = {avg_err:.4%}")

    # Plot Epsilon
    plt.figure(figsize=(8, 5))
    plt.plot(eps_values, eps_errors, marker='o', color='purple')
    plt.xlabel(r'Privacy Budget ($\epsilon$)')
    plt.ylabel('Relative Error')
    plt.title(r'Impact of $\epsilon$ on Error (Inverse Relationship)')
    plt.grid(True, alpha=0.3)
    plt.savefig('exp_fig_epsilon.png')
    plt.close()

    # --- PART B: Varying Beta (Failure Probability) ---
    # We fix epsilon = 0.8, GS_Q = 10^6
    # We test orders of magnitude to see any effect
    beta_values = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5]
    beta_errors = []
    
    print("\nB. Testing Beta values...")
    for b in beta_values:
        curr_errors = []
        for _ in range(runs):
            res, _ = run_r2t(contributions, epsilon=0.8, beta=float(b), gs_q=1e6)
            err = abs(res - true_answer) / true_answer if true_answer > 0 else 0
            curr_errors.append(err)
            
        avg_err = calculate_trimmed_mean(curr_errors, trim)
        beta_errors.append(avg_err)
        print(f"  Beta = {b:<5}: Avg Error = {avg_err:.4%}")

    # Plot Beta
    plt.figure(figsize=(8, 5))
    plt.plot(beta_values, beta_errors, marker='s', color='orange')
    plt.xscale('log') # Log scale because beta varies by orders of magnitude
    plt.xlabel(r'Failure Probability ($\beta$)')
    plt.ylabel('Relative Error')
    plt.title(r'Impact of $\beta$ on Error (Logarithmic)')
    plt.grid(True, alpha=0.3)
    plt.savefig('exp_fig_beta.png')
    plt.close()
    
    print("-> Saved 'exp_fig_epsilon.png' and 'exp_fig_beta.png'")

# Don't forget to call this in your main block:


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    contribs, true_sum = load_data()
    
    if contribs is not None and len(contribs) > 0:
        experiment_figure_1_concept(contribs, true_sum)
        experiment_table_5_utility(contribs, true_sum)
        experiment_figure_7_scalability(contribs, true_sum)
        experiment_figure_8_sensitivity(contribs, true_sum)
        experiment_parameters_analysis(contribs, true_sum)
        print("\nAll experiments completed.")
    else:
        print("Skipping experiments due to data load failure.")