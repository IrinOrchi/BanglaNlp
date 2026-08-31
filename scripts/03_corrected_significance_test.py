import json
import numpy as np
from scipy import stats

with open('results/02_cv_results.json') as f:
    d = json.load(f)

summary = d['summary']
n_folds = d['n_folds']  # 5
N_TOTAL = 61318
n_test = N_TOTAL / n_folds          # ~12264
n_train = N_TOTAL - n_test          # ~49054
ratio = n_test / n_train            # ~0.25

def corrected_t_test(diffs, n_reps, n_test, n_train):
    """Nadeau & Bengio (2003) corrected resampled t-test for k-fold CV differences."""
    diffs = np.asarray(diffs, dtype=float)
    mean_diff = diffs.mean()
    var_diff = diffs.var(ddof=1)
    correction = (1.0 / n_reps) + (n_test / n_train)
    se = np.sqrt(correction * var_diff)
    if se == 0:
        t_stat = 0.0
    else:
        t_stat = mean_diff / se
    df = n_reps - 1
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df))
    return mean_diff, t_stat, p_val

classifiers = ['LogReg', 'LinearSVC']
configs = ['classweight', 'RandomOverSample', 'SMOTE']

# Need fold-level values, which are stored under 'summary'[key]['macro_f1_folds'] / 'rajshahi_f1_folds'
results = {}
raw_pvals = []
labels_for_fdr = []

for clf in classifiers:
    base_raj = np.array(summary[f'{clf}_baseline']['rajshahi_f1_folds'])
    base_macro = np.array(summary[f'{clf}_baseline']['macro_f1_folds'])
    for cfg in configs:
        var_raj = np.array(summary[f'{clf}_{cfg}']['rajshahi_f1_folds'])
        var_macro = np.array(summary[f'{clf}_{cfg}']['macro_f1_folds'])

        diff_raj = var_raj - base_raj
        diff_macro = var_macro - base_macro

        mean_d_raj, t_raj, p_raj = corrected_t_test(diff_raj, n_folds, n_test, n_train)
        mean_d_macro, t_macro, p_macro = corrected_t_test(diff_macro, n_folds, n_test, n_train)

        # also compute naive (uncorrected) for comparison
        t_raj_naive, p_raj_naive = stats.ttest_rel(var_raj, base_raj)
        t_macro_naive, p_macro_naive = stats.ttest_rel(var_macro, base_macro)

        key = f'{clf}_{cfg}'
        results[key] = {
            'raj_diff': float(mean_d_raj), 'raj_t_corrected': float(t_raj), 'raj_p_corrected': float(p_raj),
            'raj_p_naive': float(p_raj_naive),
            'macro_diff': float(mean_d_macro), 'macro_t_corrected': float(t_macro), 'macro_p_corrected': float(p_macro),
            'macro_p_naive': float(p_macro_naive),
        }
        raw_pvals.append(p_raj); labels_for_fdr.append(f'{key}_raj')
        raw_pvals.append(p_macro); labels_for_fdr.append(f'{key}_macro')

# --- Benjamini-Hochberg FDR correction across all 12 tests ---
def benjamini_hochberg(pvals):
    pvals = np.asarray(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    bh_vals = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p-value down
    bh_vals = np.minimum.accumulate(bh_vals[::-1])[::-1]
    bh_vals = np.clip(bh_vals, 0, 1)
    out = np.empty(n)
    out[order] = bh_vals
    return out

fdr_vals = benjamini_hochberg(raw_pvals)
fdr_map = dict(zip(labels_for_fdr, fdr_vals))

print(f"n_folds={n_folds}, n_test~{n_test:.0f}, n_train~{n_train:.0f}, correction factor=(1/{n_folds} + {ratio:.3f}) = {1/n_folds + ratio:.3f}")
print(f"Naive-to-corrected SE inflation factor: {np.sqrt(1 + n_folds*ratio):.2f}x\n")

print(f"{'Comparison':30s} {'Raj diff':>9s} {'p(naive)':>9s} {'p(corr.)':>9s} {'q(FDR)':>8s} | {'Mac diff':>9s} {'p(naive)':>9s} {'p(corr.)':>9s} {'q(FDR)':>8s}")
for key, r in results.items():
    q_raj = fdr_map[f'{key}_raj']
    q_macro = fdr_map[f'{key}_macro']
    sig_raj = '*' if q_raj < 0.05 else ' '
    sig_macro = '*' if q_macro < 0.05 else ' '
    print(f"{key:30s} {r['raj_diff']:+9.3f} {r['raj_p_naive']:9.4f} {r['raj_p_corrected']:9.4f} {q_raj:7.4f}{sig_raj} | "
          f"{r['macro_diff']:+9.3f} {r['macro_p_naive']:9.4f} {r['macro_p_corrected']:9.4f} {q_macro:7.4f}{sig_macro}")

with open('results/03_corrected_significance_results.json', 'w') as f:
    json.dump({
        'results': results,
        'fdr_q_values': fdr_map,
        'correction_factor': 1/n_folds + ratio,
        'se_inflation_factor': float(np.sqrt(1 + n_folds*ratio)),
    }, f, indent=2)

print("\nSaved to results/03_corrected_significance_results.json")
