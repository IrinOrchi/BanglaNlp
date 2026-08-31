import re
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support

RANDOM_STATE = 42
N_FOLDS = 5
CLUSTER = {'Kishoreganj', 'Narsingdi', 'Tangail', 'Narail', 'Rangpur'}
DATA_PATH = 'BanglaDial-main/BanglaDial_ A Merged and Imbalanced text Dataset for Bengali Regional dialect analysis. - Sheet1.csv'

df = pd.read_csv(DATA_PATH)
df.columns = ['sentence', 'label']
url_re = re.compile(r'http\S+|www\.\S+')
bangla_re = re.compile(r'[^\u0980-\u09FF\s.,!?;:\'\"()\-]')
df['sentence'] = df['sentence'].astype(str).apply(lambda x: url_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: bangla_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df = df[df['sentence'].str.len() >= 2]
df = df.drop_duplicates(subset=['sentence', 'label']).reset_index(drop=True)
print("Cleaned dataset:", df.shape)

X_text = df['sentence'].values
y = df['label'].values
labels_sorted = sorted(set(y))

def build_features(Xtr_text, Xte_text):
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)
    char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=8000)
    Xw_tr = word_vec.fit_transform(Xtr_text); Xw_te = word_vec.transform(Xte_text)
    Xc_tr = char_vec.fit_transform(Xtr_text); Xc_te = char_vec.transform(Xte_text)
    return hstack([Xw_tr, Xc_tr]).tocsr(), hstack([Xw_te, Xc_te]).tocsr()

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

flat_macro, hard_hier_macro, oracle_hier_macro = [], [], []
flat_narsingdi, hard_narsingdi, oracle_narsingdi = [], [], []
flat_tangail, hard_tangail, oracle_tangail = [], [], []
flat_raj, hard_raj, oracle_raj = [], [], []
stage1_acc, stage1_prec_cluster, stage1_rec_cluster, stage1_f1_cluster = [], [], [], []
stage1_prec_other, stage1_rec_other, stage1_f1_other = [], [], []

fold_num = 0
for train_idx, test_idx in skf.split(X_text, y):
    fold_num += 1
    t0 = time.time()
    Xtr_text, Xte_text = X_text[train_idx], X_text[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    X_train, X_test = build_features(Xtr_text, Xte_text)

    # FLAT baseline
    flat_clf = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    flat_clf.fit(X_train, ytr)
    flat_pred = flat_clf.predict(X_test)
    flat_macro.append(f1_score(yte, flat_pred, average='macro'))
    pc = dict(zip(labels_sorted, f1_score(yte, flat_pred, average=None, labels=labels_sorted)))
    flat_narsingdi.append(pc['Narsingdi']); flat_tangail.append(pc['Tangail']); flat_raj.append(pc['Rajshahi'])

    # Stage 1: cluster vs other
    ytr_group = np.array(['cluster' if lbl in CLUSTER else 'other' for lbl in ytr])
    yte_group = np.array(['cluster' if lbl in CLUSTER else 'other' for lbl in yte])
    stage1 = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage1.fit(X_train, ytr_group)
    stage1_pred_group = stage1.predict(X_test)
    stage1_acc.append((stage1_pred_group == yte_group).mean())
    p, r, f, _ = precision_recall_fscore_support(yte_group, stage1_pred_group, labels=['cluster', 'other'])
    stage1_prec_cluster.append(p[0]); stage1_rec_cluster.append(r[0]); stage1_f1_cluster.append(f[0])
    stage1_prec_other.append(p[1]); stage1_rec_other.append(r[1]); stage1_f1_other.append(f[1])

    # Stage 2 classifiers (trained on TRUE group membership, as before)
    cluster_train_mask = (ytr_group == 'cluster')
    other_train_mask = ~cluster_train_mask
    stage2_cluster = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage2_cluster.fit(X_train[cluster_train_mask], ytr[cluster_train_mask])
    stage2_other = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage2_other.fit(X_train[other_train_mask], ytr[other_train_mask])

    # --- HARD routing (as before): route by PREDICTED stage-1 group ---
    hard_pred = np.empty(len(yte), dtype=object)
    cluster_test_mask_pred = (stage1_pred_group == 'cluster')
    other_test_mask_pred = ~cluster_test_mask_pred
    if cluster_test_mask_pred.sum() > 0:
        hard_pred[cluster_test_mask_pred] = stage2_cluster.predict(X_test[cluster_test_mask_pred])
    if other_test_mask_pred.sum() > 0:
        hard_pred[other_test_mask_pred] = stage2_other.predict(X_test[other_test_mask_pred])
    hard_hier_macro.append(f1_score(yte, hard_pred, average='macro'))
    pc_h = dict(zip(labels_sorted, f1_score(yte, hard_pred, average=None, labels=labels_sorted)))
    hard_narsingdi.append(pc_h['Narsingdi']); hard_tangail.append(pc_h['Tangail']); hard_raj.append(pc_h['Rajshahi'])

    # --- ORACLE routing: route by TRUE group membership (upper bound on hierarchical approach) ---
    oracle_pred = np.empty(len(yte), dtype=object)
    cluster_test_mask_true = (yte_group == 'cluster')
    other_test_mask_true = ~cluster_test_mask_true
    if cluster_test_mask_true.sum() > 0:
        oracle_pred[cluster_test_mask_true] = stage2_cluster.predict(X_test[cluster_test_mask_true])
    if other_test_mask_true.sum() > 0:
        oracle_pred[other_test_mask_true] = stage2_other.predict(X_test[other_test_mask_true])
    oracle_hier_macro.append(f1_score(yte, oracle_pred, average='macro'))
    pc_o = dict(zip(labels_sorted, f1_score(yte, oracle_pred, average=None, labels=labels_sorted)))
    oracle_narsingdi.append(pc_o['Narsingdi']); oracle_tangail.append(pc_o['Tangail']); oracle_raj.append(pc_o['Rajshahi'])

    print(f"Fold {fold_num}/{N_FOLDS}: flat={flat_macro[-1]:.3f} hard_hier={hard_hier_macro[-1]:.3f} "
          f"oracle_hier={oracle_hier_macro[-1]:.3f} stage1_acc={stage1_acc[-1]:.3f} ({time.time()-t0:.1f}s)")

def summarize(vals):
    a = np.array(vals)
    return float(a.mean()), float(a.std(ddof=1))

def corrected_t(diffs, n_reps=5, ratio=0.25):
    diffs = np.asarray(diffs, dtype=float)
    mean_diff = diffs.mean()
    var_diff = diffs.var(ddof=1)
    se = np.sqrt(((1.0/n_reps) + ratio) * var_diff) if var_diff > 0 else 1e-12
    t_stat = mean_diff / se
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n_reps - 1))
    return mean_diff, t_stat, p_val

def benjamini_hochberg(pvals):
    pvals = np.asarray(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    bh = ranked * n / (np.arange(n) + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0, 1)
    out = np.empty(n); out[order] = bh
    return out

results = {
    'flat_macro': summarize(flat_macro), 'hard_hier_macro': summarize(hard_hier_macro), 'oracle_hier_macro': summarize(oracle_hier_macro),
    'flat_rajshahi': summarize(flat_raj), 'hard_hier_rajshahi': summarize(hard_raj), 'oracle_hier_rajshahi': summarize(oracle_raj),
    'flat_narsingdi': summarize(flat_narsingdi), 'hard_hier_narsingdi': summarize(hard_narsingdi), 'oracle_hier_narsingdi': summarize(oracle_narsingdi),
    'flat_tangail': summarize(flat_tangail), 'hard_hier_tangail': summarize(hard_tangail), 'oracle_hier_tangail': summarize(oracle_tangail),
    'stage1_acc': summarize(stage1_acc),
    'stage1_precision_cluster': summarize(stage1_prec_cluster), 'stage1_recall_cluster': summarize(stage1_rec_cluster), 'stage1_f1_cluster': summarize(stage1_f1_cluster),
    'stage1_precision_other': summarize(stage1_prec_other), 'stage1_recall_other': summarize(stage1_rec_other), 'stage1_f1_other': summarize(stage1_f1_other),
}

print("\n=== Summary ===")
for k, (m, s) in results.items():
    print(f"{k:28s} {m:.4f} +- {s:.4f}")

# Significance: hard-vs-flat and oracle-vs-flat, for macro/rajshahi/narsingdi/tangail = 8 tests, BH-corrected
comparisons = [
    ('hard_macro', hard_hier_macro, flat_macro), ('oracle_macro', oracle_hier_macro, flat_macro),
    ('hard_rajshahi', hard_raj, flat_raj), ('oracle_rajshahi', oracle_raj, flat_raj),
    ('hard_narsingdi', hard_narsingdi, flat_narsingdi), ('oracle_narsingdi', oracle_narsingdi, flat_narsingdi),
    ('hard_tangail', hard_tangail, flat_tangail), ('oracle_tangail', oracle_tangail, flat_tangail),
]
pvals = []
diffs = []
names = []
for name, variant, base in comparisons:
    diff = np.array(variant) - np.array(base)
    mean_d, t, p = corrected_t(diff)
    pvals.append(p); diffs.append(mean_d); names.append(name)

qvals = benjamini_hochberg(pvals)
print("\n=== Table VI significance (corrected + BH across 8 tests) ===")
sig_results = {}
for name, d, p, q in zip(names, diffs, pvals, qvals):
    print(f"{name:20s} diff={d:+.4f}  p={p:.4f}  q={q:.4f}  {'*' if q<0.05 else ''}")
    sig_results[name] = {'diff': float(d), 'p': float(p), 'q': float(q)}

with open('results/06_hierarchical_oracle_results.json', 'w') as f:
    json.dump({'results': results, 'significance': sig_results}, f, indent=2)

print("\nSaved to results/06_hierarchical_oracle_results.json")
