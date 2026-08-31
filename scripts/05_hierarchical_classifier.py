import re
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

RANDOM_STATE = 42
N_FOLDS = 5
CLUSTER = {'Kishoreganj', 'Narsingdi', 'Tangail', 'Narail', 'Rangpur'}

df = pd.read_csv('BanglaDial-main/BanglaDial_ A Merged and Imbalanced text Dataset for Bengali Regional dialect analysis. - Sheet1.csv')
df.columns = ['sentence', 'label']
url_re = re.compile(r'http\S+|www\.\S+')
bangla_re = re.compile(r'[^\u0980-\u09FF\s.,!?;:\'\"()\-]')
df['sentence'] = df['sentence'].astype(str).apply(lambda x: url_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: bangla_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df = df[df['sentence'].str.len() >= 2]
df = df.drop_duplicates(subset=['sentence', 'label']).reset_index(drop=True)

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

flat_macro, flat_raj = [], []
flat_narsingdi, flat_tangail = [], []
hier_macro, hier_raj = [], []
hier_narsingdi, hier_tangail = [], []
hier_stage1_acc = []

fold_num = 0
for train_idx, test_idx in skf.split(X_text, y):
    fold_num += 1
    t0 = time.time()
    Xtr_text, Xte_text = X_text[train_idx], X_text[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    X_train, X_test = build_features(Xtr_text, Xte_text)

    # ---------- FLAT baseline (LinearSVC, unweighted) ----------
    flat_clf = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    flat_clf.fit(X_train, ytr)
    flat_pred = flat_clf.predict(X_test)
    flat_macro.append(f1_score(yte, flat_pred, average='macro'))
    pc = dict(zip(flat_clf.classes_, f1_score(yte, flat_pred, average=None, labels=flat_clf.classes_)))
    flat_raj.append(pc['Rajshahi'])
    flat_narsingdi.append(pc['Narsingdi'])
    flat_tangail.append(pc['Tangail'])

    # ---------- HIERARCHICAL: stage 1 (cluster vs other), stage 2a/2b (within-group) ----------
    ytr_group = np.array(['cluster' if lbl in CLUSTER else 'other' for lbl in ytr])
    yte_group = np.array(['cluster' if lbl in CLUSTER else 'other' for lbl in yte])

    stage1 = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage1.fit(X_train, ytr_group)
    stage1_pred_group = stage1.predict(X_test)
    hier_stage1_acc.append((stage1_pred_group == yte_group).mean())

    # Stage 2: separate classifiers per predicted group, trained on TRUE group membership of training data
    cluster_train_mask = (ytr_group == 'cluster')
    other_train_mask = ~cluster_train_mask

    stage2_cluster = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage2_cluster.fit(X_train[cluster_train_mask], ytr[cluster_train_mask])

    stage2_other = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    stage2_other.fit(X_train[other_train_mask], ytr[other_train_mask])

    # Route each test point by stage-1 PREDICTED group, then apply the matching stage-2 classifier
    final_pred = np.empty(len(yte), dtype=object)
    cluster_test_mask = (stage1_pred_group == 'cluster')
    other_test_mask = ~cluster_test_mask
    if cluster_test_mask.sum() > 0:
        final_pred[cluster_test_mask] = stage2_cluster.predict(X_test[cluster_test_mask])
    if other_test_mask.sum() > 0:
        final_pred[other_test_mask] = stage2_other.predict(X_test[other_test_mask])

    hier_macro.append(f1_score(yte, final_pred, average='macro'))
    pc_h = dict(zip(labels_sorted, f1_score(yte, final_pred, average=None, labels=labels_sorted)))
    hier_raj.append(pc_h['Rajshahi'])
    hier_narsingdi.append(pc_h['Narsingdi'])
    hier_tangail.append(pc_h['Tangail'])

    print(f"Fold {fold_num}/{N_FOLDS}: flat macro={flat_macro[-1]:.3f} hier macro={hier_macro[-1]:.3f} "
          f"stage1_acc={hier_stage1_acc[-1]:.3f}  ({time.time()-t0:.1f}s)")

def summarize(vals):
    a = np.array(vals)
    return float(a.mean()), float(a.std(ddof=1))

results = {
    'flat_macro': summarize(flat_macro), 'flat_rajshahi': summarize(flat_raj),
    'flat_narsingdi': summarize(flat_narsingdi), 'flat_tangail': summarize(flat_tangail),
    'hier_macro': summarize(hier_macro), 'hier_rajshahi': summarize(hier_raj),
    'hier_narsingdi': summarize(hier_narsingdi), 'hier_tangail': summarize(hier_tangail),
    'hier_stage1_acc': summarize(hier_stage1_acc),
    'flat_macro_folds': flat_macro, 'hier_macro_folds': hier_macro,
    'flat_rajshahi_folds': flat_raj, 'hier_rajshahi_folds': hier_raj,
    'flat_narsingdi_folds': flat_narsingdi, 'hier_narsingdi_folds': hier_narsingdi,
    'flat_tangail_folds': flat_tangail, 'hier_tangail_folds': hier_tangail,
}

print("\n=== Summary (mean +- std over 5 folds) ===")
for k in ['flat_macro','hier_macro','flat_rajshahi','hier_rajshahi','flat_narsingdi','hier_narsingdi','flat_tangail','hier_tangail','hier_stage1_acc']:
    m, s = results[k]
    print(f"{k:20s} {m:.4f} +- {s:.4f}")

from scipy import stats as sstats
def corrected_t(diffs, n_reps=5, ratio=0.25):
    diffs = np.asarray(diffs, dtype=float)
    mean_diff = diffs.mean()
    var_diff = diffs.var(ddof=1)
    correction = (1.0/n_reps) + ratio
    se = np.sqrt(correction*var_diff) if var_diff > 0 else 1e-12
    t_stat = mean_diff/se
    p_val = 2*(1-sstats.t.cdf(abs(t_stat), n_reps-1))
    return mean_diff, t_stat, p_val

for name, flat_v, hier_v in [('macro', flat_macro, hier_macro), ('rajshahi', flat_raj, hier_raj),
                               ('narsingdi', flat_narsingdi, hier_narsingdi), ('tangail', flat_tangail, hier_tangail)]:
    diff = np.array(hier_v) - np.array(flat_v)
    mean_d, t, p = corrected_t(diff)
    print(f"hier - flat [{name}]: diff={mean_d:+.4f}  corrected t={t:.2f}  p={p:.4f}")
    results[f'ttest_{name}'] = {'diff': float(mean_d), 't': float(t), 'p': float(p)}

with open('results/05_hierarchical_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\nSaved to results/05_hierarchical_results.json")
