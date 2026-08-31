import re
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.over_sampling import RandomOverSampler, SMOTE

RANDOM_STATE = 42
N_FOLDS = 5

print("Loading and cleaning data...")
df = pd.read_csv('BanglaDial-main/BanglaDial_ A Merged and Imbalanced text Dataset for Bengali Regional dialect analysis. - Sheet1.csv')
df.columns = ['sentence', 'label']

url_re = re.compile(r'http\S+|www\.\S+')
bangla_re = re.compile(r'[^\u0980-\u09FF\s.,!?;:\'\"()\-]')

full_df = df.copy()
full_df['sentence'] = full_df['sentence'].astype(str)
pre_len = full_df['sentence'].str.len().replace(0, np.nan)
post_len = full_df['sentence'].apply(lambda x: bangla_re.sub('', url_re.sub('', x))).str.len()
full_df['retention'] = post_len / pre_len
retention_by_class = full_df.groupby('label')['retention'].mean().sort_values()
print("\nMean character-retention rate after Bangla-Unicode restriction, by class:")
print(retention_by_class)

df['sentence'] = df['sentence'].astype(str).apply(lambda x: url_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: bangla_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df = df[df['sentence'].str.len() >= 2]
df = df.drop_duplicates(subset=['sentence', 'label']).reset_index(drop=True)

print("\nCleaned dataset:", df.shape)
X_text = df['sentence'].values
y = df['label'].values

def build_features(Xtr_text, Xte_text):
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)
    char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=8000)
    Xw_tr = word_vec.fit_transform(Xtr_text)
    Xw_te = word_vec.transform(Xte_text)
    Xc_tr = char_vec.fit_transform(Xtr_text)
    Xc_te = char_vec.transform(Xte_text)
    return hstack([Xw_tr, Xc_tr]).tocsr(), hstack([Xw_te, Xc_te]).tocsr()

configs = ['baseline', 'classweight', 'RandomOverSample', 'SMOTE']
classifiers = ['LogReg', 'LinearSVC']

fold_results = {f"{clf}_{cfg}": {'macro_f1': [], 'rajshahi_f1': []} for clf in classifiers for cfg in configs}

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

fold_num = 0
for train_idx, test_idx in skf.split(X_text, y):
    fold_num += 1
    t0 = time.time()
    Xtr_text, Xte_text = X_text[train_idx], X_text[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    X_train, X_test = build_features(Xtr_text, Xte_text)

    ros = RandomOverSampler(random_state=RANDOM_STATE)
    X_train_ros, y_train_ros = ros.fit_resample(X_train, ytr)

    min_count = pd.Series(ytr).value_counts().min()
    k_neighbors = min(5, min_count - 1)
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, ytr)

    for clf_name in classifiers:
        def make_clf(class_weight=None):
            if clf_name == 'LogReg':
                return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight=class_weight)
            else:
                return LinearSVC(random_state=RANDOM_STATE, max_iter=5000, class_weight=class_weight)

        variants = {
            'baseline': (make_clf(None), X_train, ytr),
            'classweight': (make_clf('balanced'), X_train, ytr),
            'RandomOverSample': (make_clf(None), X_train_ros, y_train_ros),
            'SMOTE': (make_clf(None), X_train_sm, y_train_sm),
        }
        for cfg_name, (clf, Xtr, ytr_) in variants.items():
            clf.fit(Xtr, ytr_)
            pred = clf.predict(X_test)
            macro_f1 = f1_score(yte, pred, average='macro')
            per_class = dict(zip(clf.classes_, f1_score(yte, pred, average=None, labels=clf.classes_)))
            raj_f1 = per_class.get('Rajshahi', float('nan'))
            key = f"{clf_name}_{cfg_name}"
            fold_results[key]['macro_f1'].append(macro_f1)
            fold_results[key]['rajshahi_f1'].append(raj_f1)

    print(f"Fold {fold_num}/{N_FOLDS} done in {time.time()-t0:.1f}s")

summary = {}
for key, vals in fold_results.items():
    macro = np.array(vals['macro_f1'])
    raj = np.array(vals['rajshahi_f1'])
    summary[key] = {
        'macro_f1_mean': macro.mean(), 'macro_f1_std': macro.std(ddof=1),
        'rajshahi_f1_mean': raj.mean(), 'rajshahi_f1_std': raj.std(ddof=1),
        'macro_f1_folds': macro.tolist(), 'rajshahi_f1_folds': raj.tolist(),
    }

print("\n=== 5-fold CV summary ===")
for key, s in summary.items():
    print(f"{key:30s} macro-F1={s['macro_f1_mean']:.3f}+-{s['macro_f1_std']:.3f}  "
          f"Rajshahi-F1={s['rajshahi_f1_mean']:.3f}+-{s['rajshahi_f1_std']:.3f}")

print("\n=== Paired t-tests (variant vs same-classifier baseline), Rajshahi F1 ===")
ttest_results = {}
for clf_name in classifiers:
    base_raj = np.array(fold_results[f"{clf_name}_baseline"]['rajshahi_f1'])
    base_macro = np.array(fold_results[f"{clf_name}_baseline"]['macro_f1'])
    for cfg_name in ['classweight', 'RandomOverSample', 'SMOTE']:
        var_raj = np.array(fold_results[f"{clf_name}_{cfg_name}"]['rajshahi_f1'])
        var_macro = np.array(fold_results[f"{clf_name}_{cfg_name}"]['macro_f1'])
        t_raj, p_raj = stats.ttest_rel(var_raj, base_raj)
        t_macro, p_macro = stats.ttest_rel(var_macro, base_macro)
        key = f"{clf_name}_{cfg_name}_vs_baseline"
        ttest_results[key] = {
            'raj_diff_mean': float((var_raj - base_raj).mean()),
            'raj_t': float(t_raj), 'raj_p': float(p_raj),
            'macro_diff_mean': float((var_macro - base_macro).mean()),
            'macro_t': float(t_macro), 'macro_p': float(p_macro),
        }
        sig = "*" if p_raj < 0.05 else " "
        print(f"{clf_name:10s} {cfg_name:18s} Rajshahi diff={(var_raj-base_raj).mean():+.3f}  t={t_raj:+.2f}  p={p_raj:.4f} {sig}")

with open('results/02_cv_results.json', 'w') as f:
    json.dump({
        'summary': summary,
        'ttests': ttest_results,
        'retention_by_class': retention_by_class.to_dict(),
        'n_folds': N_FOLDS,
    }, f, indent=2, ensure_ascii=False)

print("\nSaved to results/02_cv_results.json")
