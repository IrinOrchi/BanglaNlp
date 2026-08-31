"""
Reproduces: Table V (per-class precision/recall/F1, held-out 80/20 split)
            Section V-A class-size vs. F1 correlation analysis (RQ1)
            Figure 3 (class-size vs. F1 scatter plot)

Self-contained: runs the same cleaning pipeline as the other scripts directly
from the raw BanglaDial CSV, rather than depending on an intermediate file.
"""
import re
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support

RANDOM_STATE = 42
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
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)
char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=8000)
Xw_train = word_vec.fit_transform(X_train_text); Xw_test = word_vec.transform(X_test_text)
Xc_train = char_vec.fit_transform(X_train_text); Xc_test = char_vec.transform(X_test_text)
X_train = hstack([Xw_train, Xc_train]).tocsr()
X_test = hstack([Xw_test, Xc_test]).tocsr()

clf = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)

labels_sorted = sorted(set(y))
prec, rec, f1, support = precision_recall_fscore_support(y_test, pred, labels=labels_sorted)
class_sizes = df['label'].value_counts()

rows = []
print(f"{'Dialect':16s} {'N (total)':>9s} {'Precision':>9s} {'Recall':>7s} {'F1':>6s} {'Support(test)':>13s}")
for i, lbl in enumerate(labels_sorted):
    n = int(class_sizes[lbl])
    rows.append((lbl, n, float(prec[i]), float(rec[i]), float(f1[i]), int(support[i])))
    print(f"{lbl:16s} {n:9d} {prec[i]:9.3f} {rec[i]:7.3f} {f1[i]:6.3f} {support[i]:13d}")

sizes = np.array([r[1] for r in rows])
f1s = np.array([r[4] for r in rows])
pearson_r, pearson_p = stats.pearsonr(sizes, f1s)
spearman_r, spearman_p = stats.spearmanr(sizes, f1s)
log_sizes = np.log(sizes)
pearson_r_log, pearson_p_log = stats.pearsonr(log_sizes, f1s)

print(f"\nPearson r (size vs F1): {pearson_r:.3f}, p={pearson_p:.4f}")
print(f"Pearson r (log-size vs F1): {pearson_r_log:.3f}, p={pearson_p_log:.4f}")
print(f"Spearman rho (size vs F1): {spearman_r:.3f}, p={spearman_p:.4f}")

with open('results/07_perclass_prf_and_correlation.json', 'w') as f:
    json.dump({
        'per_class': [{'label': r[0], 'n_total': r[1], 'precision': r[2], 'recall': r[3], 'f1': r[4], 'support_test': r[5]} for r in rows],
        'pearson_r_size_f1': pearson_r, 'pearson_p_size_f1': pearson_p,
        'pearson_r_logsize_f1': pearson_r_log, 'pearson_p_logsize_f1': pearson_p_log,
        'spearman_r_size_f1': spearman_r, 'spearman_p_size_f1': spearman_p,
    }, f, indent=2)

# --- Figure 3: class-size vs. F1 scatter plot ---
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.figure(figsize=(6.5, 5))
plt.scatter(sizes, f1s, s=70, color='#2f6690', zorder=3)
for x, y_, lbl in zip(sizes, f1s, labels_sorted):
    plt.annotate(lbl, (x, y_), textcoords="offset points", xytext=(6, 4), fontsize=8)
z = np.polyfit(sizes, f1s, 1)
xs = np.linspace(min(sizes), max(sizes), 100)
plt.plot(xs, z[0]*xs + z[1], '--', color='#c1502e', alpha=0.7,
          label=f'Linear fit (r={pearson_r:.2f}, p={pearson_p:.2f})')
plt.xlabel('Total class size (# sentences)')
plt.ylabel('F1 (LinearSVC baseline, held-out 80/20 split)')
plt.title('Class Size vs. F1 (weak, non-significant association)')
plt.legend()
plt.tight_layout()
plt.savefig('paper/figures/fig_sizecorr.png', dpi=150)

print("\nSaved results/07_perclass_prf_and_correlation.json and paper/figures/fig_sizecorr.png")
