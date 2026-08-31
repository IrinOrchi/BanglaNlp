import re
import unicodedata
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

RANDOM_STATE = 42

df = pd.read_csv('BanglaDial-main/BanglaDial_ A Merged and Imbalanced text Dataset for Bengali Regional dialect analysis. - Sheet1.csv')
df.columns = ['sentence', 'label']
df['sentence'] = df['sentence'].astype(str)

url_re = re.compile(r'http\S+|www\.\S+')

def relaxed_clean(text):
    """Keep Letters, Numbers, Marks (any script) and whitespace -- much less aggressive
    than restricting to the Bangla Unicode block. Mirrors the original dataset authors'
    own published cleaning notebook (remove_punct_special_unicode)."""
    text = url_re.sub('', text)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch.isspace() or cat[0] in ('L', 'N', 'M'):
            out.append(ch)
    return ''.join(out)

# --- Retention rate under relaxed filter ---
pre_len = df['sentence'].str.len().replace(0, np.nan)
post_len_relaxed = df['sentence'].apply(relaxed_clean).str.len()
df['retention_relaxed'] = post_len_relaxed / pre_len
retention_relaxed_by_class = df.groupby('label')['retention_relaxed'].mean().sort_values()
print("=== Retention rate under RELAXED (Letter/Number/Mark) filter ===")
print(retention_relaxed_by_class)

# --- Build cleaned dataset under relaxed filter (same subsequent steps: whitespace norm, len>=2, dedup) ---
df2 = df.copy()
df2['sentence'] = df2['sentence'].apply(relaxed_clean)
df2['sentence'] = df2['sentence'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df2 = df2[df2['sentence'].str.len() >= 2]
df2 = df2.drop_duplicates(subset=['sentence', 'label']).reset_index(drop=True)
print("\nCleaned dataset size under relaxed filter:", df2.shape)
print(df2['label'].value_counts())

X_text = df2['sentence'].values
y = df2['label'].values
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)
char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=8000)
Xw_train = word_vec.fit_transform(X_train_text); Xw_test = word_vec.transform(X_test_text)
Xc_train = char_vec.fit_transform(X_train_text); Xc_test = char_vec.transform(X_test_text)
X_train = hstack([Xw_train, Xc_train]).tocsr()
X_test = hstack([Xw_test, Xc_test]).tocsr()

labels_sorted = sorted(set(y))
out = {}

for name, clf in [('LogReg', LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                   ('LinearSVC', LinearSVC(max_iter=5000, random_state=RANDOM_STATE))]:
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    macro_f1 = f1_score(y_test, pred, average='macro')
    per_class = dict(zip(clf.classes_, f1_score(y_test, pred, average=None, labels=clf.classes_)))
    cm = confusion_matrix(y_test, pred, labels=labels_sorted)
    print(f"\n[{name}, relaxed preprocessing] macro-F1={macro_f1:.3f}  Rajshahi-F1={per_class.get('Rajshahi', float('nan')):.3f}")
    for l in ['Kishoreganj', 'Narsingdi', 'Tangail', 'Narail', 'Rangpur']:
        print(f"    {l:15s} F1={per_class[l]:.3f}")
    out[name] = {'macro_f1': macro_f1, 'per_class_f1': per_class, 'confmat': cm.tolist()}

    # top confused pairs
    pairs = []
    for i in range(len(labels_sorted)):
        for j in range(len(labels_sorted)):
            if i != j:
                pairs.append((cm[i, j], labels_sorted[i], labels_sorted[j]))
    pairs.sort(reverse=True)
    print(f"    Top 10 confused pairs ({name}, relaxed):")
    cluster = {'Kishoreganj', 'Narsingdi', 'Tangail', 'Narail', 'Rangpur'}
    n_in_cluster = 0
    for count, t, p in pairs[:10]:
        in_cluster = (t in cluster and p in cluster)
        n_in_cluster += in_cluster
        print(f"      {t} -> {p}: {count} {'[cluster]' if in_cluster else ''}")
    print(f"    -> {n_in_cluster}/10 top confusions remain within the original 5-dialect cluster")
    out[name]['n_top10_in_cluster'] = n_in_cluster

with open('/home/claude/data/ablation_relaxed_preprocessing.json', 'w') as f:
    json.dump({
        'retention_relaxed_by_class': retention_relaxed_by_class.to_dict(),
        'cleaned_size': len(df2),
        'results': out,
        'labels_sorted': labels_sorted,
    }, f, indent=2, ensure_ascii=False)

print("\nSaved to ablation_relaxed_preprocessing.json")
