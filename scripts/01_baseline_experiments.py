import re
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import RandomOverSampler, SMOTE

RANDOM_STATE = 42

print("Loading data...")
df = pd.read_csv('BanglaDial-main/BanglaDial_ A Merged and Imbalanced text Dataset for Bengali Regional dialect analysis. - Sheet1.csv')
df.columns = ['sentence', 'label']
print("Raw:", df.shape)

# --- Preprocessing pipeline (matches paper Section III-A) ---
url_re = re.compile(r'http\S+|www\.\S+')
bangla_re = re.compile(r'[^\u0980-\u09FF\u0964\u0965\s.,!?;:\'\"()\-]')

df['sentence'] = df['sentence'].astype(str).apply(lambda x: url_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: bangla_re.sub('', x))
df['sentence'] = df['sentence'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df = df[df['sentence'].str.len() >= 2]
df = df.drop_duplicates(subset=['sentence', 'label']).reset_index(drop=True)

print("Cleaned:", df.shape)
print(df['label'].value_counts())

X_text = df['sentence'].values
y = df['label'].values

# --- Stratified 80/20 split ---
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print("Train/Test sizes:", len(X_train_text), len(X_test_text))

# --- Feature representation: word (1,2-gram) + char (2-4 gram) TF-IDF, 8000 each, min_df=3 ---
word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)
char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, max_features=8000)

Xw_train = word_vec.fit_transform(X_train_text)
Xw_test = word_vec.transform(X_test_text)
Xc_train = char_vec.fit_transform(X_train_text)
Xc_test = char_vec.transform(X_test_text)

X_train = hstack([Xw_train, Xc_train]).tocsr()
X_test = hstack([Xw_test, Xc_test]).tocsr()
print("Feature matrix:", X_train.shape, X_test.shape)

results = {}
confmats = {}

def evaluate(name, clf, Xtr, ytr, Xte, yte, labels_order):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    macro_f1 = f1_score(yte, pred, average='macro')
    weighted_f1 = f1_score(yte, pred, average='weighted')
    per_class = dict(zip(
        clf.classes_ if hasattr(clf, 'classes_') else labels_order,
        f1_score(yte, pred, average=None, labels=clf.classes_ if hasattr(clf, 'classes_') else labels_order)
    ))
    elapsed = time.time() - t0
    print(f"[{name}] macro-F1={macro_f1:.3f} weighted-F1={weighted_f1:.3f} Rajshahi-F1={per_class.get('Rajshahi', float('nan')):.3f} ({elapsed:.1f}s)")
    results[name] = {
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_class_f1': per_class,
        'time_sec': elapsed,
    }
    cm = confusion_matrix(yte, pred, labels=sorted(set(y)))
    confmats[name] = cm.tolist()
    return clf, pred

labels_sorted = sorted(set(y))

# --- Baselines ---
print("\n=== Baselines ===")
logreg = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
evaluate('LogReg_baseline', logreg, X_train, y_train, X_test, y_test, labels_sorted)

svc = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
evaluate('LinearSVC_baseline', svc, X_train, y_train, X_test, y_test, labels_sorted)

# --- Class-weighted ---
print("\n=== Class-weighted ===")
logreg_cw = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE)
evaluate('LogReg_classweight', logreg_cw, X_train, y_train, X_test, y_test, labels_sorted)

svc_cw = LinearSVC(random_state=RANDOM_STATE, max_iter=5000, class_weight='balanced')
evaluate('LinearSVC_classweight', svc_cw, X_train, y_train, X_test, y_test, labels_sorted)

# --- Random oversampling ---
print("\n=== Random oversampling ===")
ros = RandomOverSampler(random_state=RANDOM_STATE)
X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)
print("Resampled train size:", X_train_ros.shape)

logreg_ros = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
evaluate('LogReg_RandomOverSample', logreg_ros, X_train_ros, y_train_ros, X_test, y_test, labels_sorted)

svc_ros = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
evaluate('LinearSVC_RandomOverSample', svc_ros, X_train_ros, y_train_ros, X_test, y_test, labels_sorted)

# --- SMOTE ---
print("\n=== SMOTE ===")
min_count = pd.Series(y_train).value_counts().min()
k_neighbors = min(5, min_count - 1)
print("Using k_neighbors =", k_neighbors, "min class count in train =", min_count)
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print("SMOTE train size:", X_train_sm.shape)

logreg_sm = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
evaluate('LogReg_SMOTE', logreg_sm, X_train_sm, y_train_sm, X_test, y_test, labels_sorted)

svc_sm = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
evaluate('LinearSVC_SMOTE', svc_sm, X_train_sm, y_train_sm, X_test, y_test, labels_sorted)

# --- Save results ---
with open('results/01_baseline_results.json', 'w') as f:
    json.dump({'results': results, 'confmats': confmats, 'labels_sorted': labels_sorted,
               'class_counts': df['label'].value_counts().to_dict(),
               'train_size': len(X_train_text), 'test_size': len(X_test_text)}, f, ensure_ascii=False, indent=2)

print("\nDone. Results saved to results/01_baseline_results.json")
