
import warnings
warnings.filterwarnings("ignore")

import time
import json
import gc
import numpy as np
import pandas as pd
import neuralnet as R
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

# ============================================================
# 1. Load Data and Features
# ============================================================
idx_all = R.idx_all
yy = R.yy
N = len(yy)
Xc, cont, ex = R.build(R.CFG["M4_fullfeaturepanel"])
tr0, te0 = R.fl[0]

def hx(X):
    return np.hstack([X, ex]) if ex is not None else X

# ============================================================
# 2. Create Inner Training and Validation Split
# ============================================================
vc = pd.Series(yy[tr0]).value_counts()
strat = np.where(pd.Series(yy[tr0]).map(vc).values < 2, -1, yy[tr0])
itr, iva = train_test_split(np.arange(len(tr0)), test_size=0.2, random_state=0, stratify=strat)
itr, iva = tr0[itr], tr0[iva]

# ============================================================
# 3. Define Training and Evaluation Functions
# ============================================================
def fitpred(C, X, tr, te):
    model = LogisticRegression(C=C, max_iter=200)
    model.fit(X[tr], yy[tr])
    P = np.zeros((len(te), len(classes)), dtype=np.float32)
    P[:, model.classes_] = model.predict_proba(X[te])
    return P

def evaluate(P, labels):
    pr = P.argmax(axis=1)
    return dict(
        top1=float(np.mean(pr == labels)),
        top3=float(top3(P, labels).mean()),
        macro_recall=float(recall_score(labels, pr, average="macro", labels=np.unique(labels), zero_division=0))
    )

def print_results(name, metrics, seconds):
    print("\n" + "=" * 55)
    print(f"Model Results: {name}")
    print("=" * 55)
    print(f"Top-1 Accuracy : {metrics['top1'] * 100:.2f}%")
    print(f"Top-3 Accuracy : {metrics['top3'] * 100:.2f}%")
    print(f"Macro Recall   : {metrics['macro_recall'] * 100:.2f}%")
    print(f"Training Time  : {seconds:.0f} seconds")
    print("=" * 55, flush=True)

def print_combined_table(results, title):
    df = pd.DataFrame(results).copy()
    for col in ["top1", "top3", "macro_recall"]:
        df[col] = (df[col] * 100).round(2)
    df = df.rename(columns={
        "config": "Model", "top1": "Top-1 (%)", "top3": "Top-3 (%)",
        "macro_recall": "Macro Recall (%)", "secs": "Time (s)"
    }).sort_values("Top-3 (%)", ascending=False)
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(df.to_string(index=False))
    print("=" * 100, flush=True)
    return df

# ============================================================
# 4. Evaluate Default Logistic Regression (5-Fold CV)
# ============================================================
def cv(C, tag):
    P = np.zeros((N, len(classes)), dtype=np.float32)
    fold_results = []
    start_cv = time.time()

    for k, (tr, te) in enumerate(R.fl):
        start = time.time()
        X = hx(R.prep(Xc, cont, tr))
        P[te] = fitpred(C, X, tr, te)
        metrics = evaluate(P[te], yy[te])
        elapsed = time.time() - start
        print_results(f"LR_{tag}_Fold_{k + 1}", metrics, elapsed)
        fold_results.append(dict(config=f"LR_{tag}_Fold_{k + 1}", **metrics, secs=round(elapsed)))
        del X
        gc.collect()

    np.save(O + f"oof_LR_{tag}.npy", P)
    print_combined_table(fold_results, f"LOGISTIC REGRESSION {tag.upper()} - FOLD COMPARISON").to_csv(
        O + f"tune_cv_LR_{tag}_comparison.csv", index=False
    )
    final_metrics = evaluate(P, yy)
    total_time = time.time() - start_cv
    print_results(f"LR_{tag}_Overall", final_metrics, total_time)
    pd.DataFrame([dict(config=f"LR_{tag}_Overall", **final_metrics, secs=round(total_time))]).to_csv(
        O + f"tune_final_LR_{tag}.csv", index=False
    )
    return dict(config=f"LR_{tag}", **final_metrics, secs=round(total_time))

default_result = cv(1.0, "default")

# ============================================================
# 5. Hyperparameter Search
# ============================================================
Xi = hx(R.prep(Xc, cont, itr))
res = []
for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    start = time.time()
    P = fitpred(C, Xi, itr, iva)
    metrics = evaluate(P, yy[iva])
    elapsed = time.time() - start
    name = f"LR_C_{C}"
    print_results(name, metrics, elapsed)
    res.append(dict(config=name, C=C, **metrics, secs=round(elapsed)))
    pd.DataFrame(res).to_csv(O + "tune_search_LR.csv", index=False)
    del P
    gc.collect()

# ============================================================
# 6. Combined Hyperparameter Search Results
# ============================================================
print_combined_table(res, "LOGISTIC REGRESSION HYPERPARAMETER COMPARISON").to_csv(
    O + "tune_search_LR_comparison.csv", index=False
)

# ============================================================
# 7. Select Best Hyperparameter
# ============================================================
best = max(res, key=lambda r: r["top3"])["C"]
print(f"\nBest Logistic Regression C: {best}", flush=True)
with open(O + "tune_best_LR.json", "w") as f:
    json.dump({"C": best}, f, indent=4)

# ============================================================
# 8. Compare Default and Tuned on Outer Fold 0
# ============================================================
Xo = hx(R.prep(Xc, cont, tr0))
fold0_results = []
out = {}
for name, C in [("default", 1.0), ("tuned", best)]:
    start = time.time()
    out[name] = fitpred(C, Xo, tr0, te0)
    metrics = evaluate(out[name], yy[te0])
    elapsed = time.time() - start
    print_results(f"LR_{name}_Fold0", metrics, elapsed)
    fold0_results.append(dict(config=f"LR_{name}_Fold0", **metrics, secs=round(elapsed)))

print_combined_table(fold0_results, "DEFAULT VS TUNED LOGISTIC REGRESSION - FOLD 0").to_csv(
    O + "tune_fold0_LR_comparison.csv", index=False
)
np.save(O + "tune_fold0_LR_default.npy", out["default"])
np.save(O + "tune_fold0_LR_tuned.npy", out["tuned"])

# ============================================================
# 9. Evaluate Tuned Logistic Regression (5-Fold CV)
# ============================================================
tuned_result = cv(best, "tuned")

# ============================================================
# 10. Final Combined Default vs Tuned Results
# ============================================================
print_combined_table(
    [default_result, tuned_result],
    "FINAL LOGISTIC REGRESSION MODEL COMPARISON"
).to_csv(O + "logreg_model_comparison.csv", index=False)
