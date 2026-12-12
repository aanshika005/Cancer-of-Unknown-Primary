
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score


# ============================================================
# 1. Load Features and Create Tuning Split
# ============================================================

idx_all = R.idx_all
yy = R.yy
N = len(yy)

Xc, cont, ex = R.build(R.CFG["M4_fullfeaturepanel"])

def hx(X):
    return np.hstack([X, ex])

tr0, te0 = R.fl[0]
vc = pd.Series(yy[tr0]).value_counts()
strat = np.where(pd.Series(yy[tr0]).map(vc).values < 2, -1, yy[tr0])

itr, iva = train_test_split(
    np.arange(len(tr0)), test_size=0.2, random_state=0, stratify=strat
)
itr, iva = tr0[itr], tr0[iva]

# ============================================================
# 2. Define Helper Functions
# ============================================================

def fitpred(C, X, tr, te):
    m = LogisticRegression(C=C, max_iter=200).fit(X[tr], yy[tr])
    P = np.zeros((len(te), len(classes)), dtype=np.float32)
    P[:, m.classes_] = m.predict_proba(X[te])
    return P

def cv(C, tag):
    t0 = time.time()
    P = np.zeros((N, len(classes)), dtype=np.float32)

    for k, (tr, te) in enumerate(R.fl):
        X = hx(R.prep(Xc, cont, tr))
        P[te] = fitpred(C, X, tr, te)
        print(tag, "fold", k, round(time.time() - t0), "s", flush=True)

    np.save(O + f"oof_LR_{tag}.npy", P)

    pr = P.argmax(axis=1)

    r = dict(
        config=f"LR_{tag}",
        C=C,
        top1=(pr == yy).mean(),
        top3=top3(P, yy).mean(),
        macro_recall=recall_score(
            yy, pr, average="macro",
            labels=np.unique(yy), zero_division=0
        ),
        secs=round(time.time() - t0)
    )

    print(f"\n{'=' * 55}")
    print(f"Model Results: Logistic Regression ({tag.title()})")
    print(f"{'=' * 55}")
    print(f"Regularization C : {r['C']}")
    print(f"Top-1 Accuracy   : {r['top1']:.2%}")
    print(f"Top-3 Accuracy   : {r['top3']:.2%}")
    print(f"Macro Recall     : {r['macro_recall']:.2%}")
    print(f"Training Time    : {r['secs']} seconds")
    print(f"{'=' * 55}\n", flush=True)

    pd.DataFrame([r]).to_csv(O + f"res_LR_{tag}.csv", index=False)

    return r

# ============================================================
# 3. Run Default Logistic Regression (5-Fold CV)
# ============================================================

results = []

print("\nTraining: Logistic Regression (Default)", flush=True)
results.append(cv(1.0, "default"))

# ============================================================
# 4. Search for the Best Regularization Strength (C)
# ============================================================

Xi = hx(R.prep(Xc, cont, itr))
res = []

for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    P = fitpred(C, Xi, itr, iva)

    r = dict(
        C=C,
        val_top3=float(top3(P, yy[iva]).mean()),
        val_top1=float((P.argmax(1) == yy[iva]).mean())
    )

    res.append(r)
    print(f"C = {C:<6} | Top-1: {r['val_top1']:.2%} | Top-3: {r['val_top3']:.2%}", flush=True)

    pd.DataFrame(res).to_csv(O + "tune_search_LR.csv", index=False)

best = max(res, key=lambda r: r["val_top3"])["C"]

print(f"\nBest Regularization Strength: C = {best}\n", flush=True)

with open(O + "tune_best_LR.json", "w") as f:
    json.dump({"C": best}, f)

# ============================================================
# 5. Run Tuned Logistic Regression (5-Fold CV)
# ============================================================

print("\nTraining: Logistic Regression (Tuned)", flush=True)
results.append(cv(best, "tuned"))

# ============================================================
# 6. Display Combined Model Comparison
# ============================================================

summary = pd.DataFrame(results)

for col in ["top1", "top3", "macro_recall"]:
    summary[col] = (summary[col] * 100).round(2)

summary = summary.rename(columns={
    "config": "Model",
    "C": "Regularization (C)",
    "top1": "Top-1 (%)",
    "top3": "Top-3 (%)",
    "macro_recall": "Macro Recall (%)",
    "secs": "Time (s)"
})

summary = summary.sort_values("Top-3 (%)", ascending=False)

print("\n" + "=" * 105)
print("FINAL LOGISTIC REGRESSION MODEL COMPARISON")
print("=" * 105)
print(summary.to_string(index=False))
print("=" * 105)

summary.to_csv(O + "logreg_model_comparison.csv", index=False)
