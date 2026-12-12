
import warnings
warnings.filterwarnings("ignore")

import time
import json
import gc
import numpy as np
import pandas as pd
import randomforest as RC
import neuralnet as R
from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

# ============================================================
# 1. Load Data and Create Tuning Split
# ============================================================
idx_all = RC.idx_all
yy = y[idx_all]
N = len(yy)
Xc, _, cont, ex = RC.build(RC.CFG["RF_fullfeaturepanel"])
fl = folds(idx_all)
tr0, te0 = fl[0]

vc = pd.Series(yy[tr0]).value_counts()
strat = np.where(pd.Series(yy[tr0]).map(vc).values < 2, -1, yy[tr0])
itr, iva = train_test_split(np.arange(len(tr0)), test_size=0.2, random_state=0, stratify=strat)
itr, iva = tr0[itr], tr0[iva]

# ============================================================
# 2. Define Hyperparameters
# ============================================================
DEF = dict(n=150, leaf=2, mf="sqrt", depth=None)
grid = dict(
    n=[150, 300], leaf=[1, 2, 5, 10],
    mf=["sqrt", "log2", 0.05, 0.1], depth=[None, 40]
)
rng = np.random.default_rng(0)
cands = [DEF]
while len(cands) < 9:
    c = {k: v[rng.integers(len(v))] for k, v in grid.items()}
    if c not in cands:
        cands.append(c)

# ============================================================
# 3. Define Training and Evaluation Functions
# ============================================================
def prepare_features(tr):
    X = R.prep(Xc, cont, tr)
    return np.hstack([X, ex]) if ex is not None else X

def fitpred(c, tr, te, seed):
    X = prepare_features(tr)
    model = RandomForestClassifier(
        n_estimators=c["n"], min_samples_leaf=c["leaf"],
        max_features=c["mf"], max_depth=c["depth"],
        n_jobs=2, random_state=seed
    )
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
# 4. Hyperparameter Search
# ============================================================
res = []
for k, c in enumerate(cands):
    start = time.time()
    P = fitpred(c, itr, iva, 7)
    metrics = evaluate(P, yy[iva])
    elapsed = time.time() - start
    res.append(dict(cfg=k, **{a: str(b) for a, b in c.items()},
                    val_top3=metrics["top3"], val_top1=metrics["top1"],
                    val_macro_recall=metrics["macro_recall"], secs=round(elapsed)))
    print_results(f"RF_Config_{k}", metrics, elapsed)
    pd.DataFrame(res).to_csv(O + "tune_search_RF.csv", index=False)
    del P
    gc.collect()

# ============================================================
# 5. Combined Hyperparameter Results
# ============================================================
search_results = [
    dict(config=f"RF_Config_{r['cfg']}", top1=r["val_top1"], top3=r["val_top3"],
         macro_recall=r["val_macro_recall"], secs=r["secs"])
    for r in res
]
print_combined_table(search_results, "RANDOM FOREST HYPERPARAMETER COMPARISON").to_csv(
    O + "tune_search_RF_comparison.csv", index=False
)

# ============================================================
# 6. Select Best Hyperparameters
# ============================================================
best = max(range(len(cands)), key=lambda k: res[k]["val_top3"])
bc = cands[best]
print(f"\nBest Configuration: RF_Config_{best} | Parameters: {bc}", flush=True)
with open(O + "tune_best_RF.json", "w") as f:
    json.dump(bc, f, indent=4)

# ============================================================
# 7. Compare Default and Tuned Models on Fold 0
# ============================================================
out, fold0_results = {}, []
for name, c in [("default", DEF), ("tuned", bc)]:
    start = time.time()
    out[name] = fitpred(c, tr0, te0, 7)
    metrics = evaluate(out[name], yy[te0])
    elapsed = time.time() - start
    print_results(f"RF_{name}_Fold0", metrics, elapsed)
    fold0_results.append(dict(config=f"RF_{name}_Fold0", **metrics, secs=round(elapsed)))

print_combined_table(fold0_results, "DEFAULT VS TUNED RF - FOLD 0").to_csv(
    O + "tune_fold0_RF_comparison.csv", index=False
)
np.save(O + "tune_fold0_RF_default.npy", out["default"])
np.save(O + "tune_fold0_RF_tuned.npy", out["tuned"])

# ============================================================
# 8. Run Full 5-Fold Cross-Validation
# ============================================================
P = np.zeros((N, len(classes)), dtype=np.float32)
cv_results = []
cv_start = time.time()
for k, (tr, te) in enumerate(fl):
    start = time.time()
    P[te] = fitpred(bc, tr, te, k)
    metrics = evaluate(P[te], yy[te])
    elapsed = time.time() - start
    print_results(f"RF_Tuned_Fold_{k + 1}", metrics, elapsed)
    cv_results.append(dict(config=f"RF_Tuned_Fold_{k + 1}", **metrics, secs=round(elapsed)))
    gc.collect()

print_combined_table(cv_results, "TUNED RF - 5-FOLD RESULTS").to_csv(
    O + "tune_cv_RF_comparison.csv", index=False
)

# ============================================================
# 9. Save and Print Final Results
# ============================================================
np.save(O + "oof_RF_tuned.npy", P)
final_metrics = evaluate(P, yy)
total_time = time.time() - cv_start
print_results("RF_fullfeaturepanel_Tuned", final_metrics, total_time)
pd.DataFrame([dict(config="RF_fullfeaturepanel_Tuned", **final_metrics, secs=round(total_time))]).to_csv(
    O + "tune_final_RF_results.csv", index=False
)
