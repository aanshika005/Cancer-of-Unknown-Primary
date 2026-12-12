
import gc
import time
import numpy as np
import pandas as pd
import neuralnet as R

from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

# ============================================================
# 1. Define Model Configurations
# ============================================================

CFG = {
    "A_shared332": dict(pre={"MUT", "CNA", "CLIN"}, shared=True),
    "B_union_untested0": dict(pre={"MUT", "CNA", "CLIN"}, zero=True),
    "C_union_triState": dict(pre={"MUT", "CNA", "CLIN"}),
    "D_plus_mutdetail": dict(pre={"MUT", "CNA", "CLIN", "TRUNC", "MIS", "HS", "SV"}),
    "E_full_triState": dict(pre=None),
    "F_full_untested0": dict(pre=None, zero=True),
    "G_full_29types": dict(pre=None, only29=True),
    "RF_fullfeaturepanel": dict(mlp_features=True)
}

# ============================================================
# 2. Load Labeled Samples and Shared Cross-Validation Folds
# ============================================================

idx_all = R.idx_all
yy = R.yy
fl = R.fl

vc = pd.Series(yy).value_counts()
big = set(vc.index[vc >= 150])

# ============================================================
# 3. Build Feature Matrix
# ============================================================

def build(c):
    if c.get("mlp_features"):
        Xc, cont, ex = R.build(R.CFG["M4_fullfeaturepanel"])
        return Xc, None, cont, ex

    cols = colsel(c.get("pre"), shared_only=c.get("shared", False))
    g = gcol[cols]
    bound = g >= 0
    Xc = X0[np.ix_(idx_all, cols)].astype(np.float32)

    if not c.get("shared", False) and bound.any():
        Tm = ~tested[np.ix_(idx_all, g[bound])]
        sub = Xc[:, bound]
        sub[Tm] = 0 if c.get("zero") else np.nan
        Xc[:, bound] = sub
        del Tm, sub

    return Xc, cols, None, None

# ============================================================
# 4. Train and Evaluate Random Forest
# ============================================================

def run(name):
    c = CFG[name]
    t0 = time.time()

    Xc, cols, cont, ex = build(c)

    keep = np.ones(len(idx_all), dtype=bool)

    if c.get("only29"):
        keep = np.isin(yy, list(big))

    sel = np.where(keep)[0]

    if c.get("only29"):
        fl2 = [(sel[a], sel[b]) for a, b in folds(idx_all[sel])]
    else:
        fl2 = fl

    P = np.zeros((len(idx_all), len(classes)), dtype=np.float32)
    done = np.zeros(len(idx_all), dtype=bool)
    n_feat = 0

    for k, (tr, te) in enumerate(fl2):
        if c.get("mlp_features"):
            X = R.prep(Xc, cont, tr)
            X = np.hstack([X, ex]) if ex is not None else X
        else:
            X = Xc

        n_feat = X.shape[1]

        m = RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=2,
            random_state=k
        ).fit(X[tr], yy[tr])

        P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
        done[te] = True

        del m
        if c.get("mlp_features"):
            del X
        gc.collect()

        print(
            name, "fold", k, n_feat, "feats",
            round(time.time() - t0), "s",
            flush=True
        )

    np.save(O + f"oof_{name}.npy", P)
    np.save(O + "idx_all.npy", idx_all)

    pr = P[done].argmax(axis=1)
    ty = yy[done]

    r = dict(
        config=name,
        n_feat=n_feat,
        n=int(done.sum()),
        top1=float((pr == ty).mean()),
        top3=float(top3(P[done], ty).mean()),
        macro_recall=float(recall_score(
            ty, pr, average="macro",
            labels=np.unique(ty), zero_division=0
        )),
        macroF1=float(f1_score(
            ty, pr, average="macro",
            labels=np.unique(ty), zero_division=0
        )),
        secs=round(time.time() - t0)
    )

    print(f"\n{'=' * 55}")
    print(f"Model Results: {name}")
    print(f"{'=' * 55}")
    print(f"Features       : {r['n_feat']}")
    print(f"Patients       : {r['n']}")
    print(f"Top-1 Accuracy : {r['top1']:.2%}")
    print(f"Top-3 Accuracy : {r['top3']:.2%}")
    print(f"Macro Recall   : {r['macro_recall']:.2%}")
    print(f"Macro F1       : {r['macroF1']:.2%}")
    print(f"Training Time  : {r['secs']} seconds")
    print(f"{'=' * 55}\n", flush=True)

    pd.DataFrame([r]).to_csv(O + f"res_{name}.csv", index=False)

    return r

# ============================================================
# 5. Run All Models and Display Combined Results
# ============================================================

if __name__ == "__main__":
    results = []

    for name in CFG:
        print(f"\nTraining: {name}", flush=True)
        results.append(run(name))

    summary = pd.DataFrame(results)

    for col in ["top1", "top3", "macro_recall", "macroF1"]:
        summary[col] = (summary[col] * 100).round(2)

    summary = summary.rename(columns={
        "config": "Model",
        "n_feat": "Features",
        "n": "Patients",
        "top1": "Top-1 (%)",
        "top3": "Top-3 (%)",
        "macro_recall": "Macro Recall (%)",
        "macroF1": "Macro F1 (%)",
        "secs": "Time (s)"
    })

    summary = summary.sort_values("Top-3 (%)", ascending=False)

    print("\n" + "=" * 105)
    print("FINAL RANDOM FOREST MODEL COMPARISON")
    print("=" * 105)
    print(summary.to_string(index=False))
    print("=" * 105)

    summary.to_csv(O + "randomforest.csv", index=False)
