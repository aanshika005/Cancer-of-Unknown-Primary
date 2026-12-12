
import warnings
warnings.filterwarnings("ignore")

import sys
import gc

from common import *
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import recall_score

# ============================================================
# 1. Load Labeled Samples and Initialize Variables
# ============================================================

idx_all = np.where(lab)[0]
yy = y[idx_all]
mt = meta.iloc[idx_all]
fl = folds(idx_all)

pre = np.array([n.split("_")[0] for n in names])
BASIC = {"MUT", "CNA", "CLIN"}
CONTP = ["CLIN", "SPEC", "INDEL", "ARM", "FGA", "SIG", "CNA"]

# ============================================================
# 2. Define Model Configurations
# ============================================================

CFG = {
    "M1_sharedgenes": dict(pre=BASIC, shared=True),
    "M2_allgenes": dict(pre=BASIC),
    "M3_allgenepanel": dict(pre=BASIC, panel=True),
    "M4_29commontypes": dict(pre=None, panel=True, only29=True),
    "M4_fullfeaturepanel": dict(pre=None, panel=True),
    "M5_sharedfeaturegene": dict(pre=None, shared=True, panel=True),
    "M6_improvfeatures": dict(pre=None, panel=True, extra=True),
    "M7_metsite": dict(pre=None, panel=True, extra="met"),
    "M8_ancestry": dict(pre=None, panel=True, extra="anc")
}

# ============================================================
# 3. Build Feature Matrix
# ============================================================

def build(c):
    cols = colsel(c.get("pre"), shared_only=c.get("shared", False))
    g = gcol[cols]
    bound = g >= 0
    Xc = X0[np.ix_(idx_all, cols)].astype(np.float32)

    if bound.any():
        Tm = ~tested[np.ix_(idx_all, g[bound])]
        sub = Xc[:, bound]
        sub[Tm] = 0
        Xc[:, bound] = sub
        del Tm, sub

    cont = np.isin(pre[cols], CONTP)
    extra = []

    if c.get("panel"):
        extra.append(pd.get_dummies(mt.panel).values.astype(np.float32))

    ex = c.get("extra")

    if ex in (True, "met"):
        ms = mt.metastatic_site.fillna("NA")
        top = ms.value_counts().index[:25]
        extra.append(
            pd.get_dummies(ms.where(ms.isin(top), "other")).values.astype(np.float32)
        )

    if ex in (True, "anc"):
        extra.append(pd.get_dummies(mt.ancestry.fillna("NA")).values.astype(np.float32))

    return Xc, cont, (np.hstack(extra) if extra else None)

# ============================================================
# 4. Preprocess Feature Matrix
# ============================================================

def prep(Xc, cont, tr):
    prev = (Xc[tr] != 0).mean(0)
    keep = cont | ((~cont) & (prev >= 0.005))
    X = Xc[:, keep].copy()
    ck = cont[keep]

    C = X[:, ck]
    med = np.nanmedian(C[tr], axis=0)
    C = np.where(np.isnan(C), med, C)
    C = np.sign(C) * np.log1p(np.abs(C))

    mu = C[tr].mean(0)
    sd = C[tr].std(0) + 1e-6

    X[:, ck] = (C - mu) / sd

    return np.nan_to_num(X)

# ============================================================
# 5. Train and Evaluate MLP Models
# ============================================================

def run(name, seeds=3):
    c = CFG[name]
    t0 = time.time()

    Xc, cont, ex = build(c)
    P = np.zeros((len(idx_all), len(classes)), dtype=np.float32)
    done = np.ones(len(idx_all), bool)

    vcn = pd.Series(yy).value_counts()
    bigs = set(vcn.index[vcn >= 150])
    sel = np.arange(len(idx_all))

    if c.get("only29"):
        sel = np.where([v in bigs for v in yy])[0]
        done = np.zeros(len(idx_all), bool)
        done[sel] = True

    fl2 = fl if not c.get("only29") else [
        (sel[a], sel[b]) for a, b in folds(idx_all[sel])
    ]

    for k, (tr, te) in enumerate(fl2):
        X = prep(Xc, cont, tr)
        X = np.hstack([X, ex]) if ex is not None else X

        for sd in range(seeds):
            m = MLPClassifier(
                hidden_layer_sizes=(512, 256),
                alpha=1e-3,
                batch_size=256,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=4,
                max_iter=40,
                random_state=100 * k + sd
            ).fit(X[tr], yy[tr])

            P[np.ix_(te, m.classes_)] += m.predict_proba(X[te]) / seeds

        print(name, "fold", k, X.shape[1], "feats",
              round(time.time() - t0), "s", flush=True)
        gc.collect()

    np.save(O + f"oof_{name}.npy", P)

    pr = P.argmax(1)

    r = dict(
        config=name,
        top1=(pr[done] == yy[done]).mean(),
        top3=top3(P[done], yy[done]).mean(),
        macro_recall=recall_score(
            yy[done], pr[done], average="macro",
            labels=np.unique(yy[done]), zero_division=0
        ),
        secs=round(time.time() - t0)
    )

    print(f"\n{'=' * 55}")
    print(f"Model Results: {name}")
    print(f"{'=' * 55}")
    print(f"Top-1 Accuracy : {r['top1']:.2%}")
    print(f"Top-3 Accuracy : {r['top3']:.2%}")
    print(f"Macro Recall   : {r['macro_recall']:.2%}")
    print(f"Training Time  : {r['secs']} seconds")
    print(f"{'=' * 55}\n", flush=True)

    return r

# ============================================================
# 6. Run Selected Model Configurations
# ============================================================

#if __name__ == "__main__":
#    for n in sys.argv[1:]:
#        run(n)

# ============================================================
# 6. Run All Models and Display Combined Results
# ============================================================

if __name__ == "__main__":
    results = []

    for n in CFG:
        print(f"\nTraining: {n}", flush=True)
        r = run(n)
        results.append(r)

    summary = pd.DataFrame(results)

    for col in ["top1", "top3", "macro_recall"]:
        summary[col] = (summary[col] * 100).round(2)

    summary = summary.rename(columns={
        "config": "Model",
        "top1": "Top-1 (%)",
        "top3": "Top-3 (%)",
        "macro_recall": "Macro Recall (%)",
        "secs": "Time (s)"
    })

    summary = summary.sort_values("Top-3 (%)", ascending=False)

    print("\n" + "=" * 105)
    print("FINAL MLP MODEL COMPARISON")
    print("=" * 105)
    print(summary.to_string(index=False))
    print("=" * 105)

    summary.to_csv(O + "neuralnet.csv", index=False)
