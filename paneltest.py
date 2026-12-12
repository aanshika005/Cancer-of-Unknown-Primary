
import warnings
warnings.filterwarnings("ignore")
import gc
import time
import numpy as np
import pandas as pd
import neuralnet as R
from common import *
from sklearn.neural_network import MLPClassifier

# 1. Load Data and Set Parameters
SEEDS = 2
idx_all = R.idx_all
yy = R.yy
mt = R.mt
pan = mt.panel.values
N = len(yy)

# 2. Define Model Training Function
def fitpred(X, tr, te, seed0):
    P = np.zeros((len(te), len(classes)), dtype=np.float32)
    for sd in range(SEEDS):
        m = MLPClassifier(hidden_layer_sizes=(512, 256), alpha=1e-3, batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=4, max_iter=40, random_state=seed0 + sd)
        m.fit(X[tr], yy[tr])
        P[:, m.classes_] += m.predict_proba(X[te]) / SEEDS
    return P

# 3. Define Evaluation and Output Functions
def evaluate(P, labels):
    return dict(top1=float((P.argmax(1) == labels).mean()), top3=float(top3(P, labels).mean()))

def print_results(name, metrics, seconds):
    print("\n" + "=" * 55)
    print(f"Model Results: {name}")
    print("=" * 55)
    print(f"Top-1 Accuracy : {metrics['top1'] * 100:.2f}%")
    print(f"Top-3 Accuracy : {metrics['top3'] * 100:.2f}%")
    print(f"Training Time  : {seconds:.0f} seconds")
    print("=" * 55, flush=True)

def print_combined_table(results, title):
    df = pd.DataFrame(results).copy()
    for col in ["top1", "top3"]:
        df[col] = (df[col] * 100).round(2)
    df = df.rename(columns={"variant": "Model", "panel": "Panel", "top1": "Top-1 (%)", "top3": "Top-3 (%)", "secs": "Time (s)"})
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)
    print(df.to_string(index=False))
    print("=" * 95, flush=True)
    return df

# 4. Build Feature Variants
def build_variant(v):
    cfg = dict(pre=None, shared=(v == "V2_shared_tmbnorm"))
    Xc, cont, _ = R.build(cfg)
    if v == "V2_shared_tmbnorm":
        cols = colsel(None, shared_only=True)
        nm = names[cols]
        for nme in ["CLIN_TMB", "CLIN_MSI"]:
            j = int(np.where(nm == nme)[0][0])
            s = pd.Series(Xc[:, j])
            Xc[:, j] = s.groupby(pan).rank(pct=True).values.astype(np.float32)
    return Xc, cont

# 5. Run Cross-Validation and Leave-One-Panel-Out Tests
rows = []
summary = []
rng = np.random.default_rng(7)

for v in ["V1_allgenes_nopanelflag", "V2_shared_tmbnorm"]:
    variant_start = time.time()
    Xc, cont = build_variant(v)
    Pcv = np.zeros((N, len(classes)), dtype=np.float32)
    fold_results = []

    for k, (tr, te) in enumerate(R.fl):
        start = time.time()
        X = R.prep(Xc, cont, tr)
        Pcv[te] = fitpred(X, tr, te, 100 * k)
        metrics = evaluate(Pcv[te], yy[te])
        elapsed = time.time() - start
        print_results(f"{v}_Fold_{k + 1}", metrics, elapsed)
        fold_results.append(dict(variant=v, panel=f"CV_Fold_{k + 1}", **metrics, secs=round(elapsed)))
        del X
        gc.collect()

    print_combined_table(fold_results, f"{v} - 5-FOLD CV COMPARISON")
    cv_metrics = evaluate(Pcv, yy)
    cv_time = time.time() - variant_start
    print_results(f"{v}_Overall_CV", cv_metrics, cv_time)
    summary.append(dict(variant=v, panel="ALL (CV)", **cv_metrics, secs=round(cv_time)))

    for p in sorted(set(pan)):
        te = np.where(pan == p)[0]
        tr = np.where(pan != p)[0]

        start = time.time()
        X = R.prep(Xc, cont, tr)
        Pl = fitpred(X, tr, te, 500)
        lopo_time = time.time() - start
        lopo_metrics = evaluate(Pl, yy[te])
        print_results(f"{v}_{p}_LOPO", lopo_metrics, lopo_time)

        rt = rng.permutation(N)[:len(te)]
        rtr = np.setdiff1d(np.arange(N), rt)
        start = time.time()
        X2 = R.prep(Xc, cont, rtr)
        Pr = fitpred(X2, rtr, rt, 900)
        random_time = time.time() - start
        random_metrics = evaluate(Pr, yy[rt])
        print_results(f"{v}_{p}_Random", random_metrics, random_time)

        rows.append(dict(
            variant=v, panel=p, n=len(te), n_train_lopo=len(tr),
            top3_cv=top3(Pcv[te], yy[te]).mean(),
            top1_cv=(Pcv[te].argmax(1) == yy[te]).mean(),
            top3_lopo=lopo_metrics["top3"], top1_lopo=lopo_metrics["top1"],
            top3_random_same_train_size=random_metrics["top3"],
            top1_random_same_train_size=random_metrics["top1"]
        ))
        del X, X2, Pl, Pr
        gc.collect()

    rows.append(dict(variant=v, panel="ALL (CV)", n=N, top3_cv=cv_metrics["top3"], top1_cv=cv_metrics["top1"]))
    np.save(O + f"oof_panel_{v}.npy", Pcv)
    pd.DataFrame(rows).to_csv(O + "panel_tests.csv", index=False)

# 6. Print Combined Model Results
print_combined_table(summary, "FINAL FEATURE VARIANT COMPARISON").to_csv(O + "panel_model_comparison.csv", index=False)

# 7. Print Panel-Level Comparison
panel_df = pd.DataFrame(rows).copy()
for col in ["top1_cv", "top3_cv", "top1_lopo", "top3_lopo", "top1_random_same_train_size", "top3_random_same_train_size"]:
    panel_df[col] = (panel_df[col] * 100).round(2)
print("\n" + "=" * 110)
print("FINAL PANEL-LEVEL COMPARISON (ACCURACY %)")
print("=" * 110)
print(panel_df.to_string(index=False))
print("=" * 110, flush=True)

# 8. Analyze TMB Distribution by Panel and Cancer Type
top = mt.label.value_counts().index[:6]
ti = names.tolist().index("CLIN_TMB")
d = pd.DataFrame({"type": mt.label.values, "panel": pan, "tmb": X0[idx_all, ti]})
d[d.type.isin(top)].groupby(["type", "panel"]).tmb.agg(["count", "median", "mean"]).round(2).to_csv(O + "panel_tmb_by_type.csv")
print("\nDone.", flush=True)
