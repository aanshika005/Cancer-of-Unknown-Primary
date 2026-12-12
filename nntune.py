
import warnings
warnings.filterwarnings("ignore")

import time
import json
import gc
import numpy as np
import pandas as pd
import neuralnet as R

from common import *
from sklearn.metrics import recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split


# ============================================================
# 1. Load Features and Create Tuning Split
# ============================================================

idx_all = R.idx_all
yy = R.yy
N = len(yy)

Xc, cont, ex = R.build(R.CFG["M4_fullfeaturepanel"])

tr0, te0 = R.fl[0]
rng = np.random.default_rng(0)

vc = pd.Series(yy[tr0]).value_counts()
strat = np.where(
    pd.Series(yy[tr0]).map(vc).values < 2,
    -1,
    yy[tr0]
)

itr, iva = train_test_split(
    np.arange(len(tr0)),
    test_size=0.2,
    random_state=0,
    stratify=strat
)

itr, iva = tr0[itr], tr0[iva]


# ============================================================
# 2. Define Default Hyperparameters and Search Space
# ============================================================

DEF = dict(
    hidden=(512, 256),
    alpha=1e-3,
    lr=1e-3,
    batch=256,
    patience=4
)

grid = dict(
    hidden=[
        (512, 256),
        (1024, 512),
        (256, 128),
        (512, 256, 128),
        (1024, 256),
        (512, 512)
    ],
    alpha=[1e-4, 1e-3, 1e-2, 3e-2],
    lr=[3e-4, 1e-3, 3e-3],
    batch=[128, 256, 512],
    patience=[4, 8]
)

cands = [DEF]

while len(cands) < 13:
    c = {
        k: v[rng.integers(len(v))]
        for k, v in grid.items()
    }

    if c not in cands:
        cands.append(c)


# ============================================================
# 3. Define Model Training and Prediction Functions
# ============================================================

def fit(c, X, tr, seed):
    return MLPClassifier(
        hidden_layer_sizes=c["hidden"],
        alpha=c["alpha"],
        learning_rate_init=c["lr"],
        batch_size=c["batch"],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=c["patience"],
        max_iter=60,
        random_state=seed
    ).fit(X[tr], yy[tr])


def pred(models, X, te):
    P = np.zeros(
        (len(te), len(classes)),
        dtype=np.float32
    )

    for m in models:
        P[:, m.classes_] += (
            m.predict_proba(X[te]) / len(models)
        )

    return P


def hx(X):
    return np.hstack([X, ex]) if ex is not None else X


# ============================================================
# 4. Define Evaluation and Printing Functions
# ============================================================

def evaluate(P, labels):
    predictions = P.argmax(axis=1)

    return dict(
        top1=float(np.mean(predictions == labels)),
        top3=float(top3(P, labels).mean()),
        macro_recall=float(
            recall_score(
                labels,
                predictions,
                average="macro",
                labels=np.unique(labels),
                zero_division=0
            )
        )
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
    df = pd.DataFrame(results)

    display = df.copy()

    for col in ["top1", "top3", "macro_recall"]:
        display[col] = (display[col] * 100).round(2)

    display = display.rename(
        columns={
            "config": "Model",
            "top1": "Top-1 (%)",
            "top3": "Top-3 (%)",
            "macro_recall": "Macro Recall (%)",
            "secs": "Time (s)"
        }
    )

    display = display.sort_values(
        "Top-3 (%)",
        ascending=False
    )

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(display.to_string(index=False))
    print("=" * 100, flush=True)

    return display


# ============================================================
# 5. Hyperparameter Search on Inner Validation Set
# ============================================================

res = []
t0 = time.time()

Xi = hx(R.prep(Xc, cont, itr))

for k, c in enumerate(cands):
    model_start = time.time()

    ms = [
        fit(c, Xi, itr, 10 + s)
        for s in range(2)
    ]

    P = pred(ms, Xi, iva)

    metrics = evaluate(P, yy[iva])
    elapsed = time.time() - model_start

    name = f"MLP_Config_{k}"

    r = dict(
        cfg=k,
        **{a: str(b) for a, b in c.items()},
        val_top3=metrics["top3"],
        val_top1=metrics["top1"],
        val_macro_recall=metrics["macro_recall"],
        secs=round(elapsed)
    )

    res.append(r)

    print_results(name, metrics, elapsed)

    pd.DataFrame(res).to_csv(
        O + "tune_search.csv",
        index=False
    )

    del ms, P
    gc.collect()


# ============================================================
# 6. Print Combined Hyperparameter Search Results
# ============================================================

search_results = []

for r in res:
    search_results.append(
        dict(
            config=f"MLP_Config_{r['cfg']}",
            top1=r["val_top1"],
            top3=r["val_top3"],
            macro_recall=r["val_macro_recall"],
            secs=r["secs"]
        )
    )

search_summary = print_combined_table(
    search_results,
    "FINAL MLP HYPERPARAMETER SEARCH COMPARISON"
)

search_summary.to_csv(
    O + "tune_search_comparison.csv",
    index=False
)


# ============================================================
# 7. Select and Save Best Hyperparameters
# ============================================================

best = max(
    range(len(cands)),
    key=lambda k: res[k]["val_top3"]
)

bc = cands[best]

print("\n" + "=" * 55)
print("BEST HYPERPARAMETER CONFIGURATION")
print("=" * 55)
print(f"Model          : MLP_Config_{best}")
print(f"Hidden Layers  : {bc['hidden']}")
print(f"Alpha          : {bc['alpha']}")
print(f"Learning Rate  : {bc['lr']}")
print(f"Batch Size     : {bc['batch']}")
print(f"Patience       : {bc['patience']}")
print("=" * 55, flush=True)

with open(O + "tune_best.json", "w") as f:
    json.dump(
        {
            "best": best,
            "cfg": {
                a: (
                    list(b)
                    if isinstance(b, tuple)
                    else b
                )
                for a, b in bc.items()
            }
        },
        f,
        indent=4
    )


# ============================================================
# 8. Compare Default and Tuned Models on Outer Fold 0
# ============================================================

Xo = hx(R.prep(Xc, cont, tr0))

out = {}
fold0_results = []

for name, c in [
    ("default", DEF),
    ("tuned", bc)
]:
    model_start = time.time()

    ms = [
        fit(c, Xo, tr0, 100 + s)
        for s in range(3)
    ]

    out[name] = pred(ms, Xo, te0)

    metrics = evaluate(out[name], yy[te0])
    elapsed = time.time() - model_start

    print_results(
        f"MLP_{name}_Fold0",
        metrics,
        elapsed
    )

    fold0_results.append(
        dict(
            config=f"MLP_{name}_Fold0",
            **metrics,
            secs=round(elapsed)
        )
    )

    del ms
    gc.collect()


# ============================================================
# 9. Print Combined Default vs Tuned Comparison
# ============================================================

fold0_summary = print_combined_table(
    fold0_results,
    "DEFAULT VS TUNED MLP - OUTER FOLD 0"
)

fold0_summary.to_csv(
    O + "tune_fold0_comparison.csv",
    index=False
)

np.save(
    O + "tune_fold0_default.npy",
    out["default"]
)

np.save(
    O + "tune_fold0_tuned.npy",
    out["tuned"]
)


# ============================================================
# 10. Run Full 5-Fold Cross-Validation with Tuned Model
# ============================================================

P = np.zeros(
    (N, len(classes)),
    dtype=np.float32
)

cv_start = time.time()
cv_results = []

for k, (tr, te) in enumerate(R.fl):
    fold_start = time.time()

    X = hx(R.prep(Xc, cont, tr))

    ms = [
        fit(bc, X, tr, 100 * k + s)
        for s in range(3)
    ]

    P[te] = pred(ms, X, te)

    metrics = evaluate(P[te], yy[te])
    elapsed = time.time() - fold_start

    print_results(
        f"MLP_Tuned_Fold_{k + 1}",
        metrics,
        elapsed
    )

    cv_results.append(
        dict(
            config=f"MLP_Tuned_Fold_{k + 1}",
            **metrics,
            secs=round(elapsed)
        )
    )

    del X, ms
    gc.collect()


# ============================================================
# 11. Print Combined Cross-Validation Fold Results
# ============================================================

cv_summary = print_combined_table(
    cv_results,
    "TUNED MLP - 5-FOLD CROSS-VALIDATION RESULTS"
)

cv_summary.to_csv(
    O + "tune_cv_fold_comparison.csv",
    index=False
)


# ============================================================
# 12. Save and Print Final Tuned Model Results
# ============================================================

np.save(
    O + "oof_tuned_M4.npy",
    P
)

final_metrics = evaluate(P, yy)
total_cv_time = time.time() - cv_start

print_results(
    "M4_fullfeaturepanel_Tuned",
    final_metrics,
    total_cv_time
)

final_summary = pd.DataFrame([
    dict(
        config="M4_fullfeaturepanel_Tuned",
        **final_metrics,
        secs=round(total_cv_time)
    )
])

final_summary.to_csv(
    O + "tune_final_results.csv",
    index=False
)
