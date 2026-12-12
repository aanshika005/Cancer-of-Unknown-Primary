
import os
import numpy as np
import pandas as pd

from common import *
from sklearn.metrics import recall_score

# ============================================================
# 1. Load Labeled Samples and Metadata
# ============================================================

idx_all = np.where(lab)[0]
yy = y[idx_all]
mt = meta.iloc[idx_all]

rng = np.random.default_rng(0)

# ============================================================
# 2. Identify Common and Rare Cancer Types
# ============================================================

vc = pd.Series(yy).value_counts()

big = sorted(vc.index[vc >= 150])
rare = sorted(vc.index[vc < 150])

prior = np.bincount(yy, minlength=len(classes)) / len(yy)
isr = np.isin(yy, rare)

# ============================================================
# 3. Define Prior Probability Adjustment
# ============================================================

def adj(P, a):
    Q = (P + 1e-3 / len(classes)) / np.power(prior, a)
    return Q / Q.sum(axis=1, keepdims=True)

# ============================================================
# 4. Define Bootstrap Confidence Interval Function
# ============================================================

def ci(h, B=500):
    b = [
        h[rng.integers(0, len(h), len(h))].mean()
        for _ in range(B)
    ]

    return np.percentile(b, [2.5, 97.5])

# ============================================================
# 5. Define Model Evaluation Function
# ============================================================

def met(P, m=None):
    m = np.ones(len(yy), bool) if m is None else m
    pr = P[m].argmax(axis=1)

    return dict(
        top1=(pr == yy[m]).mean(),
        top3=top3(P[m], yy[m]).mean(),
        macro_recall=recall_score(
            yy[m],
            pr,
            average="macro",
            labels=np.unique(yy[m]),
            zero_division=0
        )
    )

# ============================================================
# 6. Load Out-of-Fold Predictions
# ============================================================

CF = [
    "F_full_untested0",
    "M1_sharedgenes",
    "M2_allgenes",
    "M3_allgenepanel",
    "M4_fullfeaturepanel",
    "M5_sharedfeaturegene",
    "M6_improvfeatures",
    "M7_metsite",
    "M8_ancestry"
]

OOF = {
    c: np.load(O + f"oof_{c}.npy")
    for c in CF
    if os.path.exists(O + f"oof_{c}.npy")
}

# ============================================================
# 7. Evaluate Models With Prior Adjustment
# ============================================================

rows = []

for c, P in OOF.items():
    for a in [0, 0.5]:
        Q = adj(P, a)
        r = met(Q)

        h = top3(Q, yy)
        lo, hi = ci(h)

        rows.append(
            dict(
                config=c,
                prior_adj=a,
                **r,
                top3_lo=lo,
                top3_hi=hi,
                rare_top3=top3(Q[isr], yy[isr]).mean(),
                big_top3=top3(Q[~isr], yy[~isr]).mean()
            )
        )

# ============================================================
# 8. Save and Print Overall Model Comparison
# ============================================================

T = pd.DataFrame(rows)

T.to_csv(
    O + "final_table_configs.csv",
    index=False
)

print(T.round(3).to_string())

# ============================================================
# 9. Evaluate Performance Across Sequencing Panels
# ============================================================

sub = []

for c, P in OOF.items():
    h3 = top3(P, yy)

    for g, ix in mt.groupby("panel").indices.items():
        lo, hi = ci(h3[ix])

        sub.append(
            dict(
                config=c,
                group=g,
                n=len(ix),
                top3=h3[ix].mean(),
                lo=lo,
                hi=hi
            )
        )

# ============================================================
# 10. Save and Print Panel-Level Comparison
# ============================================================

panel_results = pd.DataFrame(sub)

panel_results.to_csv(
    O + "final_table_panels.csv",
    index=False
)

print(
    panel_results.pivot(
        index="config",
        columns="group",
        values="top3"
    ).round(3).to_string()
)
