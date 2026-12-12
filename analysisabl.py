
import numpy as np
import pandas as pd
from common import *

# ============================================================
# 1. Load Labeled Samples
# ============================================================
idx = np.where(lab)[0]
yy = y[idx]

def L(n):
    return np.load(O + f"oof_{n}.npy")

# ============================================================
# 2. Generate Bootstrap Samples
# ============================================================
rng = np.random.default_rng(0)
B = [rng.integers(0, len(yy), len(yy)) for _ in range(500)]

def hit(P):
    return top3(P, yy).astype(float)

# ============================================================
# 3. Load Baseline and Full Model Predictions
# ============================================================
base = hit(L("M3_allgenepanel"))
full = hit(L("M4_fullfeaturepanel"))

# ============================================================
# 4. Define Bootstrap Confidence Interval Function
# ============================================================
def diff(a, b):
    d = a - b
    bs = [d[i].mean() for i in B]
    return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100

# ============================================================
# 5. Evaluate Feature Block Ablations
# ============================================================
rows = []
groups = [
    "mutdetail_trunc_mis",
    "hotspots",
    "arm_fga",
    "sv",
    "signatures",
    "spectrum_indel"
]

for g in groups:
    a = hit(L("ADD_" + g))
    d = hit(L("DROP_" + g))
    ad = diff(a, base)
    dd = diff(full, d)

    rows.append(dict(
        block=g,
        top3_add_alone=a.mean() * 100,
        gain_vs_basic=ad[0],
        gain_lo=ad[1],
        gain_hi=ad[2],
        top3_without=d.mean() * 100,
        loss_when_removed=dd[0],
        loss_lo=dd[1],
        loss_hi=dd[2]
    ))

# ============================================================
# 6. Add Baseline and Full Model Results
# ============================================================
r = pd.DataFrame(rows)
r.loc[len(r)] = dict(block="(basic baseline M3)", top3_add_alone=base.mean() * 100)
r.loc[len(r)] = dict(block="(full rich M4)", top3_add_alone=full.mean() * 100)

# ============================================================
# 7. Print and Save Final Ablation Results
# ============================================================
print(r.round(2).to_string())
r.round(3).to_csv(O + "final_block_ablation.csv", index=False)
