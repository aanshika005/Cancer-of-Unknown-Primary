import numpy as np
import pandas as pd
import pickle
import json
import time
import os

from sklearn.model_selection import StratifiedKFold

# ============================================================
# 1. Define Output Directory
# ============================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = os.path.join(ROOT, "output") + os.sep

# ============================================================
# 2. Load Processed Data
# ============================================================

z = np.load(O + "data.npz")

X0 = z["X"]
tested = z["tested"]
gcol = z["gcol"]

# ============================================================
# 3. Load Metadata and Feature Names
# ============================================================

M = pickle.load(open(O + "meta.pkl", "rb"))

names = np.array(M["names"])
meta = M["meta"]

# ============================================================
# 4. Load Panel Gene Information
# ============================================================

PG = json.load(open(O + "panel_genes.json"))

shared = set(PG["shared"])
genes = np.array(M["genes"])

# ============================================================
# 5. Identify Labeled and CUP Samples
# ============================================================

lab = ((meta.split == "labeled") & meta.label.notna()).values
cupm = (meta.split == "cup").values

# ============================================================
# 6. Encode Cancer Type Labels
# ============================================================

classes = sorted(meta.label[lab].unique())
cid = {c: i for i, c in enumerate(classes)}

y = np.full(len(meta), -1)
y[lab] = meta.label[lab].map(cid).values

# ============================================================
# 7. Handle Untested Genes Using Tri-State Encoding
# ============================================================

def tri_state(X=None, zero_untested=False):
    X = (X0 if X is None else X).copy()
    bound = gcol >= 0
    T = np.zeros(X.shape, dtype=bool)

    # True where the gene was not tested.
    T[:, bound] = ~tested[:, gcol[bound]]

    if zero_untested:
        X[T] = 0
    else:
        X[T] = np.nan

    return X

# ============================================================
# 8. Select Feature Columns
# ============================================================

def colsel(prefixes=None, shared_only=False, exclude=()):
    keep = np.ones(len(names), dtype=bool)

    # Select features based on their prefixes.
    if prefixes is not None:
        keep &= np.array([n.split("_")[0] in prefixes for n in names])

    # Keep only shared genes and non-gene-bound features.
    if shared_only:
        sg = np.array([
            (g >= 0 and genes[g] in shared) or g < 0
            for g in gcol
        ])
        keep &= sg

    return np.where(keep)[0]

# ============================================================
# 9. Create Stratified Cross-Validation Folds
# ============================================================

def folds(idx, k=5, seed=0):
    yy = y[idx]
    vc = pd.Series(yy).value_counts()

    # Pool tiny cancer types for stratification only.
    strat = np.where(pd.Series(yy).map(vc).values < k + 1, -1, yy)

    return list(
        StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, strat)
    )

# ============================================================
# 10. Calculate Top-3 Classification Accuracy
# ============================================================

def top3(P, yy):
    return (np.argsort(-P, axis=1)[:, :3] == yy[:, None]).any(axis=1)
