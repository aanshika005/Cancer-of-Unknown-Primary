
import warnings
warnings.filterwarnings("ignore")
import time
import numpy as np
import pandas as pd
from common import *
from neuralnet import CFG, idx_all
from sklearn.neural_network import MLPClassifier

# 1. Load Features and Identify Samples
c = CFG["M4_fullfeaturepanel"]
cols = colsel(c.get("pre"))
g = gcol[cols]
bound = g >= 0
Xa = X0[:, cols].astype(np.float32)
Tm = ~tested[:, g[bound]]
sub = Xa[:, bound]
sub[Tm] = 0
Xa[:, bound] = sub
pre = np.array([n.split("_")[0] for n in names])[cols]
cont = np.isin(pre, ["CLIN", "SPEC", "INDEL", "ARM", "FGA", "SIG", "CNA"])
tr = idx_all
cup = np.where(cupm)[0]

# 2. Preprocess Features Using Labeled Samples
prev = (Xa[tr] != 0).mean(0)
keep = cont | ((~cont) & (prev >= 0.005))
X = Xa[:, keep].copy()
ck = cont[keep]
C = X[:, ck]
med = np.nanmedian(C[tr], axis=0)
C = np.where(np.isnan(C), med, C)
C = np.sign(C) * np.log1p(np.abs(C))
mu = C[tr].mean(0)
sd = C[tr].std(0) + 1e-6
X[:, ck] = (C - mu) / sd
X = np.nan_to_num(X)
X = np.hstack([X, pd.get_dummies(meta.panel).values.astype(np.float32)])

# 3. Define Training and Output Functions
S = 5
P = np.zeros((len(cup), len(classes)), dtype=np.float32)

def print_results(seed, seconds):
    print("\n" + "=" * 55)
    print(f"Model Results: CUP_M4_Seed_{seed}")
    print("=" * 55)
    print(f"Training Samples : {len(tr):,}")
    print(f"CUP Samples      : {len(cup):,}")
    print(f"Features         : {X.shape[1]:,}")
    print(f"Training Time    : {seconds:.0f} seconds")
    print("=" * 55, flush=True)

# 4. Train Models and Predict CUP Tissue of Origin
results = []
start_total = time.time()

for s in range(S):
    start = time.time()
    m = MLPClassifier(hidden_layer_sizes=(512, 256), alpha=1e-3, batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=4, max_iter=40, random_state=900 + s)
    m.fit(X[tr], y[tr])
    P[:, m.classes_] += m.predict_proba(X[cup]) / S
    elapsed = time.time() - start
    print_results(s + 1, elapsed)
    results.append(dict(model=f"CUP_M4_Seed_{s + 1}", training_samples=len(tr), cup_samples=len(cup), features=X.shape[1], secs=round(elapsed)))

# 5. Save CUP Predictions and Metadata
np.save(O + "cup_probs.npy", P)
meta.iloc[cup].to_csv(O + "cup_meta.csv")

# 6. Print Combined Training Results
df = pd.DataFrame(results)
print("\n" + "=" * 85)
print("CUP MODEL TRAINING SUMMARY")
print("=" * 85)
print(df.to_string(index=False))
print("=" * 85)
print(f"Total Training Time : {time.time() - start_total:.0f} seconds")
print(f"Predictions Saved   : {O}cup_probs.npy")
print(f"Metadata Saved      : {O}cup_meta.csv")
print("=" * 85, flush=True)
