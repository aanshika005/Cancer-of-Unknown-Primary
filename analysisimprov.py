
from common import *
import os
from sklearn.metrics import recall_score

# ============================================================
# 1. Load Labeled Samples and Metadata
# ============================================================
idx_all = np.where(lab)[0]
yy = y[idx_all]
mt = meta.iloc[idx_all]
rng = np.random.default_rng(1)

vc = pd.Series(yy).value_counts()
big = sorted(vc.index[vc >= 150])
rare = sorted(vc.index[vc < 150])
isr = np.isin(yy, rare)

# ============================================================
# 2. Load Out-of-Fold Model Predictions
# ============================================================
def L(c):
    return np.load(O + f"oof_{c}.npy")

M4, M5, M3, M1, M6 = [
    L(c) for c in [
        "M4_fullfeaturepanel",
        "M5_sharedfeaturegene",
        "M3_allgenepanel",
        "M1_sharedgenes",
        "M6_improvfeatures"
    ]
]

# ============================================================
# 3. Define Paired Bootstrap Difference Function
# ============================================================
def pdiff(Pa, Pb, B=1000):
    d = top3(Pa, yy).astype(float) - top3(Pb, yy).astype(float)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return d.mean(), *np.percentile(b, [2.5, 97.5])

# ============================================================
# 4. Compare Model Configurations
# ============================================================
rows = []
comparisons = [
    ("all genes vs shared genes (rich features)", M4, M5),
    ("all genes vs shared genes (basic features)", M3, M1),
    ("rich vs basic features (all genes)", M4, M3),
    ("+ metastatic site & ancestry", M6, M4)
]

for nm, a, b in comparisons:
    d, lo, hi = pdiff(a, b)
    rows.append(dict(comparison=nm, top3_diff=d, lo=lo, hi=hi))

D = pd.DataFrame(rows)
D.to_csv(O + "final_paired_diffs.csv", index=False)
print(D.round(4).to_string())

# ============================================================
# 5. Prepare Cross-Conformal Prediction Folds
# ============================================================
fl = folds(idx_all)
fid = np.zeros(len(idx_all), int)

for k, (a, b) in enumerate(fl):
    fid[b] = k

# ============================================================
# 6. Define Conformal Prediction Function
# ============================================================
def conformal(P, alpha, mondrian=False):
    inset = np.zeros(P.shape, bool)

    for k in range(5):
        cal = fid != k
        te = fid == k
        s = 1 - P[np.where(cal)[0], yy[cal]]

        if not mondrian:
            n = len(s)
            q = np.quantile(s, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            inset[te] = P[te] >= 1 - q
        else:
            for c in range(P.shape[1]):
                sc = s[yy[cal] == c]
                n = len(sc)
                q = 1.0 if n == 0 else np.quantile(
                    sc, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"
                )
                inset[te, c] = P[te, c] >= 1 - q
                
    return inset

# ============================================================
# 7. Evaluate Marginal and Mondrian Conformal Prediction
# ============================================================
rows = []
sg = []

for alpha in [0.2, 0.1]:
    for mond in [False, True]:
        S = conformal(M4, alpha, mond)
        cov = S[np.arange(len(yy)), yy]
        sz = S.sum(axis=1)

        pc = pd.Series(cov).groupby(yy).mean()
        n = pd.Series(yy).value_counts()

        rows.append(dict(
            alpha=alpha,
            method="class-conditional (Mondrian)" if mond else "marginal",
            coverage=cov.mean(),
            mean_set=sz.mean(),
            median_set=np.median(sz),
            worst_big_class_cov=pc[big].min(),
            mean_rare_cov=pc[rare].mean(),
            rare_mean_set=sz[isr].mean(),
            big_mean_set=sz[~isr].mean()
        ))

        if alpha == 0.1:
            for col in ["panel", "sample_type"]:
                for g, ix in mt.groupby(col).indices.items():
                    sg.append(dict(
                        method="Mondrian" if mond else "marginal",
                        by=col,
                        group=g,
                        n=len(ix),
                        coverage=cov[ix].mean(),
                        mean_set=sz[ix].mean()
                    ))

# ============================================================
# 8. Save and Print Conformal Prediction Results
# ============================================================
C = pd.DataFrame(rows)
C.to_csv(O + "final_conformal.csv", index=False)
print(C.round(3).to_string())

G = pd.DataFrame(sg)
G.to_csv(O + "final_conformal_subgroups.csv", index=False)
print(G.round(3).to_string())

print(
    "fixed top-3 coverage M4:",
    round(top3(M4, yy).mean(), 3),
    "| set size 3"
)

# ============================================================
# 9. Evaluate Selective Prediction
# ============================================================
pm = M4.max(axis=1)
ok = M4.argmax(axis=1) == yy
ok3 = top3(M4, yy)

R = []
for t in [0, 0.5, 0.7, 0.9]:
    k = pm >= t
    R.append(dict(
        pmax_threshold=t,
        fraction_kept=k.mean(),
        top1_acc=ok[k].mean(),
        top3_acc=ok3[k].mean()
    ))

selective = pd.DataFrame(R)
selective.to_csv(O + "final_selective.csv", index=False)
print(selective.round(3).to_string())

# ============================================================
# 10. Evaluate Organ Concordance
# ============================================================
org = mt.groupby(yy).primary_site.agg(lambda s: s.value_counts().index[0])
pr = M4.argmax(axis=1)

print(
    "top-1 organ concordance:",
    round(np.mean(org.reindex(pr).values == org.reindex(yy).values), 3),
    "vs top-1",
    round(np.mean(pr == yy), 3)
)

# ============================================================
# 11. Generate Per-Class Performance Table
# ============================================================
pc = [
    dict(
        cancer=classes[i],
        n=int((yy == i).sum()),
        recall_top1=(M4[yy == i].argmax(axis=1) == i).mean(),
        recall_top3=top3(M4[yy == i], yy[yy == i]).mean()
    )
    for i in np.unique(yy)
]

r = pd.DataFrame(pc)
r.sort_values("n", ascending=False).to_csv(O + "final_perclass.csv", index=False)

# ============================================================
# 12. Compare Common and Rare Cancer Performance
# ============================================================
print(
    "big types macro top1/top3",
    r[r.n >= 150].recall_top1.mean().round(3),
    r[r.n >= 150].recall_top3.mean().round(3),
    "| rare",
    r[r.n < 150].recall_top1.mean().round(3),
    r[r.n < 150].recall_top3.mean().round(3)
)
