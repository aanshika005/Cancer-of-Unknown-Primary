import numpy as np
import pandas as pd
from common import *

# 1. Load Known and CUP Predictions
idx = np.where(lab)[0]
yy = y[idx]
mt = meta.iloc[idx]
Pk = np.load(O + "oof_M4_fullfeaturepanel.npy")
cup = np.where(cupm)[0]
Pc = np.load(O + "cup_probs.npy")
mc = meta.iloc[cup]
sx = names.tolist().index("CLIN_SEX_MALE")
male_k = X0[idx, sx]
male_c = X0[cup, sx]
cl = np.array(classes)

# 2. Define Output Formatting Functions
def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65, flush=True)

def print_table(df, title):
    heading(title)
    print(df.to_string(index=False), flush=True)

# 3. Compare Prediction Confidence
pk = Pk.max(1)
pc = Pc.max(1)
met = (mt.sample_type == "Metastasis").values
heading("PREDICTION CONFIDENCE COMPARISON")
print(f"Known Samples Mean Confidence       : {pk.mean():.3f}")
print(f"Known Metastases Mean Confidence    : {pk[met].mean():.3f}")
print(f"CUP Samples Mean Confidence         : {pc.mean():.3f}")
print(f"CUP Samples Median Confidence       : {np.median(pc):.3f}")

rows = []
for t in [0.5, 0.7, 0.9]:
    rows.append(dict(
        Threshold=f"{t:.1f}",
        Known_Metastases=f"{(pk[met] >= t).mean() * 100:.2f}%",
        CUP=f"{(pc >= t).mean() * 100:.2f}%"
    ))
print_table(pd.DataFrame(rows), "SHARE OF HIGH-CONFIDENCE PREDICTIONS")

# 4. Analyze Predicted Cancer Types
pred = cl[Pc.argmax(1)]
cup_types = pd.Series(pred).value_counts().head(12).reset_index()
cup_types.columns = ["Predicted Cancer Type", "Count"]
cup_types["Share (%)"] = (cup_types["Count"] / len(pred) * 100).round(2)
print_table(cup_types, "TOP 12 PREDICTED CANCER TYPES IN CUP")

known_types = mt.label[met].value_counts(normalize=True).head(8).reset_index()
known_types.columns = ["Cancer Type", "Proportion"]
known_types["Share (%)"] = (known_types.pop("Proportion") * 100).round(2)
print_table(known_types, "TOP 8 TRUE CANCER TYPES IN KNOWN METASTASES")

# 5. Evaluate Sex-Based Prediction Plausibility
fem = {"Ovarian Cancer", "Cervical Cancer", "Uterine Sarcoma", "Endometrial Cancer"}
mal = {"Prostate Cancer", "Penile Cancer"}
pf = np.isin(pred, list(fem))
pm = np.isin(pred, list(mal))

heading("CUP SEX-BASED PREDICTION PLAUSIBILITY")
print(f"CUP Samples with Known Sex         : {np.isfinite(male_c).sum():,}")
print(f"Male Fraction Among Known Sex      : {np.nanmean(male_c) * 100:.2f}%")
print(f"Predicted Female-Only Cancer Types : {pf.sum():,}")
print(f"  Male Patients in This Group      : {(male_c[pf] == 1).sum():,}")
print(f"Predicted Male-Only Cancer Types   : {pm.sum():,}")
print(f"  Female Patients in This Group    : {(male_c[pm] == 0).sum():,}")

# 6. Check Sex-Based Predictions on Known Samples
pk_pred = cl[Pk.argmax(1)]
known_fem = np.isin(pk_pred, list(fem))
heading("KNOWN SAMPLE SEX-BASED SANITY CHECK")
print(f"Predicted Female-Only Cancer Types : {known_fem.sum():,}")
print(f"Male Patients in This Group        : {(male_k[known_fem] == 1).sum():,}")

# 7. Compare Metastatic Sites and Predicted Types
site_rows = []
for s in ["Liver", "Lung", "Bone", "Brain", "Lymph Node"]:
    k = (mc.metastatic_site == s).values
    if k.sum() >= 20:
        kk = (mt.metastatic_site == s).values
        cup_dist = pd.Series(pred[k]).value_counts(normalize=True).head(5)
        known_dist = mt.label[kk].value_counts(normalize=True).head(5)
        for cancer, share in cup_dist.items():
            site_rows.append(dict(Site=s, Group="CUP Predicted", Cancer=cancer, Share=f"{share * 100:.2f}%"))
        for cancer, share in known_dist.items():
            site_rows.append(dict(Site=s, Group="Known True", Cancer=cancer, Share=f"{share * 100:.2f}%"))

print_table(pd.DataFrame(site_rows, columns=["Site", "Group", "Cancer", "Share"]), "METASTATIC SITE VS CANCER TYPE")

site_counts = mc.metastatic_site.value_counts().head(6).reset_index()
site_counts.columns = ["Metastatic Site", "Count"]
print_table(site_counts, "TOP CUP METASTATIC SITES")

sample_counts = mc.sample_type.value_counts().reset_index()
sample_counts.columns = ["Sample Type", "Count"]
print_table(sample_counts, "CUP SAMPLE TYPE DISTRIBUTION")

# 8. Analyze Prediction Entropy
cup_entropy = -(Pc * np.log(Pc + 1e-9)).sum(1).mean()
known_entropy = -(Pk[met] * np.log(Pk[met] + 1e-9)).sum(1).mean()
heading("PREDICTION UNCERTAINTY")
print(f"CUP Median Maximum Probability     : {np.median(pc):.3f}")
print(f"CUP Mean Entropy                   : {cup_entropy:.3f}")
print(f"Known Metastases Mean Entropy      : {known_entropy:.3f}")

# 9. Save CUP Prediction Summary
summary = pd.DataFrame({
    "patient": mc.patient.values,
    "pred1": pred,
    "p1": pc,
    "metsite": mc.metastatic_site.values
})
summary.to_csv(O + "final_cup_predictions_summary.csv", index=False)

heading("FINAL CUP ANALYSIS SUMMARY")
print(f"Known Cancer Samples Analyzed      : {len(idx):,}")
print(f"CUP Samples Analyzed               : {len(cup):,}")
print(f"Cancer Types                       : {len(classes)}")
print(f"CUP Mean Prediction Confidence     : {pc.mean() * 100:.2f}%")
print(f"CUP High-Confidence (pmax >= 0.7)  : {(pc >= 0.7).mean() * 100:.2f}%")
print(f"Results Saved                      : {O}final_cup_predictions_summary.csv")
print("=" * 65, flush=True)
