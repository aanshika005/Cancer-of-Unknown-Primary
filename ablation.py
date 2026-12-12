
import sys
import neuralnet as R

# ============================================================
# 1. Define Feature Groups
# ============================================================

B = {"MUT", "CNA", "CLIN"}
ALL = {"MUT", "MIS", "HS", "CNA", "SV", "TRUNC", "ARM", "SIG", "CLIN", "SPEC", "INDEL", "FGA"}

G = {
    "mutdetail_trunc_mis": {"TRUNC", "MIS"},
    "hotspots": {"HS"},
    "arm_fga": {"ARM", "FGA"},
    "sv": {"SV"},
    "signatures": {"SIG"},
    "spectrum_indel": {"SPEC", "INDEL"}
}

# ============================================================
# 2. Define Ablation Model Configurations
# ============================================================

for g, s in G.items():
    R.CFG["ADD_" + g] = dict(pre=B | s, panel=True)
    R.CFG["DROP_" + g] = dict(pre=ALL - s, panel=True)

# ============================================================
# 3. Run Selected Ablation Models
# ============================================================

#if __name__ == "__main__":
#   for n in sys.argv[1:]:
#        R.run(n)

# ============================================================
# 3. Run All Ablation Models and Print Combined Results
# ============================================================

if __name__ == "__main__":
    import pandas as pd
    from common import O

    results = []

    for name in R.CFG:
        if name.startswith(("ADD_", "DROP_")):
            print(f"\nTraining: {name}", flush=True)
            results.append(R.run(name))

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

    summary = summary.sort_values(
        "Top-3 (%)", ascending=False
    )

    print("\n" + "=" * 90)
    print("FINAL ABLATION MODEL COMPARISON")
    print("=" * 90)
    print(summary.to_string(index=False))
    print("=" * 90)

    summary.to_csv(O + "ablation_model_comparison.csv", index=False)

