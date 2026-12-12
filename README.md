# How to run the project 

Every code lives in `code`. Raw data: `msk_impact_50k_2026/`.
All outputs go to `output` (created automatically). Paths are relative to the scripts, so no editing is needed.
Run every command using Python 3 with numpy, pandas, scikit-learn.

Do NOT commit raw data or any output tables to GitHub (data licence is CC BY-NC-ND). Code only.

## 1. Build features (about the slowest data step)
    python datapipeline.py
Writes `data.npz`, `meta.pkl`, `panel_genes.json`, `tested.npy`, `X.npy`, `gene_col.npy`.

## 2. Train models (out-of-fold predictions via 5-fold CV)
    python neuralnet.py
    python randomforest.py
    python logisticreg.py

## 3. Ablation (what drives the gain)
    python ablation.py

## 4. Tuning
    python nntune.py
    python rftune.py
    python lrtune.py

## 5. Analysis tables
    python analysis.py
    python analysisimprov.py
    python analysisabl.py
    python comparemodels.py

## 6. Extra checks and unknown primary
    python paneltest.py
    python finalCUP.py
    python CUPcheck.py

