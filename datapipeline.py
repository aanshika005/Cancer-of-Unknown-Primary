import pandas as pd
import numpy as np
import os
import json
import pickle
import time
import sys

# ============================================================
# 1. Paths and Logging
# ============================================================

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

D = os.path.join(BASE, "msk_impact_50k_2026/")
O = os.path.join(BASE, "output/")
os.makedirs(O, exist_ok=True)
t0 = time.time()

def P(m):
    print(f'[{time.time() - t0:.0f}s] {m}', flush=True)

# ============================================================
# 2. Load Clinical Data
# ============================================================

s = pd.read_csv(D + 'data_clinical_sample.txt', sep='\t', comment='#', low_memory=False)
p = pd.read_csv(D + 'data_clinical_patient.txt', sep='\t', comment='#', low_memory=False).set_index('PATIENT_ID')
s['pur'] = pd.to_numeric(s.TUMOR_PURITY, errors='coerce').fillna(s.FACETS_PURITY * 100)

# ============================================================
# 3. Separate Labeled and CUP Samples
# ============================================================

CUP = 'Cancer of Unknown Primary'
lab = s[(s.CANCER_TYPE != CUP) & s.SAMPLE_TYPE.isin(['Primary', 'Metastasis'])].sort_values(['PATIENT_ID', 'pur'], ascending=[True, False]).drop_duplicates('PATIENT_ID').assign(split='labeled')
cup = s[s.CANCER_TYPE == CUP].sort_values(['PATIENT_ID', 'pur'], ascending=[True, False]).drop_duplicates('PATIENT_ID').assign(split='cup')
c = pd.concat([lab, cup]).set_index('SAMPLE_ID')
ids = c.index
N = len(c)
P(f'labeled {len(lab)} (types {lab.CANCER_TYPE.nunique()}), cup patients {len(cup)}')
allpanel = s.set_index('SAMPLE_ID').GENE_PANEL

# ============================================================
# 4. Load Mutation Data
# ============================================================

m = pd.read_csv(D + 'data_mutations.txt', sep='\t', usecols=['Hugo_Symbol', 'Variant_Classification', 'Variant_Type', 'Reference_Allele', 'Tumor_Seq_Allele2', 'Tumor_Sample_Barcode', 'HGVSp_Short'], low_memory=False)
P(f'mutations read {len(m)}')
m['panel'] = m.Tumor_Sample_Barcode.map(allpanel)

# ============================================================
# 5. Load Copy Number Alteration (CNA) Data
# ============================================================

cna = pd.read_csv(D + 'data_cna.txt', sep='\t', index_col=0)
P(f'cna read {cna.shape}')

# ============================================================
# 6. Infer Panel-Specific Gene Sets
# ============================================================

# A gene is inferred as tested on a panel if it is observed
# as mutated at least 3 times on that panel.
#cols = [x for x in allpanel.index[allpanel == pn]if x in cna.columns]

pg = {}
for pn in sorted(allpanel.unique()):
    vc = m.loc[m.panel == pn, 'Hugo_Symbol'].value_counts()
    g = set(vc.index[vc >= 3])
    pg[pn] = g
    P(f'{pn}: {len(g)} genes inferred as tested (nominal {pn[6:]})')

# ============================================================
# 7. Identify Union and Shared Genes
# ============================================================

genes = sorted(set.union(*pg.values()))
gi = {g: i for i, g in enumerate(genes)}
shared = sorted(set.intersection(*pg.values()))
P(f'union {len(genes)} genes, shared {len(shared)}')
json.dump({'panel_genes': {k: sorted(v) for k, v in pg.items()}, 'shared': shared}, open(O + 'panel_genes.json', 'w'))

# ============================================================
# 8. Create Panel-Gene Testing Mask
# ============================================================

pm = np.zeros((N, len(genes)), dtype=bool)
for pn, g in pg.items():
    v = np.zeros(len(genes), dtype=bool)
    v[[gi[x] for x in g]] = True
    pm[(c.GENE_PANEL == pn).values] = v

# ============================================================
# 9. Filter Mutation Records
# ============================================================

mm = m[m.Tumor_Sample_Barcode.isin(ids)]
bad = {'Silent', 'Intron', "3'UTR", "5'UTR", "3'Flank", "5'Flank", 'IGR', 'RNA'}
ns = mm[~mm.Variant_Classification.isin(bad) & (mm.Variant_Classification != 'Splice_Region') & mm.Hugo_Symbol.isin(gi)].copy()

# ============================================================
# 10. Classify Mutation Types
# ============================================================

trunc = {'Nonsense_Mutation', 'Frame_Shift_Del', 'Frame_Shift_Ins', 'Splice_Site', 'Translation_Start_Site', 'Nonstop_Mutation'}
ns['cls'] = np.where(ns.Variant_Classification.isin(trunc), 'TRUNC', np.where(ns.Variant_Classification == 'Missense_Mutation', 'MIS', 'INFRAME'))

# ============================================================
# 11. Initialize Feature Construction
# ============================================================

sidx = {x: i for i, x in enumerate(ids)}

def flagmat(df, keycol):
    ct = pd.crosstab(df.Tumor_Sample_Barcode, df[keycol]).clip(upper=1)
    return ct.reindex(ids, fill_value=0)
blocks = []
names = []
gcol = []

def add(df, prefix, minprev, gene_of=lambda k: k):
    ct = flagmat(df, 'key')
    prev = ct.mean()
    ct = ct.loc[:, prev >= minprev]
    blocks.append(ct.values.astype(np.float32))
    names.extend([f'{prefix}_{k}' for k in ct.columns])
    gcol.extend([gi.get(gene_of(k), -1) for k in ct.columns])
    P(f'{prefix}: {ct.shape[1]} features')

# ============================================================
# 12. Create General Mutation Features
# ============================================================

ns['key'] = ns.Hugo_Symbol
add(ns, 'MUT', 0.002)

# ============================================================
# 13. Create Truncating Mutation Features
# ============================================================

t = ns[ns.cls == 'TRUNC'].copy()
t['key'] = t.Hugo_Symbol
add(t, 'TRUNC', 0.003)

# ============================================================
# 14. Create Missense Mutation Features
# ============================================================

mi = ns[ns.cls == 'MIS'].copy()
mi['key'] = mi.Hugo_Symbol
add(mi, 'MIS', 0.003)

# ============================================================
# 15. Create Protein Hotspot Features
# ============================================================

hs = ns[ns.cls.isin(['MIS', 'INFRAME']) & ns.HGVSp_Short.notna()].copy()
hs['key'] = hs.Hugo_Symbol + '|' + hs.HGVSp_Short.astype(str)
cnt = hs.key.value_counts()
hs = hs[hs.key.isin(cnt.index[cnt >= 25])]
add(hs, 'HS', 0.0, gene_of=lambda k: k.split('|')[0])

# ============================================================
# 16. Create SNV Mutation Spectrum Features
# ============================================================

# Six substitution classes using pyrimidine-collapsed SNVs.
# Samples with fewer than 5 SNVs receive NaN values.

sn = mm[(mm.Variant_Type == 'SNP') & mm.Reference_Allele.isin(list('ACGT')) & mm.Tumor_Seq_Allele2.isin(list('ACGT'))].copy()
comp = str.maketrans('AG', 'TC')
flip = sn.Reference_Allele.isin(['A', 'G'])
ref = np.where(flip, sn.Reference_Allele.map(lambda x: x.translate(str.maketrans('ACGT', 'TGCA'))), sn.Reference_Allele)
alt = np.where(flip, sn.Tumor_Seq_Allele2.map(lambda x: x.translate(str.maketrans('ACGT', 'TGCA'))), sn.Tumor_Seq_Allele2)
sn['sub'] = pd.Series(ref, index=sn.index) + '>' + pd.Series(alt, index=sn.index)
sp = pd.crosstab(sn.Tumor_Sample_Barcode, sn['sub']).reindex(ids, fill_value=0)
tot = sp.sum(axis=1)
spf = sp.div(tot.where(tot >= 5), axis=0)
blocks.append(spf.values.astype(np.float32))
names.extend([f'SPEC_{x}' for x in spf.columns])
gcol.extend([-1] * spf.shape[1])

# ============================================================
# 17. Create Indel Fraction Feature
# ============================================================

indel = mm[mm.Variant_Type.isin(['INS', 'DEL'])].groupby('Tumor_Sample_Barcode').size().reindex(ids, fill_value=0)
allm = mm.groupby('Tumor_Sample_Barcode').size().reindex(ids, fill_value=0)
blocks.append((indel / allm.where(allm >= 5)).values.astype(np.float32)[:, None])
names.append('INDEL_FRAC')
gcol.append(-1)
P('spectrum done')

# ============================================================
# 18. Create Gene-Level CNA Features
# ============================================================

# CNA values are discrete: -2, -1, 0, 1, 2.

cn = cna.reindex(columns=ids)
cnv = cn.T.fillna(0)
prev = (cnv != 0).mean()
keep = prev.index[prev >= 0.003]
blocks.append(cnv[keep].values.astype(np.float32))
names.extend([f'CNA_{g}' for g in keep])
gcol.extend([gi.get(g, -1) for g in keep])
P(f'CNA: {len(keep)} features')

# ============================================================
# 19. Load Arm-Level CNA Data
# ============================================================

arm = pd.read_csv(D + 'data_armlevel_cna.txt', sep='\t', index_col=0).drop(columns=['NAME', 'DESCRIPTION'], errors='ignore')
P('arm unique values: ' + str(pd.unique(arm.values.ravel())[:8]))
# 'Unchanged' must be 0 (not missing); true blanks stay NaN (arm not assessed).
mp = {'Gain': 1, 'Loss': -1, 'Unchanged': 0, 'gain': 1, 'loss': -1, 'unchanged': 0}
am = arm.reindex(columns=ids).T
am = am.apply(lambda col: col.map(mp) if col.dtype == object else col)
am = am.apply(pd.to_numeric, errors='coerce')
blocks.append(am.values.astype(np.float32))
names.extend([f'ARM_{a}' for a in am.columns])
gcol.extend([-1] * am.shape[1])

# ============================================================
# 20. Create Arm-Level Fraction Genome Altered Feature
# ============================================================

fga = ((am.notna() & am.ne(0)).sum(axis=1) / am.notna().sum(axis=1).replace(0, np.nan))
blocks.append(fga.values.astype(np.float32)[:, None])
names.append('FGA_ARM')
gcol.append(-1)

# ============================================================
# 21. Load Structural Variant Data
# ============================================================

sv = pd.read_csv(D + 'data_sv.txt', sep='\t', usecols=['Sample_Id', 'SV_Status', 'Site1_Hugo_Symbol', 'Site2_Hugo_Symbol'])
sv = sv[sv.Sample_Id.isin(ids)]

# ============================================================
# 22. Create Structural Variant Features
# ============================================================

long = pd.concat([sv[['Sample_Id', 'Site1_Hugo_Symbol']].set_axis(['s', 'g'], axis=1), sv[['Sample_Id', 'Site2_Hugo_Symbol']].set_axis(['s', 'g'], axis=1)]).dropna().drop_duplicates()
vc = long.g.value_counts()
long = long[long.g.isin(vc.index[vc >= 15])]
svm = pd.crosstab(long.s, long.g).clip(upper=1).reindex(ids, fill_value=0)
blocks.append(svm.values.astype(np.float32))
names.extend([f'SV_{g}' for g in svm.columns])
gcol.extend([gi.get(g, -1) for g in svm.columns])
P(f'SV: {svm.shape[1]} features')

# ============================================================
# 23. Load Mutational Signature Contributions
# ============================================================

sg = pd.read_csv(D + 'data_mutational_signatures_contribution_v2.txt', sep='\t', index_col=0).drop(columns=['NAME', 'DESCRIPTION', 'URL'], errors='ignore')
sg = sg.reindex(columns=ids).T
P(f'signatures {sg.shape}, non-missing samples {sg.notna().any(axis=1).sum()}')
blocks.append(sg.values.astype(np.float32))
names.extend([f'SIG_{x}' for x in sg.columns])
gcol.extend([-1] * sg.shape[1])

# ============================================================
# 24. Create Clinical Features
# ============================================================

pt = c.PATIENT_ID.map(p.SEX)
clin = pd.DataFrame({'AGE': pd.to_numeric(c.PATIENT_ID.map(p.AGE_AT_DX).astype(str).str.replace('>79', '80').str.replace('<18', '17'), errors='coerce'), 'SEX_MALE': (pt == 'Male').astype(float).where(pt.isin(['Male', 'Female'])), 'TMB': c.TMB_SCORE, 'MSI': c.MSI_SCORE, 'PURITY': c.pur, 'PLOIDY': c.FACETS_PLOIDY, 'WGD': (c.ASCN_WGD == 'WGD').astype(float).where(c.ASCN_WGD.notna())})
blocks.append(clin.values.astype(np.float32))
names.extend(['CLIN_' + x for x in clin.columns])
gcol.extend([-1] * clin.shape[1])

# ============================================================
# 25. Combine All Feature Blocks
# ============================================================

X = np.concatenate(blocks, axis=1)
gcol = np.array(gcol)
P(f'X {X.shape}')

# ============================================================
# 26. Create Sample Metadata
# ============================================================

meta = pd.DataFrame({'patient': c.PATIENT_ID, 'label': c.CANCER_TYPE, 'split': c.split, 'panel': c.GENE_PANEL, 'sample_type': c.SAMPLE_TYPE, 'primary_site': c.PRIMARY_SITE, 'metastatic_site': c.METASTATIC_SITE, 'ancestry': c.PATIENT_ID.map(p.ANCESTRY_LABEL), 'oncotree': c.ONCOTREE_CODE}, index=ids)

# ============================================================
# 27. Save Processed Data and Metadata
# ============================================================

np.save(O + 'X.npy', X)
np.save(O + 'gene_col.npy', gcol)
np.save(O + 'tested.npy', pm)
pickle.dump({'names': names, 'genes': genes, 'meta': meta}, open(O + 'meta.pkl', 'wb'))
# Single file that every downstream script (common.py) loads.
np.savez_compressed(O + 'data.npz', X=X, tested=pm, gcol=gcol)
P('saved')
