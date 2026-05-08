# 7T SWI Prediction of IDH Genotype in Diffuse Gliomas

This repository contains the Python analysis scripts used for the manuscript **"Superiority of 7T over 3T Susceptibility-Weighted Imaging for Predicting IDH Genotype in Adult Diffuse Gliomas."**

The study included 40 adult-type diffuse glioma patients with paired 3T and 7T SWI examinations: 24 IDH-wildtype glioblastomas and 16 IDH-mutant gliomas. rCBV measurements were available in 32 patients.

## Data

Patient-level spreadsheets are not distributed because they contain clinical research data. The local working files are expected under `data/`, but this folder is excluded from version control.

The primary patient-level variables are:

- outcome: `组别`, coded as 1 = IDH-wildtype glioblastoma and 2 = IDH-mutant glioma
- 7T SWI predictors: `7T2mm以下出血灶个数`, `7T2mm以下ITSS评分`, `7T2mm以上出血灶单层面积（mm²）`
- 3T SWI predictors: `3T2mm以下出血灶个数`, `3T2mm以下ITSS评分`, `3T2mm以上出血灶单层面积（mm²）`
- perfusion predictor: `rCBV`

## Environment

Python 3.12 was used for the manuscript analyses.

```bash
pip install -r requirements.txt
```

## Experimental repository 

Assess interobserver agreement for SWI-derived measurements using ICC for continuous/count variables, weighted kappa for ITSS grades, and Bland-Altman plots.

```bash
python exp/icc_bland_altman.py
```

Run the main ROC analyses comparing 3T SWI, 7T SWI, and rCBV predictors for IDH genotype prediction.

```bash
python exp/roc_multi_model_batch.py
```

Estimate bootstrap confidence intervals for AUC values using 1000 resampling iterations.

```bash
python exp/roc_bootstrap_6models.py
```

Compute Youden cutoffs, sensitivity, specificity, and paired DeLong comparisons with missing-indicator handling for combined predictors.

```bash
python exp/roc_delong_youden.py
```

Run an SPSS-aligned ROC and paired DeLong cross-check for the 3T versus 7T SWI comparisons.

```bash
python exp/roc_delong_spss_basic.py
```

Additional exploratory and internal validation scripts are retained in `exp/archive/` for transparency, but they are not primary manuscript analysis scripts.
