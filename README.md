# Chemistry-Informed Dual-Expert Learning for Predicting Ozone-Pollutant Reaction Kinetics

DECAT includes training and prediction source, pretrained weights, the original experimental dataset, and a [Streamlit app](https://decat-ozone.streamlit.app/).

## Authors

Guosen Zhang<sup>a,b,1</sup>, Ninghan Wen<sup>a,1</sup>, Chaosen Yang<sup>b</sup>, Jinqi Jiang<sup>a,b</sup>, Haoran Chen<sup>b</sup>, Yiwen Tang<sup>a</sup>, Lei Wang<sup>a</sup>, Pengchao Xie<sup>b,*</sup>, Xueming Liu<sup>a,*</sup>

<sup>a</sup> School of Artificial Intelligence and Automation, Institute of Medical Equipment Science and Engineering, Huazhong University of Science and Technology, Wuhan 430074, China

<sup>b</sup> Institute of Artificial Intelligence, Hubei Key Laboratory of Multi-media Pollution Cooperative Control in Yangtze Basin, Key Laboratory of Water & Wastewater Treatment (MOHURD), Hubei Provincial Engineering Research Center for Water Quality Safety and Pollution Control, Huazhong University of Science and Technology, Wuhan 430074, China

<sup>1</sup> Guosen Zhang and Ninghan Wen contributed equally to this work.

<sup>*</sup> Corresponding authors: Xueming Liu (xm_liu@hust.edu.cn); Pengchao Xie (pengchao_xie@hust.edu.cn).

## Run

Use Python 3.13. From the repository root:

```shell
python -m pip install -r deployment/requirements.txt
python -m streamlit run deployment/streamlit_app.py
```

On Linux, install the system packages in `packages.txt`. For Streamlit Community Cloud, select Python 3.13 and `deployment/streamlit_app.py` as the main file. The hosted app runs the DECAT-1636 (`INT_A_100pct_fcfp4_s242`) Top-5 ensemble with residual RF and Morgan-2048 applicability domain assessment, kept awake automatically every 4 hours by `.github/workflows/activate-app.yml`.

## Train

The curated 1,636-record dataset (`data/DECAT_Dataset_with_References.xlsx` and `data/DECAT_Dataset_1636.csv`) is self-contained and includes `NO.`, `Compounds`, `CAS`, `SMILES`, `category27_label`, `log k`, `pH`, `pH_imputed`, `Temperature_C`, `Rate_Constant_Type`, `Reference`, `Split_RecordLevel`, and `Mol_Group_ID`.

```shell
python core/locked_package/train.py --verify-only
python core/locked_package/train.py --output-root outputs/training
```

You can also pass `--inputs molecular_inputs.csv` (`NO.`, `SMILES`, `category27_label`, and optional `CAS`) to override structures/labels while preserving the workbook measurements. The program generates fingerprints and validates the deterministic split locally; local training outputs are excluded from Git.

## Files

- `data/DECAT_Dataset_with_References.xlsx` and `data/DECAT_Dataset_1636.csv`: 1,636 curated aqueous-phase ozone reaction kinetic records (13 columns: `NO.`, `Compounds`, `CAS`, `SMILES`, `category27_label`, `log k`, `pH`, `pH_imputed`, `Temperature_C`, `Rate_Constant_Type`, `Reference`, `Split_RecordLevel`, `Mol_Group_ID`).
- `data/splits/fixed_split_record_level_seed292_1636.json`: locked record-level holdout split (`1,223` train / `199` validation / `214` test, seed 292).
- `data/splits/compound_disjoint_5split_75_125_125_1636.json`: five stratified compound-disjoint splits (`75:12.5:12.5`, 1,024 pooled test records across 585 unique molecular groups).
- `data/external_validation_20_v2.csv`: independent 20-pollutant pH 7.0 external validation benchmark (ten-key zero-overlap, `INT_A_10s nn+res.RF` and seven baseline predictions).
- `data/hts_ad_screening_summary_1636.csv`: applicability-domain high-throughput pollutant-library screening summary counts.
- `core/locked_package/src/decat/`: model, data processing, training, inference, chemistry, evaluation, interpretation, and plotting source.
- `core/locked_package/configs/`: model settings and fitted preprocessing parameters.
- `deployment/artifacts/`: neural checkpoints, residual model, and ensemble configuration.
- `deployment/data/category_overrides.csv`: structure-to-class assignments needed by the predictor.
- `SHA256SUMS.txt`: SHA-256 checksums for all public datasets, fixed splits, configs, and deployment artifacts.

Archived releases are available on [Zenodo](https://doi.org/10.5281/zenodo.21922104).

Code is covered by the [MIT License](LICENSE-CODE-MIT.txt). Data and model weights are covered by the [research-use terms](LICENSE-DATA-MODEL-RESEARCH-USE.txt); third-party source materials retain their own terms.
