# scDrugNet

scDrugNet uses network diffusion to link drug targets with cancer cell programs from single-cell transcriptomic data. It supports drug–cell group similarity analysis and AML drug prioritization using TME and pharmacological evidence.

## Requirements

Python 3 with NumPy, pandas, SciPy, NetworkX and scikit-learn. Python 3.9, NetworkX 2.6.3 and SciPy 1.7.1 are suggested starting versions.

## Pan-cancer analysis

Run from the repository root in a fresh output directory setup.

```bash
mkdir results
python main.py
python drug_celltype_similarity.py
```

Profiles are saved in `results/` and similarities in `Pan_cancer_outputs/`.

## AML prioritization

```bash
python aml_network_scoring.py
python aml_directional_scoring.py
```

Results are written to `AML_outputs/final/`.

## Files

- `data/`, `msi/` and `diffusion_profiles.py` contain the network inputs and diffusion implementation.
- `Pan_cancer/` and `AML/` contain dataset-specific mappings and reference inputs.
- `drug_celltype_similarity.py`, `aml_network_scoring.py` and `aml_directional_scoring.py` perform similarity analysis and prioritization.
