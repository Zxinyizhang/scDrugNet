# scDrugNet

scDrugNet uses network diffusion to link drug targets with cancer cell programs from single-cell transcriptomic data. It supports drug–cell group similarity analysis and AML drug prioritization using TME and pharmacological evidence.

## Requirements

Python 3 with NumPy, pandas, SciPy, NetworkX and scikit-learn. The current diffusion code uses legacy APIs. Python 3.9, NetworkX 2.6.3 and SciPy 1.7.1 are suggested starting versions.

## Pan-cancer analysis

Run from the repository root in a fresh output directory setup.

```bash
mkdir results
python main.py
python drug_celltype_similarity.py
```

Profiles are saved in `results/` and similarities in `Pan_cancer_outputs/`. On Windows, add a `if __name__ == "__main__":` guard around the executable body of `main.py` before running multiprocessing.

## AML prioritization

Prepare AML diffusion profiles using `MSI(indication2protein_file_path="AML/2_indication_to_protein_converted.tsv")`. The scoring workflow expects `drug_mapping.csv` and `drug_patient_similarity_current.csv` in `AML_outputs/final/network/`. The latter must contain `Drug`, `Indication` and `Cosine`; the former must contain `Drug`, `Drug_ID` and `Drug_name`. These intermediate files must be generated before scoring.

Additional inputs in `AML/` include `target_expression_fraction.csv`, `drug.target.interaction.tsv.gz`, `Model.csv` and `CRISPRGeneEffect.csv`. Expression labels should include C7–C12 and the TME cell-type names in the communication table. The optional `beataml_reference.csv` is used for evaluation.

```bash
python aml_network_scoring.py
python aml_directional_scoring.py
```

Results are written to `AML_outputs/final/`. DrugCentral names are matched automatically; unmatched or ambiguous drugs are recorded in the matching audit.

## Files

- `data/`, `msi/` and `diffusion_profiles.py` contain the network inputs and diffusion implementation.
- `Pan_cancer/` and `AML/` contain dataset-specific mappings and reference inputs.
- `drug_celltype_similarity.py`, `aml_network_scoring.py` and `aml_directional_scoring.py` perform similarity analysis and prioritization.
