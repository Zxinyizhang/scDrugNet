# scDrugNet

scDrugNet is a network diffusion framework for relating drug targets to cancer cell programs defined from single-cell transcriptomic data. It maps drug targets and cell-group marker genes onto a protein–protein interaction (PPI) and Gene Ontology (GO) network and computes a personalized diffusion profile for each entity. The AML workflow additionally combines cancer cell and tumor microenvironment (TME) associations with drug action, target expression and gene dependency evidence to prioritize candidate drugs.

## Repository layout

| Path | Description |
| --- | --- |
| `main.py` | Default entry point for generating Pan-cancer diffusion profiles. |
| `msi/` | Construction and weighting of the integrated molecular and functional network. |
| `diffusion_profiles.py` | Weighted random walk with restart and profile export. |
| `drug_celltype_similarity.py` | Profile loading, similarity and proximity metrics. Its default entry point uses Pan-cancer inputs. |
| `aml_network_scoring.py` | AML cancer-cell and TME scoring, with a target-expression constraint. |
| `aml_directional_scoring.py` | AML pharmacological support, final ranking and optional Beat AML evaluation. |
| `data/` | Drug–protein, PPI, protein–GO and GO–GO edge tables. |
| `Pan_cancer/` | Pan-cancer cell-group mappings and marker genes. |
| `AML/` | AML cell-group mappings, CellChat communication weights and Beat AML reference data. Additional inputs are described below. |

## Environment

Run commands from the repository root. The scripts use Python, NumPy, pandas, SciPy, NetworkX and scikit-learn. The current diffusion implementation uses the legacy `nx.to_scipy_sparse_matrix` and SciPy top-level NumPy aliases. Newer releases may require API updates.

The following is a starting environment for the legacy code. It is not a verified lockfile for the full analysis.

~~~bash
conda create -n scdrugnet python=3.9 numpy=1.20.3 scipy=1.7.1 networkx=2.6.3 pandas=1.3.4 scikit-learn=1.0.2
conda activate scdrugnet
~~~

## Network and diffusion

The network uses drug–protein, cell-group–protein, protein–protein, protein–GO and GO–GO relationships. Cell-group edges represent genes upregulated relative to other groups in the corresponding cell category. Drug edges represent known protein targets.

The default settings in `main.py` use a continuation probability of 0.9, a maximum of 1,000 iterations and a tolerance of `1e-6`. The implementation checks the L1 change against `N * tol`, where `N` is the number of network nodes. Relationship weights are set in `main.py`. Use the relationship type keys from main.py verbatim.

For the default Pan-cancer workflow, create the output directory and run

~~~bash
mkdir results
python main.py
python drug_celltype_similarity.py
~~~

The first command sequence assumes a fresh `results/` directory. The profile step writes `graph.pkl`, `node2idx.pkl` and one `*_p_visit_array.npy` file per drug or cell group. The similarity script writes `Pan_cancer_outputs/2drug_patient_similarity_all_metrics.csv`.

The scripts currently use paths relative to the repository root. On Windows, wrap the executable body of `main.py` in an `if __name__ == "__main__":` guard before running its multiprocessing code. Ensure that each expected profile was written, since a worker failure may not be raised by the parent process.

The similarity script computes cosine similarity, negative L1/L2/Canberra distances, Pearson and Spearman correlations, and seed-based proximity measures. It compares the full saved vectors, including entity nodes. To restrict comparisons to proteins and GO terms, explicitly select those indices and recompute the metrics consistently.

## AML prioritization

### Required inputs

The AML scoring scripts expect the following paths. Some inputs are external or derived and are not included in the repository.

| File | Required contents |
| --- | --- |
| `AML/2_indication_to_protein_converted.tsv` | Cell-group to protein edges. Includes pooled malignant cells (C1), TME types (C2–C6) and patient-derived malignant groups (C7–C12). |
| `AML/cellchat_long_format.csv` | `Sender`, `Target`, `weight`. The network score uses positive TME-to-Malignant cells weights. |
| `AML/target_expression_fraction.csv` | Derived table with `Gene`, `Celltype`, `Expression_fraction` in [0, 1]. Include C7–C12 and the TME cell-type names used in the mapping and communication tables. |
| `AML/drug.target.interaction.tsv.gz` | DrugCentral target annotations with `DRUG_NAME`, `STRUCT_ID`, `GENE`, `ACTION_TYPE`, `MOA`, `ORGANISM`. |
| `AML/Model.csv` | DepMap model metadata with `ModelID` and `OncotreePrimaryDisease`. |
| `AML/CRISPRGeneEffect.csv` | DepMap CRISPR gene-effect matrix, with model IDs in the first column and gene symbols or `symbol (Entrez ID)` in the header. |
| `AML/beataml_reference.csv` | Optional evaluation table with `Drug`, `Median_AUC`, `N_patients`, `Reference_sensitive`. Drug IDs must match the scoring universe. |

Use the corresponding data providers' access and redistribution terms for external datasets. Record the releases, preprocessing and gene-ID mapping used in the analysis. The expression fraction table must be computed from the same annotated single-cell data used to define the groups. No expression-generation script is currently provided.

### Prepare AML profiles and similarities

The default entry points use Pan-cancer paths. For AML, build the network with
`MSI(indication2protein_file_path="AML/2_indication_to_protein_converted.tsv")`. Use a separate profile directory for each dataset. The AML scoring script expects `drug_mapping.csv` and `drug_patient_similarity_current.csv` in `AML_outputs/final/network/` by default.

The following **supplementary example** can be saved as `prepare_aml.py` in the repository root. It uses the repository's existing diffusion and cosine functions and writes the two intermediate files. This helper is not included as a tracked script. Run it in a fresh output directory or move previous outputs before rerunning.

~~~python
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from msi.msi import MSI
from diffusion_profiles import DiffusionProfiles
from drug_celltype_similarity import safe_cosine


def main():
    profiles = Path("AML_outputs/diffusion")
    network = Path("AML_outputs/final/network")
    profiles.mkdir(parents=True, exist_ok=True)
    network.mkdir(parents=True, exist_ok=True)
    msi = MSI(indication2protein_file_path="AML/2_indication_to_protein_converted.tsv")
    msi.load()
    dp = DiffusionProfiles(
        alpha=0.9, max_iter=1000, tol=1e-6, num_cores=4,
        weights={"down_biological_function": 4, "indication": 3.5,
                 "biological_function": 6, "up_biological_function": 2,
                 "protein": 4, "drug": 3.5},
        save_load_file_path=str(profiles),
    )
    drugs = sorted(msi.drugs_in_graph)
    groups = sorted(msi.indications_in_graph)
    for node in drugs + groups:
        if dp.clean_file_name(node) != node:
            raise ValueError(f"Profile filename would change ID: {node!r}")
    dp.calculate_diffusion_profiles(msi)

    def profile_path(node):
        return profiles / f"{node}_p_visit_array.npy"

    missing = [node for node in drugs + groups if not profile_path(node).is_file()]
    if missing:
        raise RuntimeError(f"Missing diffusion profiles: {missing[:10]}")
    cells = {c: np.load(profile_path(c)) for c in groups}
    mapping = []
    with (network / "drug_patient_similarity_current.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Drug", "Indication", "Cosine"])
        for drug in drugs:
            name = msi.node2name.get(drug)
            mapping.append((drug, drug, drug if pd.isna(name) else name))
            vector = np.load(profile_path(drug))
            for cell in groups:
                writer.writerow([drug, cell, safe_cosine(vector, cells[cell])])
    pd.DataFrame(mapping, columns=["Drug", "Drug_ID", "Drug_name"]).to_csv(
        network / "drug_mapping.csv", index=False)


if __name__ == "__main__":
    main()
~~~

This example follows the full-vector cosine convention of `drug_celltype_similarity.py`. If the analysis uses protein/GO-only profiles, apply the same node mask to both vectors before computing cosine. Keep that choice consistent with the reported results. Diffusion can be memory- and time-intensive.

### Score and evaluate

After preparing the inputs and intermediate files, run

~~~bash
python prepare_aml.py
python aml_network_scoring.py
python aml_directional_scoring.py
~~~

The network script also accepts `--similarity-dir PATH` for the directory containing the two intermediate CSV files.

The network score averages cosine similarity across C7–C12 and computes a communication-weighted TME similarity. The two components are independently min–max scaled across drugs and combined with weights 0.7 and 0.3. The pooled malignant group C1 is excluded from the cancer-group average. Drugs with complete target-expression information and no target detected in at least 10% of cells in any evaluated group are excluded from the expression-filtered ranking. Incomplete expression evidence is retained as unknown.

The directional script matches drug names and IDs to DrugCentral structure IDs by normalized name, retaining unique matches. It uses curated human inhibitory actions, target expression and the fraction of AML models with CRISPR gene effect at or below −0.5. The final score combines the network percentile with directional support using weights 0.7 and 0.3. Missing directional support contributes zero. Ambiguous and unmatched names are recorded in the matching audit. No manual alias file is required by the current script.

Outputs are written to `AML_outputs/final/`. They include `network_scores.csv`, `tme_weights.csv` and, under `directional/`, `directional_all_scores.csv`, `directional_target_evidence.csv`, `drug_target_actions.csv`, `drugcentral_matching_audit.csv` and `top50_review.csv`. When the Beat AML reference file is present, the directional script also writes evaluation ranks and metrics. The reference labels are used for evaluation after ranking.

## Reproducibility notes

- Check the drug and cell-group IDs, node ordering and profile dimensions before reusing saved profiles. Do not mix outputs from different network builds.
- Inspect the matching audit and expression status counts when interpreting directional scores. Unknown evidence is distinct from a measured lack of support.
- TME weights depend on the input communication table. Inspect `tme_weights.csv` for the contribution of each cell type.
- The helper above is an example bridge for the current scripts. The full workflow requires the external inputs and has not been verified here against the original analysis outputs.
