import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load diffusion profiles
# -----------------------------
def load_diffusion_profiles(file_path):
    diffusion_profiles = {}
    drugs = []
    indications = []

    indication_pattern = re.compile(r"^C\d+")

    for filename in os.listdir(file_path):
        if filename.endswith("_p_visit_array.npy"):
            name = filename.split("_p_visit_array.npy")[0]
            profile = np.load(os.path.join(file_path, filename))
            diffusion_profiles[name] = profile

            if indication_pattern.match(name):
                indications.append(name)
            else:
                drugs.append(name)

    drugs.sort()
    indications.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else 10**9)
    return diffusion_profiles, drugs, indications

# -----------------------------
# Load node2idx
# -----------------------------
def load_node2idx(results_dir="results/"):
    path = os.path.join(results_dir, "node2idx.pkl")
    with open(path, "rb") as f:
        node2idx = pickle.load(f)
    return node2idx

def map_node_to_idx(node, node2idx):
    """
    node_2 在你的 tsv 里是数字ID（如 4332、6283）。
    而 graph/node2idx 的 key 可能是 int 或 str。
    这里做一个稳健映射。
    """
    if node in node2idx:
        return node2idx[node]

    # 尝试 int/str 双向
    try:
        n_int = int(node)
        if n_int in node2idx:
            return node2idx[n_int]
        n_str = str(n_int)
        if n_str in node2idx:
            return node2idx[n_str]
    except Exception:
        pass

    n_str = str(node)
    if n_str in node2idx:
        return node2idx[n_str]

    return None

# -----------------------------
# Build seed/target idx maps from TSVs
# -----------------------------
def build_cell_seeds_from_tsv(indication_to_protein_tsv, node2idx):
    """
    TSV columns:
    node_1: C1/C2...
    node_2: protein node id (numeric)
    node_1_type: indication
    node_2_type: protein
    node_1_name: cell type name e.g. Malignant cells / pDCs
    node_2_name: gene/protein symbol
    """
    df = pd.read_csv(indication_to_protein_tsv, sep="\t")
    df = df[df["node_2_type"] == "protein"].copy()

    cell2idx_list = {}
    for cell, sub in df.groupby("node_1"):
        idxs = []
        for n in sub["node_2"].tolist():
            idx = map_node_to_idx(n, node2idx)
            if idx is not None:
                idxs.append(idx)
        # 去重
        idxs = sorted(set(idxs))
        cell2idx_list[cell] = idxs

    return cell2idx_list

def build_drug_targets_from_tsv(drug_to_protein_tsv, node2idx):
    """
    TSV columns:
    node_1: DrugBank ID e.g. DB08910
    node_2: protein node id (numeric)
    node_1_type: drug
    node_2_type: protein
    """
    df = pd.read_csv(drug_to_protein_tsv, sep="\t")
    df = df[df["node_2_type"] == "protein"].copy()

    drug2idx_list = {}
    for drug, sub in df.groupby("node_1"):
        idxs = []
        for n in sub["node_2"].tolist():
            idx = map_node_to_idx(n, node2idx)
            if idx is not None:
                idxs.append(idx)
        idxs = sorted(set(idxs))
        drug2idx_list[drug] = idxs

    return drug2idx_list

# -----------------------------
# Vector metrics
# -----------------------------
def safe_cosine(a, b):
    return float(cosine_similarity([a], [b])[0][0])

def safe_l1(a, b):
    return float(np.sum(np.abs(a - b)))

def safe_l2(a, b):
    diff = a - b
    return float(np.sqrt(np.sum(diff * diff)))

def safe_canberra(a, b, eps=1e-12):
    denom = np.abs(a) + np.abs(b) + eps
    return float(np.sum(np.abs(a - b) / denom))

def safe_pearson(a, b, eps=1e-12):
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = (np.linalg.norm(a0) * np.linalg.norm(b0)) + eps
    return float(np.dot(a0, b0) / denom)

def safe_spearman(a, b):
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    return safe_pearson(ra, rb)

# -----------------------------
# Proximity
# -----------------------------
def mean_on_idx(vec, idx_list):
    if idx_list is None or len(idx_list) == 0:
        return None
    idx = np.array(idx_list, dtype=int)
    idx = idx[(idx >= 0) & (idx < vec.shape[0])]
    if idx.size == 0:
        return None
    return float(np.mean(vec[idx]))

def compute_proximity(drug_vec, cell_vec, drug_target_idx, cell_seed_idx):
    P_cell_to_drug = mean_on_idx(cell_vec, drug_target_idx)
    P_drug_to_cell = mean_on_idx(drug_vec, cell_seed_idx)
    P_sym = None
    if P_cell_to_drug is not None and P_drug_to_cell is not None:
        P_sym = float(P_cell_to_drug * P_drug_to_cell)
    return P_cell_to_drug, P_drug_to_cell, P_sym

# -----------------------------
# Main compute
# -----------------------------
def calculate_all_metrics(diffusion_profiles, drugs, indications,
                          drug2targets_idx, cell2seeds_idx,
                          use_spearman=True):
    results = []

    for drug in drugs:
        drug_vec = diffusion_profiles.get(drug)
        if drug_vec is None:
            continue

        drug_target_idx = drug2targets_idx.get(drug, [])

        for cell in indications:
            cell_vec = diffusion_profiles.get(cell)
            if cell_vec is None:
                continue

            # dimension check
            if drug_vec.shape[0] != cell_vec.shape[0]:
                results.append({
                    "Drug": drug, "Indication": cell,
                    "Cosine": None, "Neg_L1": None, "Neg_L2": None,
                    "Neg_Canberra": None, "Pearson": None, "Spearman": None,
                    "P_cell_to_drug": None, "P_drug_to_cell": None, "P_sym": None,
                    "n_drug_targets": len(drug_target_idx),
                    "n_cell_seeds": len(cell2seeds_idx.get(cell, [])),
                    "Note": "Dimension mismatch"
                })
                continue

            # vector similarities/distances
            cos = safe_cosine(drug_vec, cell_vec)
            l1 = safe_l1(drug_vec, cell_vec)
            l2 = safe_l2(drug_vec, cell_vec)
            canb = safe_canberra(drug_vec, cell_vec)
            pear = safe_pearson(drug_vec, cell_vec)
            spear = safe_spearman(drug_vec, cell_vec) if use_spearman else None

            # convert distances to similarities (paper style)
            neg_l1 = -l1
            neg_l2 = -l2
            neg_canb = -canb

            # proximity
            cell_seed_idx = cell2seeds_idx.get(cell, [])
            P_cell_to_drug, P_drug_to_cell, P_sym = compute_proximity(
                drug_vec, cell_vec, drug_target_idx, cell_seed_idx
            )

            note = ""
            if len(drug_target_idx) == 0:
                note += "No drug targets from TSV; "
            if len(cell_seed_idx) == 0:
                note += "No cell seeds from TSV; "

            results.append({
                "Drug": drug, "Indication": cell,
                "Cosine": cos,
                "Neg_L1": neg_l1,
                "Neg_L2": neg_l2,
                "Neg_Canberra": neg_canb,
                "Pearson": pear,
                "Spearman": spear,
                "P_cell_to_drug": P_cell_to_drug,
                "P_drug_to_cell": P_drug_to_cell,
                "P_sym": P_sym,
                "n_drug_targets": len(drug_target_idx),
                "n_cell_seeds": len(cell_seed_idx),
                "Note": note.strip()
            })

    return results

def save_results(results, output_dir, filename="drug_celltype_similarity_all_metrics.csv"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    out_path = os.path.join(output_dir, filename)
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return df

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    RESULTS_DIR = "results/"
    OUT_DIR = "AML_outputs/" #下面一行记得改
    IND2PRO_TSV = os.path.join("AML", "2_indication_to_protein_converted.tsv")
    DRUG2PRO_TSV = os.path.join("data", "1_drug_to_protein.tsv")

    print("Loading diffusion profiles...")
    diffusion_profiles, drugs, indications = load_diffusion_profiles(RESULTS_DIR)
    print(f"Found drugs={len(drugs)}, cell types={len(indications)}")

    print("Loading node2idx...")
    node2idx = load_node2idx(RESULTS_DIR)
    print(f"node2idx size={len(node2idx)}")

    print("Building cell seeds from TSV...")
    cell2seeds_idx = build_cell_seeds_from_tsv(IND2PRO_TSV, node2idx)

    print("Building drug targets from TSV...")
    drug2targets_idx = build_drug_targets_from_tsv(DRUG2PRO_TSV, node2idx)

    # 可选：快速 sanity print
    # print("Example C1 seeds idx n=", len(cell2seeds_idx.get("C1", [])))
    # print("Example DB08910 targets idx n=", len(drug2targets_idx.get("DB08910", [])))

    print("Calculating all metrics...")
    results = calculate_all_metrics(
        diffusion_profiles, drugs, indications,
        drug2targets_idx, cell2seeds_idx,
        use_spearman=True
    )

    print("Saving results...")
    df = save_results(results, OUT_DIR, filename="2drug_patient_similarity_all_metrics.csv")
    # print("Calculating all metrics...")
    # target_cell = "C0026764"
    # indications = [c for c in indications if c == target_cell]
    # if not indications:
    #     raise ValueError(f"{target_cell} not found in diffusion profiles!")

    # results = calculate_all_metrics(
    #     diffusion_profiles, drugs, indications,
    #     drug2targets_idx, cell2seeds_idx,
    #     use_spearman=True
    # )

    # print("Saving results...")
    # df = save_results(results, OUT_DIR, filename="C0026764_vs_all_drugs_all_metrics.csv")
    
    # # 额外：为你快速生成 Pomalidomide 的排序表（如果存在）
    # if "DB08910" in df["Drug"].unique():
    #     sub = df[df["Drug"] == "DB08910"].copy()
    #     # 一个简单综合分（你可调整权重）
    #     sub["Score_simple"] = (
    #         sub["Cosine"].fillna(0) +
    #         sub["Pearson"].fillna(0) +
    #         sub["Spearman"].fillna(0) +
    #         sub["P_sym"].fillna(0)
    #     )
    #     sub = sub.sort_values("Score_simple", ascending=False)
    #     pom_path = os.path.join(OUT_DIR, "DB08910_rank_by_simple_score.csv")
    #     sub.to_csv(pom_path, index=False)
    #     print(f"Saved Pomalidomide ranking: {pom_path}")
