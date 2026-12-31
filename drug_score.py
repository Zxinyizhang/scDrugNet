#--------R得到的细胞通讯强度文件转换格式-------------
import pandas as pd

# 读取 cellchat_weight_matrix.csv 文件
comm_df = pd.read_csv("AML/cellchat_weight_matrix.csv", index_col=0)

# 使用 melt 将矩阵转换为三列：Sender, Target, weight
comm_long_df = comm_df.reset_index().melt(id_vars=['index'], var_name='Target', value_name='weight')
comm_long_df.rename(columns={'index': 'Sender'}, inplace=True)

# 保存为新的csv文件
comm_long_df.to_csv("AML/cellchat_long_format.csv", index=False)

# 显示转换后的数据
comm_long_df.head()


# #----------------筛选相似度数据，把肿瘤亚群几个簇去掉-------------
# import pandas as pd

# # 读取数据
# df = pd.read_csv("AML_outputs/drug_patient_similarity_all_metrics.csv")

# # 筛选需要的列
# df_filtered = df[["Drug", "Indication", "Cosine"]]

# # 过滤 Indication 列，去除 C11, C12, C13, C14, C15
# exclude_types = ["C7", "C8", "C9", "C10", "C11", "C12"]
# df_filtered = df_filtered[~df_filtered["Indication"].isin(exclude_types)]

# # 重命名列
# df_filtered.rename(columns={"Cosine": "Similarity"}, inplace=True)

# # 保存为新的文件
# df_filtered.to_csv("AML_outputs/drug_celltype_similarity.csv", index=False)


# #--------------------------药物综合得分------------------
# import pandas as pd
# import numpy as np

# COMM_PATH = "AML/cellchat_long_format.csv"
# SIM_PATH  = "AML_outputs/drug_celltype_similarity.csv"
# MAP_PATH  = "AML/2_indication_to_protein_converted.tsv"
# OUTPUT    = "AML_outputs/drug_overall_score.csv"
# LAMBDA = 0.5
# TUMOR_CT = "Malignant cells"

# comm_df = pd.read_csv(COMM_PATH)          # Sender, Target, weight
# sim_df  = pd.read_csv(SIM_PATH)           # Drug, Indication(code), Similarity
# map_df  = pd.read_csv(MAP_PATH, sep="\t") # node_1(code), node_1_name(name)

# map_df.columns = map_df.columns.str.strip()
# code2name = dict(zip(map_df["node_1"].astype(str), map_df["node_1_name"].astype(str)))
# sim_df["Indication_name"] = sim_df["Indication"].astype(str).map(code2name).fillna(sim_df["Indication"].astype(str))

# sim_avg = sim_df.groupby(["Drug", "Indication_name"], as_index=False)["Similarity"].mean()
# sim_pivot = sim_avg.pivot_table(index="Drug", columns="Indication_name", values="Similarity", fill_value=0.0)

# comm_sel = comm_df[comm_df["Target"] == TUMOR_CT].copy()
# x = comm_sel["weight"].clip(lower=0).to_numpy(float)
# w = np.exp(x)  # tau=1
# comm_sel["C_norm"] = w / (w.sum() if w.sum() != 0 else 1.0)
# C_vec = comm_sel.set_index("Sender")["C_norm"]

# # 对齐列：缺失的 sender 相似度补 0
# for ct in C_vec.index:
#     if ct not in sim_pivot.columns:
#         sim_pivot[ct] = 0.0
# if TUMOR_CT not in sim_pivot.columns:
#     sim_pivot[TUMOR_CT] = 0.0

# S_tumor = sim_pivot[TUMOR_CT]
# S_env_weighted = (sim_pivot[C_vec.index] * C_vec).sum(axis=1) / (C_vec.sum() if C_vec.sum() != 0 else 1.0)
# Score = LAMBDA * S_tumor + (1 - LAMBDA) * S_env_weighted

# out = pd.DataFrame({
#     "Drug": sim_pivot.index,
#     "S_drug_tumor": S_tumor.values,
#     "S_env_weighted": S_env_weighted.values,
#     "Score": Score.values,
# })

# # 三种排名（1=最高），并列取最小名次
# out["Rank_S_drug_tumor"]   = out["S_drug_tumor"].rank(ascending=False, method="min").astype(int)
# out["Rank_S_env_weighted"] = out["S_env_weighted"].rank(ascending=False, method="min").astype(int)
# out["Rank_Score"]          = out["Score"].rank(ascending=False, method="min").astype(int)

# out = out.sort_values(["Rank_Score", "Drug"])
# out.to_csv(OUTPUT, index=False)
# print(f"[OK] saved: {OUTPUT} (n={len(out)})")

import pandas as pd
import numpy as np

COMM_PATH = "AML/cellchat_long_format.csv"
SIM_PATH  = "AML_outputs/drug_patient_similarity_all_metrics.csv"
MAP_PATH  = "AML/2_indication_to_protein_converted.tsv"
OUTPUT    = "AML_outputs/drug_overall_score_final.csv"

TUMOR_CT = "Malignant cells"
MALIGNANT_SUBCLUSTERS = ["C7", "C8", "C9", "C10", "C11", "C12"]

ALPHA = 0.7
BETA  = 0.3

# -------------------- 读取数据 --------------------
comm_df = pd.read_csv(COMM_PATH)          # Sender, Target, weight
sim_df  = pd.read_csv(SIM_PATH)           # Drug, Indication, Cosine, ...
map_df  = pd.read_csv(MAP_PATH, sep="\t") # node_1(code), node_1_name(name)

map_df.columns = map_df.columns.str.strip()
code2name = dict(zip(map_df["node_1"].astype(str), map_df["node_1_name"].astype(str)))

sim_df = sim_df[["Drug", "Indication", "Cosine"]].copy()
sim_df["Indication"] = sim_df["Indication"].astype(str)
sim_df["Indication_name"] = sim_df["Indication"].map(code2name).fillna(sim_df["Indication"])
sim_df.rename(columns={"Cosine": "Similarity"}, inplace=True)

# -------------------- 恶性亚群部分 --------------------
tumor_df = sim_df[sim_df["Indication"].isin(MALIGNANT_SUBCLUSTERS)].copy()

if tumor_df.empty:
    raise ValueError(f"No malignant subcluster rows found in Indication: {MALIGNANT_SUBCLUSTERS}")

tumor_avg = (
    tumor_df.groupby(["Drug", "Indication"], as_index=False)["Similarity"]
    .mean()
)

tumor_pivot = tumor_avg.pivot_table(
    index="Drug", columns="Indication", values="Similarity", fill_value=0.0
)

for sub in MALIGNANT_SUBCLUSTERS:
    if sub not in tumor_pivot.columns:
        tumor_pivot[sub] = 0.0

tumor_pivot = tumor_pivot[MALIGNANT_SUBCLUSTERS]

tumor_weights = pd.Series(1.0 / len(MALIGNANT_SUBCLUSTERS), index=MALIGNANT_SUBCLUSTERS)
S_tumor_raw = (tumor_pivot * tumor_weights).sum(axis=1)

# -------------------- 微环境部分 --------------------
comm_sel = comm_df[comm_df["Target"].astype(str) == TUMOR_CT].copy()
exclude_sender = set(MALIGNANT_SUBCLUSTERS + [TUMOR_CT])
comm_sel = comm_sel[~comm_sel["Sender"].astype(str).isin(exclude_sender)].copy()

env_weights = comm_sel.groupby("Sender", as_index=True)["weight"].sum()
env_weights = env_weights.clip(lower=0)

if env_weights.sum() == 0:
    env_weights[:] = 0.0
else:
    env_weights = env_weights / env_weights.sum()

# 用名称匹配微环境
env_df = sim_df[
    (~sim_df["Indication"].isin(MALIGNANT_SUBCLUSTERS)) &
    (sim_df["Indication_name"] != TUMOR_CT)
].copy()

env_celltypes = [x for x in env_weights.index if x in env_df["Indication_name"].unique()]
env_weights = env_weights.loc[env_celltypes]

print("[DEBUG] env celltypes matched:", env_celltypes[:20], " ... total =", len(env_celltypes))

env_avg = (
    env_df[env_df["Indication_name"].isin(env_celltypes)]
    .groupby(["Drug", "Indication_name"], as_index=False)["Similarity"]
    .mean()
)

env_pivot = env_avg.pivot_table(
    index="Drug", columns="Indication_name", values="Similarity", fill_value=0.0
)

for ct in env_celltypes:
    if ct not in env_pivot.columns:
        env_pivot[ct] = 0.0

env_pivot = env_pivot[env_celltypes]

S_env_raw = (env_pivot * env_weights).sum(axis=1)

# -------------------- 对齐所有药物 --------------------
all_drugs = sorted(set(sim_df["Drug"]))
S_tumor_raw = S_tumor_raw.reindex(all_drugs, fill_value=0.0)
S_env_raw = S_env_raw.reindex(all_drugs, fill_value=0.0)

# -------------------- min-max 归一化 --------------------
def minmax_norm(s):
    s = s.astype(float)
    smin, smax = s.min(), s.max()
    if smax == smin:
        return pd.Series(0.0, index=s.index)
    return (s - smin) / (smax - smin)

S_tumor_norm = minmax_norm(S_tumor_raw)
S_env_norm = minmax_norm(S_env_raw)

# -------------------- 综合得分 --------------------
Score_raw = ALPHA * S_tumor_raw + BETA * S_env_raw
Score = ALPHA * S_tumor_norm + BETA * S_env_norm

out = pd.DataFrame({
    "Drug": all_drugs,
    "S_tumor_raw": S_tumor_raw.values,
    "S_env_raw": S_env_raw.values,
    "Score_raw": Score_raw.values,
    "S_tumor_norm": S_tumor_norm.values,
    "S_env_norm": S_env_norm.values,
    "Score": Score.values,
})

out["Rank_S_tumor_raw"] = out["S_tumor_raw"].rank(ascending=False, method="min").astype(int)
out["Rank_S_env_raw"] = out["S_env_raw"].rank(ascending=False, method="min").astype(int)
out["Rank_S_tumor_norm"] = out["S_tumor_norm"].rank(ascending=False, method="min").astype(int)
out["Rank_S_env_norm"] = out["S_env_norm"].rank(ascending=False, method="min").astype(int)
out["Rank_Score_raw"] = out["Score_raw"].rank(ascending=False, method="min").astype(int)
out["Rank_Score"] = out["Score"].rank(ascending=False, method="min").astype(int)
out = out.sort_values(["Rank_Score", "Drug"])
out.to_csv(OUTPUT, index=False)

print(f"[OK] saved: {OUTPUT} (n={len(out)})")
print(f"[INFO] malignant subclusters used: {MALIGNANT_SUBCLUSTERS}")
print(f"[INFO] microenvironment cell types used: {env_celltypes}")


#-------------已知药物的排名----------------
import pandas as pd

IN_PATH  = "AML_outputs/drug_overall_score_final.csv"
CTD_PATH = "AML/CTD_D015470_matched_drugs_with_score.csv"
OUT_PATH = "AML_outputs/selected_drug_ranks_final.csv"

ctd = pd.read_csv(CTD_PATH)
drug_col = ctd.columns[0]
score_col = next(c for c in ctd.columns if c.strip().lower().replace(" ", "_") == "inference_score")
ctd[drug_col] = ctd[drug_col].astype(str).str.strip()
ctd[score_col] = pd.to_numeric(ctd[score_col], errors="coerce")

df = pd.read_csv(IN_PATH)
df["Drug"] = df["Drug"].astype(str).str.strip()

cols = ["Drug","S_tumor_raw", "S_env_raw", "Score_raw", "S_tumor_norm", "S_env_norm", "Score", "Rank_S_tumor_raw", "Rank_S_env_raw", "Rank_Score_raw", "Rank_S_tumor_norm", "Rank_S_env_norm","Rank_Score"]

hit = (df[df["Drug"].isin(ctd[drug_col])]
       .loc[:, [c for c in cols if c in df.columns]]   # 直接筛这些列（若缺失自动跳过）
       .merge(ctd[[drug_col, score_col]].rename(columns={drug_col:"Drug", score_col:"Inference_Score"}),
              on="Drug", how="left")
       .sort_values(["Rank_Score","Drug"]))

hit.to_csv(OUT_PATH, index=False)
print(f"[OK] saved: {OUT_PATH} (n={len(hit)})")

miss = ctd.loc[~ctd[drug_col].isin(df["Drug"]), drug_col].dropna().unique()
if len(miss):
    print("[WARN] not found:", ", ".join(map(str, miss)))


#----------------随机排名
import pandas as pd
import numpy as np

# 读取文件
df_all = pd.read_csv("AML_outputs/drug_overall_score_final.csv")
df_sel = pd.read_csv("AML/CTD_D015470_matched_drugs_with_score.csv")

# 取第一列 Drug，并随机打乱
drug_col = df_all.columns[0]
all_drugs = df_all[drug_col].dropna().astype(str).tolist()

rng = np.random.default_rng(1234)   # 固定随机种子，保证可复现
shuffled = all_drugs.copy()
rng.shuffle(shuffled)

# 生成排名（1 = 随机后的第1名）
rank_map = {drug: rank for rank, drug in enumerate(shuffled, start=1)}

# 在第二个文件中查找对应排名
sel_col = df_sel.columns[0]
out = df_sel.copy()
out["RandomRank"] = out[sel_col].astype(str).map(rank_map)

# 保存
out.to_csv("AML_outputs/selected_drug_ranks_random.csv", index=False)
print("saved to AML_outputs/selected_drug_ranks_random.csv")