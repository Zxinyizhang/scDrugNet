"""Observed network scores and expression constraints; no random backgrounds."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Input and output paths
ROOT = Path('AML_outputs/final/network')
AML = Path('AML')
TARGET_PATH = Path('data/1_drug_to_protein.tsv')
EXPR_PATH = AML / 'target_expression_fraction.csv'
COMM_PATH = AML / 'cellchat_long_format.csv'
IND_MAP = AML / '2_indication_to_protein_converted.tsv'
OUT = Path('AML_outputs/final')

TUMOR = [f'C{i}' for i in range(7, 13)]
TUMOR_CT = 'Malignant cells'
EXCLUDED_IND = {'C1'}  # pooled malignant cells, not a separate scoring group
ALPHA, BETA = 0.7, 0.3
EXPR_THRESHOLD = 0.10


def read(path, columns, sep=','):
    df = pd.read_csv(path, sep=sep, usecols=columns, dtype=str)
    for c in columns:
        df[c] = df[c].str.strip()
    return df


def numeric(df, column, low, high=np.inf, allow_missing=False):
    df[column] = pd.to_numeric(df[column], errors='raise')
    v = df[column]
    if ((v.isna().any() and not allow_missing) or
            not np.isfinite(v.dropna()).all() or
            not v.dropna().between(low, high).all()):
        raise ValueError(f'Invalid values in {column}; expected [{low}, {high}]')


def tme_weights(indications):
    mapping = read(IND_MAP, ['node_1', 'node_1_name'], '\t').drop_duplicates()
    comm = read(COMM_PATH, ['Sender', 'Target', 'weight'])
    malignant_ids = set(TUMOR) | EXCLUDED_IND
    malignant_names = set(mapping.loc[mapping.node_1.isin(malignant_ids), 'node_1_name'].dropna())
    excluded_senders = malignant_ids | malignant_names | {TUMOR_CT}
    comm = comm[(comm.Target == TUMOR_CT) & ~comm.Sender.isin(excluded_senders)].copy()
    numeric(comm, 'weight', -np.inf)
    w = comm.groupby('Sender').weight.sum().clip(lower=0)
    w = w[w > 0]
    rows = []
    for name, weight in w.items():
        ids = mapping.loc[(mapping.node_1_name == name) &
                          mapping.node_1.isin(indications) &
                          ~mapping.node_1.isin(malignant_ids), 'node_1'].unique()
        if len(ids) != 1:
            raise ValueError(f'TME sender {name!r}: expected one indication ID, got {list(ids)}. Check the mapping TSV.')
        rows.append((ids[0], name, weight))
    weights = pd.DataFrame(rows, columns=['Indication', 'Celltype', 'Weight'])
    if weights.empty or weights.Indication.duplicated().any():
        raise ValueError('No valid TME weights, or multiple senders map to one indication.')
    weights.Weight /= weights.Weight.sum()
    return weights


def aggregate(df, keys, tumor, weights):
    # Strictly require each evaluated indication; never fill missing cosine with 0.
    cols = tumor + weights.Indication.tolist()
    df = df[df.Indication.isin(cols)]
    wide = df.pivot(index=keys, columns='Indication', values='Cosine').reindex(columns=cols)
    if wide.isna().any().any():
        raise ValueError('Missing cosine values for one or more drug/group combinations.')
    return pd.DataFrame({'Tumor': wide[tumor].mean(axis=1),
                         'TME': wide[weights.Indication.tolist()] @ weights.Weight.to_numpy()},
                        index=wide.index)


def minmax(s):
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 0 else s * 0


def score_expression(drugs, weights):
    targets = read(TARGET_PATH, ['node_1', 'node_2_name'], '\t').rename(
        columns={'node_1': 'Drug_ID', 'node_2_name': 'Gene'})
    missing = set(drugs) - set(targets.Drug_ID.dropna())
    if missing:
        raise ValueError(f'{len(missing)} scored drug IDs missing from {TARGET_PATH}; examples: {sorted(missing)[:10]}')
    incomplete = set(targets.loc[targets.Gene.isna() | targets.Gene.eq(''), 'Drug_ID'])
    targets = targets.dropna().loc[lambda x: x.Gene.ne('')].assign(Gene=lambda x: x.Gene.str.upper()).drop_duplicates()
    genes = read(EXPR_PATH, ['Gene', 'Celltype', 'Expression_fraction'])
    genes['Gene'] = genes.Gene.str.upper()
    numeric(genes, 'Expression_fraction', 0, 1, allow_missing=True)
    if genes.duplicated(['Gene', 'Celltype']).any():
        raise ValueError('Duplicate Gene/Celltype records in target_expression_fraction.csv')
    expr = genes.pivot(index='Gene', columns='Celltype', values='Expression_fraction')
    groups = TUMOR + weights.Celltype.tolist()
    if not set(groups).issubset(expr.columns):
        raise ValueError(f'Missing expression groups: {sorted(set(groups) - set(expr.columns))}')
    target_sets = targets.groupby('Drug_ID').Gene.apply(list).to_dict()
    rows = []
    for drug in drugs:
        ids = target_sets.get(drug, [])
        values = expr.reindex(index=ids, columns=groups)
        n = len(ids)
        def support(cols):
            v = values[cols]
            supported = v.ge(EXPR_THRESHOLD).any(axis=1)
            if supported.any():
                state = 'pass'
            elif n == 0 or drug in incomplete or v.isna().any().any():
                state = 'unknown'
            else:
                state = 'fail'
            return state, int(supported.sum()), v.max().max() if n else np.nan
        a, na, ma = support(TUMOR)
        b, nb, mb = support(weights.Celltype.tolist())
        status = 'pass' if 'pass' in (a, b) else ('fail' if a == b == 'fail' else 'unknown')
        rows.append((drug, n, int(values.notna().any(axis=1).sum()), a, b, na, nb, ma, mb, status))
    return pd.DataFrame(rows, columns=['Drug', 'N_targets', 'N_targets_with_expression',
        'Tumor_expression_status', 'TME_expression_status', 'N_supported_tumor_targets',
        'N_supported_TME_targets', 'Max_tumor_expression_fraction', 'Max_TME_expression_fraction',
        'Expression_status']).set_index('Drug')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--similarity-dir', default=str(ROOT))
    args = parser.parse_args()
    root = Path(args.similarity_dir)
    paths = (root/'drug_mapping.csv', root/'drug_patient_similarity_current.csv',
             TARGET_PATH, EXPR_PATH, COMM_PATH, IND_MAP)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    mapping = read(paths[0], ['Drug', 'Drug_ID', 'Drug_name']).set_index('Drug')
    if not mapping.index.is_unique or mapping.Drug_ID.isna().any() or not (mapping.index == mapping.Drug_ID).all():
        raise ValueError('Expected unique original node IDs in Drug and Drug_ID')
    real = read(paths[1], ['Drug', 'Indication', 'Cosine'])
    numeric(real, 'Cosine', -1.00000001, 1.00000001)
    if set(real.Drug) != set(mapping.index):
        raise ValueError('Observed drug IDs do not match drug_mapping.csv')
    weights = tme_weights(set(real.Indication))
    obs = aggregate(real, ['Drug'], TUMOR, weights)
    if set(obs.index) != set(mapping.index):
        raise ValueError('Missing observed scores for some drugs')
    scores = mapping.join(obs.add_prefix('Observed_')).join(score_expression(mapping.index, weights))
    scores['Original_score'] = ALPHA * minmax(scores.Observed_Tumor) + BETA * minmax(scores.Observed_TME)
    names = scores.Drug_name.fillna('').map(lambda s: ''.join(c for c in s.casefold() if c.isalnum()))
    scores['Potential_duplicate_name'] = names.ne('') & names.duplicated(keep=False)
    eligible = scores.Expression_status.ne('fail')
    scores['Original_rank'] = scores.Original_score.rank(method='min', ascending=False).astype('Int64')
    scores['Expression_rank'] = scores.Original_score.where(eligible).rank(method='min', ascending=False).astype('Int64')
    OUT.mkdir(parents=True, exist_ok=True)
    weights.to_csv(OUT/'tme_weights.csv', index=False)
    scores.reset_index().to_csv(OUT/'network_scores.csv', index=False)
    print('[GROUPS]', TUMOR, weights.Indication.tolist(), 'excluded C1')
    print('[EXPRESSION]', scores.Expression_status.value_counts().to_dict())
    print('[DONE]', OUT/'network_scores.csv')


if __name__ == '__main__':
    main()
