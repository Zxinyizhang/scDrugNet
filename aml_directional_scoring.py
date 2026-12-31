"""Action-informed AML drug prioritization; no Beat AML labels used in scoring.
Python 3.8+, pandas, numpy. Run from scDrugNet root.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

SCORES = Path('AML_outputs/final/network_scores.csv')
TARGETS = Path('data/1_drug_to_protein.tsv')
EXPR = Path('AML/target_expression_fraction.csv')
MOA = Path('AML/drug.target.interaction.tsv.gz')
MODEL = Path('AML/Model.csv')
CRISPR = Path('AML/CRISPRGeneEffect.csv')
OUT = Path('AML_outputs/final/directional')
BEATAML = Path('AML/beataml_reference.csv')
# Optional, manually verified Drug_ID,STRUCT_ID mappings (not based on AUC).
ALIASES = Path('AML/drugcentral_verified_ids.csv')
GROUPS = ['C%d' % i for i in range(7, 13)]
EXPR_MIN = 0.10
DEPENDENCY_CUTOFF = -0.5
NETWORK_WEIGHT = 0.7
TOP_N = 50
INHIBIT = {'inhibitor', 'antagonist', 'blocker', 'inverse agonist',
           'negative allosteric modulator', 'negative modulator', 'degrader',
           'antisense inhibitor', 'rnai inhibitor', 'allosteric antagonist'}
ACTIVATE = {'agonist', 'activator', 'partial agonist', 'positive allosteric modulator',
            'positive modulator', 'opener'}


def namekey(s):
    return re.sub(r'[^a-z0-9]', '', str(s).casefold()) if pd.notna(s) else ''


def load_moa(scores, targets):
    m = pd.read_csv(MOA, sep='\t', dtype=str, low_memory=False)
    m.columns = m.columns.str.strip().str.upper()
    required = {'DRUG_NAME', 'STRUCT_ID', 'GENE', 'ACTION_TYPE', 'MOA', 'ORGANISM'}
    if not required.issubset(m.columns):
        raise ValueError('DrugCentral missing columns: %s; available: %s' %
                         (sorted(required - set(m.columns)), list(m.columns)))
    m = m.dropna(subset=['DRUG_NAME', 'STRUCT_ID']).copy()
    m['key'] = m.DRUG_NAME.map(namekey)
    m['STRUCT_ID'] = m.STRUCT_ID.str.strip()
    lookup = m.groupby('key').STRUCT_ID.agg(set).to_dict()
    manual = {}
    if ALIASES.is_file():
        a = pd.read_csv(ALIASES, dtype=str)
        if a.Drug_ID.duplicated().any():
            raise ValueError('Duplicate IDs in verified alias file')
        manual = dict(zip(a.Drug_ID, a.STRUCT_ID))
        if not set(manual.values()).issubset(set(m.STRUCT_ID)):
            raise ValueError('Unknown DrugCentral STRUCT_ID in alias file')
    rows = []
    for r in scores[['Drug', 'Drug_name']].itertuples(index=False):
        hits = lookup.get(namekey(r.Drug_name), set()) | lookup.get(namekey(r.Drug), set())
        if r.Drug in manual:
            hits = {manual[r.Drug]}
        rows.append((r.Drug, next(iter(hits)) if len(hits) == 1 else None,
                     'matched' if len(hits) == 1 else ('ambiguous' if hits else 'unmatched'),
                     ';'.join(sorted(hits))))
    audit = pd.DataFrame(rows, columns=['Drug', 'STRUCT_ID', 'MOA_match', 'Candidate_STRUCT_IDs'])
    # Curated efficacy/MOA targets only; a binding or affinity record does not imply inhibition.
    human = m.ORGANISM.str.strip().str.casefold().isin(['homo sapiens', 'human'])
    curated = m.MOA.str.strip().str.casefold().isin(['1','1.0','true','yes','t'])
    m = m.loc[human & curated].dropna(subset=['GENE','ACTION_TYPE']).copy()
    m['Gene'] = m.GENE.str.strip().str.upper()
    m['Action'] = m.ACTION_TYPE.str.casefold().str.replace(r'[-_]+', ' ', regex=True).str.strip()
    m['Direction'] = np.select([m.Action.isin(INHIBIT), m.Action.isin(ACTIVATE)],
                               ['inhibit', 'activate'], default='unknown')
    # Do not split multi-gene complex records or infer direction for unclassified actions.
    m = m[['STRUCT_ID','Gene','Action','Direction']].drop_duplicates()
    signed = audit.dropna(subset=['STRUCT_ID']).merge(m, on='STRUCT_ID')
    signed = signed.merge(targets, on=['Drug','Gene'], how='inner')
    return audit, signed


def load_dependency():
    model = pd.read_csv(MODEL, dtype=str)
    if not {'ModelID','OncotreePrimaryDisease'}.issubset(model.columns):
        raise ValueError('Model.csv needs ModelID and OncotreePrimaryDisease')
    aml = set(model.loc[model.OncotreePrimaryDisease.str.strip().str.casefold()
                        .eq('acute myeloid leukemia'), 'ModelID'])
    dep = pd.read_csv(CRISPR, index_col=0, low_memory=False)
    dep.index = dep.index.astype(str)
    dep = dep.loc[dep.index.isin(aml)]
    if dep.empty or not dep.index.is_unique:
        raise ValueError('No unique AML cell lines matched between Model and CRISPR files')
    dep.columns = [re.sub(r'\s*\(\d+\)$', '', str(c)).strip().upper() for c in dep.columns]
    if dep.columns.duplicated().any():
        raise ValueError('Duplicate gene symbols in CRISPRGeneEffect; resolve gene IDs first')
    dep = dep.apply(pd.to_numeric, errors='raise')
    n = dep.notna().sum()
    frac = dep.le(DEPENDENCY_CUTOFF).sum().div(n.replace(0, np.nan))
    print('[DEPMAP] %d AML models; %d genes' % (len(dep), dep.shape[1]))
    return pd.DataFrame({'Gene':dep.columns, 'N_AML_models':n.values,
                         'Dependency_fraction':frac.values, 'Median_gene_effect':dep.median().values})


def evaluate(result):
    # Evaluation only, called after the complete ranking is written.
    if not BEATAML.is_file():
        print('[EVAL] Optional Beat AML file not found:', BEATAML)
        return
    ref = pd.read_csv(BEATAML, dtype={'Drug':str})
    cols = ['Drug','Median_AUC','N_patients','Reference_sensitive']
    optional = [c for c in ['inhibitor','Evidence_type','Evidence_source','AUC_rank_common'] if c in ref.columns]
    ref = ref[cols + optional].dropna(subset=['Median_AUC'])
    if ref.Drug.duplicated().any() or not set(ref.Drug).issubset(set(result.Drug)):
        raise ValueError('Beat AML evaluation requires unique matched IDs in the scoring universe')
    ref['Reference_sensitive'] = ref.Reference_sensitive.astype(str).str.lower().isin(['true','1','1.0'])
    joined = ref.merge(result,on='Drug',how='left',validate='one_to_one')
    joined.sort_values('Directional_rank').to_csv(OUT/'beataml_directional_ranks.csv',index=False)
    k = int(np.ceil(len(result)*.10))
    rows = []
    for method, rank, score in [('Original','Original_rank','Original_score'),
                                ('Expression','Expression_rank','Original_score'),
                                ('Directional','Directional_rank','Directional_score')]:
        ordered = result.dropna(subset=[rank]).sort_values([score,'Drug'],ascending=[False,True])
        chosen = set(ordered.head(k).Drug)
        hit = joined.Drug.isin(chosen)
        positive = joined.Reference_sensitive
        # All filtered drugs tied below every eligible drug for common-set Spearman.
        r = joined[rank].fillna(len(result)+1)
        rho = r.rank().corr(joined.Median_AUC.rank())
        rows.append((method,k,len(joined),int(hit.sum()),int(positive.sum()),int((hit & positive).sum()),
                     (hit & positive).sum()/positive.sum() if positive.any() else np.nan,
                     rho,float(r.median())))
    metrics = pd.DataFrame(rows,columns=['Method','K_global','N_common','BeatAML_hits','N_sensitive',
        'Sensitive_hits','Global_Recall_at_10pct','Spearman','Median_global_rank_filtered_as_bottom'])
    metrics.to_csv(OUT/'beataml_directional_metrics.csv',index=False)
    print(metrics.to_string(index=False))


def main():
    for p in (SCORES,TARGETS,EXPR,MOA,MODEL,CRISPR):
        if not p.is_file():
            raise FileNotFoundError(p)
    scores = pd.read_csv(SCORES, dtype={'Drug':str,'Drug_name':str})
    if scores.Drug.duplicated().any() or scores.Original_score.isna().any():
        raise ValueError('Expected unique drugs and complete Original_score')
    targets = pd.read_csv(TARGETS, sep='\t', dtype=str, usecols=['node_1','node_2_name'])
    targets = targets.rename(columns={'node_1':'Drug','node_2_name':'Gene'}).dropna()
    targets['Gene'] = targets.Gene.str.strip().str.upper()
    targets = targets.drop_duplicates()
    expr = pd.read_csv(EXPR, dtype={'Gene':str,'Celltype':str})
    expr['Gene'] = expr.Gene.str.strip().str.upper()
    expr['Celltype'] = expr.Celltype.str.strip()
    expr = expr[expr.Celltype.isin(GROUPS)].copy()
    if not set(GROUPS).issubset(expr.Celltype.unique()):
        raise ValueError('Missing C7-C12 expression groups')
    expr['Expression_fraction'] = pd.to_numeric(expr.Expression_fraction, errors='raise')
    if not expr.Expression_fraction.dropna().between(0,1).all():
        raise ValueError('Expression fractions must be 0-1')
    wide = expr.pivot(index='Gene', columns='Celltype', values='Expression_fraction').reindex(columns=GROUPS)
    emax = wide.max(axis=1)
    estatus = np.where(emax.ge(EXPR_MIN), 'pass',
                      np.where(wide.notna().all(axis=1), 'fail', 'unknown'))
    exp = pd.DataFrame({'Gene':wide.index,'Max_AML_expression':emax.values,'Expression_gate':estatus})
    audit, signed = load_moa(scores, targets)
    # Opposite directions for a drug-gene pair are ambiguous, not inhibitory evidence.
    pair = signed.groupby(['Drug','Gene']).Direction.agg(lambda x: set(x)-{'unknown'}).reset_index()
    pair['Action_status'] = pair.Direction.map(lambda x: next(iter(x)) if len(x)==1 else ('conflict' if x else 'unknown'))
    pair = pair.drop(columns='Direction').merge(exp,on='Gene',how='left').merge(load_dependency(),on='Gene',how='left')
    pair['Expression_gate'] = pair.Expression_gate.fillna('unknown')
    evaluable = pair.Action_status.eq('inhibit') & pair.Expression_gate.isin(['pass','fail']) & pair.Dependency_fraction.notna()
    pair['Target_support'] = np.where(evaluable, np.where(pair.Expression_gate.eq('pass'), pair.Dependency_fraction, 0), np.nan)
    support = pair.groupby('Drug').Target_support.agg(['mean','count']).rename(columns={'mean':'Directional_support','count':'N_evaluable_inhibitory_targets'})
    result = scores.merge(audit,on='Drug',how='left').merge(support,left_on='Drug',right_index=True,how='left')
    result['N_evaluable_inhibitory_targets'] = result.N_evaluable_inhibitory_targets.fillna(0).astype(int)
    result['Direction_evidence_status'] = np.where(result.N_evaluable_inhibitory_targets.gt(0),'evaluable','unknown')
    # Rank scale avoids the compressed score distribution dominated by Fostamatinib.
    n = len(result)
    result['Network_percentile'] = (result.Original_score.rank(method='average')-1)/max(1,n-1)
    result['Directional_score'] = NETWORK_WEIGHT*result.Network_percentile + (1-NETWORK_WEIGHT)*result.Directional_support.fillna(0)
    eligible = result.Expression_status.ne('fail')
    result['Directional_rank'] = result.Directional_score.where(eligible).rank(ascending=False,method='min')
    result['Dependency_only_rank'] = result.Directional_support.where(eligible).rank(ascending=False,method='min')
    result['Rank_improvement'] = result.Expression_rank - result.Directional_rank
    result['DrugCentral_duplicate'] = result.STRUCT_ID.notna() & result.STRUCT_ID.duplicated(keep=False)
    # Preserve all nodes for comparisons; candidate review flags are not therapeutic claims.
    OUT.mkdir(parents=True,exist_ok=True)
    result = result.sort_values(['Directional_rank','Drug'],na_position='last')
    result.to_csv(OUT/'directional_all_scores.csv',index=False)
    pair.to_csv(OUT/'directional_target_evidence.csv',index=False)
    signed.to_csv(OUT/'drug_target_actions.csv',index=False)
    audit.to_csv(OUT/'drugcentral_matching_audit.csv',index=False)
    combo = result.Drug.isin(['MM_COM','DBMM_COM']) | result.Drug_name.fillna('').eq('MM_COM')
    result.loc[eligible.reindex(result.index) & ~combo].head(TOP_N).to_csv(OUT/'top50_review.csv',index=False)
    print('[MATCH]', audit.MOA_match.value_counts().to_dict())
    print('[EVIDENCE]', result.Direction_evidence_status.value_counts().to_dict())
    print('[DONE]', OUT)
    evaluate(result)


if __name__ == '__main__':
    main()
