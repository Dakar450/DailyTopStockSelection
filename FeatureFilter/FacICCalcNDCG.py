# -*- coding: utf-8 -*-
import os
import gc
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import f_oneway, ttest_1samp
from multiprocessing import Pool
from datetime import timedelta
from dateutil.relativedelta import relativedelta

from TimeSplit import TimeSplit

# === 路径配置 === #
DAILY_IC_CSV      = '/home/user92/model_train/FeatureFilter/0613metrics_ndcg/daily_ic.csv'
TOPK_COUNTS_CSV   = '/home/user92/model_train/FeatureFilter/0613metrics_ndcg/daily_topK_counts.csv'
FAC_CORR_PATH     = '/project/model_share/share_1/factor_data/fac20250613raw/daily_spearman_corr0613.fea'
VALID_FACTOR_JSON = '/home/user92/model_train/NanFilted0613valid_factors.json'
OUT_PATH          = 'FacSelect0613_NDCG.json'

START_QUARTER     = '2023Q1'
END_QUARTER       = '2024Q4'
CORR_THRESHOLD    = 0.85
N_FACTORS_MAX     = 3000
N_PROCESSES       = 8

# ---------- 工具函数 ----------
def greedy_lowcorr(corr_df, items, thresh=0.85, initial_sel=None):
    selected = [] if initial_sel is None else initial_sel[:]
    for fac in items:
        if fac not in corr_df.columns or fac not in corr_df.index:
            continue
        if all(abs(corr_df.loc[fac, s]) <= thresh for s in selected):
            selected.append(fac)
    return selected

def compute_pvalue_stability(series: pd.Series, dates: pd.Index):
    series = series.loc[dates.intersection(series.index)].dropna().sort_index()
    windows = np.array_split(series, 4)
    if any(len(w) < 10 for w in windows):
        return np.nan
    try:
        return f_oneway(*windows).pvalue
    except:
        return np.nan

def get_best_group_ret_pvalue(df):
    best_p = np.nan
    for i in range(5):
        for j in range(i + 1, 5):
            try:
                diff = df[i] - df[j]
                if diff.dropna().shape[0] < 10:
                    continue
                p = ttest_1samp(diff, popmean=0, nan_policy='omit').pvalue
                if np.isnan(best_p) or p < best_p:
                    best_p = p
            except:
                continue
    return best_p

def compute_quarterly_avg_corr_matrix(fac_corr: pd.DataFrame, start_quarter: str, end_quarter: str):
    quarters = pd.period_range(start_quarter, end_quarter, freq='Q')
    quarterly_dict = {}
    for q in tqdm(quarters, desc="计算季度平均相关矩阵"):
        window_end = q.start_time - timedelta(days=10)
        window_start = window_end - relativedelta(years=2) + timedelta(days=1)
        ix_date = fac_corr.index.get_level_values('date')
        mask = (ix_date >= window_start) & (ix_date <= window_end)
        slice_df = fac_corr.loc[mask]
        avg_corr = slice_df.groupby(level='factor_1').mean()
        quarterly_dict[str(q)] = avg_corr
    return quarterly_dict

# ---------- 单季度处理函数 ----------
def quarter_worker(args):
    season, valid_factors, ic_df, groupret_df, corr_mat, date_list = args
    ts = TimeSplit(season, date_list)
    _, train_dates, _ = ts.get_split()
    train_dates = pd.to_datetime(train_dates)

    pval_dict = {}
    for fac in tqdm(valid_factors, desc=f"{season} 因子进度"):
        if fac not in ic_df.columns or fac not in groupret_df.columns.get_level_values(0):
            continue

        s_ic = ic_df[fac]
        s_gr = pd.DataFrame({i: groupret_df[(fac, i)] for i in range(5)})

        p_ic_zero = ttest_1samp(s_ic.dropna(), popmean=0, nan_policy='omit').pvalue if s_ic.dropna().shape[0] > 10 else np.nan
        p_ic_stab = compute_pvalue_stability(s_ic, train_dates)

        p_gr = get_best_group_ret_pvalue(s_gr.loc[train_dates])
        p_gr_stab = compute_pvalue_stability(s_gr.mean(axis=1), train_dates)

        pval_dict[fac] = {
            'pval_ic': p_ic_zero,
            'pval_ic_stab': p_ic_stab,
            'pval_group': p_gr,
            'pval_group_stab': p_gr_stab
        }

    set1 = [k for k,v in pval_dict.items() if v['pval_ic']<0.01 and v['pval_ic_stab']>0.1]
    set2 = [k for k,v in pval_dict.items() if v['pval_group']<0.01 and v['pval_group_stab']>0.1]
    union = list(set(set1 + set2))

    if not union:
        print(f"{season}: no factors passed significance filtering")
        return (season, [])

    pval_rank_df = pd.DataFrame(pval_dict).T
    pval_rank_df['score'] = pval_rank_df[['pval_ic','pval_group']].rank().min(axis=1)
    sort_list = pval_rank_df.loc[union]['score'].sort_values().index.tolist()

    selected = greedy_lowcorr(corr_mat, sort_list, thresh=CORR_THRESHOLD)
    selected = selected[:N_FACTORS_MAX]
    print(f"{season}: selected {len(selected)} factors")
    return (season, selected)

# ---------- 主函数 ----------
def main():
    with open(VALID_FACTOR_JSON, 'r') as f:
        valid_map = json.load(f)

    ic = pd.read_csv(DAILY_IC_CSV, index_col=0, parse_dates=True)
    counts = pd.read_csv(TOPK_COUNTS_CSV)
    counts['date'] = pd.to_datetime(counts['date'])
    groupret = counts.pivot_table(index='date', columns=['factor','bin'], values='freq', aggfunc='mean')
    groupret.columns = pd.MultiIndex.from_tuples([(f, int(b)) for f,b in groupret.columns])

    fac_corr = pd.read_feather(FAC_CORR_PATH)
    fac_corr['date'] = pd.to_datetime(fac_corr['date'].astype(str))
    fac_corr = fac_corr.set_index(['date','factor_1']).sort_index()
    quarterly_corr = compute_quarterly_avg_corr_matrix(fac_corr, START_QUARTER, END_QUARTER)

    date_list = sorted(ic.index)
    quarter_list = list(pd.period_range(START_QUARTER, END_QUARTER, freq='Q'))

    task_args = []
    for q in quarter_list:
        season = str(q)
        ts = TimeSplit(season, date_list)
        _, all_train, _ = ts.get_split()
        train_dates = pd.to_datetime(all_train)

        ic_tr = ic.loc[train_dates.intersection(ic.index)]
        groupret_tr = groupret.loc[train_dates.intersection(groupret.index)]
        corr_mat = quarterly_corr.get(season, pd.DataFrame())
        valid_factors = valid_map.get(season, [])

        task_args.append((season, valid_factors, ic_tr, groupret_tr, corr_mat, date_list))

    with Pool(N_PROCESSES) as pool:
        results = dict(tqdm(pool.imap_unordered(quarter_worker, task_args), total=len(task_args)))

    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n 筛选完成，结果保存至 {OUT_PATH}")

if __name__ == '__main__':
    main()

