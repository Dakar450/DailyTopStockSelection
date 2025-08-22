#!/usr/bin/env python3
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
IC_CSV_PATH         = '/home/user92/model_train/FeatureFilter/0613metrics_ndcg/daily_ic.csv'
TOPFREQ_CSV_PATH    = '/home/user92/model_train/FeatureFilter/0613metrics_ndcg/daily_topK_counts.csv'
FAC_CORR_PATH       = '/project/model_share/share_1/factor_data/fac20250613raw/daily_spearman_corr0613.fea'
VALID_FACTOR_JSON   = '/home/user92/model_train/NanFilted0613valid_factors.json'
OUT_PATH            = 'FacSelect0613_ndcg.json'

START_QUARTER       = '2023Q1'
END_QUARTER         = '2024Q4'
CORR_THRESHOLD      = 0.85
N_FACTORS_MAX       = 3000
N_PROCESSES         = 1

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
    series = series.loc[dates.intersection(series.index)].dropna()
    ts = series.sort_index()
    windows = np.array_split(ts, 4)
    if any(len(w) < 10 for w in windows):
        return np.nan
    try:
        return f_oneway(*windows).pvalue
    except:
        return np.nan

def compute_quarterly_avg_corr_matrix(fac_corr: pd.DataFrame, start_quarter: str, end_quarter: str):
    quarters = pd.period_range(start_quarter, end_quarter, freq='Q')
    quarterly_dict = {}
    for q in tqdm(quarters, desc="计算季度平均相关矩阵"):
        window_end   = q.start_time - timedelta(days=10)
        window_start = window_end - relativedelta(years=2) + timedelta(days=1)
        ix_date = fac_corr.index.get_level_values('date')
        mask = (ix_date >= window_start) & (ix_date <= window_end)
        slice_df = fac_corr.loc[mask]
        avg_corr = slice_df.groupby(level='factor_1').mean()
        quarterly_dict[str(q)] = avg_corr
    return quarterly_dict

# ---------- 单季度处理函数 ----------
def quarter_worker(args):
    season, valid_factors, ic_df, freq_df, corr_mat, date_list = args
    ts = TimeSplit(season, date_list)
    _, all_train, _ = ts.get_split()
    train_dates = pd.Index(pd.to_datetime(all_train)).strftime("%Y%m%d")

    freq_df = freq_df[freq_df['date'].isin(train_dates)]
    freq_df = freq_df.set_index(['date', 'factor', 'bin'])

    score_dict = {}
    for fac in tqdm(valid_factors, desc=f"{season} 因子进度"):
        if fac not in ic_df.columns:
            continue
        ic_series = ic_df[fac].copy()
        ic_p = ttest_1samp(ic_series.dropna(), popmean=0, nan_policy='omit').pvalue if len(ic_series.dropna()) > 10 else np.nan
        ic_stab = compute_pvalue_stability(ic_series, train_dates)

        df = freq_df.loc[pd.IndexSlice[:, fac, :], :].reset_index()
        df = df.pivot(index='date', columns='bin', values='freq')

        bin_mean = df.mean()
        top_bin = bin_mean.idxmax()
        top_series = df[top_bin]

        if bin_mean[top_bin] < 0.2:
            continue

        stab_p = compute_pvalue_stability(top_series, train_dates)
        sig_p = ttest_1samp(top_series.dropna(), popmean=0.2, nan_policy='omit').pvalue

        score_dict[fac] = {
            'ic_pval': ic_p,
            'ic_stab': ic_stab,
            'freq_stab': stab_p,
            'freq_sig': sig_p
        }

    # 频率和IC分别筛选 + 并集
    freq_ok = [k for k, v in score_dict.items() if v['freq_stab'] > 0.1 and v['freq_sig'] < 0.05]
    ic_ok   = [k for k, v in score_dict.items() if v['ic_pval'] < 0.01 and v['ic_stab'] > 0.1]
    selected_set = list(set(freq_ok).union(ic_ok))

    print(f"\n[{season}] 筛选统计：")
    print(f"  - freq通过数量: {len(freq_ok)}")
    print(f"  - ic通过数量  : {len(ic_ok)}")
    print(f"  - 并集后数量  : {len(selected_set)}")

    if not selected_set:
        print(f"{season}: no factors passed NDCG+IC filter")
        return (season, [])

    rank_df = pd.DataFrame(score_dict).T
    rank_df['score'] = rank_df[['freq_sig', 'ic_pval']].rank().min(axis=1)
    sort_list = rank_df.loc[selected_set]['score'].sort_values().index.tolist()

    selected = greedy_lowcorr(corr_mat, sort_list, thresh=CORR_THRESHOLD)
    selected = selected[:N_FACTORS_MAX]
    print(f"{season}: selected {len(selected)} factors")
    return (season, selected)

    '''
    if not selected_set:
        print(f"{season}: no factors passed NDCG filter")
        return (season, [])

    rank_df = pd.DataFrame(score_dict).T
    rank_df['score'] = rank_df[['freq_sig', 'ic_pval']].rank().min(axis=1)
    sort_list = rank_df.loc[selected_set]['score'].sort_values().index.tolist()
    selected = greedy_lowcorr(corr_mat, sort_list, thresh=CORR_THRESHOLD)
    selected = selected[:N_FACTORS_MAX]
    print(f"{season}: selected {len(selected)} factors")
    return (season, selected)
    '''


# ---------- 主函数 ----------
def main():
    with open(VALID_FACTOR_JSON, 'r') as f:
        valid_map = json.load(f)

    ic_df = pd.read_csv(IC_CSV_PATH, index_col=0, parse_dates=True)
    ic_df.index = ic_df.index.strftime("%Y%m%d")

    freq_df = pd.read_csv(TOPFREQ_CSV_PATH)
    freq_df['date'] = freq_df['date'].astype(str)

    fac_corr = pd.read_feather(FAC_CORR_PATH)
    fac_corr['date'] = pd.to_datetime(fac_corr['date'].astype(str))
    fac_corr = fac_corr.set_index(['date','factor_1']).sort_index()
    quarterly_corr = compute_quarterly_avg_corr_matrix(fac_corr, START_QUARTER, END_QUARTER)

    date_list = sorted(ic_df.index)
    quarter_list = list(pd.period_range(START_QUARTER, END_QUARTER, freq='Q'))

    task_args = []
    for q in quarter_list:
        season = str(q)
        ts = TimeSplit(season, date_list)
        _, all_train, _ = ts.get_split()
        train_dates = pd.Index(pd.to_datetime(all_train)).strftime("%Y%m%d")

        ic_tr = ic_df.loc[train_dates.intersection(ic_df.index)]
        corr_mat = quarterly_corr[season]
        valid_factors = valid_map.get(season, [])

        task_args.append((season, valid_factors, ic_tr, freq_df, corr_mat, date_list))

    with Pool(N_PROCESSES) as pool:
        results = dict(tqdm(pool.imap_unordered(quarter_worker, task_args), total=len(task_args)))

    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n NDCG筛选完成，结果保存至 {OUT_PATH}")

if __name__ == '__main__':
    main()
