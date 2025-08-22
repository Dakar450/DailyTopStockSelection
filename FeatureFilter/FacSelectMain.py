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
PEARSON_CSV       = '/home/user92/model_train/FeatureFilter/0613metrics/pearson_ic.csv'
SPEARMAN_CSV      = '/home/user92/model_train/FeatureFilter/0613metrics/spearman_ic.csv'
GROUPRET_CSV      = '/home/user92/model_train/FeatureFilter/0613metrics/group_ret.csv'
FAC_CORR_PATH     = '/project/model_share/share_1/factor_data/fac20250613raw/daily_spearman_corr0613.fea'
VALID_FACTOR_JSON = '/home/user92/model_train/NanFilted0613valid_factors.json'
OUT_PATH          = 'FacSelect0613_1.json'

START_QUARTER     = '2023Q1'
END_QUARTER       = '2024Q4'
CORR_THRESHOLD    = 0.8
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
    """四个半年分组做ANOVA"""
    series = series.loc[dates.intersection(series.index)].dropna()
    ts = series.sort_index()
    windows = np.array_split(ts, 4)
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
                p = ttest_1samp(df[i] - df[j], popmean=0, nan_policy='omit').pvalue
                if np.isnan(best_p) or p < best_p:
                    best_p = p
            except:
                continue
    return best_p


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
    season, valid_factors, pearson_tr, spearman_tr, groupret_tr, corr_mat, date_list = args
    # 获取训练集日期列表
    ts = TimeSplit(season, date_list)
    _, all_train, _ = ts.get_split()
    train_dates = pd.to_datetime(all_train)

    pval_dict = {}
    for col in tqdm(valid_factors, desc=f"{season} 因子进度"):
        if col not in pearson_tr.columns or col not in spearman_tr.columns:
            continue
        s1 = pearson_tr[col]
        s2 = spearman_tr[col]
        s3 = groupret_tr[col] if col in groupret_tr.columns.levels[0] else None

        p0 = ttest_1samp(s1.dropna(), popmean=0, nan_policy='omit').pvalue if len(s1.dropna()) > 10 else np.nan
        ps = compute_pvalue_stability(s1, train_dates)

        sp0 = ttest_1samp(s2.dropna(), popmean=0, nan_policy='omit').pvalue if len(s2.dropna()) > 10 else np.nan
        ss = compute_pvalue_stability(s2, train_dates)

        if s3 is not None:
            gr_df = pd.DataFrame({i: groupret_tr[(col, i)] for i in range(5)})
            gp = get_best_group_ret_pvalue(gr_df.loc[train_dates])
            gp_stab = compute_pvalue_stability(gr_df.mean(axis=1), train_dates)
        else:
            gp = np.nan
            gp_stab = np.nan

        pval_dict[col] = {
            'pval_pearson': p0,
            'pval_pearson_stab': ps,
            'pval_spearman': sp0,
            'pval_spearman_stab': ss,
            'pval_group': gp,
            'pval_group_stab': gp_stab
        }

    # 显著集合
    set1 = [k for k,v in pval_dict.items() if v['pval_pearson']<0.01 and v['pval_pearson_stab']>0.1]
    set2 = [k for k,v in pval_dict.items() if v['pval_spearman']<0.01 and v['pval_spearman_stab']>0.1]
    set3 = [k for k,v in pval_dict.items() if v['pval_group']<0.01 and v['pval_group_stab']>0.1]
    union = list(set(set1+set2+set3))

    if not union:
        print(f"{season}: no factors passed significance filtering")
        return (season, [])

    pval_rank_df = pd.DataFrame(pval_dict).T
    cols = ['pval_pearson','pval_spearman','pval_group']
    missing = [c for c in cols if c not in pval_rank_df.columns]
    if missing:
        print(f"{season}: missing columns {missing}, skipping")
        return (season, [])

    pval_rank_df['score'] = pval_rank_df[cols].rank().min(axis=1)
    sort_list = pval_rank_df.loc[union]['score'].sort_values().index.tolist()

    selected = greedy_lowcorr(corr_mat, sort_list, thresh=CORR_THRESHOLD)
    selected = selected[:N_FACTORS_MAX]
    print(f"{season}: selected {len(selected)} factors")
    return (season, selected)

# ---------- 主函数 ----------
def main():
    # 加载有效因子映射（季度->因子列表）
    with open(VALID_FACTOR_JSON, 'r') as f:
        valid_map = json.load(f)

    # 加载指标数据
    pearson = pd.read_csv(PEARSON_CSV, index_col=0, parse_dates=True)
    spearman = pd.read_csv(SPEARMAN_CSV, index_col=0, parse_dates=True)
    group_ret = pd.read_csv(GROUPRET_CSV, header=[0,1], index_col=0, parse_dates=True)
    # 修正 group_ret 第二层索引到 int
    new_cols = [(fac, int(g)) for fac, g in group_ret.columns]
    group_ret.columns = pd.MultiIndex.from_tuples(new_cols, names=group_ret.columns.names)

    # 读取 corr 数据并预计算季度平均相关矩阵
    fac_corr = pd.read_feather(FAC_CORR_PATH)
    fac_corr['date'] = pd.to_datetime(fac_corr['date'].astype(str))
    fac_corr = fac_corr.set_index(['date','factor_1']).sort_index()
    quarterly_corr = compute_quarterly_avg_corr_matrix(fac_corr, START_QUARTER, END_QUARTER)

    date_list = sorted(pearson.index)
    quarter_list = list(pd.period_range(START_QUARTER, END_QUARTER, freq='Q'))

    # 准备多进程任务参数：预切分训练子集 & corr_mat
    task_args = []
    for q in quarter_list:
        season = str(q)
        ts = TimeSplit(season, date_list)
        _, all_train, _ = ts.get_split()
        train_dates = pd.to_datetime(all_train)

        pearson_tr = pearson.loc[train_dates]
        spearman_tr = spearman.loc[train_dates]
        groupret_tr = group_ret.loc[train_dates]
        corr_mat = quarterly_corr[season]
        valid_factors = valid_map.get(season, [])

        task_args.append((season, valid_factors,
                          pearson_tr, spearman_tr, groupret_tr,
                          corr_mat, date_list))

    # 并行执行
    with Pool(N_PROCESSES) as pool:
        results = dict(tqdm(pool.imap_unordered(quarter_worker, task_args), total=len(task_args)))

    # 保存结果
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n 筛选完成，结果保存至 {OUT_PATH}")

if __name__ == '__main__':
    main()
