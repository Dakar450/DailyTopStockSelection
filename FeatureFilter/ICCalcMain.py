# -*- coding: utf-8 -*-
import os
import pandas as pd
import json
import numpy as np
from scipy.stats import pearsonr, ttest_1samp
from multiprocessing import Pool
from tqdm import tqdm
from TimeSplit import TimeSplit

# === 用户配置区 ===
INPUT_FEA = '/project/model_share/share_1/factor_data/fac20250613raw/fac20250613.fea'
LABEL_FEA = '/project/model_share/share_1/label_data/label1.fea'
OUT_DIR   = os.path.expanduser('~/model_train/FeatureFilter/0613metrics')
ALPHA = 0.01
GAP_DAYS = 10
NFOLDS = 4
MODE = 'sequential'
NUM_WORKERS = 64
quarters = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4']

fac_data = pd.read_feather(INPUT_FEA).set_index(['date', 'Code']).sort_index()
ret_wide = pd.read_feather(LABEL_FEA).set_index('index').sort_index()
ret_wide.index.name = 'date'

fac_cols = fac_data.columns.tolist()
dates = np.sort(fac_data.index.get_level_values('date').unique())

def get_metrics(fac_ser, dates, ret_wide, n_bins=5):
    def _safe_corr(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        # 方差为0（常数列）时，按约定返回0
        if a.size < 2 or b.size < 2:
            return 0.0
        if np.nanstd(a, ddof=0) == 0.0 or np.nanstd(b, ddof=0) == 0.0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    out_pearson, out_spearman, out_group_ret = [], [], []

    for date in dates:
        # 取当天数据，不存在则记NaN
        try:
            f_sub = fac_ser.xs(date, level='date')
        except KeyError:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan] * n_bins)
            continue
        if date not in ret_wide.index:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan] * n_bins)
            continue

        r_sub = ret_wide.loc[date]
        df = pd.DataFrame({'fac': f_sub, 'ret': r_sub}).dropna()

        if len(df) < 5:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan] * n_bins)
            continue

        # === Pearson IC（常数列→0）===
        pearson = _safe_corr(df['fac'].values, df['ret'].values)

        # === Spearman（先rank再Pearson；常数列→0）===
        fac_rank = df['fac'].rank(method='average')  # 不用pct也可以
        ret_rank = df['ret'].rank(method='average')
        spearman = _safe_corr(fac_rank.values, ret_rank.values)

        # === 分组收益（分不出组则NaN）===
        group_ret = [np.nan] * n_bins
        try:
            # 因子唯一值过少时，qcut会合并分位点；duplicates='drop'避免异常
            if df['fac'].nunique(dropna=True) >= 2:
                q_idx = pd.qcut(df['fac'], n_bins, labels=False, duplicates='drop')
                present_bins = np.unique(q_idx.values)
                for g in present_bins:
                    g = int(g)
                    if 0 <= g < n_bins:
                        group_ret[g] = df.loc[q_idx == g, 'ret'].mean()
        except Exception:
            group_ret = [np.nan] * n_bins

        out_pearson.append(pearson)
        out_spearman.append(spearman)
        out_group_ret.append(group_ret)

    return out_pearson, out_spearman, out_group_ret

'''
# ---- 计算指标（因子原始、mean5、std5） ---- #
def get_metrics(fac_ser, dates, ret_wide):
    out_pearson = []
    out_spearman = []
    out_group_ret = []
    for date in dates:
        try:
            f_sub = fac_ser.xs(date, level='date')
        except KeyError:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan]*5)
            continue
        if date not in ret_wide.index:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan]*5)
            continue
        r_sub = ret_wide.loc[date].copy()
        # 合并后自动对齐index（Code），并且NaN自动过滤
        df = pd.DataFrame({'fac': f_sub, 'ret': r_sub}).dropna()
        if len(df) < 5:
            out_pearson.append(np.nan)
            out_spearman.append(np.nan)
            out_group_ret.append([np.nan]*5)
            continue
        # Pearson IC
        
        pearson = df['fac'].corr(df['ret'])
        # Fast Spearman: rank first, then Pearson
        fac_rank = df['fac'].rank(pct=True)
        ret_rank = df['ret'].rank(pct=True)
        spearman = np.corrcoef(fac_rank, ret_rank)[0, 1]
        # 分组收益
        try:
            qcut_idx = pd.qcut(df['fac'], 5, labels=False, duplicates='drop')
            group_ret = [df['ret'][qcut_idx == grp].mean() for grp in range(5)]
        except Exception:
            group_ret = [np.nan]*5
        out_pearson.append(pearson)
        out_spearman.append(spearman)
        out_group_ret.append(group_ret)
    return out_pearson, out_spearman, out_group_ret
'''
def process_factor_date(args):
    fac_col, fac_ser, dates, ret_wide = args
    results = {}
    # 1. 原始
    results[fac_col] = get_metrics(fac_ser, dates, ret_wide)
    return results

if __name__ == '__main__':
    from multiprocessing import get_context

    # 新因子名
    metrics_names = []
    for fac_col in fac_cols:
        metrics_names.extend([fac_col])

    pearson_ic  = pd.DataFrame(index=dates, columns=metrics_names, dtype=float)
    spearman_ic = pd.DataFrame(index=dates, columns=metrics_names, dtype=float)
    group_ret_cols = pd.MultiIndex.from_product([metrics_names, range(5)], names=["fac_name", "group"])
    group_ret = pd.DataFrame(index=dates, columns=group_ret_cols, dtype=float)

    # 每个进程只传一列！
    NUM_WORKERS = 32  # 机器充裕的话可调大
    args_list = [(fac_col, fac_data[fac_col], dates, ret_wide) for fac_col in fac_cols]

    ctx = get_context('fork')
    with ctx.Pool(NUM_WORKERS) as pool:
        for res_dict in tqdm(pool.imap_unordered(process_factor_date, args_list),
                             total=len(fac_cols), desc="按因子并行"):
            for fac_metric_name, (pearson_list, spearman_list, group_ret_list) in res_dict.items():
                pearson_ic[fac_metric_name]  = pearson_list
                spearman_ic[fac_metric_name] = spearman_list
                for g in range(5):
                    group_ret[(fac_metric_name, g)] = [x[g] if isinstance(x, list) else np.nan for x in group_ret_list]

    # 输出
    os.makedirs(OUT_DIR, exist_ok=True)
    pearson_ic.index.name  = 'date'; pearson_ic.columns.name  = 'fac_name'
    spearman_ic.index.name = 'date'; spearman_ic.columns.name = 'fac_name'
    group_ret.index.name   = 'date'

    pearson_ic.to_csv(os.path.join(OUT_DIR, 'pearson_ic.csv'))
    spearman_ic.to_csv(os.path.join(OUT_DIR, 'spearman_ic.csv'))
    group_ret.to_csv(os.path.join(OUT_DIR, 'group_ret.csv'))
    print("全部计算完成，数据保存在", OUT_DIR)