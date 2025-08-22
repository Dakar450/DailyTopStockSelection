# -*- coding: utf-8 -*-
import os
import pandas as pd
import json
import numpy as np
from scipy.stats import ttest_1samp
from multiprocessing import Pool
from tqdm import tqdm
from TimeSplit import TimeSplit

# === 用户配置区 ===
INPUT_FEA = '/project/model_share/share_4/factor_data/fac20250724/fac20250724.fea'
LABEL_FEA = '/project/model_share/share_1/label_data/label1.fea'
OUT_DIR   = os.path.expanduser('~/model_train/FeatureFilter/0724metricsLag')
ALPHA = 0.01
NUM_WORKERS = 32
quarters = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4']

os.makedirs(OUT_DIR, exist_ok=True)

def fast_calc_daily_ic(fac_mat, ret_mat):
    # fac_mat, ret_mat: index=date, columns=Code
    idx = fac_mat.index.intersection(ret_mat.index)
    cols = fac_mat.columns.intersection(ret_mat.columns)
    if len(idx) == 0 or len(cols) == 0:
        return pd.Series(dtype=float)
    f = fac_mat.loc[idx, cols]
    r = ret_mat.loc[idx, cols]
    f_rank = f.rank(axis=1, pct=True)
    daily_ic = f_rank.corrwith(r, axis=1)
    return daily_ic.dropna()

def single_factor_worker(args):
    fac_name, fac_series, ret_mat = args
    fac_mat = fac_series.unstack('Code').sort_index()
    results = {}
    # lag1
    fac_mat_lag1 = fac_mat.shift(1)
    ic_lag1 = fast_calc_daily_ic(fac_mat_lag1, ret_mat)
    p_lag1 = ttest_1samp(ic_lag1, 0)[1] if len(ic_lag1) >= 5 else 1.0
    results['lag1'] = p_lag1
    # 原始IC
    ic_ori = fast_calc_daily_ic(fac_mat, ret_mat)
    p_ori = ttest_1samp(ic_ori, 0)[1] if len(ic_ori) >= 5 else 1.0
    results['ori'] = p_ori
    # MA3
    ic_ma3 = fast_calc_daily_ic(fac_mat.rolling(3).mean(), ret_mat)
    p_ma3 = ttest_1samp(ic_ma3, 0)[1] if len(ic_ma3) >= 5 else 1.0
    results['ma3'] = p_ma3
    # MA5
    ic_ma5 = fast_calc_daily_ic(fac_mat.rolling(5).mean(), ret_mat)
    p_ma5 = ttest_1samp(ic_ma5, 0)[1] if len(ic_ma5) >= 5 else 1.0
    results['ma5'] = p_ma5
    return fac_name, results

def main():
    fac_data = pd.read_feather(INPUT_FEA).set_index(['date', 'Code']).sort_index()
    fac_data.index = fac_data.index.set_levels(pd.to_datetime(fac_data.index.levels[0], format='%Y%m%d'), level=0)
    factor_cols = list(fac_data.columns)
    ret_wide = pd.read_feather(LABEL_FEA).set_index('index').sort_index()
    ret_wide.index.name = 'date'
    ret_wide.index = pd.to_datetime(ret_wide.index, format='%Y%m%d')
    with open('NanFilted0724valid_factors.json', 'r', encoding='utf-8') as f:
        valid_factors_dict = json.load(f)

    all_dates = ret_wide.index.unique().tolist()
    all_lag = {}
    all_ma = {}

    for q in quarters:
        factor_select = valid_factors_dict.get(q, factor_cols)
        ts = TimeSplit(str(q), date_list=all_dates, gap_days=10, n_folds=4, mode='sequential')
        _, train_dates, _ = ts.get_split()
        ret_win = ret_wide.loc[train_dates]

        tasks = [
            (fac, fac_data[fac][fac_data.index.get_level_values(0).isin(train_dates)], ret_win)
            for fac in factor_select
        ]

        lag_factors = {}      # key: 因子名, value: p-value
        ma_factors = {}       # key: 因子名, value: {"best_win": ..., "p_value": ...}
        with Pool(NUM_WORKERS) as pool:
            for fac_name, results in tqdm(pool.imap(single_factor_worker, tasks), total=len(tasks), desc=f"{q} Lag/MA"):
                # 1. lag p-value < 0.01
                if results['lag1'] < ALPHA:
                    lag_factors[fac_name] = results['lag1']
                # 2. MA窗口更优且显著
                best_win = None
                best_p = None
                for win in ['ma3', 'ma5']:
                    if results[win] < results['ori'] and results[win] < ALPHA:
                        if best_p is None or results[win] < best_p:
                            best_win = win
                            best_p = results[win]
                if best_win is not None:
                    ma_factors[fac_name] = {"best_win": best_win, "p_value": best_p}
                    
        all_lag[q] = lag_factors
        all_ma[q] = ma_factors
        print(f"{q}: {len(lag_factors)} lag factors, {len(ma_factors)} ma factors")


    with open(os.path.join(OUT_DIR, 'lag_ic_significant.json'), 'w', encoding='utf-8') as f:
        json.dump({'lag_ic_significant': all_lag}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, 'ma_more_significant.json'), 'w', encoding='utf-8') as f:
        json.dump({'ma_more_significant': all_ma}, f, ensure_ascii=False, indent=2)

    print(f"Done: {len(lag_factors)} lag factors, {len(ma_factors)} ma factors. Files saved to {OUT_DIR}")

if __name__ == '__main__':
    main()
