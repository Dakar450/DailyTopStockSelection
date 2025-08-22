import os
import gc
import json
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import List, Dict
from datetime import timedelta
from multiprocessing import Pool
from dateutil.relativedelta import relativedelta
from TimeSplit import TimeSplit

def greedy_lowcorr(arr, items, name_to_idx, thresh, initial_sel=None):
    sel = list(initial_sel) if initial_sel is not None else []
    for name in items:
        if name in sel:
            continue
        idx = name_to_idx[name]
        if all(abs(arr[idx, name_to_idx[s]]) <= thresh for s in sel):
            sel.append(name)
    return sel

def filter_fac_corr_by_quarter(fac_corr: pd.DataFrame, factor_json: dict, quarter: str) -> pd.DataFrame:
    whitelist = factor_json.get(quarter, [])
    whitelist = set(whitelist)
    if not whitelist:
        return pd.DataFrame()
    idx_mask = fac_corr.index.get_level_values('factor_1').isin(whitelist)
    col_mask = [col for col in fac_corr.columns if col in whitelist]
    fac_corr_q = fac_corr.loc[idx_mask, col_mask]
    return fac_corr_q

def _process_quarter_lowcorr(args):
    quarter, fac_corr, date_list, threshold, iterations, factor_json = args
    ts = TimeSplit(season=quarter, date_list=date_list, gap_days=10, n_folds=1, mode='sequential')
    _, all_train, _ = ts.get_split()

    all_train_set = set(all_train)
    ix_date = fac_corr.index.get_level_values('date')
    sub_corr = fac_corr.loc[ix_date.isin(all_train_set)]

    # 每季度根据json筛因子
    sub_corr = filter_fac_corr_by_quarter(sub_corr, factor_json, quarter)
    if sub_corr.empty:
        return quarter, []

    mean_corr = sub_corr.groupby(level='factor_1').mean().astype('float32')
    del sub_corr
    gc.collect()

    arr = mean_corr.values
    names = list(mean_corr.columns)
    name_to_idx = {name: i for i, name in enumerate(names)}
    remaining = names.copy()
    selected = []
    iter_sets = []
    for _ in tqdm(range(iterations), desc=f"{quarter} Iter", leave=False):
        if not remaining:
            break
        set0 = greedy_lowcorr(arr, remaining, name_to_idx, threshold)
        cand = [n for n in selected if n not in set0]
        set1 = greedy_lowcorr(arr, cand, name_to_idx, threshold, initial_sel=set0)
        iter_sets.append(set1)
        for name in set0:
            if name not in selected:
                selected.append(name)
            if name in remaining:
                remaining.remove(name)
    return quarter, iter_sets

def run_lowcorr_bagging_sets(
    fac_corr: pd.DataFrame,
    date_list: List[pd.Timestamp],
    start_quarter: str,
    end_quarter: str,
    factor_json: dict,
    threshold: float = 0.5,
    iterations: int = 12,
    n_jobs: int = 8) -> Dict[str, List[List[str]]]:
    quarters = pd.period_range(start_quarter, end_quarter, freq='Q').astype(str)
    args_list = [(q, fac_corr, date_list, threshold, iterations, factor_json) for q in quarters]
    with Pool(n_jobs) as pool:
        results = list(tqdm(pool.imap(_process_quarter_lowcorr, args_list), total=len(args_list), desc="LowCorrBagging Quarters"))
    return dict(results)

def main():
    # === 参数配置 ===
    corr_fea_path = '/project/user92backup/daily_spearman_corr0724.fea'
    factor_json_path = '/home/user92/model_train/NanFilted0724valid_factors.json'
    start_q = '2023Q1'
    end_q = '2024Q4'
    threshold = 0.5
    iterations = 12
    n_jobs = 8

    # === Step 1: 读取 feather 格式 corr_matrix ===
    fac_corr = pd.read_feather(corr_fea_path)
    fac_corr['date'] = pd.to_datetime(fac_corr['date'], format='%Y%m%d')
    fac_corr.set_index(['date', 'factor_1'], inplace=True)
    fac_corr = fac_corr.astype('float32')

    # === Step 2: 读取季度因子 JSON ===
    with open(factor_json_path, 'r') as f:
        factor_json = json.load(f)

    # === Step 3: 拿日期列表 ===
    date_list = sorted(fac_corr.index.get_level_values('date').unique())

    # === Step 4: 运行低相关 bagging ===
    result = run_lowcorr_bagging_sets(
        fac_corr=fac_corr,
        date_list=date_list,
        start_quarter=start_q,
        end_quarter=end_q,
        factor_json=factor_json,
        threshold=threshold,
        iterations=iterations,
        n_jobs=n_jobs
    )

    # === Step 5: 保存为 JSON ===
    json_out_path = "lowcorr_bagging_sets.json"
    result_clean = {q: [[str(fac) for fac in group] for group in groups] for q, groups in result.items()}

    with open(json_out_path, "w") as f:
        json.dump(result_clean, f, indent=2)

    print(f"[Saved] bagging sets to: {json_out_path}")

if __name__ == '__main__':
    main()
