import os
import re
from glob import glob
from collections import defaultdict

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from multiprocessing import Pool

# 硬编码参数
FEATURE_DIR = '/project/user92backup/613AllNN_FE_Features128_20'
RET_PATH    = '/project/model_share/share_1/label_data/label1.fea'
SEASONS     = ['2023Q1','2023Q2','2023Q3','2023Q4','2024Q1','2024Q2','2024Q3','2024Q4']
N_JOBS      = 64
# 选择要分析的 fold 列表（例如 [0,1,2,3] 或 [0]）
FOLD_LIST   = [0, 1, 2, 3]


def load_mlp_features_by_cluster_fold(feature_dir, season, mode='train'):
    """
    加载并合并单季度 MLP 特征，返回 MultiIndex (date, Code) 的 DataFrame
    """
    pattern = os.path.join(feature_dir, f"{season}_c*_fold*_{mode}.fea")
    files = sorted(glob(pattern))
    if not files:
        print(f"[Warning] No {mode} files for {season}")
        return None

    cluster_data = []
    for file in files:
        match = re.search(rf'{season}_c(\d+)_fold(\d+)_{mode}\.fea', os.path.basename(file))
        if not match:
            continue
        cid, fid = int(match.group(1)), int(match.group(2))
        df = pd.read_feather(file)
        df.set_index(['date', 'Code'], inplace=True)
        df.columns = [f"mlp_{season}_c{cid}_fold{fid}_{j}" for j in range(df.shape[1])]
        cluster_data.append(df)

    if not cluster_data:
        print(f"[Warning] No valid data for {mode} in {season}")
        return None

    merged = pd.concat(cluster_data, axis=1, join='outer')
    merged.dropna(how='all', inplace=True)
    return merged


def process_one_day(args):
    """
    计算指定 fold 列表对应特征的 IC 和 mean(abs(corr))
    args: (feat_day_df, ret_series)
    返回: (ic_mean, mean_abs_corr)
    """
    feat_day, ret_day = args
    # 筛选指定 fold 列
    cols = [c for c in feat_day.columns if any(f'_fold{fid}_' in c for fid in FOLD_LIST)]
    feat_day = feat_day[cols]
    # 对齐索引
    common = feat_day.index.intersection(ret_day.index)
    feat_day = feat_day.loc[common]
    ret_day = ret_day.loc[common]
    # 计算 IC: 每列与收益的 Pearson 相关，再求平均
    ic_vals = feat_day.apply(lambda col: col.corr(ret_day))
    ic_mean = ic_vals.mean()
    # 计算相关矩阵的 mean(abs(corr))
    corr_mat = feat_day.corr().values
    mask = ~np.eye(corr_mat.shape[0], dtype=bool)
    mean_abs_corr = np.mean(np.abs(corr_mat[mask]))
    return ic_mean, mean_abs_corr


def main():
    # 读取收益数据
    ret_df = pd.read_feather(RET_PATH).set_index('index')
    ret_df.index = pd.to_datetime(ret_df.index)
    ret_df.index.name = 'date'

    all_train_ics, all_train_corrs = [], []
    all_test_ics, all_test_corrs   = [], []

    for season in SEASONS:
        print(f"=== Season {season} ===")
        train_df = load_mlp_features_by_cluster_fold(FEATURE_DIR, season, 'train')
        test_df  = load_mlp_features_by_cluster_fold(FEATURE_DIR, season, 'test')
        if train_df is None or test_df is None:
            continue

        # 提取日期列表，并与收益日期对齐
        train_dates = sorted(set(train_df.index.get_level_values('date')) & set(ret_df.index))
        test_dates  = sorted(set(test_df.index.get_level_values('date'))  & set(ret_df.index))

        # 构建任务：每天的特征块和收益序列
        train_tasks = [(train_df.xs(d, level='date'), ret_df.loc[d]) for d in train_dates]
        test_tasks  = [(test_df.xs(d, level='date'),  ret_df.loc[d]) for d in test_dates]

        # 并行计算 Train
        with Pool(N_JOBS) as pool:
            train_results = list(tqdm(pool.imap(process_one_day, train_tasks, chunksize=1),
                                      total=len(train_tasks), desc=f"{season} train"))
        train_ics, train_corrs = zip(*train_results) if train_results else ([], [])
        n_train = len(train_ics)
        all_train_ics.extend(train_ics)
        all_train_corrs.extend(train_corrs)
        print(f"{season} TRAIN -> IC mean: {np.nanmean(train_ics):.4f}, std: {np.nanstd(train_ics):.4f}",
              f", sem: {np.nanstd(train_ics)/np.sqrt(n_train):.4f}; ",
              f"mean(abs(corr)) mean: {np.nanmean(train_corrs):.4f}, std: {np.nanstd(train_corrs):.4f}",
              f", sem: {np.nanstd(train_corrs)/np.sqrt(n_train):.4f}")

        # 并行计算 Test
        with Pool(N_JOBS) as pool:
            test_results = list(tqdm(pool.imap(process_one_day, test_tasks, chunksize=1),
                                     total=len(test_tasks), desc=f"{season} test"))
        test_ics, test_corrs = zip(*test_results) if test_results else ([], [])
        n_test = len(test_ics)
        all_test_ics.extend(test_ics)
        all_test_corrs.extend(test_corrs)
        print(f"{season} TEST  -> IC mean: {np.nanmean(test_ics):.4f}, std: {np.nanstd(test_ics):.4f}",
              f", sem: {np.nanstd(test_ics)/np.sqrt(n_test):.4f}; ",
              f"mean(abs(corr)) mean: {np.nanmean(test_corrs):.4f}, std: {np.nanstd(test_corrs):.4f}",
              f", sem: {np.nanstd(test_corrs)/np.sqrt(n_test):.4f}")

        # === 按季度统计并绘图 ===
    season_ic_stats = []
    season_corr_stats = []

    for i, season in enumerate(SEASONS):
        # 当前季度对应的结果切片
        train_results = all_train_ics[i], all_train_corrs[i]
        test_results  = all_test_ics[i],  all_test_corrs[i]

        # 筛选当前季度对应日期数量（提前已按顺序 append）
        # 由于前面用 extend，切片方式为 step=8
        train_ics = all_train_ics[i::len(SEASONS)]
        train_corrs = all_train_corrs[i::len(SEASONS)]
        test_ics = all_test_ics[i::len(SEASONS)]
        test_corrs = all_test_corrs[i::len(SEASONS)]

        # 计算统计量
        season_ic_stats.append({
            'season': season,
            'train_mean': np.nanmean(train_ics),
            'train_sem':  np.nanstd(train_ics) / np.sqrt(len(train_ics)),
            'test_mean':  np.nanmean(test_ics),
            'test_sem':   np.nanstd(test_ics)  / np.sqrt(len(test_ics)),
        })
        season_corr_stats.append({
            'season': season,
            'train_mean': np.nanmean(train_corrs),
            'train_sem':  np.nanstd(train_corrs) / np.sqrt(len(train_corrs)),
            'test_mean':  np.nanmean(test_corrs),
            'test_sem':   np.nanstd(test_corrs)  / np.sqrt(len(test_corrs)),
        })

    # === 绘图 IC ===
    seasons = [s['season'] for s in season_ic_stats]
    train_ic_means = [s['train_mean'] for s in season_ic_stats]
    test_ic_means  = [s['test_mean']  for s in season_ic_stats]
    train_ic_sems  = [s['train_sem']  for s in season_ic_stats]
    test_ic_sems   = [s['test_sem']   for s in season_ic_stats]

    plt.figure(figsize=(10, 4))
    plt.errorbar(seasons, train_ic_means, yerr=train_ic_sems, marker='o', label='Train')
    plt.errorbar(seasons, test_ic_means,  yerr=test_ic_sems,  marker='s', label='Test')
    plt.title('IC Mean ± SEM by Season')
    plt.ylabel('IC')
    plt.grid(True)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('IC_lineplot_by_season.png')
    plt.show()

    # === 绘图 Corr ===
    train_corr_means = [s['train_mean'] for s in season_corr_stats]
    test_corr_means  = [s['test_mean']  for s in season_corr_stats]
    train_corr_sems  = [s['train_sem']  for s in season_corr_stats]
    test_corr_sems   = [s['test_sem']   for s in season_corr_stats]

    plt.figure(figsize=(10, 4))
    plt.errorbar(seasons, train_corr_means, yerr=train_corr_sems, marker='o', label='Train')
    plt.errorbar(seasons, test_corr_means,  yerr=test_corr_sems,  marker='s', label='Test')
    plt.title('Mean Abs Corr ± SEM by Season')
    plt.ylabel('Mean Abs Corr')
    plt.grid(True)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('Corr_lineplot_by_season.png')
    plt.show()


if __name__ == '__main__':
    main()
