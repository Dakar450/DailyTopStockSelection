#!/usr/bin/env python3
import os, gc, sys
from multiprocessing import get_context
import pandas as pd
from tqdm import tqdm

# —— 配置 —— #
INPUT_FEA   = '/project/model_share/share_1/factor_data/fac20250807/fac20250807.fea'
OUTPUT_FEA  = os.path.expanduser('/project/user92backup/daily_spearman_corr0807.fea')
NUM_WORKERS = 64

# 1) 父进程一次性读入
fac_df = pd.read_feather(INPUT_FEA).set_index(['date','Code'])

def compute_date(date):
    df = fac_df.xs(date, level='date')

    # 用当日每个因子的中位数填充缺失值
    df = df.fillna(df.median())

    # 如果填完后还少于两行或两列，跳过
    if df.shape[0] < 2 or df.shape[1] < 2:
        return None

    # Spearman = Pearson of ranks
    ranked = df.rank(axis=0, method='average')
    corr = ranked.corr(method='pearson')

    corr_df = corr.reset_index().rename(columns={'index': 'factor_1'})
    corr_df.insert(0, 'date', date)

    del df, ranked, corr
    gc.collect()
    return corr_df


if __name__ == '__main__':
    # 强制 fork 模式（Linux 默认）
    ctx   = get_context('fork')
    dates = fac_df.index.get_level_values('date').unique()
    results = []

    # 用 tqdm 显示进度，并确保 stdout 无缓冲
    with ctx.Pool(NUM_WORKERS) as pool, \
         tqdm(total=len(dates),
              desc='计算每日 Spearman Rank-Corr',
              unit='天',
              file=sys.stdout,
              miniters=1) as pbar:
        for df in pool.imap_unordered(compute_date, dates):
            if df is not None:
                results.append(df)
            pbar.update()
            pbar.refresh()

    # 一次性拼接并写出
    if results:
        full = pd.concat(results, ignore_index=True)
        os.makedirs(os.path.dirname(OUTPUT_FEA), exist_ok=True)
        full.to_feather(OUTPUT_FEA)
        print('全部完成，输出文件：', OUTPUT_FEA, flush=True)
    else:
        print('没有可处理的数据。', flush=True)
