# NanFilterMain.py

import pandas as pd
import json
from TimeSplit import TimeSplit
from multiprocessing import Pool, cpu_count

##############################
# 参数区：所有输入参数在此处配置
##############################
FAC_PATH = '/project/model_share/share_1/factor_data/fac20250613raw/fac20250613.fea'
OUT_PATH = './NanFilted0613valid_factors.json'
THRESHOLD = 0.3              # NaN最大容忍比例
N_JOBS = 8                   # 并行核数
SEASONS = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4']  # 要处理的季度列表
##############################

def process_one_season(args):
    season, fac_raw, date_list, threshold = args

    ts = TimeSplit(season=season, date_list=date_list, gap_days=10, n_folds=4, mode='shuffle')
    folds, all_train, _ = ts.get_split()

    all_train_str = [pd.to_datetime(d).strftime('%Y%m%d') for d in all_train]
    fac_slice = fac_raw.loc[fac_raw.index.get_level_values('date').isin(all_train_str)]

    nan_ratio = fac_slice.isna().mean()
    valid_factors = nan_ratio[nan_ratio <= threshold].index.tolist()

    return season, valid_factors


def get_valid_factors_parallel(fac_raw: pd.DataFrame, date_list: list, seasons: list, threshold: float = 0.3, n_jobs: int = None):
    args_list = [(season, fac_raw, date_list, threshold) for season in seasons]
    n_jobs = n_jobs or cpu_count()

    with Pool(n_jobs) as pool:
        results = pool.map(process_one_season, args_list)

    return dict(results)


if __name__ == "__main__":
    # 1. 加载因子数据
    print(f"Loading factor data from {FAC_PATH}...")
    fac_raw = pd.read_feather(FAC_PATH)
    fac_raw['date'] = pd.to_datetime(fac_raw['date'], format='%Y%m%d')
    fac_raw.set_index(['date', 'Code'], inplace=True)

    # 2. 获取所有交易日
    all_dates = sorted(fac_raw.index.get_level_values('date').unique())

    # 3. 并行筛选每季度有效因子
    print(f"Processing {len(SEASONS)} seasons with {N_JOBS} workers...")
    result = get_valid_factors_parallel(fac_raw, all_dates, SEASONS, THRESHOLD, N_JOBS)

    # 4. 保存为 JSON
    print(f"Saving valid factor list to {OUT_PATH}...")
    with open(OUT_PATH, 'w') as f:
        json.dump(result, f, indent=2)

    print("Done.")
