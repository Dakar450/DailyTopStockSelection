from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pandas as pd
import numpy as np
from typing import List

class TimeSplit:
    """
    复杂版：
    1. 生成整体训练集(all_train)和测试集(test)（包含Q3/Q4硬编码逻辑及gap_days）
    2. 在all_train上按照mode分成n_folds折：
       - mode='sequential'：按时间顺序等分
       - mode='shuffle'：随机划分成n_folds折，保证每折大小相同

    参数：
      season: 季度字符串，如 '2024Q3'
      date_list: 所有日期列表
      min_train_date: 最早训练日期
      gap_days: 在整体训练集中从末尾剔除的天数
      n_folds: 折数
      mode: 'sequential' 或 'shuffle'
    返回：
      folds: List[(train_i, valid_i)]
      all_train: List[datetime]
      test: List[datetime]
    """
    def __init__(
        self,
        season: str,
        date_list: list,
        gap_days: int = 10,
        n_folds: int = 4,
        mode: str = 'sequential'
    ):
        self.season = season.upper()
        self.date_list = sorted(
            pd.to_datetime(d).normalize() if not isinstance(d, datetime) else d
            for d in date_list
        )
        self.gap_days = gap_days
        self.n_folds = n_folds
        self.mode = mode  # 'sequential' or 'shuffle'

        # 排除区间: 2024-02-01 至 2024-02-23
        self.not_train_date = [
            d for d in self.date_list
            if datetime(2024,2,1) <= d <= datetime(2024,2,23)
        ]
        # 硬编码交易日列表: 10/08–10/11, 10/14–10/16
        days3 = [8,9,10,11,14,15,16]
        self.extra_days = [datetime(2024,10,d) for d in days3]

        # 季度测试区间
        q = pd.Period(self.season, freq='Q')
        self.test_start = q.start_time.normalize()
        self.test_end   = q.end_time.normalize()

    def get_split(self):
        # 1) 生成整体训练集 all_train
        all_train = [d for d in self.date_list if d < self.test_start]
        if self.gap_days > 0:
            all_train = all_train[:-self.gap_days]
        all_train = [d for d in all_train if d not in self.not_train_date]
        if self.season == '2024Q4':
            all_train = sorted(set(self.extra_days + all_train))

        # 2) 生成测试集 test
        test = [d for d in self.date_list if self.test_start <= d <= self.test_end]
        if self.season == '2024Q3':
            test = sorted(set(test + self.extra_days))
        if self.season == '2024Q4':
            cutoff = max(self.extra_days)
            test = [d for d in test if d > cutoff]

        # 3) 在 all_train 上划分 folds
        folds = []
        dates = all_train.copy()
        n = len(dates)
        # 顺序划分
        if self.mode == 'sequential':
            base = n // self.n_folds
            rem = n % self.n_folds
            sizes = [base + (1 if i < rem else 0) for i in range(self.n_folds)]
            idx = 0
            for size in sizes:
                valid_i = dates[idx:idx+size]
                train_i = dates[:idx] + dates[idx+size:]
                folds.append((train_i, valid_i))
                idx += size
        # 随机划分
        else:
            rng = np.random.RandomState(42)
            shuffled = dates.copy()
            rng.shuffle(shuffled)
            base = n // self.n_folds
            rem = n % self.n_folds
            sizes = [base + (1 if i < rem else 0) for i in range(self.n_folds)]
            idx = 0
            for size in sizes:
                valid_i = sorted(shuffled[idx:idx+size])
                train_i = [d for d in shuffled if d not in valid_i]
                folds.append((sorted(train_i), valid_i))
                idx += size
        return folds, all_train, test
    
    
    @staticmethod
    def sample_batch_dates(date_pool: List[datetime], batch_size: int, seed: int = 42) -> List[List[datetime]]:
        """
        从给定日期池中按 batch_size 生成多个 batch（不重复覆盖）
        """
        rng = np.random.default_rng(seed)
        shuffled = date_pool.copy()
        rng.shuffle(shuffled)
        n = len(shuffled)
        batches = [shuffled[i:i+batch_size] for i in range(0, n, batch_size)]
        return batches


'''
class TimeSplit:
    def __init__(self, season: str, date_list: list, min_train_date='2021-01-01'):
        self.season = season
        self.date_list = sorted([
            pd.to_datetime(d) if not isinstance(d, datetime) else d
            for d in date_list
        ])
        q = pd.Period(season, freq='Q')
        self.min_train_date = pd.to_datetime(min_train_date)
        self.test_start = q.start_time.normalize()
        self.test_end = q.end_time.normalize()
        start_date = self.test_start
        self.valid_date_split = [
            start_date - relativedelta(months=24),
            start_date - relativedelta(months=18),
            start_date - relativedelta(months=12),
            start_date - relativedelta(months=6),
            start_date
        ]
        self.not_train_date = [d for d in self.date_list if pd.to_datetime("20240201") <= d <= pd.to_datetime("20240223")]

    def get_split(self, gap_days=10):
        folds = []
        for i in range(4):
            train_start = self.valid_date_split[0]
            valid_start = self.valid_date_split[i]
            valid_end = self.valid_date_split[i + 1]

            if train_start < self.min_train_date:
                train_start = self.min_train_date

            train_dates = [x for x in self.date_list if train_start <= x < valid_start][:-gap_days] + \
                          [x for x in self.date_list if valid_end <= x < self.test_start][gap_days:-gap_days]
            train_dates = [x for x in train_dates if x not in self.not_train_date]

            valid_dates = [x for x in self.date_list if valid_start <= x < valid_end][:-gap_days]
            folds.append((train_dates, valid_dates))

        all_train_dates = [x for x in self.date_list if self.valid_date_split[0] <= x < self.test_start][:-gap_days]
        all_train_dates = [x for x in all_train_dates if x not in self.not_train_date]

        test_dates = [d for d in self.date_list
                      if self.test_start <= d <= self.test_end]

        return folds, all_train_dates, test_dates
'''