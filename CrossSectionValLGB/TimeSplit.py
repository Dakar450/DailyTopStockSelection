from datetime import datetime
from dateutil.relativedelta import relativedelta
import pandas as pd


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
        # 训练集开始时间 = 测试集前两年 or min_train_date
        self.train_start = self.test_start - pd.DateOffset(years=2)
        if self.train_start < self.min_train_date:
            self.train_start = self.min_train_date
        self.not_train_date = [
            d for d in self.date_list
            if pd.to_datetime("2024-02-01") <= d <= pd.to_datetime("2024-02-23")
        ]


    def get_split(self, gap_days=10):
        # 训练集：从train_start到test_start前gap_days天（排除not_train_date）
        all_train_dates = [x for x in self.date_list if self.train_start <= x < self.test_start]
        if gap_days > 0:
            all_train_dates = all_train_dates[:-gap_days]
        all_train_dates = [x for x in all_train_dates if x not in self.not_train_date]

        # 测试集：test_start到test_end
        test_dates = [d for d in self.date_list if self.test_start <= d <= self.test_end]
        if self.season == '2024Q3':
            extra_days = [8, 9, 10, 11, 14, 15, 16]
            extra = [datetime(2024, 10, d) for d in extra_days]
            test_dates = sorted(set(test_dates + extra))
        if self.season == '2024Q4':
            all_train_dates += [d for d in self.date_list if datetime(2024, 10, 1) <= d <= datetime(2024, 10, 16)]
            test_dates   = [d for d in test_dates if d > datetime(2024, 10, 16)]

        return all_train_dates, test_dates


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
        # 训练集开始时间 = 测试集前两年 or min_train_date
        self.train_start = self.test_start - pd.DateOffset(years=2)
        if self.train_start < self.min_train_date:
            self.train_start = self.min_train_date
        self.not_train_date = [
            d for d in self.date_list
            if pd.to_datetime("2024-02-01") <= d <= pd.to_datetime("2024-02-23")
        ]

    def get_split(self, gap_days=10):
        # 训练集：从train_start到test_start前gap_days天（排除not_train_date）
        all_train_dates = [x for x in self.date_list if self.train_start <= x < self.test_start]
        if gap_days > 0:
            all_train_dates = all_train_dates[:-gap_days]
        all_train_dates = [x for x in all_train_dates if x not in self.not_train_date]

        # 测试集：test_start到test_end
        test_dates = [d for d in self.date_list if self.test_start <= d <= self.test_end]
        if self.season == '2024Q3':
            test += [d for d in self.date_list if datetime(2024, 10, 1) <= d <= datetime(2024, 10, 16)]
        if self.season == '2024Q4':
            train += [d for d in self.date_list if datetime(2024, 10, 1) <= d <= datetime(2024, 10, 16)]
            test   = [d for d in test if d > datetime(2024, 10, 16)]

        return all_train_dates, test_dates
'''

