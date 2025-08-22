# LightGBMModel.py
import lightgbm as lgb
import pandas as pd
from custom_loss import exp_weight_rmse_loss, weighted_rmse_eval
import numpy as np

class LightGBMModel:
    def __init__(self, params):
        self.params = params
        self.model = None
        self.best_iteration = None
        self.weight = self.params.pop("weight", None)  # 从参数中移除 weight，如果存在的话

    def train(self, X_train, y_train, group_train = None, X_val=None, y_val=None, group_val = None, feval=None):
        if self.params.get("objective") == "rank_xendcg" and group_train is not None:
            # 如果是排序任务，使用 group 参数
            train_data = lgb.Dataset(X_train, label=y_train, group=group_train)
            val_data = lgb.Dataset(X_val, label=y_val, group=group_val)
            self.model = lgb.train(
                parmas = self.params,
                train_set = train_data,
                valid_sets=[val_data],
                num_boost_round=1000,
                callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=True)]
            )
            self.best_iteration = self.model.best_iteration    
        else:
            # 如果是回归任务，不使用 group 参数
            if self.weight:
                # 如果需要加权，使用 weight 参数
                alpha = 0.15
                train_w = np.exp(alpha * y_train)
                train_data = lgb.Dataset(X_train, label=y_train, weight=train_w)
                val_w = np.exp(alpha * y_val)
                val_data = lgb.Dataset(X_val, label=y_val, weight=val_w)
            else:
                train_data = lgb.Dataset(X_train, label=y_train)
                val_data = lgb.Dataset(X_val, label=y_val)     
            if feval is not None:
            # 如果提供了自定义损失函数和评估函数
                self.model = lgb.train(
                    self.params,
                    train_data,
                    valid_sets=[val_data],
                    num_boost_round=1000,
                    feval=feval,
                    callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=True)]
                )
            else:
                self.model = lgb.train(
                    self.params,
                    train_data,
                    valid_sets=[val_data],
                    num_boost_round=1000,
                    callbacks = [lgb.early_stopping(stopping_rounds=10, verbose=True)]
                )
            self.best_iteration = self.model.best_iteration

    def predict(self, X):
        return self.model.predict(X, num_iteration=self.best_iteration)
