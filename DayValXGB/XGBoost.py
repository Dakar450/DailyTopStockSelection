import xgboost as xgb
import pandas as pd
import numpy as np
from custom_loss import exp_weight_rmse_loss

class XGBoostModel:
    def __init__(self, params):
        self.params = params
        self.model = None
        self.best_iteration = None
        # 是否启用自定义 loss
        self.use_custom_obj = False
        self.custom_obj = None
        if self.params.get("objective") == "reg:squarederror" and self.params.get("use_exp_weight_loss", False):
            alpha = self.params.get("alpha", 0.15)
            self.custom_obj = exp_weight_rmse_loss(alpha)
            self.use_custom_obj = True
        
    def train(self, X_train, y_train, group_train=None, X_val=None, y_val=None, group_val=None, best_iters=None, sample_weight=None, sample_weight_val=None, feval=None):
        dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weight)
        if group_train is not None:
            dtrain.set_group(group_train)

        evals = [(dtrain, 'train')]

        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val, weight=sample_weight_val)
            if group_val is not None:
                dval.set_group(group_val)
            evals.append((dval, 'valid'))

            self.model = xgb.train(
                self.params,
                dtrain,
                num_boost_round=1000 if best_iters is None else best_iters,
                evals=evals,
                early_stopping_rounds=10,
                verbose_eval=False,
                obj=self.custom_obj if self.use_custom_obj else None
            )
            self.best_iteration = self.model.best_iteration
        else:
            self.model = xgb.train(
                self.params,
                dtrain,
                num_boost_round=best_iters or 600,
                obj=self.custom_obj if self.use_custom_obj else None
            )
            self.best_iteration = best_iters or 600

    def predict(self, X):
        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest, iteration_range=(0, self.best_iteration))
