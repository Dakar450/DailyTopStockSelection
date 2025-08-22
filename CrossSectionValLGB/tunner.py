# tunner.py
import optuna
from optuna.samplers import TPESampler
from LightGBMModel import LightGBMModel
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score
import numpy as np
import pandas as pd
from custom_loss import exp_weight_rmse_loss, weighted_rmse_eval, compute_wpcc, compute_predwpcc

class LightGBMTunner:
    def __init__(self, folds, X, y, search_space: dict, fixed_params: dict, quarter: str, n_trials: int = 50, n_startup_trials: int = 10, feval = None, eval_metric = None, mode = None):
        self.folds = folds  # list of (train_dates, val_dates)
        self.X = X
        self.y = y
        self.search_space = search_space
        self.fixed_params = fixed_params
        self.n_trials = n_trials
        self.n_startup_trials = n_startup_trials
        self.quarter = quarter
        self.eval_metric = eval_metric
        self.feval = feval  
        self.mode = mode
    
    def _make_group(self, idx):
        """给定行索引列表或布尔数组，返回 group list"""
        sub = self.y.loc[idx].reset_index(level='Code', drop=True)
        return sub.groupby(level='date').size().tolist()
    
    def encode_rank_xendcg_y(self, y_tr, y_va, quantiles=None, labels=None):
        """
        y_tr, y_va: Series, MultiIndex ['date', 'Code']，数值为ret
        quantiles: 分箱分位点
        labels: 标签
        返回：y_tr_label, y_va_label （与输入index对齐的Series）
        """
        if quantiles is None:
            quantiles = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
        if labels is None:
            labels = list(range(len(quantiles) - 1))
        labels = np.array(labels)

        # 1. 每天train codes分箱边界
        bins_dict = y_tr.groupby(level='date').apply(lambda x: np.unique(np.quantile(x.values, quantiles))).to_dict()

        # 2. 向量化映射
        def get_label_for_val(val, bins, labels):
            return labels[np.digitize(val, bins[1:-1], right=True)]

        # train
        bins_for_train = y_tr.index.get_level_values('date').map(bins_dict)
        vals_train = y_tr.values
        y_tr_label = np.array([get_label_for_val(v, b, labels) for v, b in zip(vals_train, bins_for_train)])
        y_tr_label = pd.Series(y_tr_label, index=y_tr.index)

        # val
        bins_for_val = y_va.index.get_level_values('date').map(bins_dict)
        vals_val = y_va.values
        y_va_label = np.array([get_label_for_val(v, b, labels) for v, b in zip(vals_val, bins_for_val)])
        y_va_label = pd.Series(y_va_label, index=y_va.index)

        return y_tr_label, y_va_label

    
    def encode_zscore_y(self, y_tr, y_va):
        """
        y_tr, y_va: Series, MultiIndex ['date', 'Code']
        返回: y_tr_z, y_va_z (与输入index对齐的Series)
        """
        # 1. 统计train各天mean/std（std为0自动置1）
        mean_std = y_tr.groupby(level='date').agg(['mean', 'std'])
        mean_map = mean_std['mean'].to_dict()
        std_map = mean_std['std'].replace(0, 1.0).to_dict()

        # 2. 映射到train/val
        dates_tr = y_tr.index.get_level_values('date')
        dates_va = y_va.index.get_level_values('date')
        y_tr_z = (y_tr - dates_tr.map(mean_map)) / dates_tr.map(std_map)
        y_va_z = (y_va - dates_va.map(mean_map)) / dates_va.map(std_map)
        return y_tr_z, y_va_z

    
    def train_cv(self, params):
        fold_results = []
        self.models = []
        for mask_tr, mask_va in self.folds:   # <--- 这里就是K折的主循环！必须保留！
            X_tr, X_va = self.X.loc[mask_tr], self.X.loc[mask_va]
            y_tr, y_va = self.y.loc[mask_tr], self.y.loc[mask_va]
            idx_tr = X_tr.index
            idx_va = X_va.index

            if self.mode == "rank_xendcg":
                quantiles = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
                labels = list(range(len(quantiles)-1))
                y_tr_label, y_va_label = self.encode_rank_xendcg_y(y_tr = y_tr, y_va = y_va, quantiles = quantiles, labels = labels)
                grp_tr = y_tr_label.groupby(level='date').size().tolist()
                grp_va = y_va_label.groupby(level='date').size().tolist()
                params['ndcg_eval_at'] = params.get('ndcg_eval_at', [2000])  # 确保有默认值
                model = LightGBMModel(params)
                model.train(X_train=X_tr, y_train=y_tr_label, group_train=grp_tr,
                            X_val=X_va, y_val=y_va_label, group_val=grp_va, feval=self.feval)
                preds = model.predict(X_va)
                fold_results.append({
                    'model': model,
                    'best_iter': model.best_iteration,
                    'preds': preds,
                    'y': y_va_label
                })
                
            else:
                y_tr_z, y_va_z = self.encode_zscore_y(y_tr = y_tr, y_va = y_va)
                model = LightGBMModel(params)
                model.train(X_train=X_tr, y_train=y_tr_z,
                            X_val=X_va, y_val=y_va_z, feval=self.feval)
                preds = model.predict(X_va)
                fold_results.append({
                    'model': model,
                    'best_iter': model.best_iteration,
                    'preds': preds,
                    'y': y_va_z
                })
            del X_tr, X_va, y_tr, y_va, model
        return fold_results
    
    def _score(self, fold_results, params):
        mode = self.mode
        eval_metric = self.eval_metric
        preds_list = [res["preds"] for res in fold_results]
        y_list     = [res["y"]     for res in fold_results]

        all_preds = np.concatenate(preds_list)
        all_y     = np.concatenate([y.values for y in y_list])
        all_idx   = pd.concat(y_list).index  # MultiIndex(date, Code)

        df = pd.DataFrame({
            "pred": all_preds,
            "y"   : all_y
        }, index=all_idx)
        preds = df['pred']
        y_val = df['y']
        if mode == "rank_xendcg":
            daily_ndcgs = []
            for date in y_val.index.get_level_values("date").unique():
                mask = y_val.index.get_level_values("date") == date
                true = y_val[mask].values
                pred = preds[mask]
                ndcg = ndcg_score([true], [pred], k=params.get("ndcg_eval_at", [1500])[0])
                daily_ndcgs.append(ndcg)
            score = np.mean(daily_ndcgs)
        else:
            df_val = pd.DataFrame({"pred": preds, "y": y_val}, index=y_val.index)  
            if eval_metric == "pred_wpcc":
                metric_func = compute_predwpcc
            elif eval_metric == "wpcc":
                metric_func = compute_wpcc
            else:
                metric_func = None
            df_val["predNorm"] = df_val.groupby(level='date')['pred'].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
            if metric_func is not None:
                # 通用：按日聚合
                daily_scores = df_val.groupby(level='date').apply(lambda df0: metric_func(df0['predNorm'], df0['y']))
                score = daily_scores.mean()
            else:
                # 默认为日均IC（zscore后spearman）
                ic = df_val.groupby(level='date').apply(lambda df0: df0['predNorm'].corr(df0['y']))
                score = ic.mean()
        return score
    
    def objective(self, trial):
        params = {
            **self.fixed_params,
            "learning_rate": trial.suggest_float("learning_rate", *self.search_space["learning_rate"]),
            "num_leaves": trial.suggest_int("num_leaves", *self.search_space["num_leaves"]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", *self.search_space["min_data_in_leaf"]),
            "lambda_l2": trial.suggest_float("lambda_l2", *self.search_space["lambda_l2"]),
            "subsample": trial.suggest_float("subsample", *self.search_space["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *self.search_space["colsample_bytree"])
        }
        fold_results = self.train_cv(params)
        mean_score = self._score(fold_results, params)
        return mean_score

    def tune(self):
        sampler = TPESampler(n_startup_trials=self.n_startup_trials)
        study = optuna.create_study(direction="maximize", sampler = sampler, study_name=f"LightGBM_Tuning_{self.quarter}")
        study.optimize(self.objective, n_trials=self.n_trials)
        best_params = study.best_params
        fold_results = self.train_cv(best_params)
        return {
            "fold_results": fold_results,
            "best_params": best_params
        }
    
    '''
    def objective(self, trial):
        params = {
            **self.fixed_params,
            "learning_rate": trial.suggest_float("learning_rate", *self.search_space["learning_rate"]),
            "num_leaves": trial.suggest_int("num_leaves", *self.search_space["num_leaves"]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", *self.search_space["min_data_in_leaf"]),
            "lambda_l2": trial.suggest_float("lambda_l2", *self.search_space["lambda_l2"]),
            "subsample": trial.suggest_float("subsample", *self.search_space["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *self.search_space["colsample_bytree"])
        }
        scores = []
        best_iters = []
        mode = self.mode
        eval_metric = self.eval_metric
        for train_dates, val_dates in self.folds:
            X_train = self.X.loc[self.X.index.get_level_values("date").isin(train_dates)]
            y_train = self.y.loc[X_train.index]
            X_val = self.X.loc[self.X.index.get_level_values("date").isin(val_dates)]
            y_val = self.y.loc[X_val.index]

            model = LightGBMModel(params)
            if mode == "rank_xendcg":
                mask_tr = self.X.index.get_level_values("date").isin(train_dates)
                mask_va = self.X.index.get_level_values("date").isin(val_dates)
                grp_tr = self._make_group(mask_tr)
                grp_va = self._make_group(mask_va)
                model = LightGBMModel(params)
                model.train(X_train = X_train, y_train = y_train, group_train=grp_tr, X_val=X_val, y_val=y_val, group_val=grp_va, best_iters=None)
                preds = model.predict(X_val)
                daily_ndcgs = []
                for date in y_val.index.get_level_values("date").unique():
                    # 用布尔掩码定位同一天的行
                    mask = y_val.index.get_level_values("date") == date
                    true = y_val[mask].values
                    pred = preds[mask]      # 用相同的布尔数组来切 numpy 数组
                    ndcg = ndcg_score([true], [pred], k=params.get("ndcg_eval_at", [1000])[0])
                    daily_ndcgs.append(ndcg)
                score = np.mean(daily_ndcgs)
                scores.append(score)
                best_iters.append(model.best_iteration)

            else:
                model.train(X_train = X_train, y_train = y_train, X_val = X_val, y_val = y_val, feval=self.feval)
                preds = model.predict(X_val)
                df_val = pd.DataFrame({"pred": preds, "y": y_val}, index =X_val.index)
                if mode == "ret_reg" or "weightedret_reg":
                    if eval_metric == "wpcc":
                        dates = X_val.index.get_level_values("date")
                        daily_scores = []
                        for date in dates.unique():
                            mask = dates == date
                            daily_scores.append(compute_wpcc(df_val.loc[mask, "pred"], df_val.loc[mask, "y"]))
                        scores.append(np.mean(daily_scores))
                    else:
                        df_val["predNorm"] = df_val.groupby(level='date')['pred'].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
                        ic = df_val.groupby(level = "date")[["predNorm", "y"]].corr().loc[:, "predNorm"].xs("y", level=1)
                        mean_ic = ic.mean()
                        scores.append(mean_ic)     
                elif mode == "rank_reg":
                    df_val["pred_rank"] = df_val.groupby(level = "date")["pred"].rank()
                    df_val['ret_rank'] = df_val.groupby(level='date')['y'].rank()
                    ic = df_val.groupby(level = "date")[["pred_rank", "ret_rank"]].corr().loc[:, "pred_rank"].xs("ret_rank", level=1)
                    mean_ic = ic.mean()
                    scores.append(mean_ic)  
            best_iters.append(model.best_iteration)

        trial.set_user_attr("best_iterations", best_iters)
        return np.mean(scores)

    def tune(self):
        sampler = TPESampler(n_startup_trials=self.n_startup_trials)
        study = optuna.create_study(direction="maximize", sampler = sampler, study_name=f"LightGBM_Tuning_{self.quarter}")
        study.optimize(self.objective, n_trials=self.n_trials)
        best_params = study.best_params
        best_iters = study.best_trial.user_attrs.get("best_iterations", [])
        best_params["best_iterations"] = best_iters
        return best_params
    '''
