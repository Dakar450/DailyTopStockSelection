# Bagging_main.py
# Usage: python Bagging_main.py

import json
import os
import gc
import pickle

# Environment settings
cpu_num = 10
os.environ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
MAX_WORKERS = 4

from multiprocessing import Process
import numpy as np
import pandas as pd
from utils import DataLoader
from LightGBMModel import LightGBMModel
from custom_loss import exp_weight_rmse_loss, weighted_rmse_eval, compute_wpcc, compute_predwpcc
from TimeSplit import TimeSplit
from tunner import LightGBMTunner
from BuyStrategy import BuyStrategy



# Single-quarter processing with period-based K-Fold and low-corr bagging
def run_one_quarter(test_quarter, data, gpu_id, config, groups):
    mode = config.get("mode")
    do_tune = config.get("tune", False)
    # Map custom eval
    FUNC_MAP = {
    "weighted_rmse_eval":   weighted_rmse_eval,
    "wpcc":                 compute_wpcc,
    "pred_wpcc":            compute_predwpcc
    }
    feval_name = config.get("feval", None)
    feval = FUNC_MAP.get(feval_name, None)
    
    # 加载当季数据
    X = data
    fixed_params = config["fixed_params"].copy()
    fixed_params["objective"] = {"rank_reg": "regression", "rank_xendcg": "rank_xendcg", "ret_reg": "regression", "weightedret_reg": exp_weight_rmse_loss, "yweightedret_reg": "regression"}[mode]
    fixed_params["metric"] = {"rank_reg": "rmse", "ret_reg": "rmse", "rank_xendcg": "ndcg", "weightedret_reg": None, "yweightedret_reg": "rmse"}[mode]
    if mode in ["ret_reg", "weightedret_reg", "yweightedret_reg"]:
        y = data.groupby(level='date')['ret'].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    elif mode == "rank_reg":
        y = data.groupby(level = 'date')['ret'].rank(ascending=True, method = "average")
    elif mode == "rank_xendcg":
        fixed_params["ndcg_eval_at"] = config['fixed_params'].get("ndcg_eval_at", [1200])
        quantiles = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]
        labels = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        y = (data['ret'].groupby(level='date').transform(lambda x: pd.qcut(x, quantiles, labels=labels)).astype(int))
    y.name = "y_label"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # 设置当前进程使用的GPU
    # 调参或使用默认参数
    if mode == "yweightedret_reg":
        fixed_params["weight"] = True
    base_params = fixed_params
    default_params = config.get("default_params")
    # Sort data and get period folds
    data.sort_index(inplace=True)
    dates = data.index.get_level_values("date").unique()
    splitter = TimeSplit(season = test_quarter, date_list=dates, n_folds = 4, mode = 'shuffle')
    folds, all_train_dates, test_dates = splitter.get_split()  # period K-Fold fileciteturn4file5

    # Split train/test by date
    train_data = data.loc[data.index.get_level_values("date").isin(all_train_dates)]
    test_data = data.loc[data.index.get_level_values("date").isin(test_dates)]

    # Initialize tuner with period folds
    # Bag over low-corr subsets
    preds_list = []
    best_params = None
    full_params = None
    for i, facs in enumerate(groups):
        valid_facs = [f for f in facs if f in train_data.columns]
        X_tr = train_data[valid_facs]
        y_tr = y.loc[X_tr.index]
        tuner = LightGBMTunner(
            folds=folds,
            X=X_tr,
            y=y_tr,
            search_space=config.get("search_space", {}),
            fixed_params=base_params,
            quarter=test_quarter,
            n_trials=config.get("n_trials", 50),
            n_startup_trials=config.get("n_startup_trials", 30),
            feval=feval,
             eval_metric=config.get("eval_metric"),
            mode=mode
        )
        # Tuning logic
        if i == 0 and do_tune:
            out = tuner.tune()
            fold_results = out["fold_results"]
            best_params = out["best_params"]
            full_params = {**base_params, **best_params}
        else:
            if full_params is None:
                full_params = {**base_params, **default_params}
            fold_results = tuner.train_cv(full_params)

        models = [r["model"] for r in fold_results]
        best_iters = [r["best_iter"] for r in fold_results]
        # 2) 预测时用各自的 best_iter
        X_te = test_data[valid_facs]
        preds = np.zeros(X_te.shape[0])
        for m, it in zip(models, best_iters):
             preds += m.predict(X_te)
        preds /= len(models)
        preds_list.append(preds)
        print(test_quarter, i)

    # Ensemble predictions
    preds_df = pd.DataFrame(
        np.vstack(preds_list).T,
        index=test_data.index,
        columns=[f"pred_{i}" for i in range(len(preds_list))])
    final_pred = np.mean(preds_list, axis=0)
    test_df = test_data.copy()
    test_df["pred"] = final_pred
    test_results = test_df[["pred", "liquid", "ret"]]
    test_results = test_results.join(preds_df)
    # Backtest
    stats = []
    for strat_type in ["greedy", "equal", "liquid_equal"]:
        strat = BuyStrategy(
            test_df[["pred", "liquid", "ret"]],
            top_pct=config["strategy"]["top_pct"],
            budget=config["strategy"]["budget"],
            strategy_type=strat_type
        )
        stats.append(strat.run().assign(fold=test_quarter, strategy=strat_type))

    # Save results
    result = {
        "test_quarter": test_quarter,
        "model_params": best_params,
        "stats": stats,
        "ModelResult": test_results
    }
    os.makedirs("BaggingResultsywrmse2", exist_ok=True)
    with open(f"BaggingResultsywrmse2/result_{test_quarter}.pkl", "wb") as f:
        pickle.dump(result, f)
    print(f"Completed {test_quarter}")

# —— Main entry ——
if __name__ == "__main__":
    with open("/home/user92/model_train/TreeValEnsemble/config.json") as f:
        config = json.load(f)
    with open(config["factor_list_path"]) as f:
        low_corr_sets = json.load(f)
    quarters = config.get("test_quarters")

    loader = DataLoader(
        data_path=config["data_path"],
        fac_name=config["fac_name"],
        ret_name=config["ret_name"],
        liquid_name=config["liquid_name"]
    )
    loader.load_full_data()

    gpu_ids = list(range(8))[::-1]
    
    procs = []

    def _worker(q, gpu):
        os.environ["OMP_NUM_THREADS"] = "10"
        os.environ["OPENBLAS_NUM_THREADS"] = "10"
        os.environ["MKL_NUM_THREADS"] = "10"
        os.environ["NUMEXPR_NUM_THREADS"] = "10"
        groups = low_corr_sets[q]
        # load all factors once
        flat = list(set(f for facs in groups for f in facs))
        data_i, _ = loader.get_dataset(flat, q)
        run_one_quarter(q, data_i, gpu, config, groups)
        gc.collect()

    for i, q in enumerate(quarters):
        while len(procs) >= MAX_WORKERS:
            procs[0].join(); procs.pop(0)
        p = Process(target=_worker, args=(q, gpu_ids[i]))
        p.start(); procs.append(p)

    for p in procs: p.join()
    print("All quarters completed. Results saved to BaggingResults.")
