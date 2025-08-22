# main.py
import json
from multiprocessing import Process
import pandas as pd
from utils import DataLoader
import numpy as np
import pickle
import os
from custom_loss import exp_weight_rmse_loss,weighted_rmse_eval, compute_wpcc, compute_predwpcc


os.environ["OMP_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["NUMEXPR_NUM_THREADS"] = "10"


# 运行单个季度的流水线，包括调参、训练、回测，并收集结果
def run_one_quarter(test_quarter, data, gpu_id, config, factor_list):
    from LightGBMModel import LightGBMModel
    from TimeSplit import TimeSplit
    from tunner import LightGBMTunner
    from BuyStrategy import BuyStrategy


    # 时间切分：得到4折 folds、完整训练日期 all_train_dates、测试日期 test_dates
    data.sort_index(inplace = True)
    dates = data.index.get_level_values('date').unique()
    splitter = TimeSplit(season = test_quarter, date_list=dates, n_folds = 5, mode = 'shuffle')
    folds, all_train_dates, test_dates = splitter.get_split()
    
    # 加载损失函数等
    FUNC_MAP = {
    "weighted_rmse_eval":   weighted_rmse_eval,
    "wpcc":                 compute_wpcc,
    "pred_wpcc":            compute_predwpcc
    }
    mode = config.get("mode")
    feval_name = config.get("feval", None)
    feval = FUNC_MAP.get(feval_name, None)
    
    # 加载当季数据
    X = data[factor_list]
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
        
    tuner = LightGBMTunner(
        folds=folds,
        X=X, y=y,
        search_space=config["search_space"],
        fixed_params=fixed_params,
        quarter=test_quarter,
        n_trials=config.get("n_trials", 50),
        n_startup_trials=config.get("n_startup_trials", 30),
        feval=feval,
        eval_metric=config.get("eval_metric", None),
        mode=config.get("mode"),
    )

    # 调参 or 不调参
    if config.get("tune", False):
        out = tuner.tune()
        fold_results = out["fold_results"]
        best_params = out["best_params"]
    else:
        fold_results = tuner.train_cv(fixed_params)
        best_params = fixed_params

    models = [r["model"] for r in fold_results]
    best_iters = [r["best_iter"] for r in fold_results]

    # 测试集集成预测
    test_df = data.loc[data.index.get_level_values("date").isin(test_dates)].copy()
    X_te = test_df[factor_list]
    preds = np.zeros(len(X_te))
    for m, it in zip(models, best_iters):
        preds += m.predict(X_te)
    preds /= len(models)
    test_df["pred"] = preds
    test_result = test_df[["pred", "liquid", "ret"]]

    # 7. 回测 & 记录
    stats = []
    for strategy_type in ["greedy", "equal", "liquid_equal"]:
        strat = BuyStrategy(test_result, top_pct=config["strategy"]["top_pct"], budget=config["strategy"]["budget"], strategy_type=strategy_type)
        perf = strat.run()
        stats.append(perf.assign(fold=test_quarter, strategy=strategy_type))

    # 8. 返回模型参数、绩效和选股列表
    result = {
        "test_quarter": test_quarter,
        "model_params": best_params,
        "Models": models,
        "stats": stats,
        "ModelResult": test_result
    }
    os.makedirs("TreeResults613ywrmseShuffle2", exist_ok=True)
    with open(f"TreeResults613ywrmseShuffle2/result_{test_quarter}.pkl", "wb") as f:
        pickle.dump(result, f)
    print(f"Completed {test_quarter}, Results collected.")


def main():
    # 读取配置
    with open("/home/user92/model_train/TreeModel/config.json") as f:
        config = json.load(f)
    folds = config["test_quarters"]
    with open(config["factor_list_path"]) as f:
        factor_list = json.load(f)
    
    loader = DataLoader(data_path=config["data_path"], fac_name=config["fac_name"], ret_name=config["ret_name"], liquid_name=config["liquid_name"])
    loader.load_full_data()
    
    gpu_ids = list(range(8))[::-1]  # 8个GPU设备，逆序使用


    procs = []
    for i, quarter in enumerate(folds):
        datai, factors = loader.get_dataset(factor_list[quarter], quarter)
        print(quarter)
        p = Process(
            target=run_one_quarter,
            args=(quarter, datai, gpu_ids[i], config, factors)
        )
        p.start()
        procs.append(p)
    del loader, datai, factors
    for p in procs:
        p.join()
        
    
    print("Completed all folds. Results saved to pkl files.")

if __name__ == "__main__":
    main()