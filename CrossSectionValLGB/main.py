# main.py
import json
from multiprocessing import Process
import pandas as pd
from utils import DataLoader
import pickle
import os
from custom_loss import exp_weight_rmse_loss,weighted_rmse_eval, compute_wpcc, compute_predwpcc
import numpy as np
import gc


os.environ["OMP_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["NUMEXPR_NUM_THREADS"] = "10"

def make_folds_by_code_random_split(train_data, n_folds=4):
    dates = train_data.index.get_level_values('date').unique()
    last_date = dates.max()
    codes = train_data.loc[train_data.index.get_level_values('date') == last_date].index.get_level_values('Code').unique()
    codes = np.array(codes)
    rng = np.random.default_rng()
    rng.shuffle(codes)
    fold_ids = np.arange(len(codes)) % n_folds
    code2fold = dict(zip(codes, fold_ids))
    folds = []
    for fold in range(n_folds):
        valid_mask = train_data.index.get_level_values('Code').map(lambda c: code2fold.get(c, -1)) == fold
        train_mask = ~valid_mask
        folds.append((train_mask, valid_mask))
    return folds



# 运行单个季度的流水线，包括调参、训练、回测，并收集结果
def run_one_quarter(test_quarter, data, gpu_id, config, factor_list):
    from LightGBMModel import LightGBMModel
    from TimeSplit import TimeSplit
    from tunner import LightGBMTunner
    from BuyStrategy import BuyStrategy
    # 时间切分：得到4折 folds、完整训练日期 all_train_dates、测试日期 test_dates
    data.sort_index(inplace = True)
    dates = data.index.get_level_values('date').unique()
    splitter = TimeSplit(test_quarter, dates)
    train_dates, test_dates = splitter.get_split()
    
    # 加载损失函数等
    FUNC_MAP = {
    "weighted_rmse_eval":   weighted_rmse_eval,
    "wpcc":                 compute_wpcc,
    "pred_wpcc":            compute_predwpcc
    }
    mode = config.get("mode")
    feval_name = config.get("feval", None)
    feval = FUNC_MAP.get(feval_name, None)
    train_mask = data.index.get_level_values('date').isin(train_dates)
    test_mask = data.index.get_level_values('date').isin(test_dates)
    train_data = data.loc[train_mask]
    test_data = data.loc[test_mask]
    folds = make_folds_by_code_random_split(train_data = train_data, n_folds = 4)
    
    # 加载当季数据
    X = train_data[factor_list]
    y = train_data['ret']
    fixed_params = config["fixed_params"].copy()
    fixed_params["objective"] = {"rank_reg": "regression", "rank_xendcg": "rank_xendcg", "ret_reg": "regression", "weightedret_reg": exp_weight_rmse_loss, "yweightedret_reg": "regression"}[mode]
    fixed_params["metric"] = {"rank_reg": "rmse", "ret_reg": "rmse", "rank_xendcg": "ndcg", "weightedret_reg": None, "yweightedret_reg": "rmse"}[mode]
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
    os.makedirs("TreeResults613ywrmse2", exist_ok=True)
    with open(f"TreeResults613ywrmse2/result_{test_quarter}.pkl", "wb") as f:
        pickle.dump(result, f)
    print(f"Completed {test_quarter}, Results collected.")


# 并行执行的最大进程数
MAX_WORKERS = 4

# —— 全局读取配置 & 初始化 loader ——
with open("/home/user92/model_train/CrossValTreeModel/config.json") as f:
    config = json.load(f)
folds = config["test_quarters"]
with open(config["factor_list_path"]) as f:
    factor_dict = json.load(f)

loader = DataLoader(
    data_path=config["data_path"],
    fac_name=config["fac_name"],
    ret_name=config["ret_name"],
    liquid_name=config["liquid_name"],
)
loader.load_full_data()
# 逆序分配 8 个 GPU ID
gpu_ids = list(range(8))[::-1]


def _worker(quarter, gpu_id):
    """
    在子进程里按季度加载数据并执行流水线
    """
    datai, factors = loader.get_dataset(factor_dict[quarter], quarter)
    print(f"[PID {os.getpid()}] Running quarter {quarter}")
    run_one_quarter(quarter, datai, gpu_id, config, factors)
    # 清理并回收内存
    del datai, factors
    gc.collect()


def main():
    procs = []
    for i, quarter in enumerate(folds):
        # 限制并行进程数
        while len(procs) >= MAX_WORKERS:
            procs[0].join()
            procs.pop(0)

        p = Process(target=_worker, args=(quarter, gpu_ids[i]))
        p.start()
        procs.append(p)

    # 等待所有子进程结束
    for p in procs:
        p.join()

    print("All quarters completed. Results saved to pkl files.")



'''
def main():
    # 读取配置
    with open("/home/user92/model_train/CrossValTreeModel/config.json") as f:
        config = json.load(f)
    folds = config["test_quarters"]
    with open(config["factor_list_path"]) as f:
        factor_list = json.load(f)
    
    loader = DataLoader(data_path=config["data_path"], fac_name=config["fac_name"], ret_name=config["ret_name"], liquid_name=config["liquid_name"])
    loader.load_full_data()
    
    gpu_ids = list(range(8))[::-1]  # 8个GPU设备，逆序使用

    max_workers = 4
    args_list = []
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
'''

if __name__ == "__main__":
    main()
