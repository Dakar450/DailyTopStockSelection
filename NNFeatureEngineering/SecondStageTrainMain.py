import os, tempfile
import shutil

# 限制 CPU 多线程使用
tmpdir = '/home/user92/tmp'
os.makedirs(tmpdir, exist_ok=True)

# 设置环境变量，让所有库都用这个目录当临时目录
os.environ['TMPDIR'] = tmpdir
os.environ['TEMP']   = tmpdir
os.environ['TMP']    = tmpdir

# 强制 tempfile 直接使用这个目录
tempfile.tempdir = tmpdir

os.environ["OMP_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["NUMEXPR_NUM_THREADS"] = "10"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import numpy as np
import pandas as pd
from glob import glob
import re
from collections import defaultdict
from sklearn.model_selection import KFold
import torch
from torch.utils.data import Dataset, DataLoader
from MLP_Block import SecondStageLitModule
from pytorch_lightning import Trainer
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor


# ==== Manual Configuration (edit before running) ====
feature_dir = '/project/user92backup/613AllNN_FE_Features128_20'  # 特征目录
label_file  = '/project/model_share/share_1/label_data/label1.fea'
seasons     = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4']       # 支持多个季度
save_dir    = './AllPhase2_MLP128_20'
hidden_dims = [128, 32]
lr          = 1e-3
dropout     = 0.2
w_corr      = 0.0
weight_decay= 1e-4
max_epochs  = 30
batch_days  = 8                # 每个 batch 包含几天的数据
decay_ratio = 0.3
patience    = 5
k_folds     = 4               # K 折数
random_state= 42               # 随机种子
# GPU 列表，对应每个季度可选手动指定
MAX_Workers = 8
gpu_ids     = [0, 1, 2, 3]  # 根据实际 GPU 数量调整
# ==========================


# 加载标签（宽格式）：
# Feather 数据以 'index' 列存日期，其他列为 Code
ret_raw = pd.read_feather(label_file)
ret_raw = ret_raw.set_index('index')
ret_raw.index = pd.to_datetime(ret_raw.index, format='%Y%m%d')
ret_raw.index.name = 'date'
# 栈化成长格式：MultiIndex (date, Code) -> column 'ret'
ret = ret_raw.stack().rename('ret').to_frame()
# 对每个交易日的 ret 做横截面标准化（z‐score）
ret['ret'] = (
    ret
    .groupby(level='date')['ret']
    .transform(lambda x: (x - x.mean()) / x.std())
)

# 动态加载特征函数定义
from collections import defaultdict as _defaultdict

def load_mlp_features_by_cluster_fold(feature_dir: str, season: str, mode: str = 'train'):
    pattern = os.path.join(feature_dir, f"{season}_c*_fold*_{mode}.fea")
    files = sorted(glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {mode} files for {season}")
    cluster_fold = _defaultdict(list)
    for fp in files:
        m = re.search(rf'{season}_c(\d+)_fold\d+_{mode}\.fea', os.path.basename(fp))
        if m:
            cid = int(m.group(1))
            cluster_fold[cid].append(fp)
    dfs = []
    for cid, flist in sorted(cluster_fold.items()):
        fold_dfs = []
        for idx, fp in enumerate(sorted(flist)):
            df = pd.read_feather(fp)
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
            df.set_index(['date','Code'], inplace=True)
            df.columns = [f'mlp_{season}_c{cid}_fold{idx}_{i}' for i in range(df.shape[1])]
            fold_dfs.append(df)
        dfs.append(pd.concat(fold_dfs, axis=1))
    merged = pd.concat(dfs, axis=1, join='outer')
    merged.dropna(how='all', inplace=True)
    return merged

# 每日样本 Dataset
def collate_days(batch):
    xs, ys = zip(*batch)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

class DayDataset(Dataset):
    def __init__(self, feats: pd.DataFrame, labels: pd.DataFrame):
        self.X = feats.values
        self.y = labels.values
        dates = feats.index.get_level_values('date')
        self.date2idx = defaultdict(list)
        for i, d in enumerate(dates):
            self.date2idx[d].append(i)
        self.unique_dates = list(self.date2idx.keys())
    def __len__(self):
        return len(self.unique_dates)
    def __getitem__(self, idx):
        d = self.unique_dates[idx]
        idxs = self.date2idx[d]
        return torch.from_numpy(self.X[idxs]).float(), torch.from_numpy(self.y[idxs]).float()

def run_one_season(season: str, gpu_id: int):
    '''
    print(f"=== Season: {season} ===")
    train_df = load_mlp_features_by_cluster_fold(feature_dir, season, 'train')
    test_df  = load_mlp_features_by_cluster_fold(feature_dir, season, 'test')

    X_tr = train_df.values
    y_tr = ret.loc[train_df.index]['ret'].values
    X_test = test_df.values

    model = RandomForestRegressor(n_estimators=30, max_depth=8, n_jobs = 10) 

    # LinearRegression() 
    model.fit(X_tr, y_tr)
    test_preds = model.predict(X_test)

    df_pred = pd.DataFrame(test_preds.reshape(-1,1), index=test_df.index, columns=['pred'])
    out_file = os.path.join(save_dir, season, f"{season}_test_preds.csv")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    df_pred.to_csv(out_file)
    print(f"Saved preds to {out_file}")
    '''
    # 指定 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(10)
    print(f"=== Season: {season} (GPU {gpu_id}) ===")

    # 加载特征
    train_df = load_mlp_features_by_cluster_fold(feature_dir, season, 'train')
    test_df  = load_mlp_features_by_cluster_fold(feature_dir, season, 'test')

    # 获取训练日期并进行 K-Fold 划分
    all_days = np.array(sorted(train_df.index.get_level_values('date').unique()))
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
    all_test_preds = []

    for fold, (tr_idx, vl_idx) in enumerate(kf.split(all_days)):
        # 1) 先定义目录
        fold_dir = os.path.join(save_dir, season, f"fold{fold}")
        
        # 2) 如果存在就删掉
        if os.path.isdir(fold_dir):
            shutil.rmtree(fold_dir)
        # 3) 重新创建
        os.makedirs(fold_dir, exist_ok=True)
        
        tr_days = all_days[tr_idx]
        vl_days = all_days[vl_idx]

        tr_feats = train_df[train_df.index.get_level_values('date').isin(tr_days)]
        vl_feats = train_df[train_df.index.get_level_values('date').isin(vl_days)]
        y_tr = ret.loc[tr_feats.index]
        y_vl = ret.loc[vl_feats.index]

        train_loader = DataLoader(
            DayDataset(tr_feats, y_tr), batch_size=batch_days,
            shuffle=True, collate_fn=collate_days,
            num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            DayDataset(vl_feats, y_vl), batch_size=batch_days,
            shuffle=False, collate_fn=collate_days,
            num_workers=0, pin_memory=True
        )

        fold_dir = os.path.join(save_dir, season, f"fold{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        model = SecondStageLitModule(
            input_dim=tr_feats.shape[1], hidden_dims=hidden_dims,
            lr=lr, w_corr=w_corr, dropout=dropout,
            weight_decay=weight_decay, decay_ratio=decay_ratio,
            patience=patience, save_dir=fold_dir
        )
        trainer = Trainer(
            max_epochs=max_epochs,
            accelerator='gpu',
            callbacks=model.configure_callbacks(),
            default_root_dir=fold_dir,
            enable_progress_bar=False
        )
        trainer.fit(model, train_loader, val_loader)

        # 测试集预测
        test_loader = DataLoader(
            DayDataset(test_df, ret.loc[test_df.index]), batch_size=batch_days,
            shuffle=False, collate_fn=collate_days,
            num_workers=0, pin_memory=True
        )
        preds = [model(xb.to(model.device)).cpu() for xb, _ in test_loader]
        preds_fold = torch.cat(preds, dim=0).detach().cpu().numpy()
        all_test_preds.append(preds_fold)
    # 平均预测并保存
    avg_preds = np.mean(np.stack(all_test_preds, axis=1), axis=1)
    df_avg = pd.DataFrame(avg_preds.reshape(-1, 1), index=test_df.index, columns=['pred_avg'])
    out_file = os.path.join(save_dir, season, f"{season}_test_preds_avg.csv")
    df_avg.to_csv(out_file)
    print(f"Saved averaged preds to {out_file}")
    
    
if __name__ == '__main__':
    os.makedirs(save_dir, exist_ok=True)
    from multiprocessing import Process
    procs = []
    for i, season in enumerate(seasons):
        gpu_id = gpu_ids[i % len(gpu_ids)]
        p = Process(target=run_one_season, args=(season, gpu_id))
        p.start()
        procs.append(p)
        # 当并发进程达到上限时，等待最早启动的进程结束
        if len(procs) >= MAX_Workers:
            procs[0].join()
            procs.pop(0)
    # 等待所有剩余进程结束
    for p in procs:
        p.join()
    
