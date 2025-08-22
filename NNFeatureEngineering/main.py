# main.py
import os
import json
os.environ["OMP_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["NUMEXPR_NUM_THREADS"] = "10"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
from typing import List
import gc
import torch
import pandas as pd
import numpy as np
from multiprocessing import Process
from TimeSplit import TimeSplit
from utils import Data_Loader
from Cluster import seasonal_mean_corr_matrix, cluster_corr_constrained
from MLP_Block import ClusterLitModule
from torch.utils.data import Dataset, DataLoader, TensorDataset, BatchSampler
from TimeSplit import TimeSplit
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

MAX_WORKERS = 4

# 一个小 Dataset，把 X、y 和 date 绑在一起
class TensorDateDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, dates: List):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.dates = dates
    def __len__(self):
        return len(self.dates)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.dates[idx]

# 把一个 batch（list of (X,y,date)）打包成 (Xbat, ybat, [dates])
def collate_fn(batch):
    X = torch.stack([item[0] for item in batch], dim=0)
    y = torch.stack([item[1] for item in batch], dim=0)
    dates = [item[2] for item in batch]
    return X, y, dates

# 按“天”打包的 BatchSampler
class DayBatchSampler(BatchSampler):
    def __init__(self, date_index: List, batch_size_days: int, drop_last=False, seed=42):
        # date_index 是每行对应的日期列表（可能重复）
        self.date_to_inds = {}
        for i, d in enumerate(date_index):
            self.date_to_inds.setdefault(d, []).append(i)

        # 用 TimeSplit.sample_batch_dates 拆成“每几天一组”的日期列表
        unique_dates = list(dict.fromkeys(date_index))
        self.batches = TimeSplit.sample_batch_dates(unique_dates, batch_size_days, seed=seed)
        self.batch_size_days = batch_size_days
        self.drop_last = drop_last

    def __iter__(self):
        for batch_dates in self.batches:
            if len(batch_dates) < self.batch_size_days and self.drop_last:
                continue
            idxs = []
            for d in batch_dates:
                idxs.extend(self.date_to_inds[d])
            yield idxs

    def __len__(self):
        if self.drop_last:
            return sum(1 for b in self.batches if len(b)==self.batch_size_days)
        return len(self.batches)

def MeanAbsCorr(corr):
    mat_all = np.abs(corr.values)   # 先取绝对值
    n_all   = mat_all.shape[0]
    mask_all = ~np.isnan(mat_all)
    diag_all = np.eye(n_all, dtype=bool)
    off_mask_all = mask_all & ~diag_all
    sum_off_all   = np.nansum(mat_all[off_mask_all])
    count_off_all = off_mask_all.sum()
    overall_offdiag_mean = sum_off_all / count_off_all
    return overall_offdiag_mean

def compute_output_dim(ratio: float,
                       base_dim: int = 128,
                       decay: float = 0.3,
                       min_dim: int = 64,
                       max_dim: int = 256,
                       step: int = 8) -> int:
    raw = base_dim * np.exp(-decay * (ratio - 1))
    clamped = float(np.clip(raw, min_dim, max_dim))
    aligned = int(round(clamped / step) * step)
    aligned = max(aligned, min_dim)  # 确保不小于 min_dim
    aligned = min(aligned, max_dim)  # 确保不大于
    return aligned

def run_one_season(season, merged_df, faclist, ts_dict, corr, cfg, gpu_id):
    """一个季度：n_folds 折训练 & train/test 特征输出"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    torch.set_num_threads(cfg.get('num_threads', 10))
    
    # 只聚当前 merged_df 中存在的因子
    valid_factors = [f for f in corr.index if f in merged_df.columns]
    corr = corr.loc[valid_factors, valid_factors]

    clusters = cluster_corr_constrained(
        corr,
        k=cfg['cluster']['k'],
        threshold=cfg['cluster']['threshold'],
        random_state=cfg['cluster']['random_state']
    )
    
    all_mean_corr = MeanAbsCorr(corr)
    # 划分 folds + test
    folds = ts_dict['folds'] 
    all_train = ts_dict['all_train']
    test_dates = ts_dict['test']  
    for cid, factors in clusters.items():
        # 1) 在每个 fold 上训练，并对该 fold 的 train & val 输出特征
        cluster_mean_corr = MeanAbsCorr(corr.loc[factors, factors])
        ratio = cluster_mean_corr/all_mean_corr
        output_dim = compute_output_dim(ratio = ratio)
        print(season, f"Cluster {cid} - Ratio: {ratio:.4f}, Output Dim: {output_dim}")
        for fold_idx, (train_dates, val_dates) in enumerate(folds):
            df_tr = merged_df.loc[merged_df.index.get_level_values('date').isin(train_dates)]
            df_val = merged_df.loc[merged_df.index.get_level_values('date').isin(val_dates)]
            X_tr, y_tr = df_tr[factors].values, df_tr['ret'].values
            X_val, y_val = df_val[factors].values, df_val['ret'].values
            save_dir = os.path.join(cfg['output']['model_dir'], season, f"cluster_{cid}", f"fold{fold_idx}")
            os.makedirs(save_dir, exist_ok=True)
            # --- 准备训练集 DataLoader（按天批） ---
            ds_tr = TensorDateDataset(
                X_tr, y_tr,
                df_tr.index.get_level_values('date').tolist()
            )
            sampler = DayBatchSampler(
                date_index=df_tr.index.get_level_values('date').tolist(),
                batch_size_days=cfg['mlp']['batch_size'],
                drop_last=False,
                seed=cfg.get('seed', 42)
            )
            train_loader = DataLoader(
                ds_tr,
                batch_sampler=sampler,
                collate_fn=collate_fn,
                num_workers=cfg['mlp'].get('num_workers', 4),
                pin_memory=True
            )

            # --- 准备验证集 DataLoader（同样按天批，或简单按样本批都行）---
            ds_val = TensorDateDataset(
                X_val, y_val,
                df_val.index.get_level_values('date').tolist()
            )
            val_sampler = DayBatchSampler(
                date_index=df_val.index.get_level_values('date').tolist(),
                batch_size_days=cfg['mlp']['batch_size'],
                drop_last=False,
                seed=cfg.get('seed', 42)
            )
            val_loader = DataLoader(
                ds_val,
                batch_sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=0,
                pin_memory=True
            )

            model = ClusterLitModule.train_model(
                train_loader=train_loader,
                val_loader=val_loader,
                input_dim=len(factors),
                output_dim=output_dim,
                lr=cfg['mlp']['lr'],
                dropout_rate=cfg['mlp'].get('dropout_rate', 0.0),
                weight_decay=cfg['mlp']['weight_decay'],
                w_corr=cfg['mlp']['w_corr'],
                threshold=cfg['mlp']['threshold'],
                decay_ratio=cfg['mlp']['decay_ratio'],
                max_epochs=cfg['mlp']['max_epochs'],
                batch_size=cfg['mlp']['batch_size'],  # 这里其实没被用到，只做接口兼容
                patience=cfg['mlp']['patience'],
                save_dir=save_dir
            )
            df_tr_fold = merged_df.loc[
            merged_df.index.get_level_values('date').isin(train_dates)
            ]
            pred_tr = model.predict_model(
                df_tr_fold[factors].values,
                batch_size=cfg['mlp']['batch_size']
            )
            mi_tr = pd.MultiIndex.from_arrays([
                df_tr_fold.index.get_level_values('date'),
                df_tr_fold.index.get_level_values('Code')
            ], names=['date','Code'])
            df_tr_feat = pd.DataFrame(
                pred_tr, index=mi_tr,
                columns=[f"mlp_{season}_c{cid}_f{fold_idx}_train_{i}"
                        for i in range(pred_tr.shape[1])]
            )
            out_tr = os.path.join(
                cfg['output']['feature_dir'],
                f"{season}_c{cid}_fold{fold_idx}_train.fea"
            )
            os.makedirs(os.path.dirname(out_tr), exist_ok=True)
            df_tr_feat.reset_index().to_feather(out_tr)
            '''
            # ——— 折内 验证集 特征输出 ———
            df_val_fold = merged_df.loc[
                merged_df.index.get_level_values('date').isin(val_dates)
            ]
            pred_val = model.predict_model(
                df_val_fold[factors].values,
                batch_size=cfg['mlp']['batch_size']
            )
            mi_val = pd.MultiIndex.from_arrays([
                df_val_fold.index.get_level_values('date'),
                df_val_fold.index.get_level_values('Code')
            ], names=['date','Code'])
            df_val_feat = pd.DataFrame(
                pred_val, index=mi_val,
                columns=[f"mlp_{season}_c{cid}_f{fold_idx}_val_{i}"
                        for i in range(pred_val.shape[1])]
            )
            out_val = os.path.join(
                cfg['output']['feature_dir'],
                f"{season}_c{cid}_fold{fold_idx}_val.fea"
            )
            df_val_feat.reset_index().to_feather(out_val)
            '''
            df_all = merged_df.loc[merged_df.index.get_level_values('date').isin(all_train)]
            X_all = df_all[factors].values
            pred_all = model.predict_model(X_all, batch_size=cfg['mlp']['batch_size'])

            feat_cols_all = [
                f"mlp_{season}_c{cid}_fold{fold_idx}_{i}" for i in range(pred_all.shape[1])
            ]
            mi_all = pd.MultiIndex.from_arrays([
                df_all.index.get_level_values('date'),
                df_all.index.get_level_values('Code')
            ], names=['date','Code'])
            df_all_feat = pd.DataFrame(pred_all, index=mi_all, columns=feat_cols_all)
            out_tr = os.path.join(cfg['output']['feature_dir'], f"{season}_c{cid}_fold{fold_idx}_train.fea")
            os.makedirs(os.path.dirname(out_tr), exist_ok=True)
            df_all_feat.reset_index().to_feather(out_tr)
            # ——— 折内 Test 特征输出 ———
            df_te = merged_df.loc[merged_df.index.get_level_values('date').isin(test_dates)]
            pred_te = model.predict_model(
                df_te[factors].values,
                batch_size=cfg['mlp']['batch_size']
            )  # (n_samples, output_dim)
            feat_cols_te = [
                f"mlp_{season}_c{cid}_fold{fold_idx}_test_{i}"
                for i in range(pred_te.shape[1])
            ]
            mi_te = pd.MultiIndex.from_arrays([
                df_te.index.get_level_values('date'),
                df_te.index.get_level_values('Code')
            ], names=['date','Code'])
            df_te_feat = pd.DataFrame(pred_te, index=mi_te, columns=feat_cols_te)
            out_te = os.path.join(cfg['output']['feature_dir'], f"{season}_c{cid}_fold{fold_idx}_test.fea")
            df_te_feat.reset_index().to_feather(out_te)
            print(f"[Season {season}][Cluster {cid}][Fold {fold_idx}] Saved train/test features → {out_tr}, {out_te}")


def main(config_path='/home/user92/model_train/NN_FeatureEngineering/config.json'):
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    with open(cfg["data"]["factor_list_path"]) as f:
        factor_list = json.load(f)

    loader = Data_Loader(
        data_path=cfg['data']['data_path'],
        fac_name=cfg['data']['fac_name'],
        fac_path=cfg['data']['fac_path'],
        corr_name=cfg['data']['corr_name'],
        ret_name=cfg['data']['ret_name'],
        liquid_name=cfg['data']['liquid_name']
    )
    loader.load_full_data()

    # 只一次 TimeSplit，供聚类 & 后续折训练使用
    ts_dict = {}
    avg_Corr = {}
    corr_wide = loader.load_Corr_data()
    dates = loader.fac_df.index.get_level_values('date').unique().tolist()
    for season in cfg['seasons']:
        ts = TimeSplit(
            season=season,
            date_list=dates,
            gap_days=cfg['timesplit']['gap_days'],
            n_folds=cfg['timesplit']['n_folds'],
            mode=cfg['timesplit']['mode']
        )
        folds, all_train, test = ts.get_split()
        ts_dict[season] = {}
        ts_dict[season]['folds'] = folds
        ts_dict[season]['all_train'] = all_train
        ts_dict[season]['test'] = test
        avg_corr = seasonal_mean_corr_matrix(corr_wide, ts_dict[season]['all_train'])
        avg_Corr[season] = avg_corr
    del corr_wide
    gc.collect()

    # 并行执行
    procs = []
    gpu_ids = list(range(8))[::-1]
    os.makedirs(cfg['output']['feature_dir'], exist_ok=True)
    os.makedirs(cfg['output']['model_dir'], exist_ok=True)
    for i, season in enumerate(cfg['seasons']):
        merged_df, faclist = loader.get_dataset(factor_list[season], season)
        # 假设 merged_df 的索引有 level 'date'，且包含一列 'ret'
        merged_df['ret'] = (merged_df
            .groupby(level='date')['ret']
            .transform(lambda x: (x - x.mean()) / x.std()))

        while len(procs) >= MAX_WORKERS:
            procs.pop(0).join()
        p = Process(
            target=run_one_season,
            args=(season, merged_df, faclist, ts_dict[season], avg_Corr[season], cfg, gpu_ids[i])
        )
        p.start()
        procs.append(p)
    del loader, merged_df
    for p in procs:
        p.join()

if __name__ == '__main__':
    main()
