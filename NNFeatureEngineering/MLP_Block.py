# MLP_Block.py
import os
import torch
import torch.nn as nn
import numpy as np
from scipy.stats import ttest_1samp
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from CustomLoss import get_loss_fn
from typing import List, Union, Optional
from pytorch_lightning.callbacks import Callback

class PrintValLossCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        val = trainer.callback_metrics.get('val_loss')
        epoch = trainer.current_epoch
        if val is not None:
            print(f"[Epoch {epoch:03d}] val_loss = {val:.6f}")


class RollbackOnDrop(Callback):
    """若监控指标显著恶化（p < threshold_p），则回滚到最优 checkpoint。"""
    def __init__(self,
                 monitor: str = 'val_loss',
                 threshold_p: float = 0.05,
                 window: int = None,
                 mode: str = 'min'):
        super().__init__()
        self.monitor     = monitor
        self.threshold_p = threshold_p
        self.window      = window
        self.mode        = mode
        self.best        = float('inf') if mode == 'min' else -float('inf')
        self.history     = []

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        val = metrics.get(self.monitor)
        if val is None:
            return
        current = val.item()
        self.history.append(current)

        # 改善则更新 best
        improved = (current < self.best) if self.mode == 'min' else (current > self.best)
        if improved:
            self.best = current
            return

        # 取差值样本
        samples = self.history if self.window is None else self.history[-self.window:]
        diffs = (np.array(samples) - self.best) if self.mode == 'min' else (self.best - np.array(samples))
        if len(diffs) < 2:
            return

        # 单样本 t 检验：H0 mean(diffs)=0 vs H1 mean(diffs)>0
        t_stat, p_two = ttest_1samp(diffs, 0.0)
        p_one = p_two / 2 if t_stat > 0 else 1.0

        if p_one < self.threshold_p:
            ckpt_cb = next(cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint))
            path = ckpt_cb.best_model_path
            if path and os.path.exists(path):
                state = torch.load(path, map_location=pl_module.device)
                pl_module.load_state_dict(state['state_dict'])
                trainer.logger.log_metrics({f'{self.monitor}_rolled_back_p': p_one})
                print(f"[RollbackOnDrop] rollback to {path} (p-value={p_one:.4f})")


class LRDecayOnNoImprove(Callback):
    """若本轮 val_loss >= 上轮，则按 decay_ratio 衰减学习率。"""
    def __init__(self,
                 monitor: str = 'val_loss',
                 decay_ratio: float = 0.8):
        super().__init__()
        self.monitor     = monitor
        self.decay_ratio = decay_ratio
        self.prev_loss   = None

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        val = metrics.get(self.monitor)
        if val is None:
            return
        current = val.item()
        if self.prev_loss is not None and current >= self.prev_loss:
            opt = trainer.optimizers[0]
            for pg in opt.param_groups:
                pg['lr'] *= self.decay_ratio
            trainer.logger.log_metrics({'lr_after_decay': opt.param_groups[0]['lr']})
            print(f"[LRDecayOnNoImprove] lr decayed to {opt.param_groups[0]['lr']:.6f}")
        self.prev_loss = current
        
# 轻量残差块
class Residual(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, p: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(p) if p > 0 else nn.Identity(),
            nn.Linear(dim * expansion, dim),
        )
    def forward(self, x):
        return x + self.net(x)


class ClusterLitModule(LightningModule):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        lr: float,
        dropout_rate: float,
        weight_decay: float,
        w_corr: float,
        threshold: float,
        decay_ratio: float,
        patience: int,
        save_dir: str):
        super().__init__()
        self.save_hyperparameters(logger = False)
        
        # Simple Version
        '''
        hidden = 128  
        # 把第一层定义成 filter_layers（特征提取/降维）
        self.filter_layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LeakyReLU(),
        )

        # 输出层（head）
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(hidden, output_dim),
        )

        # 兼容：有些地方可能还用 self.layers 或 self.net
        self.layers = self.head
        self.net = nn.Sequential(self.filter_layers, self.head)
        '''
        # Clusters Version
        '''
        hidden = 128 
        # 1) filter_layers: input_dim → 256 → 128
        self.filter_layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128)
        )

        # 2) main layers: 128 → output_dim
        layers: List[nn.Module] = [nn.Tanh()]
        if self.hparams.dropout_rate > 0:
            layers.append(nn.Dropout(p=self.hparams.dropout_rate))
        layers.append(nn.Linear(128, self.hparams.output_dim))
        layers.append(nn.BatchNorm1d(self.hparams.output_dim))
        self.layers = nn.Sequential(*layers)
        '''
        # All Input Version
        hidden = 256  # 全因子输入 → 更宽的隐藏层

        # 1) filter_layers: input_dim → 512 → 256
        self.filter_layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden),
            nn.LayerNorm(hidden),
            Residual(hidden, expansion=2, p=self.hparams.dropout_rate),  # 轻量残差
        )

        # 2) main layers: 256 → output_dim
        layers: List[nn.Module] = [nn.GELU()]
        if self.hparams.dropout_rate > 0:
            layers.append(nn.Dropout(p=self.hparams.dropout_rate))
        layers.append(nn.Linear(hidden, self.hparams.output_dim))
        layers.append(nn.BatchNorm1d(self.hparams.output_dim))
        self.layers = nn.Sequential(*layers)

        
    def forward(self, x):
        x = self.filter_layers(x.float())
        return self.layers(x)

    def training_step(self, batch, batch_idx):
        """
        每个 batch 可能包含多天的数据。先按日期分割，
        对每一天分别计算 loss，再对这些 daily loss 求均值。
        """
        x, y, dates = batch
        preds = self(x)
        loss_fn = get_loss_fn(self.hparams.w_corr)

        # 去重保持顺序
        unique_dates = []
        for d in dates:
            if d not in unique_dates:
                unique_dates.append(d)

        daily_losses = []
        for d in unique_dates:
            idxs = [i for i, dt in enumerate(dates) if dt == d]
            preds_d = preds[idxs]
            y_d = y[idxs]
            daily_losses.append(loss_fn(preds_d, y_d))
        loss = torch.stack(daily_losses).mean()
        batch_size = x.size(0)
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        与 training_step 相同，每天计算 loss 并求均值。
        """
        x, y, dates = batch
        preds = self(x)
        loss_fn = get_loss_fn(self.hparams.w_corr)

        unique_dates = []
        for d in dates:
            if d not in unique_dates:
                unique_dates.append(d)

        daily_losses = []
        for d in unique_dates:
            idxs = [i for i, dt in enumerate(dates) if dt == d]
            preds_d = preds[idxs]
            y_d = y[idxs]
            daily_losses.append(loss_fn(preds_d, y_d))
        loss = torch.stack(daily_losses).mean()
        batch_size = x.size(0)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self):
        # 只返回 optimizer，不使用 ReduceLROnPlateau
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        return optimizer

    def configure_callbacks(self):
        return [
            LearningRateMonitor(logging_interval='epoch'),
            ModelCheckpoint(
                monitor='val_loss', mode='min', save_top_k=1,
                dirpath=self.hparams.save_dir,
                filename='best-{epoch:02d}-{val_loss:.4f}'
            ),
            EarlyStopping(
                monitor='val_loss', mode='min', patience=self.hparams.patience
            ),
            RollbackOnDrop(
                monitor='val_loss', threshold_p=self.hparams.threshold,
                window=None, mode='min'
            ),
            LRDecayOnNoImprove(
                monitor='val_loss', decay_ratio=self.hparams.decay_ratio
            )
        ]

    @classmethod
    def train_model(
        cls,
        train_loader,
        val_loader,
        input_dim: int,
        output_dim: int,
        lr: float,
        dropout_rate: float,
        weight_decay: float,
        w_corr: float,
        threshold: float,
        decay_ratio: float,
        max_epochs: int,
        batch_size: int,
        patience: int,
        save_dir: str
    ):
        model = cls(
            input_dim=input_dim,
            output_dim=output_dim,
            lr=lr,
            dropout_rate=dropout_rate,
            weight_decay=weight_decay,
            w_corr=w_corr,
            threshold=threshold,
            decay_ratio=decay_ratio,
            patience=patience,
            save_dir=save_dir,
        )
        trainer = Trainer(
            max_epochs=max_epochs,
            accelerator='gpu',
            default_root_dir=save_dir,
            log_every_n_steps = 45,
            enable_progress_bar=False,
            callbacks=model.configure_callbacks(),
            deterministic=True
        )
        trainer.fit(model, train_loader, val_loader)
        return model

    @torch.no_grad()
    def predict_model(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        接受 numpy.ndarray 的 X (shape: [n_samples, input_dim])
        返回 numpy.ndarray 的 predictions (shape: [n_samples, output_dim])
        """
        # 1) 切换 eval 模式
        self.eval()
        # 2) 构造一个简单 DataLoader（只含 X）
        ds = TensorDataset(torch.from_numpy(X).float())
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        # 3) 逐 batch 收集 predictions
        all_preds = []
        for (xbatch,) in loader:
            xbatch = xbatch.to(self.device)
            preds = self(xbatch)
            all_preds.append(preds.cpu())
        # 4) 拼接并返回
        return torch.cat(all_preds, dim=0).numpy()
    

class SecondStageLitModule(LightningModule):
    """
    简化版二阶段MLP，网络更轻但保留Callback逻辑。
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        lr: float = 1e-3,
        w_corr: float = 0.0,
        dropout: float = 0.0,
        weight_decay: float = 0.0,
        decay_ratio: float = 0.8,
        patience: int = 5,
        save_dir: Optional[str] = None
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)
        layers = []
        in_feat = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_feat, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_feat = h
        layers.append(nn.Linear(in_feat, 1))
        self.model = nn.Sequential(*layers)
        self.loss_fn = get_loss_fn(self.hparams.w_corr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        preds = self(x)
        loss = self.loss_fn(preds, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        preds = self(x)
        loss = self.loss_fn(preds, y)
        self.log('val_loss', loss, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )

    def configure_callbacks(self):
        return [
            LearningRateMonitor(logging_interval='epoch'),
            ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1, dirpath=self.hparams.save_dir),
            EarlyStopping(monitor='val_loss', mode='min', patience=self.hparams.patience),
            RollbackOnDrop(monitor='val_loss', threshold_p=0.05, mode='min'),
            LRDecayOnNoImprove(monitor='val_loss', decay_ratio=self.hparams.decay_ratio),
            PrintValLossCallback()
        ]

    @classmethod
    def train_model(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        input_dim: int,
        hidden_dims: List[int],
        lr: float = 1e-3,
        w_corr: float = 0.0,
        dropout: float = 0.0,
        weight_decay: float = 0.0,
        max_epochs: int = 20,
        batch_size: int = 256,
        patience: int = 5,
        decay_ratio: float = 0.8,
        save_dir: Optional[str] = None
    ):
        ds_train = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
        ds_val   = TensorDataset(torch.from_numpy(X_val).float(),   torch.from_numpy(y_val).float())
        loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
        loader_val   = DataLoader(ds_val,   batch_size=batch_size)
        model = cls(input_dim, hidden_dims, lr, w_corr, dropout, weight_decay, decay_ratio, patience, save_dir)
        trainer = Trainer(max_epochs=max_epochs, callbacks=model.configure_callbacks(), default_root_dir=save_dir, enable_progress_bar=False)
        trainer.fit(model, loader_train, loader_val)
        return model

    @torch.no_grad()
    def predict_model(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        self.eval()
        ds = TensorDataset(torch.from_numpy(X).float())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        preds = [self(xb.to(self.device))[0].cpu() for xb, in loader]
        return torch.cat(preds, dim=0).numpy()
