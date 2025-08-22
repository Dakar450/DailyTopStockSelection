import os
import torch
import torch.nn as nn


def get_loss_fn(w_corr: float = 0.2):
    def wpcc(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        batch_size, out_dim = preds.shape
        _, argsort = torch.sort(preds, descending=True, dim=0)
        # 2) 构造几何权重向量并扩展
        weight_new = torch.tensor(
            [0.5 ** ((i - 1) / (batch_size - 1)) for i in range(1, batch_size + 1)],
            device=preds.device
        ).unsqueeze(1)                  # (batch_size, 1)
        weight_new = weight_new.expand(-1, out_dim)  # (batch_size, out_dim)
        # 3) 用 gather 按列取值，避免高级索引赋值错误
        weight = weight_new.gather(0, argsort)       # (batch_size, out_dim)
        # 4) 后续按原逻辑计算加权协方差 & 标准差
        w_sum = weight.sum(dim=0)
        wcov = (preds * y * weight).sum(dim=0) / w_sum - \
            ((preds * weight).sum(dim=0) / w_sum) * ((y * weight).sum(dim=0) / w_sum)
        pred_std = torch.sqrt(((preds - preds.mean(dim=0))**2 * weight).sum(dim=0) / w_sum)
        y_std    = torch.sqrt(((y     - y.mean(dim=0))**2 * weight).sum(dim=0) / w_sum)
        return -(wcov / (pred_std * y_std)).mean()

    def corr_penalty(preds: torch.Tensor) -> torch.Tensor:
        mat = torch.triu(torch.corrcoef(preds.t()), diagonal=1)
        n = mat.shape[0]
        n_elements = n * (n - 1) / 2
        mat = mat.pow(2)
        return torch.sqrt(mat.sum() / n_elements)

    def combined(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = wpcc(preds, y)
        if w_corr > 0:
            loss = loss + w_corr * corr_penalty(preds)
        return loss

    return combined
