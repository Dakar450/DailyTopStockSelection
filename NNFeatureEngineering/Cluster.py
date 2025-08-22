from typing import Dict, List
from k_means_constrained import KMeansConstrained
import pandas as pd
import numpy as np

def seasonal_mean_corr_matrix(
    corr_wide: pd.DataFrame,
    all_train: list[pd.Timestamp]
    ) -> pd.DataFrame:
    """
    对指定季度，使用 TimeSplit 生成的 all_train 窗口，计算该窗口内
    所有日度 m×m 相关矩阵的平均矩阵。
    
    corr_wide: MultiIndex DataFrame，index=(date, factor_i)，columns=factor_j
    """
    #    第一级 level=0 是 date
    mask = corr_wide.index.get_level_values(0).isin(all_train)
    df_train = corr_wide.loc[mask]

    # 3) 按第二级 factor_i 分组，对所有列（factor_j）取均值
    #    这一步就把每个 (i,j) 对的所有日度 corr 平均掉了
    avg_corr = df_train.groupby(level=1).mean()

    # 4) 返回一个 m×m 矩阵，index=factor_i, columns=factor_j
    return avg_corr

def cluster_corr_constrained(
    avg_corr: pd.DataFrame,
    k: int,
    threshold: float = 0.98,
    random_state: int = 42
    ) -> Dict[int, List[str]]:
    """
    1) 对 avg_corr（m×m 对称相关矩阵）做贪心去冗余：
       只要有任意一对因子 |corr_ij| > threshold，就删掉与超过阈值
       因子对数量最多的那个因子（行/列），直到不再有冲突对；
    2) 对剩余矩阵中的 NaN，用该因子（行）的 mean(corr) 填充，
       然后对称化并把对角线设为 1.0；
    3) 构造距离特征向量 X_i：X[i] = 1 − |corr_i*|（每行的距离向量）；
    4) 用 k_means_constrained.KMeansConstrained，强制每簇大小在
       [⌊m'/k⌋,⌈m'/k⌉] 之间，聚成 k 个簇；
    5) 返回 {cluster_id: [因子列表]}。
    """
    # 1) 深拷贝 & 贪心删除高相关因子
    df = avg_corr.copy()
    while True:
        mtx = df.abs().copy()
        np.fill_diagonal(mtx.values, 0.0)
        conflict = mtx > threshold
        if not conflict.values.any():
            break
        counts = conflict.sum(axis=1)
        drop = counts.idxmax()
        df = df.drop(index=drop, columns=drop)

    # 2) 填充 NaN：用行均值，然后对称化
    row_means = df.mean(axis=1, skipna=True)
    # fill row-wise
    df = df.apply(lambda row: row.fillna(row_means[row.name]), axis=1)
    # ensure symmetry
    df = (df + df.T) / 2.0
    np.fill_diagonal(df.values, 1.0)

    # 3) 构造距离特征：d_ij = 1 - |corr_ij|
    X = 1.0 - np.abs(df.values)
    # clean
    X = np.nan_to_num(X, nan=1.0, posinf=1.0, neginf=1.0)
    if k <= 1:
        return {0: list(df.index)}

    # 4) 容量约束 KMeans
    m_prime = X.shape[0]
    target_size = m_prime / k
    size_min = int(target_size * 0.9)
    size_max = int(target_size * 1.1)

    kmc = KMeansConstrained(
        n_clusters=k,
        size_min=size_min,
        size_max=size_max,
        random_state=random_state
    )
    labels = kmc.fit_predict(X)

    # 5) 收集簇成员
    clusters: Dict[int, List[str]] = {}
    for lbl, factor in zip(labels, df.index):
        clusters.setdefault(int(lbl), []).append(factor)
    cluster_items = list(clusters.items())
    clusters = {new_id: item[1] for new_id, item in enumerate(cluster_items)}

    return clusters
