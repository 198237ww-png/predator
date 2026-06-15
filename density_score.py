"""
   模块核心是 **“局部几何稳定性 + 全局密度” 双维度评分 **，为粗配准点生成 (0,1) 置信度；
局部评分基于 kNN 的距离 / 法向方差，反映单点匹配可靠性；全局因子弱调制，适配不同密度的点云场景；
最终输出的置信度可用于过滤低质量点，提升点云配准的精度和鲁棒性。
   """

import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.utils import square_distance


class DensityScoreModulePP(nn.Module):
    """
    Geometry-aware density confidence module for Predator
    输出：每个 coarse point 的 confidence ∈ (0,1)
    """

    def __init__(self, k=16, hidden_dim=64):
        super().__init__()
        self.k = k

        # -------- local geometry encoder --------
        self.local_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),   # [radius, radius_var, normal_var]
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        # -------- global density modulator (weak) --------
        self.global_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    @torch.no_grad()
    def estimate_normals(self, coord, knn_idx):
        """
        PCA-based normal estimation
        """
        N = coord.shape[0]
        normals = []

        for i in range(N):
            neighbors = coord[knn_idx[i]]  # (k, 3)
            neighbors = neighbors - neighbors.mean(dim=0, keepdim=True)
            cov = neighbors.t() @ neighbors / self.k
            _, _, v = torch.svd(cov)
            normals.append(v[:, -1])

        return torch.stack(normals, dim=0)  # (N, 3)

    def forward(self, coord):
        """
        Args:
            coord: (N, 3) coarse-level point coordinates
        Returns:
            confidence: (N, 1)
        """
        N = coord.shape[0]

        # -------- kNN geometry --------
        dist = square_distance(coord.unsqueeze(0), coord.unsqueeze(0)).squeeze(0)
        knn_dist, knn_idx = torch.topk(dist, k=self.k, largest=False)

        radius = knn_dist[:, -1]                     # (N,)
        radius_var = knn_dist.var(dim=1)             # (N,)

        # -------- normal variance --------
        normals = self.estimate_normals(coord, knn_idx)
        neighbor_normals = normals[knn_idx]          # (N, k, 3)
        normal_var = neighbor_normals.var(dim=1).sum(dim=1)  # (N,)

        # -------- local geometry feature --------
        local_feat = torch.stack(
            [radius, radius_var, normal_var],
            dim=1
        )  # (N, 3)

        local_score = self.local_mlp(local_feat)  # (N, 1)

        # -------- global density (weak modulation) --------
        global_density = (1.0 / (radius.mean() + 1e-6)).view(1, 1)
        global_gate = self.global_mlp(global_density)  # (1, 1)

        # -------- final confidence --------
        confidence = local_score * (0.5 + 0.5 * global_gate)

        return confidence
