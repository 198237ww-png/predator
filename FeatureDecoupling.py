"""
 减少特征冗余

强化局部结构信息

提升点匹配的判别能力
 """

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDecoupling(nn.Module):
    """
    Intra-domain Feature Decoupling (as in MCI-Net)
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        """
        x: [B, C, N]
        """
        # 1. Global feature (C_g)
        # [B, C, 1]
        Cg = x.mean(dim=2, keepdim=True)

        # 2. Dot product <C_i, C_g>
        # [B, 1, N]
        dot = (x * Cg).sum(dim=1, keepdim=True)

        # 3. ||C_g||^2
        # [B, 1, 1]
        norm_sq = (Cg * Cg).sum(dim=1, keepdim=True) + self.eps

        # 4. Projection
        # [B, C, N]
        C_proj = dot / norm_sq * Cg

        # 5. Residual
        C_res = x - C_proj

        # 6. Final decoupled feature
        # (论文是 concat(res, global)，Predator 中更稳的是加法或 concat+1x1)
        F_out = C_res + Cg  # broadcast on N

        return F_out, C_proj, C_res
