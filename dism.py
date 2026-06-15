"""
   DISM 核心是动态内点选择 + 加权 SVD 迭代求解，解决点云配准中误匹配导致的位姿精度低问题；
通过 “置信度 + 几何距离 + 旋转稳定性” 三维权重，逐步提纯内点，提升位姿求解的鲁棒性；
最终输出配准所需的 4×4 变换矩阵和内点比例，兼顾位姿精度与质量评估。
   """
import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_svd(P, Q, w):
    """
    Weighted SVD rigid alignment
    P, Q: [M, 3]
    w:    [M]
    """
    w = w / (w.sum() + 1e-8)
    P_mean = (P * w[:, None]).sum(0)
    Q_mean = (Q * w[:, None]).sum(0)

    P_centered = P - P_mean
    Q_centered = Q - Q_mean

    H = (P_centered * w[:, None]).T @ Q_centered
    U, _, Vt = torch.linalg.svd(H)
    R = Vt.T @ U.T

    if torch.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T

    t = Q_mean - R @ P_mean
    return R, t


def rotation_error(R1, R2):
    """
    geodesic distance between two rotations
    """
    R = R1.T @ R2
    trace = torch.clamp((torch.trace(R) - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(trace)


class DISM(nn.Module):
    """
    Dynamic Inlier Selection Module (Predator-compatible)
    """
    def __init__(self, max_iter=5, eps=0.1, mutual=True):
        super().__init__()
        self.max_iter = max_iter
        self.eps = eps
        self.mutual = mutual

    @torch.no_grad()
    def forward(
        self,
        src_pcd, tgt_pcd,
        src_feats, tgt_feats,
        src_scores, tgt_scores
    ):
        """
        Inputs from Predator test pipeline

        src_pcd, tgt_pcd : [Ns/Nt, 3]
        src_feats, tgt_feats : [Ns/Nt, C]
        src_scores, tgt_scores : [Ns/Nt]

        Return:
            T_est : [4, 4]
            inlier_ratio : float
        """

        # ---------- build correspondences ----------
        # feature similarity
        sim = torch.matmul(src_feats, tgt_feats.t())  # [Ns, Nt]

        if self.mutual:
            src_idx = sim.argmax(dim=1)
            tgt_idx = sim.argmax(dim=0)
            mutual_mask = torch.arange(src_idx.size(0), device=src_idx.device) == tgt_idx[src_idx]
            src_ids = torch.where(mutual_mask)[0]
            tgt_ids = src_idx[src_ids]
        else:
            src_ids = torch.arange(sim.size(0), device=sim.device)
            tgt_ids = sim.argmax(dim=1)

        if src_ids.numel() < 3:
            return torch.eye(4).cpu().numpy(), 0.0

        P = src_pcd[src_ids]
        Q = tgt_pcd[tgt_ids]

        conf = src_scores[src_ids] * tgt_scores[tgt_ids]

        # ---------- DISM core ----------
        w, R, t = self._dism_core(P, Q, conf)

        # ---------- build transform ----------
        T = torch.eye(4, device=R.device)
        T[:3, :3] = R
        T[:3, 3] = t

        inlier_ratio = (w > 0.1).float().mean().item()

        return T.cpu().numpy(), inlier_ratio

    # ================= core =================
    def _dism_core(self, P, Q, conf):
        w = conf / (conf.max() + 1e-8)

        R, t = weighted_svd(P, Q, w)
        R_prev = R.clone()

        for k in range(1, self.max_iter + 1):
            P_trans = (R @ P.T).T + t
            res = torch.norm(P_trans - Q, dim=1)

            geo_w = torch.clamp(1 - (res / self.eps) ** 2, min=0.0)

            theta = rotation_error(R_prev, R)
            alpha = 2 * k / (self.max_iter * (self.max_iter + 1))
            hist_w = torch.exp(-alpha * theta)

            w = conf * geo_w * hist_w
            w = w / (w.max() + 1e-8)

            R_prev = R
            R, t = weighted_svd(P, Q, w)

        return w, R, t
