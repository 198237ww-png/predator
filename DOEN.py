import torch
import torch.nn as nn
import torch.nn.functional as F


def cos_simi(src_feat, tgt_feat):
    """
    src: (B, C, N)
    tgt: (B, C, M)
    return: (B, N, M)
    """
    src_norm = F.normalize(src_feat, dim=1)
    tgt_norm = F.normalize(tgt_feat, dim=1)
    return torch.matmul(src_norm.transpose(2, 1), tgt_norm)


class DOEN(nn.Module):
    """
    Plug-and-play DOEN for Predator / general point cloud networks
    """

    def __init__(self, emb_dims=256):
        super(DOEN, self).__init__()

        # 点重要性评分（attention-like）
        self.score_mlp = nn.Sequential(
            nn.Conv1d(emb_dims, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 1, 1)
        )

        # overlap预测（不依赖点数！）
        self.mask_mlp = nn.Sequential(
            nn.Conv1d(emb_dims * 2, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 1, 1)
        )

    def forward(self, src_feat, tgt_feat):
        """
        输入:
            src_feat: (B, C, N)
            tgt_feat: (B, C, M)

        输出:
            src_overlap: (B, N)
            tgt_overlap: (B, M)
        """

        # ===== 1. 计算相似度 =====
        simi = cos_simi(src_feat, tgt_feat)  # (B, N, M)
        simi_t = simi.transpose(1, 2)        # (B, M, N)

        # ===== 2. 点重要性评分 =====
        src_score = self.score_mlp(src_feat)  # (B,1,N)
        tgt_score = self.score_mlp(tgt_feat)  # (B,1,M)

        src_score = torch.softmax(src_score, dim=2)
        tgt_score = torch.softmax(tgt_score, dim=2)

        # ===== 3. cross attention聚合 =====
        src_context = torch.matmul(simi, tgt_feat.transpose(2, 1))  # (B,N,C)
        tgt_context = torch.matmul(simi_t, src_feat.transpose(2, 1))  # (B,M,C)

        src_context = src_context.transpose(2, 1)  # (B,C,N)
        tgt_context = tgt_context.transpose(2, 1)  # (B,C,M)

        # ===== 4. 拼接特征 =====
        src_fuse = torch.cat([src_feat, src_context], dim=1)
        tgt_fuse = torch.cat([tgt_feat, tgt_context], dim=1)

        # ===== 5. overlap预测 =====
        src_overlap = self.mask_mlp(src_fuse).squeeze(1)  # (B,N)
        tgt_overlap = self.mask_mlp(tgt_fuse).squeeze(1)  # (B,M)

        return src_overlap, tgt_overlap