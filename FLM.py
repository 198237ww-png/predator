import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureInteractionModule(nn.Module):
    def __init__(self, d_in, mlp_hidden=64):
        super().__init__()
        self.d_in = d_in

        self.global_mlp = nn.Sequential(
            nn.Linear(2 * d_in, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, d_in)
        )

        self.alpha = nn.Parameter(torch.zeros(d_in))
        self.beta = nn.Parameter(torch.zeros(d_in))

    def forward(self, F_p, F_q):
        B, M, d = F_p.shape
        _, N, _ = F_q.shape

        # 低 overlap / 空点云：直接跳过
        if M == 0 or N == 0:
            return F_p, F_q

        def global_feat(feat):
            feat_t = feat.transpose(1, 2)  # (B, d, K)
            f_max = F.max_pool1d(feat_t, feat_t.shape[-1]).squeeze(-1)
            f_avg = F.avg_pool1d(feat_t, feat_t.shape[-1]).squeeze(-1)
            return self.global_mlp(torch.cat([f_max, f_avg], dim=-1))

        f_p = global_feat(F_p)
        f_q = global_feat(F_q)

        gate = F.cosine_similarity(f_p, f_q, dim=-1).clamp(min=0).view(B, 1, 1)

        cross = gate * torch.bmm(
            f_p.unsqueeze(2),  # (B, d, 1)
            f_q.unsqueeze(1)   # (B, 1, d)
        )

        F_p_emb = torch.bmm(F_p, cross)
        F_q_emb = torch.bmm(F_q, cross.transpose(1, 2))

        # ✅ 维度不变
        F_p_out = F_p + F_p_emb * self.alpha.view(1,1,-1)
        F_q_out = F_q + F_q_emb * self.beta.view(1,1,-1)

        return F_p_out, F_q_out
