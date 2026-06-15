
import torch
import torch.nn as nn
import torch.nn.functional as F

# ===================== GNAM =====================
class GraphNeighborhoodAggregationModule(nn.Module):
    def __init__(self, in_channels, k=16):
        super().__init__()
        self.k = k
        self.pred_layer = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, 1),
            nn.Tanh()
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, 1)
        )
        self.gcn_conv = nn.Linear(in_channels, in_channels)

    def global_graph_construction(self, feat):
        B, N, C = feat.shape
        w_l = self.pred_layer(feat).squeeze(-1)
        A = torch.bmm(w_l.unsqueeze(-1), w_l.unsqueeze(1))
        I = torch.eye(N, device=feat.device)[None]
        A_tilde = A + I
        D_tilde = A_tilde.sum(-1)
        D_inv_sqrt = torch.diag_embed(D_tilde.pow(-0.5))
        L = D_inv_sqrt @ A_tilde @ D_inv_sqrt
        return L

    def adaptive_neighborhood_aggregation(self, feat, L):
        B, N, C = feat.shape
        feat_gcn = self.gcn_conv(L @ feat)
        dist = torch.cdist(feat_gcn, feat_gcn)
        _, knn_idx = dist.topk(k=self.k, dim=-1, largest=False)
        B_idx = torch.arange(B, device=feat.device)[:,None,None]
        neighbor_feat = feat_gcn[B_idx, knn_idx]
        center_feat = feat_gcn.unsqueeze(2).repeat(1,1,self.k,1)
        edge_feat = torch.cat([center_feat, center_feat - neighbor_feat], -1)
        attn = F.softmax(self.attn_mlp(edge_feat).squeeze(-1), -1)
        agg_feat = (attn.unsqueeze(-1) * neighbor_feat).sum(2)
        return agg_feat

    def forward(self, feat_F):
        L = self.global_graph_construction(feat_F)
        return self.adaptive_neighborhood_aggregation(feat_F, L)

# ===================== 域内特征解耦 =====================
class IntraDomainFeatureDecoupling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(channels, channels)
        self.fuse = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU()
        )
    def forward(self, x):
        g = x.mean(1, keepdim=True)
        proj = self.proj(x)
        res = x - proj
        out = self.fuse(torch.cat([res, g.repeat(1, x.shape[1], 1)], -1))
        return out
# -------------------------------------------------------------------------
# 1. 域内特征解耦（每个域单独解耦）
# -------------------------------------------------------------------------
class IntraDomainFeatureDecoupling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.fuse = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU()
        )

    def forward(self, x):
        # x: [B, N, dim]
        B, N, dim = x.shape
        global_feat = x.mean(dim=1, keepdim=True)                  # [B,1,dim]
        proj_feat = self.proj(x)                                   # 全局对齐分量
        res_feat = x - proj_feat                                   # 局部残差分量
        concat = torch.cat([res_feat, global_feat.repeat(1,N,1)], -1)
        return self.fuse(concat)

# -------------------------------------------------------------------------
# 2. 单支跨域交叉注意力（给ICI用的基础单元）
# -------------------------------------------------------------------------
class CrossDomainAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.lambda_param = nn.Parameter(torch.tensor(0.0))

    def forward(self, main_feat, aux1_feat, aux2_feat):
        # main_feat: 主域 [B,N,dim]
        # aux1/aux2: 两个辅助域 [B,N,dim]
        q = self.q(main_feat)
        k = self.k(torch.cat([aux1_feat, aux2_feat], dim=1))
        v = self.v(torch.cat([aux1_feat, aux2_feat], dim=1))

        attn = torch.softmax(q @ k.transpose(-2,-1) / (q.shape[-1]**0.5), dim=-1)
        out = attn @ v
        return main_feat + self.lambda_param * out


class PCIM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 三个域各自的解耦
        self.decouple_C = IntraDomainFeatureDecoupling(dim)
        self.decouple_F = IntraDomainFeatureDecoupling(dim)
        self.decouple_G = IntraDomainFeatureDecoupling(dim)

        # 三个并行跨域注意力分支
        self.branch_C = CrossDomainAttention(dim)  # 主：C，辅：F+G
        self.branch_F = CrossDomainAttention(dim)  # 主：F，辅：C+G
        self.branch_G = CrossDomainAttention(dim)  # 主：G，辅：C+F

    def forward(self, F_C, F_F, F_G):
        # 输入：三个域特征 [B,N,dim]
        # 1. 域内解耦
        C_de = self.decouple_C(F_C)
        F_de = self.decouple_F(F_F)
        G_de = self.decouple_G(F_G)

        # 2. 三分支并行域间交叉注意力（论文核心！）
        feat_C = self.branch_C(C_de, F_de, G_de)
        feat_F = self.branch_F(F_de, C_de, G_de)
        feat_G = self.branch_G(G_de, C_de, F_de)

        # 3. 通道拼接（论文最终输出）
        out = torch.cat([feat_C, feat_F, feat_G], dim=-1)  # [B,N,3*dim]
        return out