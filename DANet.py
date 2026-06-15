import torch
import torch.nn as nn
import torch.nn.functional as F
def knn(x, k):
    # x: [B, 3, N] 点云坐标
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    # 数值钳位，防止浮点运算溢出导致的nan
    pairwise_distance = torch.clamp(pairwise_distance, min=-1e6, max=1e6)
    # 核心修复：取距离最小的k个近邻，原错误代码取了最远点
    idx = pairwise_distance.topk(k=k, dim=-1, largest=False)[1]
    return idx

def get_enhanced_neighbors(x, feature, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)

    # 邻域索引一次性计算，坐标和特征完全复用，消除冗余计算
    if idx is None:
        idx = knn(x, k=k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx.long() + idx_base.long()
    idx_flat = idx.view(-1)  # 索引仅展开1次，全程复用

    _, x_dims, _ = x.size()
    x_flat = x.transpose(2, 1).contiguous().view(batch_size * num_points, -1)
    neighbor_x = x_flat[idx_flat, :].view(batch_size, num_points, k, x_dims)
    x_center = x.transpose(2, 1).contiguous().view(batch_size, num_points, 1, x_dims).repeat(1, 1, k, 1)

    rel_x = neighbor_x - x_center  # 相对坐标
    dist = torch.norm(rel_x, dim=-1, keepdim=True)  # 欧氏距离

    dist_weight = torch.exp(-dist / torch.mean(dist, dim=-2, keepdim=True))

    neighbor_x_encoded = torch.cat((rel_x, x_center, dist), dim=3).permute(0, 3, 1, 2)


    dist_stat = torch.mean(dist, dim=-2, keepdim=True).squeeze(-1).permute(0, 2, 1)

    _, feat_dims, _ = feature.size()
    feat_flat = feature.transpose(2, 1).contiguous().view(batch_size * num_points, -1)
    neighbor_feat = feat_flat[idx_flat, :].view(batch_size, num_points, k, feat_dims)
    feat_center = feature.transpose(2, 1).contiguous().view(batch_size, num_points, 1, feat_dims).repeat(1, 1, k, 1)
    # 特征差分编码，同时融入距离软加权，强化近邻特征贡献
    neighbor_feat_encoded = torch.cat((neighbor_feat - feat_center, feat_center), dim=3)
    neighbor_feat_encoded = neighbor_feat_encoded * dist_weight  # 距离加权
    neighbor_feat_encoded = neighbor_feat_encoded.permute(0, 3, 1, 2)

    return neighbor_x_encoded, neighbor_feat_encoded, dist_stat
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        # 用Conv1d替代Linear，适配点云格式，无需频繁squeeze/unsqueeze
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.SiLU(),
            nn.Conv1d(channels // reduction, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, N] 原生点云格式，无需维度转换
        # 全局通道均值池化，生成全局通道描述符
        global_feat = x.mean(dim=-1, keepdim=True)
        scale = self.mlp(global_feat)
        return x * scale

class GeometricSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 输入通道：均值池化(1)+最大值池化(1)+几何距离统计(1) = 3通道
        self.mlp = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),  # 替换BatchNorm，适配小batch训练
            nn.SiLU(),
            nn.Conv1d(16, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, dist_stat=None):
        # x: [B, C, N] 输入特征
        # dist_stat: [B, 1, N] 几何距离统计量，核心几何先验
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 几何先验注入：拼接距离统计量，让注意力同时关注语义和几何合理性
        if dist_stat is not None:
            att_input = torch.cat([avg_out, max_out, dist_stat], dim=1)
        else:
            att_input = torch.cat([avg_out, max_out], dim=1)

        att_score = self.mlp(att_input)  # [B, 1, N] 空间注意力权重
        return x * att_score, att_score
class PnP3D_Global_Attention(nn.Module):
    def __init__(self, input_features_dim, gn_groups=8):
        super().__init__()
        self.gn_groups = gn_groups

        self.conv_mlp1 = nn.Conv2d(7, input_features_dim // 2, kernel_size=1)
        self.gn_mlp1 = nn.GroupNorm(self.gn_groups, input_features_dim // 2)

        # 语义特征编码头：输入维度匹配邻域特征拼接后的2*C维度
        self.conv_mlp2 = nn.Conv2d(input_features_dim * 2, input_features_dim // 2, kernel_size=1)
        self.gn_mlp2 = nn.GroupNorm(self.gn_groups, input_features_dim // 2)

        # 双分支降维投影，解耦通道和空间注意力
        self.conv_down1 = nn.Conv1d(input_features_dim, input_features_dim // 8, kernel_size=1, bias=False)
        self.conv_down2 = nn.Conv1d(input_features_dim, input_features_dim // 8, kernel_size=1, bias=False)

        # 双分支注意力模块
        self.channel_att = ChannelAttention(input_features_dim // 8)
        self.point_att = GeometricSpatialAttention()

        # 特征升维映射
        self.conv_up = nn.Conv1d(input_features_dim // 8, input_features_dim, kernel_size=1)
        self.gn_up = nn.GroupNorm(self.gn_groups, input_features_dim)

        # --------------------------
        self.gamma = nn.Parameter(torch.zeros(1))

        # 双线性融合归一化，稳定特征方差，避免梯度消失/爆炸
        self.norm_fusion = nn.InstanceNorm1d(input_features_dim // 8)

        # 激活函数统一使用SiLU，深层网络表现优于ReLU
        self.act = nn.SiLU()

    def forward(self, xyz, features, k, overlap_score=None):


        neighbor_xyz, neighbor_feat, dist_stat = get_enhanced_neighbors(xyz, features, k=k)

        # 2. 几何与语义特征编码
        geom_encoding = self.act(self.gn_mlp1(self.conv_mlp1(neighbor_xyz)))
        feat_encoding = self.act(self.gn_mlp2(self.conv_mlp2(neighbor_feat)))

        # 3. 局部邻域最大池化聚合，保留全局上下文
        f_encoding = torch.cat((geom_encoding, feat_encoding), dim=1)
        f_encoding = f_encoding.max(dim=-1, keepdim=False)[0]  # [B, C, N]

        # 【Predator专属优化】复用原生重叠分数，纯前向加权聚焦重叠区域，无新增loss
        if overlap_score is not None:
            f_encoding = f_encoding * (overlap_score + 0.3)  # 0.3保底，避免背景特征完全归零

        # 4. 双分支解耦降维，分别处理通道和空间注意力
        f_encoding_1 = self.act(self.conv_down1(f_encoding))
        f_encoding_2 = self.act(self.conv_down2(f_encoding))

        # 5. 全局通道注意力分支
        f_channel = self.channel_att(f_encoding_1)  # [B, C', N]
        # 生成全局通道描述符，用于双线性融合
        f_channel_global = f_channel.mean(dim=-1, keepdim=True)  # [B, C', 1]

        # 6. 几何引导空间注意力分支（真正注入几何先验）
        f_point, spatial_score = self.point_att(f_encoding_2, dist_stat)  # [B, C', N]


        final_encoding = torch.matmul(f_channel_global, spatial_score)
        # 绝对值+epsilon防止开根号负数，后接归一化稳定方差
        final_encoding = torch.sqrt(torch.abs(final_encoding) + 1e-8)
        final_encoding = self.norm_fusion(final_encoding)

        final_encoding = final_encoding + f_channel + f_point
        final_encoding = self.act(self.gn_up(self.conv_up(final_encoding)))
        f_out = f_encoding + self.gamma * final_encoding

        return f_out
class Predator_DANet_Attention(nn.Module):
    def __init__(self, in_channels, ratio=8):
        super().__init__()
        self.ratio = ratio
        self.in_channels = in_channels

        # 语义投影头
        self.query_conv = nn.Conv1d(in_channels, in_channels // ratio, kernel_size=1, bias=False)
        self.key_conv = nn.Conv1d(in_channels, in_channels // ratio, kernel_size=1, bias=False)
        self.value_conv = nn.Conv1d(in_channels, in_channels, kernel_size=1, bias=False)

        self.geom_proj = nn.Sequential(
            nn.Linear(7, in_channels // ratio),
            nn.SiLU(),
            nn.Linear(in_channels // ratio, in_channels // ratio)
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, xyz=None, superpoint_idx=None):

        B, C, N = x.size()
        if superpoint_idx is not None:
            #  gather 超点特征: [B, C, K]
            x_sp = torch.gather(x, 2, superpoint_idx.unsqueeze(1).repeat(1, C, 1))
            x = x_sp
            B, C, K = x.size()
            working_N = K
        else:
            working_N = N

        proj_query = self.query_conv(x).permute(0, 2, 1)  # [B, N, C/r]
        proj_key = self.key_conv(x)  # [B, C/r, N]
        proj_value = self.value_conv(x).permute(0, 2, 1)  # [B, N, C]

        if xyz is not None and superpoint_idx is not None:
            # 提取超点坐标
            xyz_sp = torch.gather(xyz, 2, superpoint_idx.unsqueeze(1).repeat(1, 3, 1))  # [B, 3, K]

            # 计算超点之间的几何特征 (相对坐标 + 距离)
            xyz_sp_t = xyz_sp.permute(0, 2, 1).unsqueeze(2)  # [B, K, 1, 3]
            xyz_sp_expand = xyz_sp.permute(0, 2, 1).unsqueeze(1)  # [B, 1, K, 3]
            rel_xyz = xyz_sp_t - xyz_sp_expand  # [B, K, K, 3]
            dist = torch.norm(rel_xyz, dim=-1, keepdim=True)  # [B, K, K, 1]
            geom_feat = torch.cat([rel_xyz, dist, xyz_sp_expand.repeat(1, working_N, 1, 1)], dim=-1)  # [B, K, K, 7]

            # 投影几何特征并加到 Key 上
            geom_emb = self.geom_proj(geom_feat)  # [B, K, K, C/r]
            # 这里为了简化，我们对几何 embedding 做均值，加到 proj_key 上
            geom_emb = geom_emb.mean(dim=1).permute(0, 2, 1)  # [B, C/r, K]
            proj_key = proj_key + geom_emb
        energy = torch.bmm(proj_query, proj_key)  # [B, N, N]
        attention = F.softmax(energy, dim=-1)
        outputs = torch.bmm(attention, proj_value).permute(0, 2, 1)  # [B, C, N]
        outputs = self.gamma * outputs + x
        return outputs

class PnP3D_DANet_Combined(nn.Module):
    def __init__(self, input_features_dim):
        super().__init__()
        # 1. 你的局部几何注意力模块 (用之前优化好的版本)
        self.local_attn = PnP3D_Global_Attention(input_features_dim)

        # 2. DANet 全局语义注意力模块 (稀疏版)
        self.global_attn = Predator_DANet_Attention(input_features_dim, ratio=8)

        # 3. 特征融合层
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(input_features_dim * 2, input_features_dim, kernel_size=1),
            nn.GroupNorm(8, input_features_dim),
            nn.SiLU()
        )

    def forward(self, xyz, features, k=20, overlap_score=None):
        # 1. 局部几何增强
        feat_local = self.local_attn(xyz, features, k, overlap_score)
        feat_global = self.global_attn(feat_local)

        feat_combined = torch.cat([feat_local, feat_global], dim=1)
        feat_out = self.fusion_conv(feat_combined)
        return feat_out