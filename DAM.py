import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super(ChannelAttention, self).__init__()

        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: B × N × C
        """

        # 全局平均池化
        w = torch.mean(x, dim=1)   # B × C

        # 生成通道权重
        w = self.mlp(w)            # B × C
        w = w.unsqueeze(1)         # B × 1 × C


        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super(SpatialAttention, self).__init__()

        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)

        self.scale = channels ** -0.5

    def forward(self, x):
        """
        x: B × N × C
        """

        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)

        # attention matrix
        attn = torch.matmul(Q, K.transpose(1, 2)) * self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)

        return out


class AttentionFusion(nn.Module):
    def __init__(self, channels):
        super(AttentionFusion, self).__init__()

        self.fuse = nn.Linear(channels * 2, channels)

    def forward(self, fs, fc):
        """
        fs : spatial feature
        fc : channel feature
        """

        f = torch.cat([fs, fc], dim=-1)
        f = self.fuse(f)

        return f
class DAM(nn.Module):
    def __init__(self, channels):
        super(DAM, self).__init__()

        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention(channels)
        self.af = AttentionFusion(channels)

    def forward(self, x):
        """
        x : B × N × C
        """

        # Channel Attention
        fc = self.ca(x)

        # Spatial Attention
        fs = self.sa(x)

        # Fusion
        f = self.af(fs, fc)

        # Residual connection
        out = f + x

        return out