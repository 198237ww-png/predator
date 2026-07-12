import torch
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy
import torch.utils.checkpoint as checkpoint
from lib.utils import square_distance


# =========================================================
# Geometry-aware KNN Graph Feature
# =========================================================
def get_graph_feature(coords, feats, k=10):
    B, C, N = feats.size()
    dist = square_distance(coords.transpose(1, 2), coords.transpose(1, 2))  # [B,N,N]
    idx = dist.topk(k=k + 1, dim=-1, largest=False, sorted=True)[1]
    idx = idx[:, :, 1:]  # remove self
    neighbor_dist = torch.gather(dist, 2, idx)  # [B,N,k]
    idx_expand = idx.unsqueeze(1).repeat(1, C, 1, 1)
    all_feats = feats.unsqueeze(2).repeat(1, 1, N, 1)
    neighbor_feats = torch.gather(all_feats, -1, idx_expand)
    center = feats.unsqueeze(-1).repeat(1, 1, 1, k)
    edge_feature = torch.cat([center, neighbor_feats - center], dim=1)
    return edge_feature, neighbor_dist


def gaussian_geometry(dist, sigma=0.1):
    return torch.exp(-dist / (2 * sigma * sigma))



def MLP(channels: list, do_bn=True):
    layers = []
    for i in range(1, len(channels)):
        layers.append(nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < len(channels) - 1:
            if do_bn: layers.append(nn.InstanceNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)



def geometry_attention(query, key, value, geo_bias=None, lam=1.0):
    dim = query.shape[1]
    score = torch.einsum('bdhn,bdhm->bhnm', query, key) / (dim ** 0.5)
    if geo_bias is not None: score = score + lam * geo_bias
    prob = torch.softmax(score, dim=-1)
    out = torch.einsum('bhnm,bdhm->bdhn', prob, value)
    return out, prob



class MultiHeadedAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(d_model, d_model, 1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query, key, value, geo_bias=None):
        batch = query.size(0)
        query, key, value = [layer(x).view(batch, self.dim, self.num_heads, -1) for layer, x in
                             zip(self.proj, (query, key, value))]
        x, _ = geometry_attention(query, key, value, geo_bias)
        x = x.contiguous().view(batch, self.dim * self.num_heads, -1)
        return self.merge(x)



class SelfAttention(nn.Module):
    def __init__(self, feature_dim, k=10, sigma=0.1):
        super(SelfAttention, self).__init__()
        self.k, self.sigma = k, sigma
        self.conv1 = nn.Conv2d(feature_dim * 2, feature_dim, 1, bias=False)
        self.in1 = nn.InstanceNorm2d(feature_dim)
        self.conv2 = nn.Conv2d(feature_dim * 2, feature_dim, 1, bias=False)
        self.in2 = nn.InstanceNorm2d(feature_dim)
        self.conv3 = nn.Conv1d(feature_dim * 3, feature_dim, 1, bias=False)
        self.in3 = nn.InstanceNorm1d(feature_dim)
        self.geo_proj = nn.Conv2d(feature_dim, feature_dim, 1)

    def forward(self, coords, features):
        B, C, N = features.shape
        x0 = features.unsqueeze(-1)

        # first graph convolution
        edge, dist = get_graph_feature(coords, features, self.k)
        x1 = F.leaky_relu(self.in1(self.conv1(edge)), 0.2)
        x1 = x1 * gaussian_geometry(dist, self.sigma).unsqueeze(1)
        x1 = x1.max(dim=-1, keepdim=True)[0]

        # second graph convolution
        edge2, dist2 = get_graph_feature(coords, x1.squeeze(-1), self.k)
        x2 = F.leaky_relu(self.in2(self.conv2(edge2)), 0.2)
        x2 = x2 * gaussian_geometry(dist2, self.sigma).unsqueeze(1)
        x2 = x2.max(dim=-1, keepdim=True)[0]

        # feature aggregation
        out = torch.cat([x0, x1, x2], dim=1)
        out = F.leaky_relu(self.in3(self.conv3(out.squeeze(-1))), 0.2)
        return out


# =========================================================
# Cross Attention with Geometry Bias
# =========================================================
class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super().__init__()
        self.attn = MultiHeadedAttention(num_heads, feature_dim)
        self.mlp = MLP([feature_dim * 2, feature_dim * 2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, source):
        message = self.attn(x, source, source)
        return self.mlp(torch.cat([x, message], dim=1))


# =========================================================
# Final GCN
# =========================================================
class GCN(nn.Module):
    def __init__(self, num_head: int, feature_dim: int, k: int, layer_names: list):
        super().__init__()
        self.layers = []
        for atten_type in layer_names:
            if atten_type == 'cross':
                self.layers.append(AttentionalPropagation(feature_dim, num_head))
            elif atten_type == 'self':
                self.layers.append(SelfAttention(feature_dim, k))
        self.layers = nn.ModuleList(self.layers)
        self.names = layer_names

    def forward(self, coords0, coords1, desc0, desc1):
        for layer, name in zip(self.layers, self.names):
            if name == 'cross':
                desc0 = desc0 + layer(desc0, desc1)
                desc1 = desc1 + layer(desc1, desc0)
            elif name == 'self':
                desc0 = layer(coords0, desc0)
                desc1 = layer(coords1, desc1)
        return desc0, desc1