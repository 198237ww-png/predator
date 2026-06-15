import torch
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy
import torch.utils.checkpoint as checkpoint
from lib.utils import square_distance


def get_graph_feature(coords, feats, k=10, dynamic=False):

    B, C, N = feats.size()

    if dynamic:
        dist = square_distance(
            feats.detach().transpose(1, 2),
            feats.detach().transpose(1, 2)
        )
    else:
        dist = square_distance(
            feats.detach().transpose(1, 2),
            feats.detach().transpose(1, 2)
        )

    idx = dist.topk(
        k=k+1,
        dim=-1,
        largest=False,
        sorted=True
    )[1][:,:,1:]

    idx_feat = idx.unsqueeze(1).repeat(1,C,1,1)

    all_feats = feats.unsqueeze(2).repeat(1,1,N,1)

    neighbor_feats = torch.gather(
        all_feats,
        dim=-1,
        index=idx_feat
    )

    center_feats = feats.unsqueeze(-1).repeat(1,1,1,k)

    edge_feats = torch.cat(
        [center_feats, neighbor_feats-center_feats],
        dim=1
    )

    return edge_feats
class EdgeAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.attn = nn.Sequential(
            nn.Conv2d(channels, channels//4, 1),
            nn.InstanceNorm2d(channels//4),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels//4, 1, 1)
        )

    def forward(self, edge_feat):

        weight = torch.softmax(
            self.attn(edge_feat),
            dim=-1
        )

        out = torch.sum(
            edge_feat * weight,
            dim=-1,
            keepdim=True
        )

        return out

class SelfAttention(nn.Module):
    def __init__(self, feature_dim, k=10):
        super(SelfAttention, self).__init__()
        self.edge_attn1 = EdgeAttention(feature_dim)
        self.edge_attn2 = EdgeAttention(feature_dim * 2)
        self.conv1 = nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=1, bias=False)
        self.in1 = nn.InstanceNorm2d(feature_dim)

        self.conv2 = nn.Conv2d(feature_dim * 2, feature_dim * 2, kernel_size=1, bias=False)
        self.in2 = nn.InstanceNorm2d(feature_dim * 2)

        self.conv3 = nn.Conv2d(feature_dim * 4, feature_dim, kernel_size=1, bias=False)
        self.in3 = nn.InstanceNorm2d(feature_dim)

        self.k = k

    def forward(self, coords, features):
        B, C, N = features.size()

        x0 = features.unsqueeze(-1)

        edge1 = get_graph_feature(
            coords,
            x0.squeeze(-1),
            self.k,
            dynamic=False
        )

        edge1 = F.leaky_relu(
            self.in1(self.conv1(edge1)),
            0.2
        )

        x1 = self.edge_attn1(edge1)

        edge2 = get_graph_feature(
            coords,
            x1.squeeze(-1),
            self.k,
            dynamic=True
        )

        edge2 = F.leaky_relu(
            self.in2(self.conv2(edge2)),
            0.2
        )

        x2 = self.edge_attn2(edge2)

        x3 = torch.cat(
            [x0, x1, x2],
            dim=1
        )

        x3 = F.leaky_relu(
            self.in3(self.conv3(x3)),
            0.2
        )

        return x3.view(B, -1, N)


def MLP(channels: list, do_bn=True):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(
            nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n - 1):
            if do_bn:
                layers.append(nn.InstanceNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def attention(query, key, value):
    dim = query.shape[1]
    scores = torch.einsum('bdhn,bdhm->bhnm', query, key) / dim ** .5
    prob = torch.nn.functional.softmax(scores, dim=-1)
    return torch.einsum('bhnm,bdhm->bdhn', prob, value), prob


class MultiHeadedAttention(nn.Module):
    """ Multi-head attention to increase model expressivitiy """

    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query, key, value):
        batch_dim = query.size(0)
        query, key, value = [l(x).view(batch_dim, self.dim, self.num_heads, -1)
                             for l, x in zip(self.proj, (query, key, value))]
        x, _ = attention(query, key, value)
        return self.merge(x.contiguous().view(batch_dim, self.dim * self.num_heads, -1))


class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.attn = MultiHeadedAttention(num_heads, feature_dim)
        self.mlp = MLP([feature_dim * 2, feature_dim * 2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, source):
        message = self.attn(x, source, source)
        return self.mlp(torch.cat([x, message], dim=1))


class GCN(nn.Module):
    """
        Alternate between self-attention and cross-attention
        Input:
            coords:     [B, 3, N]
            feats:      [B, C, N]
        Output:
            feats:      [B, C, N]
        """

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
                # desc0 = desc0 + checkpoint.checkpoint(layer, desc0, desc1)
                # desc1 = desc1 + checkpoint.checkpoint(layer, desc1, desc0)
                desc0 = desc0 + layer(desc0, desc1)
                desc1 = desc1 + layer(desc1, desc0)
            elif name == 'self':
                desc0 = layer(coords0, desc0)
                desc1 = layer(coords1, desc1)
        return desc0, desc1