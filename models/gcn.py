import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Union, Dict, Optional, Tuple
import numpy as np
from copy import deepcopy
from lib.utils import square_distance

def pairwise_distance(
    x: torch.Tensor, y: torch.Tensor, normalized: bool = False, channel_first: bool = False
) -> torch.Tensor:
    r"""Pairwise distance of two (batched) point clouds.

    Args:
        x (Tensor): (*, N, C) or (*, C, N)
        y (Tensor): (*, M, C) or (*, C, M)
        normalized (bool=False): if the points are normalized, we have "x2 + y2 = 1", so "d2 = 2 - 2xy".
        channel_first (bool=False): if True, the points shape is (*, C, N).

    Returns:
        dist: torch.Tensor (*, N, M)
    """
    if channel_first:
        channel_dim = -2
        xy = torch.matmul(x.transpose(-1, -2), y)  # [(*, C, N) -> (*, N, C)] x (*, C, M)
    else:
        channel_dim = -1
        xy = torch.matmul(x, y.transpose(-1, -2))  # (*, N, C) x [(*, M, C) -> (*, C, M)]
    if normalized:
        sq_distances = 2.0 - 2.0 * xy
    else:
        x2 = torch.sum(x ** 2, dim=channel_dim).unsqueeze(-1)  # (*, N, C) or (*, C, N) -> (*, N) -> (*, N, 1)
        y2 = torch.sum(y ** 2, dim=channel_dim).unsqueeze(-2)  # (*, M, C) or (*, C, M) -> (*, M) -> (*, 1, M)
        sq_distances = x2 - 2 * xy + y2
    sq_distances = sq_distances.clamp(min=0.0)
    return sq_distances


def index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def parse_cfg(cfg: Union[str, Dict]) -> Tuple[str, Dict]:
    assert isinstance(cfg, (str, Dict)), 'Illegal cfg type: {}.'.format(type(cfg))
    if isinstance(cfg, str):
        cfg = {'type': cfg}
    else:
        cfg = cfg.copy()
    layer = cfg.pop('type')
    return layer, cfg


ACT_LAYERS = {
    'ReLU': nn.ReLU,
    'LeakyReLU': nn.LeakyReLU,
    'ELU': nn.ELU,
    'GELU': nn.GELU,
    'Sigmoid': nn.Sigmoid,
    'Softplus': nn.Softplus,
    'Tanh': nn.Tanh,
    'Identity': nn.Identity,
}


def build_act_layer(act_cfg: Optional[Union[str, Dict]]) -> nn.Module:
    if act_cfg is None:
        return nn.Identity()
    layer, kwargs = parse_cfg(act_cfg)
    assert layer in ACT_LAYERS, f'Illegal activation: {layer}.'
    if layer == 'LeakyReLU':
        if 'negative_slope' not in kwargs:
            kwargs['negative_slope'] = 0.2
    return ACT_LAYERS[layer](**kwargs)


def build_dropout_layer(p: Optional[float], **kwargs) -> nn.Module:
    if p is None or p == 0:
        return nn.Identity()
    else:
        return nn.Dropout(p=p, **kwargs)


class AttentionOutput(nn.Module):
    def __init__(self, d_model, dropout=None, activation_fn='ReLU'):
        super().__init__()
        self.expand = nn.Linear(d_model, d_model * 2)
        self.activation = build_act_layer(activation_fn)
        self.squeeze = nn.Linear(d_model * 2, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_states):
        hidden_states = self.expand(input_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.squeeze(hidden_states)
        hidden_states = self.dropout(hidden_states)
        output_states = self.norm(input_states + hidden_states)
        return output_states


class RPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_heads` ({}).'.format(d_model, num_heads))
        self.temperature = 1.0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_model_per_head = d_model // num_heads

        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)
        self.proj_p = nn.Linear(self.d_model, self.d_model)

        self.dropout = build_dropout_layer(dropout)

    def forward(self, input_q, input_k, input_v, embed_qk, key_weights=None, key_masks=None, attention_factors=None):
        q = rearrange(self.proj_q(input_q), 'b n (h c) -> b h n c', h=self.num_heads)
        k = rearrange(self.proj_k(input_k), 'b m (h c) -> b h m c', h=self.num_heads)
        v = rearrange(self.proj_v(input_v), 'b m (h c) -> b h m c', h=self.num_heads)
        p = rearrange(self.proj_p(embed_qk), 'b n m (h c) -> b h n m c', h=self.num_heads)

        attention_scores_p = torch.einsum('bhnc,bhnmc->bhnm', q, p)
        attention_scores_e = torch.einsum('bhnc,bhmc->bhnm', q, k)
        attention_scores = (attention_scores_e + attention_scores_p) / self.d_model_per_head ** 0.5

        if attention_factors is not None:
            attention_scores = attention_factors.unsqueeze(1) * attention_scores
        if key_weights is not None:
            attention_scores = attention_scores * key_weights.unsqueeze(1).unsqueeze(1)
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1).unsqueeze(1), float('-inf'))

        attention_scores = F.softmax(attention_scores / self.temperature, dim=-1)
        attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v)
        hidden_states = rearrange(hidden_states, 'b h n c -> b n (h c)')

        return hidden_states, attention_scores


class RPEAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super().__init__()
        self.attention = RPEMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
            self,
            input_states,
            memory_states,
            position_states,
            memory_weights=None,
            memory_masks=None,
            attention_factors=None,
    ):
        hidden_states, attention_scores = self.attention(
            input_states,
            memory_states,
            memory_states,
            position_states,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
        )
        hidden_states = self.linear(hidden_states)
        hidden_states = self.dropout(hidden_states)
        output_states = self.norm(hidden_states + input_states)
        return output_states, attention_scores


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f'Sinusoidal positional encoding with odd d_model: {d_model}')
        self.d_model = d_model
        div_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_indices * (-np.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, emb_indices):
        input_shape = emb_indices.shape
        omegas = emb_indices.view(-1, 1, 1) * self.div_term.view(1, -1, 1)
        sin_embeddings = torch.sin(omegas)
        cos_embeddings = torch.cos(omegas)
        embeddings = torch.cat([sin_embeddings, cos_embeddings], dim=2)
        embeddings = embeddings.view(*input_shape, self.d_model)
        embeddings = embeddings.detach()
        return embeddings


class GeometricStructureEmbedding(nn.Module):
    def __init__(self, hidden_dim, sigma_d=0.2, sigma_a=15, angle_k=3):
        super().__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)
        self.angle_k = angle_k

        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        self.proj_d = nn.Linear(hidden_dim, hidden_dim)
        self.proj_a = nn.Linear(hidden_dim, hidden_dim)

        self.reduction_a = 'max'
        if self.reduction_a not in ['max', 'mean']:
            raise ValueError(f'Unsupported reduction mode: {self.reduction_a}.')

    @torch.no_grad()
    def get_embedding_indices(self, points):
        batch_size, num_point, _ = points.shape
        dist_map = torch.sqrt(pairwise_distance(points, points))
        d_indices = dist_map / self.sigma_d

        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)
        ref_vectors = knn_points - points.unsqueeze(2)
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, num_point, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_point, num_point, k, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)
        angles = torch.atan2(sin_values, cos_values)
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points):
        d_indices, a_indices = self.get_embedding_indices(points)

        d_embeddings = self.embedding(d_indices)
        d_embeddings = self.proj_d(d_embeddings)

        a_embeddings = self.embedding(a_indices)
        a_embeddings = self.proj_a(a_embeddings)
        if self.reduction_a == 'max':
            a_embeddings = a_embeddings.max(dim=3)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=3)

        embeddings = d_embeddings + a_embeddings
        return embeddings
class GeometricFeatureEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.geo_emb = GeometricStructureEmbedding(
            hidden_dim=dim,
            sigma_d=0.2,
            sigma_a=15,
            angle_k=3
        )

        self.geo_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, coords):
        """
        coords: [B,3,N]

        return:
        geo_feat: [B,C,N]
        """

        xyz = coords.transpose(1, 2)

        geo = self.geo_emb(xyz)

        # [B,N,N,C]
        geo = geo.mean(dim=2)

        # [B,N,C]
        geo = self.geo_proj(geo)

        return geo.transpose(1, 2)

class RPETransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, activation_fn='ReLU'):
        super().__init__()
        self.attention = RPEAttentionLayer(d_model, num_heads, dropout=dropout)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn)

    def forward(
            self,
            input_states,
            memory_states,
            position_states,
            memory_weights=None,
            memory_masks=None,
            attention_factors=None,
    ):
        hidden_states, attention_scores = self.attention(
            input_states,
            memory_states,
            position_states,
            memory_weights=memory_weights,
            memory_masks=memory_masks,
            attention_factors=attention_factors,
        )
        output_states = self.output(hidden_states)
        return output_states, attention_scores


def get_graph_feature(coords, feats, k=10):
    B, C, N = feats.size()
    dist = square_distance(coords.transpose(1, 2), coords.transpose(1, 2))
    idx = dist.topk(k=k + 1, dim=-1, largest=False, sorted=True)[1]
    idx = idx[:, :, 1:]
    idx = idx.unsqueeze(1).repeat(1, C, 1, 1)
    all_feats = feats.unsqueeze(2).repeat(1, 1, N, 1)
    neighbor_feats = torch.gather(all_feats, dim=-1, index=idx)
    feats = feats.unsqueeze(-1).repeat(1, 1, 1, k)
    feats_cat = torch.cat((feats, neighbor_feats - feats), dim=1)
    return feats_cat


class SelfAttention(nn.Module):
    def __init__(self, feature_dim, k=10):
        super().__init__()
        self.k = k
        # 自注意力完全保持原来的图卷积结构
        self.conv1 = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 1, bias=False),
            nn.InstanceNorm2d(feature_dim),
            nn.LeakyReLU(0.2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim * 2, 1, bias=False),
            nn.InstanceNorm2d(feature_dim * 2),
            nn.LeakyReLU(0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                feature_dim * 4,
                feature_dim,
                1,
                bias=False
            ),
            nn.InstanceNorm2d(feature_dim),
            nn.LeakyReLU(0.2)
        )

    def forward(self, coords, features):
        x1 = get_graph_feature(coords, features, self.k)
        x1 = self.conv1(x1)
        x1 = x1.max(dim=-1)[0]

        x2 = get_graph_feature(coords, x1, self.k)
        x2 = self.conv2(x2)
        x2 = x2.max(dim=-1)[0]

        x3 = torch.cat((features, x1, x2), dim=1).unsqueeze(-1)
        x3 = self.conv3(x3).squeeze(-1)
        return x3


def MLP(channels: list, do_bn=True):
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-1):
            if do_bn:
                layers.append(nn.InstanceNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MultiHeadedAttention(nn.Module):
    def __init__(self, num_heads, d_model):
        super().__init__()

        self.dim = d_model // num_heads
        self.num_heads = num_heads

        self.merge = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=1
        )

        self.proj = nn.ModuleList(
            [deepcopy(self.merge) for _ in range(3)]
        )

    def forward(self, query, key, value):
        B = query.size(0)

        query, key, value = [
            l(x).view(
                B,
                self.dim,
                self.num_heads,
                -1
            )
            for l, x in zip(
                self.proj,
                (query, key, value)
            )
        ]

        x, _ = attention(
            query,
            key,
            value
        )

        return self.merge(
            x.contiguous().view(
                B,
                self.dim * self.num_heads,
                -1
            )
        )

def attention(query, key, value):
    dim = query.shape[1]

    scores = torch.einsum(
        'bdhn,bdhm->bhnm',
        query,
        key
    ) / dim ** 0.5

    prob = F.softmax(scores, dim=-1)

    return torch.einsum(
        'bhnm,bdhm->bdhn',
        prob,
        value
    ), prob
class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super().__init__()

        self.attn = MultiHeadedAttention(
            num_heads,
            feature_dim
        )

        self.mlp = MLP(
            [feature_dim * 2,
             feature_dim * 2,
             feature_dim]
        )

        nn.init.constant_(
            self.mlp[-1].bias,
            0.0
        )

    def forward(self, x, source):
        message = self.attn(
            x,
            source,
            source
        )

        return self.mlp(
            torch.cat(
                [x, message],
                dim=1
            )
        )


class GCN(nn.Module):
    def __init__(
        self,
        num_head,
        feature_dim,
        k,
        layer_names
    ):
        super().__init__()

        self.geo_encoder = GeometricFeatureEmbedding(
            feature_dim
        )

        self.layers = []

        for atten_type in layer_names:
            if atten_type == 'cross':
                self.layers.append(
                    AttentionalPropagation(
                        feature_dim,
                        num_head
                    )
                )

            elif atten_type == 'self':
                self.layers.append(
                    SelfAttention(
                        feature_dim,
                        k
                    )
                )

        self.layers = nn.ModuleList(
            self.layers
        )

        self.names = layer_names

    def forward(
            self,
            coords0,
            coords1,
            desc0,
            desc1
    ):

        geo0 = self.geo_encoder(coords0)
        geo1 = self.geo_encoder(coords1)

        desc0 = desc0 + geo0
        desc1 = desc1 + geo1

        for layer, name in zip(
                self.layers,
                self.names
        ):

            if name == 'cross':

                delta0 = layer(
                    desc0,
                    desc1
                )

                delta1 = layer(
                    desc1,
                    desc0
                )

                desc0 = desc0 + delta0
                desc1 = desc1 + delta1

            elif name == 'self':

                desc0 = layer(
                    coords0,
                    desc0
                )

                desc1 = layer(
                    coords1,
                    desc1
                )

        return desc0, desc1