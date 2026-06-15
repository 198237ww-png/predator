import numpy as np
import torch.nn.functional as F
import torch
import torch.nn as nn
from einops import rearrange
from torch.autograd import Function
from typing import Union, Dict, Optional, Tuple

try:
    import pointops_cuda
except ImportError:
    pointops_cuda = None


def _batched_knn_fallback(nsample, xyz, new_xyz, offset, new_offset):
    if new_xyz is None:
        new_xyz = xyz

    xyz = xyz.contiguous()
    new_xyz = new_xyz.contiguous()
    offset = offset.to(dtype=torch.long, device=xyz.device)
    new_offset = new_offset.to(dtype=torch.long, device=xyz.device)

    idx_chunks = []
    dist_chunks = []
    xyz_start = 0
    new_xyz_start = 0

    for xyz_end, new_xyz_end in zip(offset.tolist(), new_offset.tolist()):
        xyz_part = xyz[xyz_start:xyz_end]
        new_xyz_part = new_xyz[new_xyz_start:new_xyz_end]

        if xyz_part.shape[0] == 0 or new_xyz_part.shape[0] == 0:
            xyz_start = xyz_end
            new_xyz_start = new_xyz_end
            continue

        k = min(nsample, xyz_part.shape[0])
        dists = torch.cdist(new_xyz_part, xyz_part, p=2)
        knn_dist, knn_idx = torch.topk(dists, k=k, dim=1, largest=False)
        knn_idx = knn_idx + xyz_start

        if k < nsample:
            pad_size = nsample - k
            pad_idx = knn_idx[:, -1:].expand(-1, pad_size)
            pad_dist = knn_dist[:, -1:].expand(-1, pad_size)
            knn_idx = torch.cat([knn_idx, pad_idx], dim=1)
            knn_dist = torch.cat([knn_dist, pad_dist], dim=1)

        idx_chunks.append(knn_idx.int())
        dist_chunks.append(knn_dist)

        xyz_start = xyz_end
        new_xyz_start = new_xyz_end

    if not idx_chunks:
        empty_idx = torch.zeros((0, nsample), dtype=torch.int32, device=xyz.device)
        empty_dist = torch.zeros((0, nsample), dtype=xyz.dtype, device=xyz.device)
        return empty_idx, empty_dist

    return torch.cat(idx_chunks, dim=0), torch.cat(dist_chunks, dim=0)

class KNNQuery(Function):
    @staticmethod
    def forward(ctx, nsample, xyz, new_xyz, offset, new_offset):
        """
        input: xyz: (n, 3), new_xyz: (m, 3), offset: (b), new_offset: (b)
        output: idx: (m, nsample), dist2: (m, nsample)
        """
        if new_xyz is None: new_xyz = xyz
        assert xyz.is_contiguous() and new_xyz.is_contiguous()
        m = new_xyz.shape[0]
        if pointops_cuda is None:
            return _batched_knn_fallback(nsample, xyz, new_xyz, offset, new_offset)

        idx = torch.cuda.IntTensor(m, nsample).zero_()
        dist2 = torch.cuda.FloatTensor(m, nsample).zero_()
        pointops_cuda.knnquery_cuda(m, nsample, xyz, new_xyz, offset, new_offset, idx, dist2)
        return idx, torch.sqrt(dist2)

knnquery = KNNQuery.apply


def queryandgroup(nsample, xyz, new_xyz, feat, idx=None, offset=None, new_offset=None, return_idx=False, use_xyz=True):
    """
    input: xyz: (n, 3), new_xyz: (m, 3), feat: (n, c), idx: (m, nsample), offset: (b), new_offset: (b)
    output: new_feat: (m, c+3, nsample), grouped_idx: (m, nsample)
    """
    assert xyz.is_contiguous() and new_xyz.is_contiguous() and feat.is_contiguous()
    if new_xyz is None:
        new_xyz = xyz
    if idx is None:
        idx, _ = knnquery(nsample + 1, xyz, new_xyz, offset, new_offset) # (m, nsample)
        idx = idx[:, 1:].contiguous().long()

    if return_idx:
        return idx

    n, m, c = xyz.shape[0], new_xyz.shape[0], feat.shape[1]
    grouped_xyz = xyz[idx.view(-1).long(), :].view(m, nsample, 3) # (m, nsample, 3)
    #grouped_xyz = grouping(xyz, idx) # (m, nsample, 3)
    grouped_xyz -= new_xyz.unsqueeze(1) # (m, nsample, 3)
    grouped_feat = feat[idx.view(-1).long(), :].view(m, nsample, c) # (m, nsample, c)
    #grouped_feat = grouping(feat, idx) # (m, nsample, c)

    if use_xyz:
        return torch.cat((grouped_xyz, grouped_feat), -1) # (m, nsample, 3+c)
    else:
        return grouped_feat

def build_dropout_layer(p: Optional[float], **kwargs) -> nn.Module:
    r"""Factory function for dropout layer."""
    if p is None or p == 0:
        return nn.Identity()
    else:
        return nn.Dropout(p=p, **kwargs)


def calc_ppf_gpu(points, point_normals, patches, patch_normals):
    '''
    Calculate ppf gpu
    points: [n, 3]
    point_normals: [n, 3]
    patches: [n, nsamples, 3]
    patch_normals: [n, nsamples, 3]
    '''
    points = torch.unsqueeze(points, dim=1).expand(-1, patches.shape[1], -1)
    point_normals = torch.unsqueeze(point_normals, dim=1).expand(-1, patches.shape[1], -1)
    vec_d = patches - points
    d = torch.sqrt(torch.sum(vec_d ** 2, dim=-1, keepdim=True))

    # angle(n1, vec_d)
    y1 = torch.sum(point_normals * vec_d, dim=-1, keepdim=True)
    x1 = torch.sqrt(torch.sum(torch.cross(point_normals, vec_d, dim=-1) ** 2, dim=-1, keepdim=True))
    angle1 = torch.atan2(x1, y1) / np.pi

    # angle(n2, vec_d)
    y2 = torch.sum(patch_normals * vec_d, dim=-1, keepdim=True)
    x2 = torch.sqrt(torch.sum(torch.cross(patch_normals, vec_d, dim=-1) ** 2, dim=-1, keepdim=True))
    angle2 = torch.atan2(x2, y2) / np.pi

    # angle(n1, n2)
    y3 = torch.sum(point_normals * patch_normals, dim=-1, keepdim=True)
    x3 = torch.sqrt(torch.sum(torch.cross(point_normals, patch_normals, dim=-1) ** 2, dim=-1, keepdim=True))
    angle3 = torch.atan2(x3, y3) / np.pi

    ppf = torch.cat([d, angle1, angle2, angle3], dim=-1)
    return ppf
class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model):
        super(SinusoidalPositionalEmbedding, self).__init__()
        if d_model % 2 != 0:
            raise ValueError(f'Sinusoidal positional encoding with odd d_model: {d_model}')
        self.d_model = d_model
        div_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_indices * (-np.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, emb_indices):
        r"""Sinusoidal Positional Embedding.
        Args:
            emb_indices: torch.Tensor (*)
        Returns:
            embeddings: torch.Tensor (*, D)
        """
        input_shape = emb_indices.shape
        omegas = emb_indices.view(-1, 1, 1) * self.div_term.view(1, -1, 1)  # (-1, d_model/2, 1)
        sin_embeddings = torch.sin(omegas)
        cos_embeddings = torch.cos(omegas)
        embeddings = torch.cat([sin_embeddings, cos_embeddings], dim=2)  # (-1, d_model/2, 2)
        embeddings = embeddings.view(*input_shape, self.d_model)  # (*, d_model)
        embeddings = embeddings.detach()
        return embeddings
class PPFStructualEmbedding(nn.Module):
    def __init__(self, hidden_dim, mode='local'):
        super(PPFStructualEmbedding, self).__init__()
        if mode == 'local':
            self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
            self.proj = nn.Linear(4, hidden_dim)
        elif mode == 'global':
            self.embedding = SinusoidalPositionalEmbedding(hidden_dim // 4)
            self.proj = nn.Linear(hidden_dim, hidden_dim)
        else:
            raise 'mode should be in [local, global]'
        self.mode = mode
    def forward(self, ppf):
        if self.mode == 'local':
            embeddings = self.proj(ppf)
        elif self.mode == 'global':
            d_embeddings = self.embedding(ppf[..., 0])
            a_embeddings0 = self.embedding(ppf[..., 1])
            a_embeddings1 = self.embedding(ppf[..., 2])
            a_embeddings2 = self.embedding(ppf[..., 3])
            embeddings = torch.cat([d_embeddings, a_embeddings0, a_embeddings1, a_embeddings2], dim=-1)
            embeddings = self.proj(embeddings)
            embeddings = F.normalize(embeddings, dim=-1, p=2)
        else:
            raise 'mode should be in [local, global]'

        return embeddings


class LocalRPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(LocalRPEMultiHeadAttention, self).__init__()
        if d_model % num_heads != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_heads` ({}).'.format(d_model, num_heads))

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_model_per_head = d_model // num_heads

        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)
        self.proj_p = nn.Linear(self.d_model, self.d_model)
        self.proj_vp = nn.Linear(self.d_model, self.d_model)

        self.dropout = build_dropout_layer(dropout)

    def forward(self, input_feats, embed_qk, node_idx, group_idx, key_weights=None, key_masks=None, attention_factors=None):
        r"""Scaled Dot-Product Attention with Pre-computed Relative Positional Embedding (forward)
        Args:
            input_feats: torch.Tensor (N, C)
            embed_qk: torch.Tensor (N, K, C), relative positional embedding
            node_idx: torch.Tensor (M,), indices of nodes
            group_idx: torch.Tensor(M, K,), indices of groups
            key_weights: torch.Tensor (B, M), soft masks for the keys
            key_masks: torch.Tensor (B, M), True if ignored, False if preserved
            attention_factors: torch.Tensor (B, N, M)
        Returns:
            hidden_states: torch.Tensor (B, C, N)
            attention_scores: torch.Tensor (B, H, N, M)
        """
        q = self.proj_q(input_feats) # (N, c)
        k = self.proj_k(input_feats) # (N, c)
        v = self.proj_v(input_feats) # (N, c)
        p = self.proj_p(embed_qk) # (M, K, c)
        vp = self.proj_vp(embed_qk)
        #print(q.shape, ' ', node_idx.shape, ' ', node_idx.dtype)

        q = rearrange(q[node_idx], '(b k) (h c) -> b h k c', b=node_idx.shape[0], h=self.num_heads)
        k = rearrange(k[group_idx], 'b k (h c) -> b h k c ', h=self.num_heads)
        v = rearrange(v[group_idx], 'b k (h c) -> b h k c ', h=self.num_heads)
        p = rearrange(p, 'b k (h c) -> b h k c', h=self.num_heads)
        vp = rearrange(vp, 'b k (h c) -> b h k c', h=self.num_heads)

        #q = rearrange(self.proj_q(input_q), 'b n (h c) -> b h n c', h=self.num_heads)
        #k = rearrange(self.proj_k(input_k), 'b m (h c) -> b h m c', h=self.num_heads)
        #v = rearrange(self.proj_v(input_v), 'b m (h c) -> b h m c', h=self.num_heads)
        #p = rearrange(self.proj_p(embed_qk), 'b n m (h c) -> b h n m c', h=self.num_heads)

        attention_scores_p = torch.einsum('bhnc,bhmc->bhnm', q, p)
        attention_scores_e = torch.einsum('bhnc,bhmc->bhnm', q, k)

        scale = self.d_model_per_head ** 0.5
        attention_scores = (attention_scores_e + attention_scores_p) / scale

        # 🔥 加这一行（关键）
        attention_scores = torch.clamp(attention_scores, -50, 50)

        if attention_factors is not None:
            attention_scores = attention_factors.unsqueeze(1) * attention_scores
        if key_weights is not None:
            attention_scores = attention_scores * key_weights.unsqueeze(1).unsqueeze(1)
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1).unsqueeze(1), float('-inf'))
        attention_scores = F.softmax(attention_scores, dim=-1)
        attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v + vp)

        hidden_states = rearrange(hidden_states, 'b h n c -> (b n) (h c)')
        return hidden_states, attention_scores


class LocalRPEAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(LocalRPEAttentionLayer, self).__init__()
        self.attention = LocalRPEMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_states,
        embed_qk,
        node_idx,
        group_idx,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
    ):
        hidden_states, attention_scores = self.attention(
            input_states,
            embed_qk,
            node_idx,
            group_idx,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
        )
        hidden_states = self.linear(hidden_states)
        hidden_states = self.dropout(hidden_states)
        output_states = self.norm(hidden_states + input_states[node_idx])
        return output_states, attention_scores
class LocalPPFTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        dropout=None
    ):
        r"""Geometric Transformer (GeoTransformer).
        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            activation_fn: activation function
        """
        super(LocalPPFTransformer, self).__init__()

        self.embedding = PPFStructualEmbedding(hidden_dim)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = LocalRPEAttentionLayer(d_model=hidden_dim, num_heads=num_heads, dropout=dropout)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, feats, node_idx, group_idx, ppfs):
        r"""Geometric Transformer
        Args:
            feats (Tensor): (N, in_dim)
            node_idx: (M,)
            group_idx: (M, K)
            ppfs (Tensor): (M, K, 4)
        Returns:
            new_feats: torch.Tensor (M, C2)
        """
        pos_embeddings = self.embedding(ppfs) #[M, K, hidden_dims]
        feats = self.in_proj(feats) #[N, in_dim] -> [N, hidden_dim]
        new_feats, _ = self.transformer(
            feats,
            pos_embeddings,
            node_idx,
            group_idx,

        )
        new_feats = self.out_proj(new_feats)

        return new_feats,pos_embeddings

