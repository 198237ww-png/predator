from models.blocks import *
import torch.nn.functional as F
import numpy as np
from models.gcn import GCN
from lib.utils import square_distance

def knn(src, tgt, k, normalize=False):
    '''
    Find K-nearest neighbor when ref==ref_xyz and query==src_xyz
    Return index of knn, [B, N, k]
    '''
    dist = square_distance(src, tgt, normalize)
    _, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=True)
    return idx
def get_graph_feature(x, k=20, idx=None, extra_dim=False):
    batch_size, num_dims, num_points = x.size()
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if extra_dim is False:
            idx = knn(x.transpose(-1, -2), x.transpose(-1, -2), k=k)
        else:
            idx = knn(x[:, 6:].transpose(-1, -2), x[:, 6:].transpose(-1, -2), k=k)  # idx = knn(src_xyz[:, :3], k=k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx += idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2)

    return feature  # (batch_size, 2 * num_dims, num_points, k)
class PositionEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.conv_dis = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(dim // 2),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv_ang1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv_ang2 = nn.Sequential(
            nn.Conv1d(64, dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(dim // 2),
            nn.LeakyReLU(negative_slope=0.2)
        )
        l_dim = dim // 2 + dim // 2
        self.conv = nn.Sequential(
            nn.Conv1d(l_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(dim),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, points, k=5):
        """
        :param k: The number of neighbors
        :param points: [B, dim, N]
        :return:
        """
        centroid = torch.mean(points, dim=-1, keepdim=True)  # [B, dim, 1]
        p2gc = points - centroid  # [B, dim, num]
        g_dis = torch.square(p2gc).sum(dim=1, keepdim=True)
        dis_feature = self.conv_dis(g_dis)
        p2lc = get_graph_feature(points, k, idx=None, extra_dim=False)[:, :3, :, :]  # [B, dim, num, k]
        p2gc_n = F.normalize(p2gc, dim=1)
        p2lc_n = F.normalize(p2lc, dim=1)
        alpha = torch.einsum('bdnk,bdn->bnk', p2lc_n, p2gc_n).unsqueeze(1)
        ang_feature = self.conv_ang2(self.conv_ang1(alpha).max(dim=-1, keepdim=False)[0])
        feature = torch.cat([dis_feature, ang_feature], dim=1)
        return feature


class CONV(nn.Module):
    def __init__(self, in_size=512, out_size=256, hidden_size=1024, used='proj'):
        super().__init__()
        if used == 'proj':
            self.net = nn.Sequential(
                nn.Conv1d(in_size, hidden_size, 1),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden_size, hidden_size, 1),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden_size, out_size, 1)
            )
        else:
            self.net = nn.Sequential(
                nn.Conv1d(in_size, hidden_size, 1),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden_size, out_size, 1)
            )

    def forward(self, x):
        return self.net(x)

class KPFCNN(nn.Module):

    def __init__(self, config):
        super(KPFCNN, self).__init__()

        ############
        # Parameters
        ############
        # Current radius of convolution and feature dimension
        layer = 0
        r = config.first_subsampling_dl * config.conv_radius
        in_dim = config.in_feats_dim
        out_dim = config.first_feats_dim
        self.K = config.num_kernel_points
        self.epsilon = torch.nn.Parameter(torch.tensor(-5.0))
        self.final_feats_dim = config.final_feats_dim
        self.condition = config.condition_feature
        self.add_cross_overlap = config.add_cross_score



        #####################
        # List Encoder blocks
        #####################
        # Save all block operations in a list of modules
        self.encoder_blocks = nn.ModuleList()
        self.encoder_skip_dims = []
        self.encoder_skips = []

        # Loop over consecutive blocks
        for block_i, block in enumerate(config.architecture):

            # Check equivariance
            if ('equivariant' in block) and (not out_dim % 3 == 0):
                raise ValueError('Equivariant block but features dimension is not a factor of 3')

            # Detect change to next layer for skip connection
            if np.any([tmp in block for tmp in ['pool', 'strided', 'upsample', 'global']]):
                self.encoder_skips.append(block_i)
                self.encoder_skip_dims.append(in_dim)

            # Detect upsampling block to stop
            if 'upsample' in block:
                break

            # Apply the good block function defining tf ops
            self.encoder_blocks.append(block_decider(block,
                                                     r,
                                                     in_dim,
                                                     out_dim,
                                                     layer,
                                                     config))

            # Update dimension of input from output
            if 'simple' in block:
                in_dim = out_dim // 2
            else:
                in_dim = out_dim

            # Detect change to a subsampled layer
            if 'pool' in block or 'strided' in block:
                # Update radius and feature dimension for next layer
                layer += 1
                r *= 2
                out_dim *= 2

        #####################
        # bottleneck layer and GNN part
        #####################
        gnn_feats_dim = config.gnn_feats_dim
        self.bottle = nn.Conv1d(in_dim, gnn_feats_dim, kernel_size=1, bias=True)
        k = config.dgcnn_k
        num_head = config.num_head
        self.gnn = GCN(num_head, gnn_feats_dim, k, config.nets)
        self.proj_gnn = nn.Conv1d(gnn_feats_dim, gnn_feats_dim, kernel_size=1, bias=True)
        self.proj_score = nn.Conv1d(gnn_feats_dim, 1, kernel_size=1, bias=True)

        self.overlap_refine = CONV(
            in_size=gnn_feats_dim + 3,
            out_size=gnn_feats_dim,
            hidden_size=2 * gnn_feats_dim,
            used='proj'
        )

        self.overlap_head = CONV(
            in_size=gnn_feats_dim,
            out_size=1,
            hidden_size=gnn_feats_dim // 2,
            used='proj'
        )
        self.pos_enc = PositionEncoding(gnn_feats_dim)

        #####################
        # List Decoder blocks
        #####################
        if self.add_cross_overlap:
            out_dim = gnn_feats_dim + 2
        else:
            out_dim = gnn_feats_dim + 1

        # Save all block operations in a list of modules
        self.decoder_blocks = nn.ModuleList()
        self.decoder_concats = []

        # Find first upsampling block
        start_i = 0
        for block_i, block in enumerate(config.architecture):
            if 'upsample' in block:
                start_i = block_i
                break

        # Loop over consecutive blocks
        for block_i, block in enumerate(config.architecture[start_i:]):

            # Add dimension of skip connection concat
            if block_i > 0 and 'upsample' in config.architecture[start_i + block_i - 1]:
                in_dim += self.encoder_skip_dims[layer]
                self.decoder_concats.append(block_i)

            # Apply the good block function defining tf ops
            self.decoder_blocks.append(block_decider(block,
                                                     r,
                                                     in_dim,
                                                     out_dim,
                                                     layer,
                                                     config))

            # Update dimension of input from output
            in_dim = out_dim

            # Detect change to a subsampled layer
            if 'upsample' in block:
                # Update radius and feature dimension for next layer
                layer -= 1
                r *= 0.5
                out_dim = out_dim // 2
        return

    def regular_score(self, score):
        score = torch.where(torch.isnan(score), torch.zeros_like(score), score)
        score = torch.where(torch.isinf(score), torch.zeros_like(score), score)
        return score

    def forward(self, batch):
        # Get input features
        x = batch['features'].clone().detach()
        len_src_c = batch['stack_lengths'][-1][0]
        len_src_f = batch['stack_lengths'][0][0]
        pcd_c = batch['points'][-1]
        pcd_f = batch['points'][0]
        src_pcd_c, tgt_pcd_c = pcd_c[:len_src_c], pcd_c[len_src_c:]

        sigmoid = nn.Sigmoid()
        #################################
        # 1. joint encoder part
        skip_x = []
        for block_i, block_op in enumerate(self.encoder_blocks):
            if block_i in self.encoder_skips:
                skip_x.append(x)
            x = block_op(x, batch)

        #################################
        # 2. project the bottleneck features
        feats_c = x.transpose(0, 1).unsqueeze(0)  # [1, C, N]
        feats_c = self.bottle(feats_c)  # [1, C, N]
        pcd_c_input = pcd_c.unsqueeze(0).transpose(1, 2)

        pos_feats = self.pos_enc(pcd_c_input, k=5)

        feats_c = feats_c + pos_feats
        unconditioned_feats = feats_c.transpose(1, 2).squeeze(0)

        #################################
        # 3. apply GNN to communicate the features and get overlap score
        src_feats_c, tgt_feats_c = feats_c[:, :, :len_src_c], feats_c[:, :, len_src_c:]
        #################################
        # 3. apply GNN
        #################################

        src_feats_c, tgt_feats_c = self.gnn(
            src_pcd_c.unsqueeze(0).transpose(1, 2),
            tgt_pcd_c.unsqueeze(0).transpose(1, 2),
            src_feats_c,
            tgt_feats_c
        )

        feats_c = torch.cat([src_feats_c, tgt_feats_c], dim=-1)


        feats_c = self.proj_gnn(feats_c)

        scores_c = self.proj_score(feats_c)
        feats_gnn_norm = F.normalize(
            feats_c,
            p=2,
            dim=1
        ).squeeze(0).transpose(0, 1)

        feats_gnn_raw = feats_c.squeeze(0).transpose(0, 1)

        scores_c_raw = scores_c.squeeze(0).transpose(0, 1)

        src_feats_gnn = feats_gnn_norm[:len_src_c]
        tgt_feats_gnn = feats_gnn_norm[len_src_c:]

        src_feats_raw = feats_gnn_raw[:len_src_c]
        tgt_feats_raw = feats_gnn_raw[len_src_c:]

        src_scores = scores_c_raw[:len_src_c]
        tgt_scores = scores_c_raw[len_src_c:]


        inner_products = torch.matmul(
            src_feats_gnn,
            tgt_feats_gnn.transpose(0, 1)
        )

        temperature = torch.exp(self.epsilon) + 0.03

        sim_src = F.softmax(
            inner_products / temperature,
            dim=1
        )

        sim_tgt = F.softmax(
            inner_products.transpose(0, 1) / temperature,
            dim=1
        )
        mutual = sim_src * sim_tgt.transpose(0, 1)

        src_cross = torch.matmul(
            mutual,
            tgt_scores
        )

        tgt_cross = torch.matmul(
            mutual.transpose(0, 1),
            src_scores
        )

        s1 = torch.matmul(sim_src, tgt_scores)

        s2 = torch.matmul(sim_tgt, src_scores)

        scores_saliency = torch.cat(
            [s1, s2],
            dim=0
        )
        src_overlap_feat = torch.cat([
            src_feats_raw,
            src_scores,
            src_cross,
            s1
        ], dim=1)

        tgt_overlap_feat = torch.cat([
            tgt_feats_raw,
            tgt_scores,
            tgt_cross,
            s2
        ], dim=1)

        overlap_feat = torch.cat([
            src_overlap_feat,
            tgt_overlap_feat
        ], dim=0)

        overlap_feat = overlap_feat.transpose(0, 1).unsqueeze(0)
        overlap_feat = self.overlap_refine(overlap_feat)
        scores_overlap_refined = self.overlap_head(overlap_feat)
        scores_overlap_refined = (
            scores_overlap_refined
            .squeeze(0)
            .transpose(0, 1)
        )
        if (self.condition and self.add_cross_overlap):

            x = torch.cat([
                scores_overlap_refined,
                scores_saliency,
                feats_gnn_raw
            ], dim=1)

        elif (self.condition and not self.add_cross_overlap):

            x = torch.cat([
                scores_overlap_refined,
                feats_gnn_raw
            ], dim=1)

        elif (not self.condition and self.add_cross_overlap):

            x = torch.cat([
                scores_overlap_refined,
                scores_saliency,
                unconditioned_feats
            ], dim=1)

        else:

            x = torch.cat([
                scores_overlap_refined,
                unconditioned_feats
            ], dim=1)

        for block_i, block_op in enumerate(self.decoder_blocks):
            if block_i in self.decoder_concats:
                x = torch.cat([x, skip_x.pop()], dim=1)
            x = block_op(x, batch)
        feats_f = x[:, :self.final_feats_dim]
        scores_overlap = x[:, self.final_feats_dim]
        scores_saliency = x[:, self.final_feats_dim + 1]

        # safe guard our score
        scores_overlap = torch.clamp(sigmoid(scores_overlap.view(-1)), min=0, max=1)
        scores_saliency = torch.clamp(sigmoid(scores_saliency.view(-1)), min=0, max=1)
        scores_overlap = self.regular_score(scores_overlap)
        scores_saliency = self.regular_score(scores_saliency)

        # normalise point-wise features
        feats_f = F.normalize(feats_f, p=2, dim=1)

        return feats_f, scores_overlap, scores_saliency