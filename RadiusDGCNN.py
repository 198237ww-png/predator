
"""
独立 FeatureRadiusDGCNN 模块，提取自GAFAR官方代码
支持固定半径邻域的掩码边卷积特征提取，专门解决密度不均点云的特征提取问题
"""
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Union, List, Tuple
from copy import copy

from neighbourhood import RadiusNeighbourhood

from math import log, exp

def merge_dict(dict_1, dict_2) -> dict:
    """
    recursively merge two dictionaries. returns a new dictionary

    :param dict_1:
    :param dict_2: takes precedence for duplicate entries/keys
    :return:
    """
    merged = copy(dict_2)

    for key in dict_1.keys():
        if key in merged:
            if isinstance(merged[key], dict) and isinstance(dict_1[key], dict):
                merged[key] = merge_dict(dict_1[key], merged[key])

        else:
            merged[key] = copy(dict_1[key])

    return merged


########################################################################################################################
def merge_dict_default(default: dict, other: dict) -> dict:
    """ same as merge_dict, but the output will only contain keys present default dict """
    merged = copy(default)

    for key in other.keys():
        if key in merged:
            if isinstance(merged[key], dict) and isinstance(other[key], dict):
                merged[key] = merge_dict_default(merged[key], other[key])

            else:
                merged[key] = copy(other[key])

    return merged
def get_layers_geometric(start: int, stop: int, step: int) -> List[int]:
    """
    get an approximately geometric series from <start> to <stop> in <step> number of steps.
    e.g. start = 512, step = 4:
                    | stop = 32 | stop = 64
        layer id    |     #     |     #
            0       |    512    |    512
            1       |    256    |    304
            2       |    128    |    181
            3       |     64    |    108
            4       |     32    |     64

    :param start:
    :param stop:
    :param step:
    :return:
    """

    # get direction
    if start > stop:
        l_0, l_n = stop, start
        reverse = True
    else:
        l_0, l_n = start, stop
        reverse = False

    q = exp((log(l_n) - log(l_0)) / step)
    layers = [int(round(l_0 * q ** x)) for x in range(step + 1)]

    # make sure start and stop layers are correct
    layers[0] = l_0
    layers[-1] = l_n

    if reverse:
        layers = layers[::-1]

    return layers

class MaskedBatchNorm1d(nn.BatchNorm1d):
    """带掩码的1D批量归一化，只对有效点计算统计量"""

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        :param x: 输入特征 [B, C, N]
        :param mask: 有效掩码 [B, 1, N]，True表示有效点
        :return: 归一化后的特征
        """
        if mask is None:
            return super().forward(x)

        # 只对有效点计算均值和方差
        B, C, N = x.shape
        mask = mask.expand(B, C, N)
        x_masked = x * mask

        # 计算有效点的数量
        num_valid = mask.sum(dim=(0, 2), keepdim=True) + self.eps

        # 计算均值和方差
        mean = x_masked.sum(dim=(0, 2), keepdim=True) / num_valid
        var = ((x_masked - mean) ** 2 * mask).sum(dim=(0, 2), keepdim=True) / num_valid

        # 归一化
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        # 应用仿射变换
        if self.affine:
            x_normalized = x_normalized * self.weight.view(1, C, 1) + self.bias.view(1, C, 1)

        return x_normalized
class MaskedBatchNorm2d(nn.BatchNorm2d):
    """带掩码的2D批量归一化，只对有效点计算统计量"""

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        :param x: 输入特征 [B, C, N, K]
        :param mask: 有效掩码 [B, 1, N, K]，True表示有效点
        :return: 归一化后的特征
        """
        if mask is None:
            return super().forward(x)

        # 只对有效点计算均值和方差
        B, C, N, K = x.shape
        mask = mask.expand(B, C, N, K)
        x_masked = x * mask

        # 计算有效点的数量
        num_valid = mask.sum(dim=(0, 2, 3), keepdim=True) + self.eps

        # 计算均值和方差
        mean = x_masked.sum(dim=(0, 2, 3), keepdim=True) / num_valid
        var = ((x_masked - mean) ** 2 * mask).sum(dim=(0, 2, 3), keepdim=True) / num_valid

        # 归一化
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        # 应用仿射变换
        if self.affine:
            x_normalized = x_normalized * self.weight.view(1, C, 1, 1) + self.bias.view(1, C, 1, 1)

        return x_normalized

class _MaskedDGCNNLayer(nn.Module, ABC):
    """掩码DGCNN层抽象基类"""

    def __init__(self):
        super().__init__()
        self._conv = None
        self._norm = None
        self._non_lin = None
        self._do = None

    def forward(self, batch: torch.Tensor, mask: torch.Tensor = None) -> (torch.Tensor, torch.Tensor):
        x = self._conv(batch)
        x = self._non_lin(self._norm(x, mask))
        if self._do is not None:
            x = self._do(x)
        return x, mask
class MaskedDGCNNLayer1D(_MaskedDGCNNLayer):
    """1D掩码DGCNN层（用于特征聚合后）"""

    def __init__(self, in_channels: int, out_channels: int, norm: str = 'batch', relu_slope: float = 0.2,
                 drop_out: float = None, bias: bool = False):
        super().__init__()
        if norm != 'batch':
            raise RuntimeError('目前只支持batch归一化')

        self._conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
        self._norm = MaskedBatchNorm1d(out_channels)
        self._non_lin = nn.LeakyReLU(negative_slope=relu_slope)
        self._do = nn.Dropout(drop_out) if drop_out is not None else None
class MaskedDGCNNLayer2D(_MaskedDGCNNLayer):
    """2D掩码DGCNN层（用于边卷积特征）"""

    def __init__(self, in_channels: int, out_channels: int, norm: str = 'batch', relu_slope: float = 0.2,
                 drop_out: float = None, bias: bool = False):
        super().__init__()
        if norm != 'batch':
            raise RuntimeError('目前只支持batch归一化')

        self._conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self._norm = MaskedBatchNorm2d(out_channels)
        self._non_lin = nn.LeakyReLU(negative_slope=relu_slope)
        self._do = nn.Dropout(drop_out) if drop_out is not None else None


class MaskedConv1D(nn.Module):
    """带掩码的1D卷积层"""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self._conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        return self._conv(x), mask

class MLP(nn.Module):
    """逐点MLP，PointNet风格"""
    _default = {
        'type': 'mlp',
        'input_dimension': 3,
        'feature_dimension': 32,
        'channels': None,
        'layers': 4,
        'norm': 'batch',
        'bias': True,
        'masked': False,
    }

    def __init__(self, config: dict):
        super().__init__()
        self._config = merge_dict_default(self._default, config)
        self._layers()

        masked = self._config['masked']
        num_layers = self._config['layers']
        channels = self._config['channels']
        layers = []
        norm = self._config['norm'] is not None and self._config['norm'] in ['batch', 'layer']

        for i in range(num_layers):
            layers.append([
                f'conv_{i}',
                nn.Conv1d(channels[i], channels[i + 1], kernel_size=1, bias=self._config['bias'])
            ])
            if i < num_layers - 1:
                if norm and self._config['norm'] == 'batch':
                    layers.append([
                        f'norm_{i}',
                        MaskedBatchNorm1d(channels[i + 1]) if masked else nn.BatchNorm1d(channels[i + 1])
                    ])
                elif norm and self._config['norm'] == 'layer':
                    layers.append([f'norm_{i}', nn.GroupNorm(1, channels[i + 1])])
                layers.append([f'relu_{i}', nn.ReLU()])

        self._nn = nn.ModuleDict(layers)

    def _layers(self):
        """自动计算层维度"""
        if self._config['channels']:
            if self._config['channels'][0] != self._config['input_dimension']:
                self._config['channels'].insert(0, self._config['input_dimension'])
            if self._config['channels'][-1] != self._config['feature_dimension']:
                self._config['channels'].append(self._config['feature_dimension'])
            self._config['layers'] = len(self._config['channels']) - 1
        else:
            self._config['channels'] = get_layers_geometric(
                self._config['input_dimension'],
                self._config['feature_dimension'],
                self._config['layers'],
            )

    def forward(
            self,
            data: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor]],
            idx: int = None
    ):
        if isinstance(data, torch.Tensor):
            return self._forward(data)
        elif self._config['masked']:
            if len(data) > 2:
                raise RuntimeError('掩码MLP目前只支持单个输入')
            return self._forward(data[0], mask=data[1])
        else:
            return tuple([self._forward(element) for element in data])

    def _forward(self, data: torch.Tensor, mask: torch.Tensor = None):
        for key in self._nn.keys():
            masked = key.startswith('norm') and self._config['masked']
            data = self._nn[key](data, mask=mask) if masked else self._nn[key](data)
        return data

    @property
    def config(self) -> dict:
        return self._config


class FeatureRadiusDGCNN(nn.Module):
    """
    固定半径邻域DGCNN特征提取器
    解决传统固定k近邻DGCNN在密度不均点云中特征提取失效的问题
    """
    _default = {
        'type': 'radius',
        'input_dimension': 3,  # 输入特征维度（3=坐标，6=坐标+法向量）
        'feature_dimension': 64,  # 最终输出特征维度
        'relu_slope': 0.2,  # LeakyReLU斜率
        'embedding_dimension': 1024,  # 中间嵌入最大维度
        'encoder': [64, 64, 128, 256],  # 编码器层维度
        'embedding': [512, 128, 64],  # 嵌入层维度
        'embedding_bias': True,  # 嵌入层是否使用偏置
        'encoder_layers': 4,  # 编码器层数
        'embedding_layers': 3,  # 嵌入层层数
        'dropout': False,  # 是否使用Dropout
        'dropout_rate': 0.5,  # Dropout概率
        'neighbourhood': {  # 邻域搜索配置
            'method': 'direct',  # 搜索方式：direct/cluster
            'size': 20,  # 每个点最大邻域点数
            'radius': 0.3,  # 搜索半径（米）
            'min': 1,  # 有效邻域最小点数
            'grad': False,  # 是否允许梯度通过邻域搜索
        },
        'norm': 'batch',  # 归一化方式
    }

    def __init__(self, config: dict = None, neighbourhood: RadiusNeighbourhood = None):
        """
        初始化
        :param config: 配置字典，覆盖默认配置
        :param neighbourhood: 外部传入的邻域搜索器（如果为None则自动创建）
        """
        super().__init__()
        self._config = merge_dict_default(self._default, config)

        # 初始化邻域搜索器
        if neighbourhood is not None:
            self._neighbourhood = neighbourhood
            self._manage_neighbourhood = False
        else:
            n_conf = self._config['neighbourhood']
            self._neighbourhood = RadiusNeighbourhood(
                num_point_clouds=2,
                k=n_conf['size'],
                radius=n_conf['radius'],
                method=n_conf['method'],
                grad=n_conf['grad'],
                order='bdn',  # FeatureRadiusDGCNN使用通道优先格式 [B, D, N]
                min_neighbours=n_conf['min']
            )
            self._manage_neighbourhood = True

        self._k = self._neighbourhood.k
        self._layer_dimensions()

        # 初始化编码器层
        encoder = self._config['encoder']
        self._encoder = nn.ModuleList([
            MaskedDGCNNLayer2D(
                2 * encoder[idx - 1],
                encoder[idx],
                self._config['norm'],
                self._config['relu_slope']
            ) for idx in range(1, len(encoder) - 1)
        ])

        # 最后一个编码器层，拼接所有中间特征
        self._encoder_last = MaskedDGCNNLayer1D(
            sum(encoder[1:-1]),
            encoder[-1],
            self._config['norm'],
            self._config['relu_slope']
        )

        # 初始化嵌入层（特征降维）
        embedding = self._config['embedding']
        self._feature = nn.ModuleList([
            MaskedDGCNNLayer1D(
                embedding[idx - 1],
                embedding[idx],
                self._config['norm'],
                self._config['relu_slope'],
                self._config['dropout_rate'] if self._config['dropout'] else None,
                self._config['embedding_bias']
            ) if idx < len(embedding) - 1
            else MaskedConv1D(
                embedding[idx - 1],
                embedding[idx],
                bias=self._config['embedding_bias']
            )
            for idx in range(1, len(embedding))
        ])

        # 存储有效点掩码
        self._valid = [None, None]  # 索引0=源点云，1=目标点云

    def _get_graph_feature(
            self,
            data,
            coords,
            idx=None
    ):

        batch_size, num_dims, num_points = data.shape

        # 永远只在 xyz 空间做 radius search
        self._neighbourhood.recompute(coords, idx)

        neighbours = self._neighbourhood.get_neighbours(idx)
        valid = self._neighbourhood._valid_masks[idx]

        idx_base = torch.arange(
            0,
            batch_size,
            device=data.device
        ).view(-1, 1, 1) * num_points

        neighbours = neighbours + idx_base
        neighbours = neighbours.view(-1)

        data_t = data.transpose(2, 1).contiguous()

        feature = data_t.view(
            batch_size * num_points,
            -1
        )[neighbours, :]

        feature = feature.view(
            batch_size,
            num_points,
            self._k,
            num_dims
        )

        center = data_t.view(
            batch_size,
            num_points,
            1,
            num_dims
        ).repeat(1, 1, self._k, 1)

        feature = torch.cat(
            (feature - center, center),
            dim=3
        )

        feature = feature * valid.unsqueeze(-1)

        feature = feature.permute(
            0, 3, 1, 2
        ).contiguous()



        return feature, valid.unsqueeze(1)

    def forward(
            self,
            x: torch.Tensor,
            idx: int = None
    ) -> torch.Tensor:

        # 保存原始 xyz
        coords = x[:, :3, :].contiguous()

        intermediate = []

        all_valid = torch.ones(
            (x.shape[0], 1, x.shape[2]),
            dtype=torch.bool,
            device=x.device
        )

        # encoder
        for layer in self._encoder:
            x, valid = self._get_graph_feature(
                x,
                coords,
                idx=idx
            )

            x, _ = layer(x, valid)

            # invalid neighbour -> -inf
            x[
                torch.logical_not(valid).expand(
                    -1,
                    x.shape[1],
                    -1,
                    -1
                )
            ] = -torch.inf

            # max pool
            x = x.max(
                dim=-1,
                keepdim=False
            )[0]

            # valid point
            point_valid = (
                    valid.sum(dim=-1)
                    >= self._config['neighbourhood']['min']
            )

            x[
                torch.logical_not(point_valid).expand(
                    -1,
                    x.shape[1],
                    -1
                )
            ] = 0.0

            intermediate.append(x)

            all_valid = torch.logical_and(
                all_valid,
                point_valid
            )

        self._valid[idx] = all_valid

        x = torch.cat(intermediate, dim=1)

        x, _ = self._encoder_last(
            x,
            all_valid
        )
        for layer in self._feature:
            x, _ = layer(x, all_valid)

        return x
    def _layer_dimensions(self):
        """自动计算和校验层维度"""
        # 编码器维度
        if not self._config['encoder']:
            layers = get_layers_geometric(
                self._config['input_dimension'],
                self._config['embedding_dimension'],
                self._config['encoder_layers'],
            )
            self._config['encoder'] = [self._config['input_dimension'], *layers]
        else:
            if self._config['encoder'][0] != self._config['input_dimension']:
                self._config['encoder'].insert(0, self._config['input_dimension'])
            if self._config['encoder'][-1] != self._config['embedding_dimension']:
                self._config['encoder'].append(self._config['embedding_dimension'])
            self._config['encoder_layers'] = len(self._config['encoder']) - 1

        # 嵌入层维度
        if not self._config['embedding']:
            self._config['embedding'] = get_layers_geometric(
                self._config['embedding_dimension'],
                self._config['feature_dimension'],
                self._config['embedding_layers'],
            )
        else:
            if self._config['embedding'][0] != self._config['embedding_dimension']:
                self._config['embedding'].insert(0, self._config['embedding_dimension'])
            if self._config['embedding'][-1] != self._config['feature_dimension']:
                self._config['embedding'].append(self._config['feature_dimension'])
            self._config['embedding_layers'] = len(self._config['embedding']) - 1

    def valid(self, idx: int = None) -> torch.Tensor:
        """获取指定点云的有效点掩码 [B, 1, N]"""
        return self._valid[idx if idx is not None else 0]

    def update_radius(self, r: float):
        """动态更新搜索半径"""
        self._neighbourhood.radius = r

    @property
    def config(self) -> dict:
        return self._config