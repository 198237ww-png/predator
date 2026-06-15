
import torch
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Optional, Union, List

try:
    from torch_cluster import radius

    HAS_TORCH_CLUSTER = True
except ImportError:
    HAS_TORCH_CLUSTER = False
    print("警告：未安装torch_cluster，将使用纯PyTorch半径搜索实现（速度稍慢）")


class BaseRadiusNeighbourhood(ABC):
    """半径邻域搜索抽象基类"""

    def __init__(
            self,
            k: int = 20,
            radius: float = 0.1,
            method: str = 'direct',
            grad: bool = False,
            order: str = 'bnd',
            min_neighbours: int = 1,
            **kwargs
    ):
        """
        初始化半径邻域搜索器
        :param k: 每个点最多返回的邻域点数（超过则截断为最近的k个）
        :param radius: 搜索半径（单位：米）
        :param method: 搜索实现方式
            - 'direct': 纯PyTorch直接实现（无需依赖，适合GPU小批量）
            - 'cluster': 基于torch_cluster的加速实现（速度更快，适合大批量）
        :param grad: 是否允许梯度通过邻域搜索过程（通常关闭）
        :param order: 输入点云的维度顺序
            - 'bnd': [Batch, Num_points, Dim]（KPFCNN默认）
            - 'bdn': [Batch, Dim, Num_points]（GAFAR默认）
        :param min_neighbours: 有效邻域最小点数（少于则标记为无效点）
        """
        self._k = k
        self._radius = radius ** 2.0  # 使用平方距离避免开根号，加速计算
        self._min_neighbours = min_neighbours
        self._context = nullcontext() if grad else torch.no_grad()
        self._bdn = order == 'bdn'

        # 选择搜索实现
        if method == 'direct':
            self._search_fn = self._radius_direct
        elif method == 'cluster' and HAS_TORCH_CLUSTER:
            self._search_fn = self._radius_cluster
        else:
            if method == 'cluster' and not HAS_TORCH_CLUSTER:
                print("警告：torch_cluster未安装，自动切换为direct实现")
            self._search_fn = self._radius_direct

    def _radius_direct(self, points: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        """纯PyTorch实现的半径搜索"""
        with self._context:

            if self._bdn:
                # [B, D, N]
                pairwise_inner = -2 * torch.matmul(
                    points.transpose(1, 2),
                    points
                )
                points_sq = torch.einsum('bdn,bdn->bn', points, points)

            else:
                # [B, N, D]
                pairwise_inner = -2 * torch.matmul(
                    points,
                    points.transpose(1, 2)
                )
                points_sq = torch.einsum('bnd,bnd->bn', points, points)

            # [B, N, N]
            dist_sq = (
                    points_sq.unsqueeze(1)
                    + pairwise_inner
                    + points_sq.unsqueeze(2)
            )

            # 半径内点
            in_range = dist_sq < self._radius

            # 去掉自己
            num_points = dist_sq.shape[1]
            trace = torch.arange(num_points, device=points.device)
            in_range[:, trace, trace] = False

            # 正确：取True(1)
            valid, idx = in_range.float().topk(
                k=self._k,
                dim=2,
                largest=True,
                sorted=False
            )

            valid = valid.bool()

            return idx.contiguous(), valid.contiguous()

    def _radius_cluster(self, points: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        """基于torch_cluster的加速半径搜索，适合大批量"""
        with self._context:
            if self._bdn:
                points = points.transpose(1, 2)  # [B, D, N] -> [B, N, D]
            points = points.contiguous()
            batch_size, num_points, _ = points.shape
            device = points.device

            # 生成批量索引，确保不同batch的点不会互相搜索
            batch = torch.arange(batch_size, dtype=torch.long, device=device)
            batch = batch.unsqueeze(1).expand(-1, num_points).flatten()

            # 调用torch_cluster.radius
            # 返回格式：[row_idx, col_idx]，row是查询点，col是邻域点
            row_col = radius(
                x=points.view(-1, 3),
                y=points.view(-1, 3),
                r=torch.sqrt(self._radius),
                batch_x=batch,
                batch_y=batch,
                max_num_neighbors=self._k + 1  # +1是为了排除自身
            )

            # 统计每个点的邻域数量
            row_idx, col_idx = row_col[0], row_col[1]
            counts = torch.bincount(row_idx, minlength=batch_size * num_points)
            counts = counts.view(batch_size, num_points)

            # 初始化邻域索引和有效掩码
            idx = torch.zeros(
                (batch_size, num_points, self._k), dtype=torch.long, device=device
            )
            valid = torch.zeros_like(idx, dtype=torch.bool)

            # 填充邻域索引
            for b in range(batch_size):
                batch_mask = row_idx // num_points == b
                batch_row = row_idx[batch_mask] % num_points
                batch_col = col_idx[batch_mask] % num_points

                # 排除自身
                self_mask = batch_row != batch_col
                batch_row = batch_row[self_mask]
                batch_col = batch_col[self_mask]

                # 按查询点分组填充
                for i in range(num_points):
                    point_mask = batch_row == i
                    point_neighbours = batch_col[point_mask]
                    num = min(len(point_neighbours), self._k)
                    if num > 0:
                        idx[b, i, :num] = point_neighbours[:num]
                        valid[b, i, :num] = True

            return idx, valid

    @abstractmethod
    def get_neighbours(self, idx: int = 0) -> torch.Tensor:
        """获取指定点云的邻域索引"""
        pass

    @abstractmethod
    def get_valid(self, idx: int = 0) -> torch.Tensor:
        """获取指定点云的有效点掩码（邻域点数≥min_neighbours）"""
        pass

    @abstractmethod
    def recompute(self, points: Union[torch.Tensor, List[torch.Tensor]], idx: Optional[int] = None):
        """重新计算邻域"""
        pass

    @property
    def radius(self) -> float:
        """获取当前搜索半径（米）"""
        return torch.sqrt(self._radius).item()

    @radius.setter
    def radius(self, r: float):
        """设置新的搜索半径（米）"""
        self._radius = r ** 2.0

    @property
    def k(self) -> int:
        return self._k


################################################################################
class RadiusNeighbourhood(BaseRadiusNeighbourhood):
    """静态半径邻域搜索器，支持同时管理多个点云的邻域（源+目标）"""

    def __init__(self, num_point_clouds: int = 2, *args, **kwargs):
        """
        初始化
        :param num_point_clouds: 同时管理的点云数量（配准任务通常是2：源+目标）
        """
        super().__init__(*args, **kwargs)
        self._num_pcds = num_point_clouds
        self._neighbours = [None for _ in range(num_point_clouds)]
        self._valid_masks = [None for _ in range(num_point_clouds)]
        self._point_valid = [None for _ in range(num_point_clouds)]  # 每个点是否有效

    def get_neighbours(self, idx: int = 0) -> torch.Tensor:
        """
        获取指定点云的邻域索引
        :param idx: 点云索引（0=源，1=目标）
        :return: 邻域索引 [B, N, k]
        """
        if self._neighbours[idx] is None:
            raise RuntimeError("请先调用recompute()计算邻域")
        return self._neighbours[idx]

    def get_valid(self, idx: int = 0) -> torch.Tensor:
        """
        获取指定点云的有效点掩码（邻域点数≥min_neighbours）
        :param idx: 点云索引（0=源，1=目标）
        :return: 有效掩码 [B, 1, N]
        """
        if self._point_valid[idx] is None:
            raise RuntimeError("请先调用recompute()计算邻域")
        return self._point_valid[idx]

    def recompute(self, points: Union[torch.Tensor, List[torch.Tensor]], start_idx: int = 0):
        """
        重新计算一个或多个点云的邻域
        :param points: 单个点云或点云列表
        :param start_idx: 起始索引（比如传入[src, tgt]时start_idx=0，会分别存入索引0和1）
        """
        if isinstance(points, torch.Tensor):
            # 单个点云
            idx, valid = self._search_fn(points)
            self._neighbours[start_idx] = idx
            self._valid_masks[start_idx] = valid
            # 计算每个点是否有效（邻域内至少有min_neighbours个点）
            self._point_valid[start_idx] = (valid.sum(dim=-1, keepdim=True) >= self._min_neighbours)

        elif isinstance(points, (list, tuple)):
            # 多个点云
            for i, pcd in enumerate(points):
                self.recompute(pcd, start_idx + i)

        else:
            raise TypeError(f"不支持的输入类型: {type(points)}")

    def clear(self):
        """清空所有缓存的邻域数据"""
        self._neighbours = [None for _ in range(self._num_pcds)]
        self._valid_masks = [None for _ in range(self._num_pcds)]
        self._point_valid = [None for _ in range(self._num_pcds)]