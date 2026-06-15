import torch
import torch.nn as nn
import torch.nn.functional as F
from kernels.kernel_points import load_kernels


class KPConvWConv3dAdapter(nn.Module):
    """
    即插即用的 wConv3d 适配模块
    修复点：
    1. Phi_tensor 只 register 一次（避免 KeyError）
    2. 不再使用 torch.tensor(tensor)（消除 UserWarning）
    """

    def __init__(
        self,
        radius=2.0,
        num_kernel_points=15,
        fixed_kernel_points='center',
        use_phi=True,
        phi_den=(0.1, 0.3),
        phi_kernel_size=5,
        precomputed_KP=None,
    ):
        super().__init__()

        self.use_phi = use_phi
        self.precomputed_KP = precomputed_KP

        # ===== 禁用 phi 的情况 =====
        if not self.use_phi:
            return

        # ===== 参数校验 =====
        assert phi_kernel_size % 2 == 1, "phi_kernel_size 必须为奇数"
        self.phi_kernel_size = phi_kernel_size
        self.half_size = (phi_kernel_size - 1) // 2
        self.radius = radius
        self.K = num_kernel_points
        self.fixed_kernel_points = fixed_kernel_points
        self.phi_scale = self.half_size

        # ===== 处理 phi_den =====
        if isinstance(phi_den, (list, tuple)):
            assert len(phi_den) == self.half_size
            self.phi_den = torch.tensor(phi_den, dtype=torch.float32)
        elif isinstance(phi_den, torch.Tensor):
            assert phi_den.numel() == self.half_size
            self.phi_den = phi_den.clone().detach().float()
        else:
            raise TypeError("phi_den 必须是 list / tuple / torch.Tensor")

        # ===== 生成 Phi_tensor（只注册一次）=====
        self._generate_phi_tensor()

        # ===== 预计算 fixed_phi_weights =====
        self.register_buffer(
            'fixed_phi_weights',
            self._compute_fixed_phi_weights()
        )

    # ------------------------------------------------------------------

    def _generate_phi_tensor(self):
        """生成 3D 对称 Phi 张量（安全版）"""

        # 如果已经存在，直接 return（防止重复 register）
        if hasattr(self, 'Phi_tensor'):
            return

        center = torch.tensor([1.0], dtype=self.phi_den.dtype)
        alfa = torch.cat(
            [self.phi_den, center, torch.flip(self.phi_den, dims=[0])]
        )

        alfa_3d = alfa[:, None, None]
        Phi = (
            alfa_3d
            * alfa_3d.transpose(0, 1)
            * alfa_3d.transpose(0, 2)
        )

        self.register_buffer('Phi_tensor', Phi)

    # ------------------------------------------------------------------

    def _compute_fixed_phi_weights(self):
        """预计算非可变形核点的 Phi 权重"""

        if self.precomputed_KP is not None:
            fixed_KP = self.precomputed_KP.detach().cpu()
        else:
            fixed_KP = load_kernels(
                self.radius,
                self.K,
                dimension=3,
                fixed=self.fixed_kernel_points
            )
            fixed_KP = torch.as_tensor(
                fixed_KP, dtype=torch.float32
            )

        assert fixed_KP.shape[0] == self.K

        fixed_KP_norm = (fixed_KP / self.radius).clamp(-1.0, 1.0)
        kp_phi_idx = (fixed_KP_norm + 1.0) * self.phi_scale

        Phi = self.Phi_tensor[None, None]  # (1,1,L,L,L)
        kp_grid = kp_phi_idx[None, None, None]  # (1,1,1,K,3)

        phi_weights = F.grid_sample(
            Phi,
            kp_grid,
            mode='nearest',
            padding_mode='border',
            align_corners=True,
        )

        return phi_weights.squeeze()

    # ------------------------------------------------------------------

    def forward(self, deformed_KP=None, all_weights_shape=None):
        """
        返回与 KPConv 距离权重同形状的 Phi 权重
        """

        if not self.use_phi:
            if all_weights_shape is None:
                return None
            device = (
                self.Phi_tensor.device
                if hasattr(self, 'Phi_tensor')
                else torch.device('cpu')
            )
            return torch.ones(all_weights_shape, device=device)

        if all_weights_shape is None:
            raise ValueError("use_phi=True 时必须提供 all_weights_shape")

        N, K, M = all_weights_shape
        assert K == self.K

        if deformed_KP is None:
            phi = (
                self.fixed_phi_weights[None, :, None]
                .expand(N, K, M)
            )
            return phi

        # ===== 可变形情况 =====
        assert deformed_KP.shape == (N, K, 3)

        deformed_KP_norm = (deformed_KP / self.radius).clamp(-1.0, 1.0)
        kp_phi_idx = (deformed_KP_norm + 1.0) * self.phi_scale

        kp_phi_idx = kp_phi_idx.view(-1, 3)
        kp_grid = kp_phi_idx[None, None, None]

        Phi = self.Phi_tensor[None, None]

        phi_flat = F.grid_sample(
            Phi,
            kp_grid,
            mode='nearest',
            padding_mode='border',
            align_corners=True,
        )

        phi = (
            phi_flat.squeeze()
            .view(N, K)
            .unsqueeze(2)
            .expand(N, K, M)
        )

        return phi