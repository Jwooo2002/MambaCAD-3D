"""MambaCAD-3D with direction-specific state-space projections."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scans import corospiral, merge_corospiral
from .ops.selective_scan import selective_scan_fn


class SS3D(nn.Module):
    def __init__(
            self, d_model, d_state=16, d_conv=3, ssm_ratio=2.0,
            dt_rank="auto", act_layer=nn.SiLU, **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.ssm_ratio = ssm_ratio
        self.d_inner = int(self.ssm_ratio * self.d_model)
        self.dt_rank = (math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank)
        self.k_group = 2

        # Projections
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv3d = nn.Conv3d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=(d_conv - 1) // 2, groups=self.d_inner, bias=True,
        )
        self.act = act_layer()
        self.x_proj = nn.Conv1d(
            self.d_inner * self.k_group,
            (self.dt_rank + self.d_state * 2) * self.k_group,
            kernel_size=1, groups=self.k_group,
        )
        self.dt_proj = nn.Conv1d(
            self.dt_rank * self.k_group,
            self.d_inner * self.k_group,
            kernel_size=1, groups=self.k_group,
        )

        # State-space parameters
        A = torch.arange(1, d_state + 1, dtype=torch.float32).view(1, -1).repeat(self.d_inner * self.k_group, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner * self.k_group))

        # Output projections
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, x):
        B, C, Z, H, W = x.shape
        L = Z * H * W
        x_reshaped = x.permute(0, 2, 3, 4, 1)
        x_proj, gate = self.in_proj(x_reshaped).chunk(2, dim=-1)
        x_conv = x_proj.permute(0, 4, 1, 2, 3)
        x_conv = self.act(self.conv3d(x_conv))

        scanned_x = corospiral(x_conv).reshape(B, self.k_group * self.d_inner, L)

        # Grouped Conv1d stores [dt, B, C] within each scan direction.
        # Split inside that group; a global channel split mixes directions.
        x_ssm_params = self.x_proj(scanned_x).reshape(
            B, self.k_group, self.dt_rank + 2 * self.d_state, L)
        dt, B_ssm, C_ssm = torch.split(
            x_ssm_params,
            [self.dt_rank, self.d_state, self.d_state],
            dim=2,
        )
        delta = F.softplus(self.dt_proj(dt.reshape(B, self.k_group * self.dt_rank, L)))
        B_ssm, C_ssm = B_ssm.contiguous(), C_ssm.contiguous()

        y = selective_scan_fn(
            u=scanned_x,
            delta=delta.to(dtype=scanned_x.dtype),
            A=-torch.exp(self.A_log.float()),
            B=B_ssm,
            C=C_ssm,
            D=self.D.float(),
        )

        y = y.reshape(B, self.k_group, self.d_inner, L)
        y = merge_corospiral(y, (B, self.d_inner, Z, H, W))
        y = y.permute(0, 2, 3, 4, 1)
        y = self.out_norm(y)
        y = y * self.act(gate)
        y = self.out_proj(y)
        return y.permute(0, 4, 1, 2, 3)


class VSSBlock3D(nn.Module):
    def __init__(self, hidden_dim, ssm_d_state=8, **kwargs):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.module = SS3D(d_model=hidden_dim, d_state=ssm_d_state, **kwargs)


    def forward(self, x):
        x_norm = self.ln_1(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        return x + self.module(x_norm)


class MemModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.01):
        super().__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = nn.Parameter(torch.randn(self.mem_dim, self.fea_dim))
        with torch.no_grad():
            self.memory.copy_(F.normalize(self.memory, dim=1))

    def forward(self, x):
        B, C, Z, H, W = x.shape
        x_flat = x.view(B, C, -1)
        att_weight = F.linear(x_flat.permute(0, 2, 1), self.memory)
        att_weight = F.softmax(att_weight, dim=2)

        if self.shrink_thres > 0:
            # MemAE hard shrinkage. Clamping softmax to [0,1] is an identity
            # and does not implement the configured sparsity threshold.
            difference = att_weight - self.shrink_thres
            att_weight = F.relu(difference) * att_weight / (difference.abs() + 1e-12)
            att_weight = F.normalize(att_weight, p=1, dim=2)

        mem_trans = self.memory.permute(1, 0)
        output_flat = F.linear(att_weight, mem_trans)
        output = output_flat.permute(0, 2, 1).view(B, C, Z, H, W)
        return output, att_weight


class MambaCAD(nn.Module):
    """Three-stage volumetric encoder, sparse spatial memory and convolutional decoder."""
    def __init__(self, in_chans=1, depths=(2, 2, 2), dims=(32, 64, 128),
                 ssm_d_state=8, mem_dim=300, shrink_thres=0.0025, resize_kernel=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_chans, dims[0], 3, 1, 1), nn.GELU())
        self.encoder_stages = nn.ModuleList()
        for i in range(len(depths)):
            stage_blocks = [VSSBlock3D(dims[i], ssm_d_state=ssm_d_state) for _ in range(depths[i])]
            if i < len(depths) - 1:
                stage_blocks.append(nn.Conv3d(dims[i], dims[i + 1], resize_kernel, 2, resize_kernel - 2))
            self.encoder_stages.append(nn.Sequential(*stage_blocks))

        self.mem_rep = MemModule(
            mem_dim=mem_dim,
            fea_dim=dims[-1],
            shrink_thres=shrink_thres
        )

        decoder_dims = list(reversed(dims))
        decoder_depths = list(reversed(depths))
        self.decoder_stages = nn.ModuleList()
        for i in range(len(decoder_depths)):
            stage_blocks = []
            current_dim = decoder_dims[i]
            for _ in range(decoder_depths[i]):
                stage_blocks.append(nn.Sequential(nn.Conv3d(current_dim, current_dim, 3, 1, 1), nn.GELU()))
            if i < len(decoder_depths) - 1:
                next_dim = decoder_dims[i + 1]
                stage_blocks.append(nn.ConvTranspose3d(
                    current_dim, next_dim, resize_kernel, 2, resize_kernel - 2, resize_kernel - 2
                ))
            self.decoder_stages.append(nn.Sequential(*stage_blocks))
        self.final_recon_conv = nn.Conv3d(decoder_dims[-1], in_chans, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def encode(self, x):
        x = self.stem(x)
        for stage in self.encoder_stages:
            x = stage(x)
        return x

    def decode(self, z):
        for stage in self.decoder_stages:
            z = stage(z)
        return self.final_recon_conv(z)

    def forward(self, x):
        z = self.encode(x)
        res_mem, att = self.mem_rep(z)
        x_recon = self.decode(res_mem)
        return x_recon, att


def initialized_model(seed):
    """Restore the ASOCA initialization, including the four kernel-2 resize weights."""
    torch.manual_seed(seed)
    shared = MambaCAD(resize_kernel=3).state_dict()
    torch.manual_seed(seed)
    model = MambaCAD()
    for key, tensor in model.state_dict().items():
        if tensor.shape == shared[key].shape:
            tensor.copy_(shared[key])
    return model
