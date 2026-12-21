import math

import torch
from torch import nn
import torch.nn.functional as F


class URGlobalLocalAttention(nn.Module):
    """Memory-bounded global/local temporal attention for the MTN fourth branch."""

    def __init__(
        self,
        dim,
        heads=4,
        dropout=0.1,
        max_global_tokens=256,
        local_radius=16,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"UR-GL dim must be divisible by heads; got dim={dim}, heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** (-0.5)
        self.max_global_tokens = max_global_tokens
        self.local_radius = local_radius
        self.to_qkvt = nn.Linear(dim, 4 * dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(2 * dim, dim), nn.Dropout(dropout))
        offsets = torch.arange(-local_radius, local_radius + 1, dtype=torch.float32)
        self.register_buffer(
            "local_kernel", torch.exp(-offsets.abs() / math.e).view(1, 1, -1), persistent=False
        )

    def _split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _pool_tokens(self, x):
        batch, heads, length, head_dim = x.shape
        if length <= self.max_global_tokens:
            return x
        pooled = F.adaptive_avg_pool1d(
            x.permute(0, 1, 3, 2).reshape(batch * heads, head_dim, length), self.max_global_tokens
        )
        return pooled.view(batch, heads, head_dim, self.max_global_tokens).permute(0, 1, 3, 2)

    def _local_context(self, local_value):
        batch, heads, length, head_dim = local_value.shape
        values = local_value.permute(0, 1, 3, 2).reshape(batch * heads * head_dim, 1, length)
        kernel = self.local_kernel.to(dtype=local_value.dtype)
        numerator = F.conv1d(values, kernel, padding=self.local_radius)
        denominator = F.conv1d(
            torch.ones(1, 1, length, device=local_value.device, dtype=local_value.dtype),
            kernel,
            padding=self.local_radius,
        )
        normalized = numerator / denominator.clamp_min(torch.finfo(local_value.dtype).eps)
        return normalized.view(batch, heads, head_dim, length).permute(0, 1, 3, 2)

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v, local_value = (
            self._split_heads(part) for part in self.to_qkvt(x).chunk(4, dim=-1)
        )
        pooled_k = self._pool_tokens(k)
        pooled_v = self._pool_tokens(v)
        global_logits = torch.matmul(q, pooled_k.transpose(-1, -2)) * self.scale
        global_attn = torch.softmax(global_logits, dim=-1)
        global_out = torch.matmul(global_attn, pooled_v)
        local_out = self._local_context(local_value)
        out = torch.cat((global_out, local_out), dim=-1)
        out = out.transpose(1, 2).reshape(batch, length, 2 * self.heads * self.head_dim)
        return self.to_out(out)


class URGlobalLocalBlock(nn.Module):
    """Pre-norm global/local block with an exact pointwise null at initialization."""

    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = URGlobalLocalAttention(dim, heads=heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.attn_scale = nn.Parameter(torch.zeros(1))
        self.ffn_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x = x + self.attn_scale * self.attn(self.attn_norm(x))
        return x + self.ffn_scale * self.ffn(self.ffn_norm(x))


class Aggregate(nn.Module):
    def __init__(self, len_feature):
        super(Aggregate, self).__init__()
        # Preserve checkpoint names and initialization order.
        self.conv_1 = self._temporal_branch(len_feature, dilation=1)
        self.conv_2 = self._temporal_branch(len_feature, dilation=2)
        self.conv_3 = self._temporal_branch(len_feature, dilation=4)
        self.conv_4 = nn.Sequential(
            nn.Conv1d(
                in_channels=len_feature,
                out_channels=int(len_feature / 4),
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.conv_5 = nn.Sequential(
            nn.Conv1d(
                in_channels=len_feature,
                out_channels=len_feature,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.ReLU(),
            nn.BatchNorm1d(len_feature),
        )
        channels = int(len_feature / 4)
        cpu_rng_state = torch.random.get_rng_state()
        branch_generator = torch.Generator()
        branch_generator.set_state(cpu_rng_state)
        branch_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=branch_generator).item())
        branch_generator.manual_seed(branch_seed)
        try:
            torch.random.set_rng_state(branch_generator.get_state())
            self.ur_gl = URGlobalLocalBlock(channels, heads=4, dropout=0.1)
        finally:
            torch.random.set_rng_state(cpu_rng_state)

    @staticmethod
    def _temporal_branch(channels, dilation):
        return nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=int(channels / 4),
                kernel_size=3,
                stride=1,
                dilation=dilation,
                padding=dilation,
            ),
            nn.ReLU(),
            nn.BatchNorm1d(int(channels / 4)),
        )

    def forward(self, x):
        out = x.permute(0, 2, 1)
        residual = out
        out1 = self.conv_1(out)
        out2 = self.conv_2(out)
        out3 = self.conv_3(out)
        out_d = torch.cat((out1, out2, out3), dim=1)
        out = self.conv_4(out)
        out = self.ur_gl(out.permute(0, 2, 1)).permute(0, 2, 1)
        out = torch.cat((out_d, out), dim=1)
        out = self.conv_5(out)
        out = out + residual
        out = out.permute(0, 2, 1)
        return out
