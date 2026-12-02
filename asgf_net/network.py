"""Network layers shared by ASGF-Net and the paper's ablations."""

import math

import torch
from torch import nn

from .utils.model_utils_unified import build_encoder

try:
    from entmax import entmax_bisect as external_entmax_bisect
except ImportError:
    external_entmax_bisect = None


def sparsemax_original(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax normalization used in the fixed-sparsity ablation."""
    z_sorted, _ = torch.sort(x, dim=dim, descending=True)
    z_cumsum = z_sorted.cumsum(dim=dim)
    size = x.size(dim)
    k = torch.arange(1, size + 1, device=x.device, dtype=x.dtype)
    shape = [1] * x.ndim
    shape[dim] = size
    k = k.view(shape)
    support = (1 + k * z_sorted) > z_cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (z_cumsum.gather(dim, k_z.long() - 1) - 1) / k_z
    return torch.clamp(x - tau, min=0.0)


class _EntmaxBisection(torch.autograd.Function):
    """Standalone fallback with implicit gradients for both logits and alpha.

    Outputs normalized entmax-alpha weights; alpha must be strictly >1.
    Inspired by the entmax variational definition. Prefer the deep-spin
    `entmax` package when available (we use that by default).
    """
    @staticmethod
    def forward(ctx, scores: torch.Tensor, alpha: torch.Tensor, iterations: int):
        a = alpha - 1.0
        shifted = scores - scores.max(dim=-1, keepdim=True).values
        high = torch.zeros_like(shifted[..., :1])
        low = high - 1.0 / a
        for _ in range(iterations):
            mid = (low + high) * 0.5
            prob = ((a * (shifted - mid)).clamp_min(0)) ** (1.0 / a)
            too_much = prob.sum(dim=-1, keepdim=True) >= 1.0
            low = torch.where(too_much, mid, low)
            high = torch.where(too_much, high, mid)
        tau = (low + high) * 0.5
        prob = ((a * (shifted - tau)).clamp_min(0)) ** (1.0 / a)
        prob = prob / prob.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ctx.save_for_backward(prob, alpha)
        return prob

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        p, alpha = ctx.saved_tensors
        a = alpha - 1.0
        # Jacobian of entmax wrt scores.
        s = torch.where(p > 0, p.clamp_min(1e-30).pow(2.0 - alpha), torch.zeros_like(p))
        ssum = s.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        grad_scores = s * (grad_out - (grad_out * s).sum(dim=-1, keepdim=True) / ssum)
        # Implicit Jacobian of entmax wrt alpha; normalization constraint.
        f = torch.where(
            p > 0,
            p * (1.0 - a * p.clamp_min(1e-30).log()) / a.square(),
            torch.zeros_like(p),
        )
        dp_dalpha = f - s * (f.sum(dim=-1, keepdim=True) / ssum)
        grad_alpha = (grad_out * dp_dalpha).sum(dim=-1, keepdim=True)
        grad_alpha = grad_alpha.sum_to_size(alpha.shape)
        return grad_scores, grad_alpha, None


def entmax_general(scores: torch.Tensor, alpha: torch.Tensor, iterations: int = 50):
    if external_entmax_bisect is not None:
        return external_entmax_bisect(scores, alpha=alpha, dim=-1, n_iter=iterations)
    return _EntmaxBisection.apply(scores, alpha, iterations)


class CRDLayer4ModalitySelfAttention(nn.Module):
    """CRD-Net-inspired layer4 modality-specific attention, Fig.2 / Eq.(2)-(3).

    Input and output: ResNet18 layer4 feature map [B,512,H,W].
    1x1 reduce -> multi-head self-attention over spatial positions -> 1x1 restore,
    followed by residual and 1x1 UFFN. Attention is applied INDEPENDENTLY to
    each modality, before original token projection/cross-modal Hopfield.

    This follows the paper's design pattern, not an exact author-code replica:
    paper does not fully specify the UFFN implementation in the supplied PDF.
    """
    def __init__(self, channels=512, sa_dim=128, heads=4, dropout=0.10,
                 ffn_ratio=2):
        super().__init__()
        if sa_dim % heads:
            raise ValueError("sa_dim must be divisible by heads")
        self.reduce = nn.Conv2d(channels, sa_dim, kernel_size=1, bias=False)
        self.reduce_bn = nn.BatchNorm2d(sa_dim)
        self.sa_norm = nn.LayerNorm(sa_dim)
        self.mhsa = nn.MultiheadAttention(sa_dim, heads,
                                          dropout=dropout, batch_first=True)
        self.restore = nn.Conv2d(sa_dim, channels, kernel_size=1, bias=True)
        # Small residual update protects the initial pretrained ResNet18 features.
        nn.init.normal_(self.restore.weight, std=1e-3)
        nn.init.zeros_(self.restore.bias)
        self.drop1 = nn.Dropout2d(dropout)
        self.ffn_norm = nn.LayerNorm(channels)
        hidden = channels * ffn_ratio
        self.uffn = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv2d(hidden, channels, 1), nn.Dropout2d(dropout)
        )
        nn.init.normal_(self.uffn[3].weight, std=1e-3)
        nn.init.zeros_(self.uffn[3].bias)

    def forward(self, feature):
        b, c, h, w = feature.shape
        x = self.reduce_bn(self.reduce(feature))
        x = x.flatten(2).transpose(1, 2)  # [B,H*W,sa_dim]
        qkv = self.sa_norm(x)
        attended, _ = self.mhsa(qkv, qkv, qkv, need_weights=False)
        attended = attended.transpose(1, 2).reshape(b, -1, h, w)
        x = feature + self.drop1(self.restore(attended))
        y = self.ffn_norm(x.flatten(2).transpose(1, 2))
        y = y.transpose(1, 2).reshape(b, c, h, w)
        return x + self.uffn(y)


class SpatialTokenEncoder(nn.Module):
    """Extract ResNet18 features, apply IFE, and project them into tokens."""

    def __init__(self, pretrained: bool, embed_dim: int):
        super().__init__()
        self.encoder = build_encoder(pretrained)
        self.proj = nn.Conv2d(512, embed_dim, kernel_size=1, bias=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.layer4_sma = CRDLayer4ModalitySelfAttention(
            channels=512, sa_dim=128, heads=4, dropout=0.10, ffn_ratio=2
        )

    def forward(self, x):
        features = self.layer4_sma(self.encoder(x))
        return self.norm(self.proj(features).flatten(2).transpose(1, 2))


class MLPBlock(nn.Module):
    def __init__(self, embed_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class FusionClassifier(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes))

    def forward(self, x):
        return self.net(x)


class ConditionController(nn.Module):
    """Predict one entmax parameter and residual gate per sample and direction."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.hidden = nn.Sequential(nn.LayerNorm(embed_dim * 2), nn.Linear(embed_dim * 2, 64), nn.GELU())
        self.final = nn.Linear(64, 4)
        nn.init.normal_(self.final.weight, std=1e-3)
        nn.init.zeros_(self.final.bias)
        with torch.no_grad():
            self.final.bias[2:] = math.log(0.95 / 0.05)

    def forward(self, cfp, oct_image):
        pooled = torch.cat([cfp.mean(1), oct_image.mean(1)], dim=-1)
        raw = self.final(self.hidden(pooled))
        alpha = 1.05 + 0.90 * torch.sigmoid(raw[:, :2])
        gate = torch.sigmoid(raw[:, 2:])
        return alpha, gate


class MultiHeadAdaptiveHopfield(nn.Module):
    """Preserve original q/k/v/out parameter names and beta scaling."""
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.mapping = "sample_alpha"
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.register_buffer("beta", torch.full((num_heads,), self.head_dim ** -0.5), persistent=False)

    def _split(self, x):
        b, n, e = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x):
        b, h, n, d = x.shape
        return x.transpose(1, 2).contiguous().reshape(b, n, h * d)

    def forward(self, query, memory, alpha=None):
        q = self._split(self.q_proj(query))
        k = self._split(self.k_proj(memory))
        v = self._split(self.v_proj(memory))
        logits = (q @ k.transpose(-2, -1)) * self.beta.view(1, -1, 1, 1)
        # Compute sparse mapping in float32 (autocast-safe); cast back for AV.
        fp = logits.float()
        if self.mapping == "sparsemax":
            attn = sparsemax_original(fp, dim=-1)
        elif self.mapping == "softmax":
            attn = torch.softmax(fp, dim=-1)
        elif self.mapping == "sample_alpha":
            attn = entmax_general(fp, alpha.reshape(-1, 1, 1, 1).float())
        else:
            raise ValueError(self.mapping)
        z = self.out_proj(self._merge(attn.to(v.dtype) @ v))
        return z, attn


class SparseHopfieldCrossBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.hopfield = MultiHeadAdaptiveHopfield(embed_dim, num_heads)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.ffn = MLPBlock(embed_dim, dropout)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        # Optional architecture ablation switches (True is EXACT original E5).
        self.use_ffn = True
        self.use_residual = True

    def forward(self, query, memory, alpha=None, gate=None):
        z, attn = self.hopfield(self.q_norm(query), self.kv_norm(memory), alpha)
        if gate is not None:
            z = z * gate.reshape(-1, 1, 1)
        x = self.out_norm((query + z) if self.use_residual else z)
        if self.use_ffn:
            x = self.ffn_norm(x + self.ffn(x))
        return x, attn


class DirectionalAdaptiveSparseHopfield(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        embed_dim, num_heads, dropout = 128, 4, 0.30
        self.face_encoder = SpatialTokenEncoder(pretrained, embed_dim)
        self.ct_encoder = SpatialTokenEncoder(pretrained, embed_dim)
        self.face_from_ct = SparseHopfieldCrossBlock(embed_dim, num_heads, dropout)
        self.ct_from_face = SparseHopfieldCrossBlock(embed_dim, num_heads, dropout)
        self.classifier = FusionClassifier(embed_dim, num_classes, dropout)
        self.controller = ConditionController(embed_dim)

    def forward(self, face, ct, return_aux=False):
        cfp = self.face_encoder(face)
        oct_features = self.ct_encoder(ct)
        alpha, gate = self.controller(cfp, oct_features)
        cfp_updated, cfp_attention = self.face_from_ct(cfp, oct_features, alpha[:, 0], gate[:, 0])
        oct_updated, oct_attention = self.ct_from_face(oct_features, cfp, alpha[:, 1], gate[:, 1])
        fused = torch.cat([cfp_updated.mean(1), oct_updated.mean(1)], dim=-1)
        logits = self.classifier(fused)
        if not return_aux:
            return logits
        return logits, {
            "face_from_ct_attention": cfp_attention,
            "ct_from_face_attention": oct_attention,
            "alpha_face_from_ct": alpha[:, 0],
            "alpha_ct_from_face": alpha[:, 1],
            "gate_face_from_ct": gate[:, 0],
            "gate_ct_from_face": gate[:, 1],
        }
