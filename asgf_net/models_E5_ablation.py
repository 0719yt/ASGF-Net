"""Structural ablations reported in the ASGF-Net paper."""

from dataclasses import dataclass

import torch
from torch import nn

from .network import DirectionalAdaptiveSparseHopfield

@dataclass(frozen=True)
class Ablation:
    use_cfp: bool = True
    use_oct: bool = True
    use_sma_mhsa: bool = True
    use_sma_uffn: bool = True
    use_oct_to_cfp: bool = True  # face_from_ct: OCT memory -> CFP queries
    use_cfp_to_oct: bool = True  # ct_from_face: CFP memory -> OCT queries
    mapping: str = 'adaptive'   # 'adaptive' | 'fixed15' | 'softmax' | 'sparsemax'
    use_gate: bool = True
    use_cross_ffn: bool = True
    use_cross_residual: bool = True

ABLATIONS: dict[str, Ablation] = {
    'FULL_E5': Ablation(),
    'CORE_BASE': Ablation(use_sma_mhsa=False, use_sma_uffn=False, mapping='softmax', use_gate=False),
    'CORE_SMA': Ablation(mapping='softmax', use_gate=False),
    'CORE_ALPHA': Ablation(use_sma_mhsa=False, use_sma_uffn=False, use_gate=False),
    'CORE_GATE': Ablation(use_sma_mhsa=False, use_sma_uffn=False, mapping='softmax'),
    'NO_SMA': Ablation(use_sma_mhsa=False, use_sma_uffn=False),
    'NO_SMA_MHSA': Ablation(use_sma_mhsa=False),
    'NO_SMA_UFFN': Ablation(use_sma_uffn=False),
    'NO_CROSS': Ablation(use_oct_to_cfp=False, use_cfp_to_oct=False),
    'NO_OCT_TO_CFP': Ablation(use_oct_to_cfp=False),
    'NO_CFP_TO_OCT': Ablation(use_cfp_to_oct=False),
    'FIXED_ALPHA15': Ablation(mapping='fixed15'),
    'FIXED_SPARSEMAX': Ablation(mapping='sparsemax'),
    'NO_GATE': Ablation(use_gate=False),
    'NO_CROSS_FFN': Ablation(use_cross_ffn=False),
    'NO_CROSS_RESIDUAL': Ablation(use_cross_residual=False),
    'SOFTMAX': Ablation(mapping='softmax'),
    'CFP_ONLY': Ablation(use_oct=False, use_oct_to_cfp=False, use_cfp_to_oct=False),
    'OCT_ONLY': Ablation(use_cfp=False, use_oct_to_cfp=False, use_cfp_to_oct=False),
}

CORE_ALIASES = {
    'CORE_SMA_ALPHA': 'NO_GATE',
    'CORE_SMA_GATE': 'SOFTMAX',
    'CORE_ALPHA_GATE': 'NO_SMA',
    'CORE_FULL': 'FULL_E5',
}
CORE_CONFIGS = ('CORE_BASE', 'CORE_SMA', 'CORE_ALPHA', 'CORE_GATE', *CORE_ALIASES)
PAPER_CONFIGS = (*CORE_CONFIGS, *(name for name in ABLATIONS
                                if name not in CORE_CONFIGS and name not in CORE_ALIASES.values()))


def ablation_settings(name):
    return ABLATIONS[CORE_ALIASES.get(name, name)]


class ConfigurableLayer4SMA(nn.Module):
    """Same original SMA parameters, with independent MHSA / UFFN switches."""
    def __init__(self, original_sma: nn.Module, mhsa: bool, uffn: bool):
        super().__init__()
        self.original = original_sma
        self.mhsa = mhsa
        self.uffn = uffn
        if not mhsa:
            for k in ['reduce','reduce_bn','sa_norm','mhsa','restore']:
                getattr(original_sma, k).requires_grad_(False)
        if not uffn:
            for k in ['ffn_norm','uffn']:
                getattr(original_sma, k).requires_grad_(False)

    def forward(self, feat: torch.Tensor):
        if not self.mhsa and not self.uffn:
            return feat
        base = self.original
        if self.mhsa:
            b, c, h, w = feat.shape
            t = base.reduce_bn(base.reduce(feat)).flatten(2).transpose(1, 2)
            q = base.sa_norm(t)
            a, _ = base.mhsa(q, q, q, need_weights=False)
            a = a.transpose(1, 2).reshape(b, -1, h, w)
            x = feat + base.drop1(base.restore(a))
        else:
            x = feat
        if self.uffn:
            b, c, h, w = x.shape
            y = base.ffn_norm(x.flatten(2).transpose(1, 2))
            y = y.transpose(1, 2).reshape(b, c, h, w)
            x = x + base.uffn(y)
        return x


class E5Ablation(DirectionalAdaptiveSparseHopfield):
    """Initialize the full model and apply the switches for a paper configuration."""

    def __init__(self, experiment='FULL_E5', **kwargs):
        super().__init__(**kwargs)
        self.experiment = CORE_ALIASES.get(experiment, experiment)
        self.ablation = config = ablation_settings(experiment)

        if not config.use_sma_mhsa or not config.use_sma_uffn:
            for encoder in (self.face_encoder, self.ct_encoder):
                encoder.layer4_sma = ConfigurableLayer4SMA(
                    encoder.layer4_sma, config.use_sma_mhsa, config.use_sma_uffn
                )
        for cross in (self.face_from_ct, self.ct_from_face):
            cross.use_ffn = config.use_cross_ffn
            cross.use_residual = config.use_cross_residual
            if config.mapping in ('softmax', 'sparsemax'):
                cross.hopfield.mapping = config.mapping
            if not config.use_cross_ffn:
                cross.ffn.requires_grad_(False)
                cross.ffn_norm.requires_grad_(False)

        if not config.use_cfp:
            self.face_encoder.requires_grad_(False)
        if not config.use_oct:
            self.ct_encoder.requires_grad_(False)
        if not config.use_oct_to_cfp:
            self.face_from_ct.requires_grad_(False)
        if not config.use_cfp_to_oct:
            self.ct_from_face.requires_grad_(False)
        if (not (config.use_oct_to_cfp or config.use_cfp_to_oct)
                or (config.mapping == 'softmax' and not config.use_gate)):
            self.controller.requires_grad_(False)

    def forward(self, face, ct, return_aux: bool=False):
        # Exactly the original full E5 for a faithful control baseline.
        if self.experiment == 'FULL_E5':
            return super().forward(face, ct, return_aux=return_aux)
        cfg = self.ablation
        f0 = self.face_encoder(face) if cfg.use_cfp else None
        c0 = self.ct_encoder(ct) if cfg.use_oct else None
        if f0 is None:
            f0 = torch.zeros_like(c0)
        if c0 is None:
            c0 = torch.zeros_like(f0)
        # If one modality is missing, the other is still represented in the
        # same 2*embed_dim classifier input, with a zero-valued missing slot.
        if cfg.use_cfp and cfg.use_oct and (cfg.use_oct_to_cfp or cfg.use_cfp_to_oct):
            alpha, gate = self.controller(f0, c0)
        else:
            alpha = gate = None
        if cfg.mapping == 'fixed15':
            alpha = torch.full((f0.shape[0], 2), 1.5, device=f0.device, dtype=f0.dtype)
        if cfg.mapping == 'sparsemax':
            alpha = torch.full((f0.shape[0], 2), 2.0, device=f0.device, dtype=f0.dtype)
        if cfg.mapping == 'softmax':
            alpha = torch.full((f0.shape[0], 2), 1.0, device=f0.device, dtype=f0.dtype)
        if not cfg.use_gate:
            gate = None
        a_f = alpha[:, 0] if alpha is not None else None
        a_c = alpha[:, 1] if alpha is not None else None
        g_f = gate[:, 0] if gate is not None else None
        g_c = gate[:, 1] if gate is not None else None
        attn_f = attn_c = None
        if cfg.use_oct_to_cfp:
            f1, attn_f = self.face_from_ct(f0, c0, a_f, g_f)
        else:
            f1 = f0
        if cfg.use_cfp_to_oct:
            c1, attn_c = self.ct_from_face(c0, f0, a_c, g_c)
        else:
            c1 = c0
        fused = torch.cat([f1.mean(1), c1.mean(1)], dim=-1)
        logits = self.classifier(fused)
        if not return_aux:
            return logits
        aux = {
            'face_from_ct_attention': attn_f,
            'ct_from_face_attention': attn_c,
            'alpha_face_from_ct': (alpha[:,0] if alpha is not None else f0.new_full((f0.shape[0],), 1.5)),
            'alpha_ct_from_face': (alpha[:,1] if alpha is not None else f0.new_full((f0.shape[0],), 1.5)),
            'gate_face_from_ct': (gate[:,0] if gate is not None else f0.new_ones(f0.shape[0])),
            'gate_ct_from_face': (gate[:,1] if gate is not None else f0.new_ones(f0.shape[0])),
        }
        return logits, aux
