"""
Failure-informed diffusion guidance for MMD-PP.

Contents:
    InteractionEncoder               E_phi(tau_H) -> h_i (per-timestep + global interaction embeddings).
    InteractionConditionedTemporalUnet
                                     The failure denoiser eps_theta_f(tau_k, k, c_i, h_i). Same architecture as the
                                     success TemporalUnet, with h_i injected through zero-initialized layers so that it
                                     can be warm-started from the success model weights (eps_f == eps_s at init).
    FailureGuidedDiffusion           Drop-in replacement for the success GaussianDiffusionModel at sampling time.
                                     Overrides p_mean_variance() so that the reverse-process mean is computed from
                                     eps_FI instead of eps_s. MMD's cost guidance and sampling are left untouched.
    build_failure_diffusion_model / load_failure_diffusion_model / save_failure_diffusion_model

Notation follows the project report: c_i (start/goal/map) is enforced by inpainting (hard conditioning), exactly as in
the success model; tau_H are the (normalized) trajectories of the higher-priority robots, time-aligned with robot i.
"""
import os
from typing import Dict, Optional

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from mmd.models.diffusion_models.diffusion_model_base import GaussianDiffusionModel
from mmd.models.diffusion_models.temporal_unet import TemporalUnet, UNET_DIM_MULTS

FAILURE_MODEL_SUFFIX = '-Failure'
FAILURE_CKPT_NAME = 'failure_model_ema_state_dict.pth'
FAILURE_ARGS_NAME = 'failure_args.yaml'


# ----------------------------------------------------------------------------------------------------------------------
# Encoder E_phi.
# ----------------------------------------------------------------------------------------------------------------------
class InteractionEncoder(nn.Module):
    """
    Encodes a variable-size set of higher-priority trajectories into
        h_temporal: [B, emb_dim, H]   (time-aligned with robot i's trajectory)
        h_global:   [B, emb_dim]
    Permutation invariant over the higher-priority robots (masked max + mean pooling).
    """

    def __init__(self, state_dim: int = 4, emb_dim: int = 64, kernel_size: int = 5):
        super().__init__()
        self.state_dim = state_dim
        self.emb_dim = emb_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(state_dim, emb_dim), nn.Mish(),
            nn.Linear(emb_dim, emb_dim), nn.Mish(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.pool_proj = nn.Linear(2 * emb_dim, emb_dim)
        pad = kernel_size // 2
        self.temporal = nn.Sequential(
            nn.Conv1d(emb_dim, emb_dim, kernel_size, padding=pad), nn.Mish(),
            nn.Conv1d(emb_dim, emb_dim, kernel_size, padding=pad),
        )
        self.global_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.Mish(), nn.Linear(emb_dim, emb_dim))

    def forward(self, context: Dict[str, torch.Tensor]):
        """
        context['tau_H']: [B, N, H, D] normalized higher-priority trajectories (zero-padded).
        context['mask']:  [B, N] bool, True for real (non-padding) robots.
        """
        tau_H = context['tau_H']
        mask = context['mask'].bool()
        B, N, H, D = tau_H.shape
        if N == 0:
            z = torch.zeros(B, H, self.emb_dim, device=tau_H.device, dtype=tau_H.dtype)
        else:
            feats = self.point_mlp(tau_H)  # [B, N, H, E]
            m = mask[:, :, None, None]  # [B, N, 1, 1]
            any_agent = mask.any(dim=1)[:, None, None]  # [B, 1, 1]
            f_max = feats.masked_fill(~m, float('-inf')).max(dim=1).values
            f_max = torch.where(any_agent, f_max, torch.zeros_like(f_max))
            f_mean = (feats * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
            z = self.pool_proj(torch.cat([f_max, f_mean], dim=-1))  # [B, H, E]
        z = einops.rearrange(z, 'b h e -> b e h')
        h_temporal = z + self.temporal(z)
        h_global = self.global_mlp(h_temporal.mean(dim=-1))
        return h_temporal, h_global


# ----------------------------------------------------------------------------------------------------------------------
# Failure denoiser.
# ----------------------------------------------------------------------------------------------------------------------
class RelativeInteractionEncoder(nn.Module):
    """
    Geometry-aware variant of InteractionEncoder ('rel'). Runs inside the U-Net at every denoising step and encodes
    tau_H *relative to the trajectory being denoised*: for every higher-priority robot j and time t
        [x_t - tau_H_j(t),  tau_H_j(t),  ||pos diff||,  RBF(||pos diff||; radii)]
    then pools over robots (masked max + mean, plus the min distance and its RBFs) and applies a temporal conv.
    Distances are in normalized coordinates (collision distance ~0.1).
    """

    def __init__(self, state_dim: int = 4, emb_dim: int = 64, kernel_size: int = 5,
                 radii=(0.05, 0.1, 0.2, 0.4)):
        super().__init__()
        self.state_dim = state_dim
        self.emb_dim = emb_dim
        self.register_buffer('radii', torch.tensor(radii, dtype=torch.float32))
        n_rbf = len(radii)
        self.point_mlp = nn.Sequential(
            nn.Linear(2 * state_dim + 1 + n_rbf, emb_dim), nn.Mish(),
            nn.Linear(emb_dim, emb_dim), nn.Mish(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.pool_proj = nn.Linear(2 * emb_dim + 1 + n_rbf, emb_dim)
        pad = kernel_size // 2
        self.temporal = nn.Sequential(
            nn.Conv1d(emb_dim, emb_dim, kernel_size, padding=pad), nn.Mish(),
            nn.Conv1d(emb_dim, emb_dim, kernel_size, padding=pad),
        )
        self.global_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.Mish(), nn.Linear(emb_dim, emb_dim))

    def _rbf(self, d):
        return torch.exp(-(d / self.radii) ** 2)

    def forward(self, x: torch.Tensor, context: Dict[str, torch.Tensor]):
        """x: [B, H, D] noisy normalized trajectory. context: {'tau_H': [B, N, H, D], 'mask': [B, N]}."""
        tau_H = context['tau_H']
        mask = context['mask'].bool()
        B, N, H, D = tau_H.shape
        rel = x[:, None] - tau_H  # [B, N, H, D]
        dist = rel[..., :2].norm(dim=-1, keepdim=True)  # [B, N, H, 1]
        feats = self.point_mlp(torch.cat([rel, tau_H, dist, self._rbf(dist)], dim=-1))  # [B, N, H, E]
        m = mask[:, :, None, None]
        any_agent = mask.any(dim=1)[:, None, None]
        f_max = feats.masked_fill(~m, float('-inf')).max(dim=1).values
        f_max = torch.where(any_agent, f_max, torch.zeros_like(f_max))
        f_mean = (feats * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        d_min = dist.masked_fill(~m, float('inf')).min(dim=1).values.clamp(max=2.0)  # [B, H, 1]; 2.0 if no robots
        z = self.pool_proj(torch.cat([f_max, f_mean, d_min, self._rbf(d_min)], dim=-1))  # [B, H, E]
        z = einops.rearrange(z, 'b h e -> b e h')
        h_temporal = z + self.temporal(z)
        h_global = self.global_mlp(h_temporal.mean(dim=-1))
        return h_temporal, h_global


class PassThroughContext(nn.Module):
    """context_model for the 'rel' encoder: the raw tau_H dict goes to the U-Net, which encodes it relative to x_t."""

    def forward(self, context):
        return context


def null_context(context: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The 'no higher-priority robots' context: same shapes, every robot masked out (encoder -> learned constant)."""
    return {'tau_H': torch.zeros_like(context['tau_H']), 'mask': torch.zeros_like(context['mask'])}


def _zero_module(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class InteractionConditionedTemporalUnet(TemporalUnet):
    """
    TemporalUnet (unconditional, identical parameter names to the success model) plus:
      - global_proj:  h_global -> added to the diffusion-time embedding (zero init).
      - ctx_projs[l]: h_temporal (avg-pooled to resolution l) -> added after the first ResNet block of down level l
                      (zero init).
    With zero init, the network is functionally identical to the success network it is initialized from.
    """

    def __init__(self, ctx_emb_dim: int = 64, time_emb_dim: int = 32, rel_encoder: nn.Module = None, **unet_kwargs):
        super().__init__(time_emb_dim=time_emb_dim, conditioning_type=None, **unet_kwargs)
        self.ctx_emb_dim = ctx_emb_dim
        self.rel_encoder = rel_encoder  # If set, context is the raw tau_H dict, encoded relative to x here.
        self.global_proj = _zero_module(nn.Linear(ctx_emb_dim, time_emb_dim))
        level_dims = [down[0].blocks[0].block[0].out_channels for down in self.downs]
        self.ctx_projs = nn.ModuleList([_zero_module(nn.Conv1d(ctx_emb_dim, d, 1)) for d in level_dims])

    def forward(self, x, time, context):
        """
        x: [B, H, state_dim]; time: [B]; context: None, (h_temporal [B, E, H], h_global [B, E]),
           or (rel encoder) {'tau_H': [B, N, H, D], 'mask': [B, N]}.
        """
        if isinstance(context, dict):
            context = self.rel_encoder(x, context)
        c_emb = self.time_mlp(time)
        h_temporal = None
        if context is not None:
            h_temporal, h_global = context
            c_emb = c_emb + self.global_proj(h_global)

        x = einops.rearrange(x, 'b h c -> b c h')
        hs = []
        for level, (resnet, resnet2, attn_self, _attn_cond, downsample) in enumerate(self.downs):
            x = resnet(x, c_emb)
            if h_temporal is not None:
                ctx = h_temporal if level == 0 else F.avg_pool1d(h_temporal, 2 ** level)
                x = x + self.ctx_projs[level](ctx)
            x = resnet2(x, c_emb)
            x = attn_self(x)
            hs.append(x)
            x = downsample(x)

        x = self.mid_block1(x, c_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, c_emb)

        for resnet, resnet2, attn_self, _attn_cond, upsample in self.ups:
            x = torch.cat((x, hs.pop()), dim=1)
            x = resnet(x, c_emb)
            x = resnet2(x, c_emb)
            x = attn_self(x)
            x = upsample(x)

        x = self.final_conv(x)
        return einops.rearrange(x, 'b c h -> b h c')


# ----------------------------------------------------------------------------------------------------------------------
# Build / save / load.
# ----------------------------------------------------------------------------------------------------------------------
def build_failure_diffusion_model(success_args: dict, state_dim: int, n_support_points: int,
                                  ctx_emb_dim: int = 64, tensor_args=None,
                                  encoder: str = 'global') -> GaussianDiffusionModel:
    """Failure diffusion model with the same noise schedule and U-Net size as the success model.
    encoder: 'global' (InteractionEncoder on tau_H alone) or 'rel' (RelativeInteractionEncoder on x_t - tau_H)."""
    assert encoder in ('global', 'rel'), encoder
    unet = InteractionConditionedTemporalUnet(
        ctx_emb_dim=ctx_emb_dim,
        state_dim=state_dim,
        n_support_points=n_support_points,
        unet_input_dim=success_args['unet_input_dim'],
        dim_mults=UNET_DIM_MULTS[success_args['unet_dim_mults_option']],
        rel_encoder=RelativeInteractionEncoder(state_dim, ctx_emb_dim) if encoder == 'rel' else None,
    )
    encoder = (InteractionEncoder(state_dim=state_dim, emb_dim=ctx_emb_dim) if encoder == 'global'
               else PassThroughContext())
    model = GaussianDiffusionModel(
        model=unet,
        context_model=encoder,
        variance_schedule=success_args['variance_schedule'],
        n_diffusion_steps=success_args['n_diffusion_steps'],
        predict_epsilon=success_args['predict_epsilon'],
    )
    if tensor_args is not None:
        model = model.to(tensor_args['device'])
    return model


def init_failure_from_success(failure_model: nn.Module, success_state_dict: Dict[str, torch.Tensor]):
    """Copy every matching tensor from the success model. New (zero-init) layers and the encoder are left as is."""
    own = failure_model.state_dict()
    loadable = {k: v for k, v in success_state_dict.items() if k in own and own[k].shape == v.shape}
    failure_model.load_state_dict(loadable, strict=False)
    missing = [k for k in own if k not in loadable]
    return len(loadable), missing


def save_failure_diffusion_model(model_dir: str, model: nn.Module, failure_args: dict, tag: str = ''):
    os.makedirs(model_dir, exist_ok=True)
    name = FAILURE_CKPT_NAME if not tag else FAILURE_CKPT_NAME.replace('.pth', f'_{tag}.pth')
    torch.save(model.state_dict(), os.path.join(model_dir, name))
    with open(os.path.join(model_dir, FAILURE_ARGS_NAME), 'w') as f:
        yaml.safe_dump(failure_args, f)


def load_failure_diffusion_model(model_dir: str, success_args: dict, state_dim: int, n_support_points: int,
                                 tensor_args) -> GaussianDiffusionModel:
    with open(os.path.join(model_dir, FAILURE_ARGS_NAME), 'r') as f:
        failure_args = yaml.safe_load(f)
    model = build_failure_diffusion_model(success_args, state_dim, n_support_points,
                                          ctx_emb_dim=failure_args['ctx_emb_dim'], tensor_args=tensor_args,
                                          encoder=failure_args.get('encoder', 'global'))
    state_dict = torch.load(os.path.join(model_dir, FAILURE_CKPT_NAME), map_location=tensor_args['device'])
    model.load_state_dict(state_dict)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ----------------------------------------------------------------------------------------------------------------------
# Guided sampling.
# ----------------------------------------------------------------------------------------------------------------------
class FailureGuidedDiffusion:
    """
    Wraps a success GaussianDiffusionModel and a failure GaussianDiffusionModel. Behaves like the success model
    (attribute access is delegated), except p_mean_variance() uses

        'cfg'    : eps_FI = eps_s + lambda_k * (eps_s - eps_f)     [default; negative-guidance / CFG form]
        'report' : eps_FI = eps_s - lambda_k * eps_f               [literal form in the project report]

        contrastive=True (needs a failure model trained with --ctx_dropout):
                 eps_FI = eps_s + lambda_k * (eps_f(null) - eps_f(tau_H))
                 Only the tau_H-dependent part of the failure prediction steers sampling; the generic "what failures
                 look like" direction (shared by eps_f(null) and eps_f(tau_H)) cancels.

    with lambda_k = scale (fixed) or lambda_k = alpha * (1 - cos(eps_s, eps_f)) (adaptive, per sample).

    The 'cfg' form keeps eps_FI an unbiased noise estimate when eps_s == eps_f (lambda * 0 = 0). The 'report' form
    shrinks eps_FI by (1 - lambda) in that case, which biases x0_hat even when the failure model has nothing to say.

    Interaction context is set per planning call via set_interaction_context(); if it is None (e.g. the
    highest-priority robot) sampling is exactly the baseline.
    """

    def __init__(self, success_model, failure_model,
                 scale: float = 1.0,
                 adaptive: bool = False,
                 alpha: float = 1.0,
                 form: str = 'cfg',
                 t_min: int = 0,
                 contrastive: bool = False):
        assert form in ('cfg', 'report'), form
        assert not (contrastive and form == 'report'), "contrastive guidance uses the 'cfg' form"
        assert success_model.n_diffusion_steps == failure_model.n_diffusion_steps
        assert torch.allclose(success_model.alphas_cumprod.cpu(), failure_model.alphas_cumprod.cpu())
        self.success_model = success_model
        self.failure_model = failure_model
        self.scale = scale
        self.adaptive = adaptive
        self.alpha = alpha
        self.form = form
        self.t_min = t_min
        self.contrastive = contrastive
        self._ctx_emb = None
        self._null_emb = None
        self.stats = []  # One dict per guided denoising step of the last call.

    def __getattr__(self, name):
        # Only called for attributes not found on this object: delegate to the success model.
        if name in ('success_model', 'failure_model'):
            raise AttributeError(name)
        return getattr(self.success_model, name)

    @torch.no_grad()
    def set_interaction_context(self, tau_H_normalized: Optional[torch.Tensor]):
        """tau_H_normalized: [N, H, D] normalized higher-priority trajectories in this model's frame, or None."""
        self.stats = []
        if tau_H_normalized is None or tau_H_normalized.shape[0] == 0:
            self._ctx_emb = self._null_emb = None
            return
        ctx = {'tau_H': tau_H_normalized.unsqueeze(0),
               'mask': torch.ones(1, tau_H_normalized.shape[0], dtype=torch.bool, device=tau_H_normalized.device)}
        self._ctx_emb = self.failure_model.context_model(ctx)
        self._null_emb = self.failure_model.context_model(null_context(ctx)) if self.contrastive else None

    @staticmethod
    def _expand(emb, batch_size):
        if isinstance(emb, dict):  # 'rel' encoder: raw tau_H, encoded inside the U-Net.
            return {'tau_H': emb['tau_H'].expand(batch_size, -1, -1, -1), 'mask': emb['mask'].expand(batch_size, -1)}
        h_t, h_g = emb
        return h_t.expand(batch_size, -1, -1), h_g.expand(batch_size, -1)

    @staticmethod
    def _cat(a, b):
        if isinstance(a, dict):
            return {k: torch.cat([a[k], b[k]]) for k in a}
        return tuple(torch.cat([u, v]) for u, v in zip(a, b))

    @torch.no_grad()
    def combine_eps(self, eps_s, eps_f, eps_ref=None):
        """eps_ref: the prediction eps_f is contrasted with (eps_s by default; eps_f(null) in contrastive mode)."""
        if eps_ref is None:
            eps_ref = eps_s
        B = eps_s.shape[0]
        cos = F.cosine_similarity(eps_s.reshape(B, -1), eps_f.reshape(B, -1), dim=-1)  # [B]
        if self.adaptive:
            lam = self.alpha * (1.0 - cos)
        else:
            lam = torch.full_like(cos, self.scale)
        lam_b = lam.view(B, *([1] * (eps_s.dim() - 1)))
        if self.form == 'cfg':
            eps = eps_s + lam_b * (eps_ref - eps_f)
        else:
            eps = eps_s - lam_b * eps_f
        return eps, lam, cos

    @torch.no_grad()
    def p_mean_variance(self, x, hard_conds, context, t):
        s = self.success_model
        ctx_s = s.context_model(context) if (context is not None and s.context_model is not None) else None
        eps = s.model(x, t, ctx_s)

        t_single = int(t[0].item())
        if self._ctx_emb is not None and t_single >= self.t_min and (self.scale != 0 or self.adaptive):
            B = x.shape[0]
            if self.contrastive:
                # One batched pass for eps_f(tau_H) and eps_f(null).
                ctx2 = self._cat(self._expand(self._ctx_emb, B), self._expand(self._null_emb, B))
                out = self.failure_model.model(torch.cat([x, x]), torch.cat([t, t]), ctx2)
                eps_f, eps_ref = out[:B], out[B:]
            else:
                eps_f, eps_ref = self.failure_model.model(x, t, self._expand(self._ctx_emb, B)), None
            eps, lam, cos = self.combine_eps(eps, eps_f, eps_ref)
            self.stats.append({'t': t_single, 'lambda_mean': lam.mean().item(), 'cos_mean': cos.mean().item()})

        x_recon = s.predict_start_from_noise(x, t=t, noise=eps)
        if s.clip_denoised:
            x_recon.clamp_(-1., 1.)
        return s.q_posterior(x_start=x_recon, x_t=x, t=t)
