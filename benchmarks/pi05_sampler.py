"""Explicit pi0.5 flow sampling for the baselines that read inside the sampler.

AAC and TDHD denoise several noise draws, ChunkTrust and DVAC read the velocity of
every Euler step, and AutoHorizon reads the self-attention of the action expert.
:func:`sample` re-implements ``PI05Pytorch.sample_actions`` of LeRobot (eager, no
``torch.compile``) with a hook on every step. Nothing in LeRobot is modified.
"""

from __future__ import annotations

import numpy as np
import torch
from lerobot.configs import FeatureType
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class Recorder:
    """``x_t``, ``v_t`` and ``t`` of every denoising step (batch size 1)."""

    def __init__(self) -> None:
        self.xs: list[torch.Tensor] = []
        self.vs: list[torch.Tensor] = []
        self.ts: list[float] = []

    def record(self, x: torch.Tensor, v: torch.Tensor, time: float) -> None:
        self.xs.append(x.detach().clone())
        self.vs.append(v.detach().clone())
        self.ts.append(float(time))


def _repeat(batch: dict, copies: int) -> dict:
    def expand(value):
        if isinstance(value, torch.Tensor) and value.ndim and int(value.shape[0]) == 1:
            return value.expand(copies, *value.shape[1:])
        return value

    return {
        key: [expand(item) for item in value] if isinstance(value, (list, tuple)) else expand(value)
        for key, value in batch.items()
    }


@torch.no_grad()
def _denoise(policy, batch: dict, noise: torch.Tensor, recorder: Recorder | None) -> torch.Tensor:
    """Euler sampling from ``noise`` (time 1 -> 0) in the model's normalized space."""
    model = policy.model
    images, img_masks = policy._preprocess_images(batch)  # noqa: SLF001
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    )
    attention = model._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks))  # noqa: SLF001
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=attention,
        position_ids=torch.cumsum(prefix_pad_masks, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    steps = int(policy.config.num_inference_steps)
    dt, x = -1.0 / steps, noise
    for step in range(steps):
        time = 1.0 + step * dt
        t = torch.tensor(time, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        v = model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=x, timestep=t)
        if recorder is not None:
            recorder.record(x, v, time)
        x = x + dt * v
    return x


def _unnormalize(postprocess, actions: torch.Tensor) -> torch.Tensor:
    step = next(s for s in postprocess.steps if ACTION in (getattr(s, "_tensor_stats", None) or {}))
    return step._apply_transform(actions, ACTION, FeatureType.ACTION, inverse=True)  # noqa: SLF001


def sample(policy, noise: torch.Tensor, *, recorder: Recorder | None = None, micro_batch: int = 8) -> torch.Tensor:
    """Raw action chunks ``[n, L, D]`` for the last observation of ``policy`` and noise ``[n, L, max_action_dim]``."""
    dim = int(policy.config.output_features[ACTION].shape[0])
    n = int(noise.shape[0])
    micro = max(1, min(int(micro_batch), n))
    chunks = []
    for start in range(0, n, micro):
        stop = min(start + micro, n)
        x = _denoise(policy.policy, _repeat(policy.last_batch, stop - start), noise[start:stop], recorder)
        chunks.append(_unnormalize(policy.postprocess, x[:, :, :dim]))
    return torch.cat(chunks, dim=0)


class AttentionProbe:
    """Head- and block-averaged action self-attention of the action expert at one denoising step.

    Forward hooks recompute the attention weights from the projections and the
    prefix cache that the model just used; the sampled actions do not change.
    """

    def __init__(self, policy, step: int = 2) -> None:
        from transformers.models.gemma import modeling_gemma

        self._gemma = modeling_gemma
        self.model = policy.policy.model.paligemma_with_expert.gemma_expert.model
        self.step = int(step)
        self.matrix: np.ndarray | None = None
        self._handles, self._maps, self._count = [], [], 0

    def __enter__(self) -> AttentionProbe:
        self._handles = [
            layer.self_attn.register_forward_hook(self._hook, with_kwargs=True) for layer in self.model.layers
        ]
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _hook(self, module, args, kwargs, output) -> None:
        layer = int(getattr(module, "layer_idx", 0))
        if layer == 0:
            self._maps = []
        if self._count == self.step:
            self._maps.append(self._attention(module, args, kwargs))
        if layer == len(self.model.layers) - 1:
            if self._count == self.step and self._maps:
                self.matrix = np.stack(self._maps, axis=0).mean(axis=0)
            self._count += 1

    def _attention(self, module, args, kwargs) -> np.ndarray:
        gemma = self._gemma
        hidden = args[0] if args else kwargs["hidden_states"]
        query = module.q_proj(hidden).view(*hidden.shape[:-1], -1, int(module.head_dim)).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        query, _ = gemma.apply_rotary_pos_emb(query, query, cos, sin)
        cache = kwargs["past_key_values"]
        layers = getattr(cache, "layers", None)
        keys = layers[int(module.layer_idx)].keys if layers is not None else cache.key_cache[int(module.layer_idx)]
        keys = gemma.repeat_kv(keys, int(module.num_key_value_groups))
        weights = torch.matmul(query, keys.transpose(2, 3)) * float(module.scaling)
        mask = kwargs.get("attention_mask")
        if mask is not None:
            weights = weights + mask[..., : keys.shape[-2]]
        weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
        block = weights[..., -int(query.shape[-2]) :].detach().float().cpu().numpy()
        return (block[0] if block.ndim == 4 else block).mean(axis=0)
