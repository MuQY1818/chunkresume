"""ACT inference with an explicit CVAE latent ``z`` (LeRobot pins ``z = 0`` at inference).

Re-implements ``ACTModel.forward`` so that ``n`` latents can be decoded from one observation;
the image and state tokens are computed once.
"""

from __future__ import annotations

import einops
import torch
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE


@torch.no_grad()
def decode_latents(policy, batch: dict, z: torch.Tensor) -> torch.Tensor:
    """Normalized action chunks ``[n, chunk_size, action_dim]`` for latents ``z`` of shape ``[n, latent_dim]``."""
    model, cfg = policy.model, policy.model.config
    images = batch[OBS_IMAGES] if OBS_IMAGES in batch else [batch[key] for key in cfg.image_features]
    if not isinstance(images, (list, tuple)):
        images = [images]
    n = int(z.shape[0])
    weight = model.encoder_1d_feature_pos_embed.weight
    tokens = [model.encoder_latent_input_proj(z), model.encoder_robot_state_input_proj(batch[OBS_STATE]).expand(n, -1)]
    pos = [weight[0].unsqueeze(0).expand(n, -1), weight[1].unsqueeze(0).expand(n, -1)]
    for image in images:
        feature = model.backbone(image)["feature_map"]
        feature_pos = model.encoder_cam_feat_pos_embed(feature).to(dtype=feature.dtype)
        feature = einops.rearrange(model.encoder_img_feat_input_proj(feature), "b c h w -> (h w) b c")
        feature_pos = einops.rearrange(feature_pos, "b c h w -> (h w) b c")
        tokens.extend(list(feature.expand(feature.shape[0], n, feature.shape[2])))
        pos.extend(list(feature_pos.expand(feature_pos.shape[0], n, feature_pos.shape[2])))
    tokens, pos = torch.stack(tokens, axis=0), torch.stack(pos, axis=0)
    encoded = model.encoder(tokens, pos_embed=pos)
    decoder_in = torch.zeros((cfg.chunk_size, n, cfg.dim_model), dtype=tokens.dtype, device=tokens.device)
    decoded = model.decoder(
        decoder_in, encoded, encoder_pos_embed=pos, decoder_pos_embed=model.decoder_pos_embed.weight.unsqueeze(1)
    )
    return model.action_head(decoded.transpose(0, 1))
