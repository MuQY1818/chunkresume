"""Chunking policies used in the paper.

``LeRobotPolicy`` wraps the ACT and pi0.5 checkpoints (LeRobot) and
``OpenPIPolicy`` wraps the official pi0 ALOHA checkpoint (OpenPI). Calling a
policy with an :class:`~benchmarks.envs.Observation` returns one float32 chunk
of shape ``[chunk_length, action_dim]``.

pi0.5 samples from noise. To make runs reproducible and to give every executor
the same chunk at the same query, the noise of query ``i`` in episode ``seed`` is
drawn from a generator seeded with ``(seed * 1000003 + i) mod 2^31``.

``device`` is ``auto``, ``cuda[:i]``, ``musa[:i]`` (Moore Threads, through
``torch_musa``) or ``cpu``; see :mod:`benchmarks.device`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import device as devices
from .envs import Observation


def query_noise(seed: int, index: int, shape: tuple[int, ...], device):
    return devices.randn(shape, (int(seed) * 1000003 + int(index)) & 0x7FFFFFFF, device)


def _has_step(checkpoint: Path, name: str) -> bool:
    import json

    path = checkpoint / "policy_preprocessor.json"
    return path.exists() and any(s.get("registry_name") == name for s in json.loads(path.read_text()).get("steps", []))


class LeRobotPolicy:
    def __init__(self, checkpoint: str | Path, device: str = "auto", tokenizer: str | None = None, image_size=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        device = devices.resolve(device)
        self.torch = torch
        self.checkpoint = Path(checkpoint)
        config = PreTrainedConfig.from_pretrained(str(checkpoint))
        # LeRobot loads the weights on config.device. Backends it does not know (MUSA) load on the CPU first.
        config.device = "cpu" if device.startswith("musa") else device
        self.kind = config.type
        overrides = {}
        if not device.startswith("cuda") and _has_step(self.checkpoint, "device_processor"):
            # The saved preprocessor moves inputs to CUDA; send them to the chosen device instead.
            overrides["device_processor"] = {"device": device}
        if self.kind == "act":
            config.use_amp = device.startswith("cuda")
        elif self.kind == "pi05":
            # Eager sampling: one numerical path for every condition.
            config.compile_model = False
            torch.set_float32_matmul_precision("high")
            if tokenizer is not None:
                # The checkpoint names a gated PaliGemma repo; its tokenizer is the Gemma one.
                overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer)}
        self.policy = get_policy_class(config.type).from_pretrained(str(checkpoint), config=config)
        config.device = device
        self.policy.to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(checkpoint), preprocessor_overrides=overrides or None
        )
        self.config = config
        self.device = device
        self.image_size = image_size
        self.seed = 0
        self.n_queries = 0
        # A pi0.5 baseline that reads inside the sampler sets this to its own sampling function.
        self.sampler = None

    def reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.n_queries = 0
        self.policy.reset()

    def raw_batch(self, obs: Observation) -> dict:
        """Un-batched policy input before the LeRobot preprocessor: state, task, images in [0, 1]."""
        from PIL import Image

        torch = self.torch
        batch = {"observation.state": torch.from_numpy(obs.state.astype(np.float32)), "task": [obs.instruction]}
        for camera, image in obs.images.items():
            if self.image_size is not None:
                image = np.asarray(Image.fromarray(image).resize(self.image_size, Image.Resampling.BILINEAR))
            image = image.astype(np.float32) / 255.0
            batch[f"observation.images.{camera}"] = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return batch

    def noise(self, n: int = 1, stream: int = 0):
        """Noise of the current query; ``stream`` offsets the seed for an independent draw."""
        shape = (n, int(self.config.chunk_size), int(self.config.max_action_dim))
        return query_noise(self.seed + stream, self.n_queries, shape, next(self.policy.parameters()).device)

    def to_numpy(self, actions) -> np.ndarray:
        array = actions.detach().float().cpu().numpy()
        return array[0] if array.ndim == 3 else array

    def __call__(self, obs: Observation) -> np.ndarray:
        """Return the chunk for ``obs``. The inputs of the last query stay available to the baselines."""
        torch = self.torch
        self.last_raw = self.raw_batch(obs)
        self.last_batch = self.preprocess(self.last_raw)
        if self.sampler is not None:
            chunk = self.to_numpy(self.sampler(self))
        else:
            with torch.inference_mode():
                if self.kind == "pi05":
                    actions = self.policy.predict_action_chunk(self.last_batch, noise=self.noise())
                else:
                    actions = self.policy.predict_action_chunk(self.last_batch)
            chunk = self.to_numpy(self.postprocess(actions))
        self.n_queries += 1
        return chunk.astype(np.float32)

    # ------------------------------------------------------------------ inputs of the baselines
    def _rng(self, salt: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.query_index, salt]))

    def latent_samples(self, n: int, z_scale: float = 1.0) -> np.ndarray:
        """ACT chunks ``[n, L, D]`` for ``n`` random CVAE latents at the last query (AAC on ACT)."""
        from .baselines.act_latent import decode_latents

        torch = self.torch
        device = next(self.policy.parameters()).device
        z = torch.as_tensor(
            self._rng(41).standard_normal((n, int(self.config.latent_dim))), dtype=torch.float32, device=device
        )
        with torch.inference_mode():
            samples = decode_latents(self.policy, self.last_batch, z * z_scale)
        return self.postprocess(samples).detach().float().cpu().numpy()

    def perturbed_chunk(self, eps_img: float, eps_state: float) -> np.ndarray:
        """ACT chunk for the last observation plus Gaussian noise (TDHD on ACT)."""
        torch = self.torch
        rng = self._rng(48)
        noisy = {}
        for key, value in self.last_raw.items():
            if key.startswith("observation.images.") or key == "observation.state":
                noise = torch.as_tensor(rng.standard_normal(tuple(value.shape)), dtype=value.dtype)
                if key == "observation.state":
                    value = value + float(eps_state) * noise
                else:
                    value = (value + float(eps_img) * noise).clamp_(0.0, 1.0)
            noisy[key] = value
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(self.preprocess(noisy))
        return self.to_numpy(self.postprocess(actions)).astype(np.float32)

    @property
    def query_index(self) -> int:
        """Index of the last query in the episode."""
        return self.n_queries - 1


class OpenPIPolicy:
    """The official OpenPI ``pi0_aloha_sim`` checkpoint (JAX), as in ``openpi/examples/aloha_sim``."""

    def __init__(self, checkpoint: str | Path, config_name: str = "pi0_aloha_sim"):
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        self.policy = policy_config.create_trained_policy(openpi_config.get_config(config_name), str(checkpoint))
        self.checkpoint = Path(checkpoint)

    def reset(self, seed: int) -> None:
        pass

    def __call__(self, obs: Observation) -> np.ndarray:
        from openpi_client import image_tools

        image = image_tools.convert_to_uint8(image_tools.resize_with_pad(obs.images["top"], 224, 224))
        x = {"state": obs.state.astype(np.float32), "images": {"cam_high": np.transpose(image, (2, 0, 1))}}
        return np.asarray(self.policy.infer(x)["actions"])[:, :14].astype(np.float32)
