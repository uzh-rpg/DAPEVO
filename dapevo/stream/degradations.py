"""Modality degradations for the training curriculum and the hard validation set.

Per-frame ops act on one RGB frame `(3, H, W)` in [0, 255] or one event voxel
`(V, H, W)` of raw counts. `apply_training_degradation` corrupts one modality of a
training clip at random; `HardScenario` applies a named, seeded scenario per frame.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# RandomState (training) or Generator (hard validation).
RNG = Union[np.random.RandomState, np.random.Generator]

# Named scenarios for the hard-augmented validation set.
SCENARIOS = (
    "clean",
    "dark_rgb",
    "dark_rgb_ramp",
    "noisy_rgb",
    "blur_rgb",
    "occlude_rgb",
    "dead_events",
    "noisy_events",
)

# Low-light model defaults (overridable via cfg in training).
_MAX_GAMMA = 3.0  # gamma at level=1 (gamma=1 is unchanged)
_MIN_GAIN = 0.05  # multiplicative gain at level=1
_READ_NOISE_STD = 5.0  # absolute Gaussian read noise, on the 0-255 scale

# Hard-validation strengths, harsher than the training defaults. Override via `params`.
HARD_DEFAULTS: Dict[str, float] = {
    "dark_level": 0.92,
    "read_noise_std": 18.0,
    "rgb_noise_std": 90.0,
    "max_gamma": _MAX_GAMMA,
    "min_gain": _MIN_GAIN,
    "ramp_max_level": 0.95,
    "blur_L": 0,  # 0 = random kernel per sequence; >0 = fixed length
    "occlude_frac_lo": 1.0 / 6,  # occlusion box size as a fraction of H/W
    "occlude_frac_hi": 1.0 / 3,
    "dead_events_frac": 0.4,
    "event_thin_keep": 0.25,
    "event_noise_std": 1.2,
}


# Seeding


def stable_hash(s: str) -> int:
    """Process-independent 63-bit hash of a string (Python's hash() is salted)."""
    digest = hashlib.sha1(s.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


# Atomic ops


def _level_to_gamma_gain(level: float, max_gamma: float, min_gain: float) -> Tuple[float, float]:
    """Map darkness `level` in [0, 1] to (gamma >= 1, gain <= 1)."""
    level = float(min(1.0, max(0.0, level)))
    gamma = 1.0 + level * (max_gamma - 1.0)
    gain = 1.0 - level * (1.0 - min_gain)
    return gamma, gain


def _randn_like(x: torch.Tensor, gen: RNG) -> torch.Tensor:
    """Standard-normal noise shaped like `x`, drawn on CPU and moved to x.device."""
    arr = gen.standard_normal(tuple(x.shape)).astype("float32")
    return torch.from_numpy(arr).to(x.device)


def _darken_frame(
    img: torch.Tensor,
    level: float,
    read_noise_std: float,
    gen: RNG,
    *,
    max_gamma: float = _MAX_GAMMA,
    min_gain: float = _MIN_GAIN,
) -> torch.Tensor:
    """Low light on one RGB frame `(3, H, W)` float in [0, 255]: gamma, gain, read noise."""
    gamma, gain = _level_to_gamma_gain(level, max_gamma, min_gain)
    x = (img.clamp(min=0.0) / 255.0).pow(gamma) * gain * 255.0
    if read_noise_std > 0.0:
        x = x + _randn_like(x, gen) * float(read_noise_std)
    return x.clamp(0.0, 255.0)


def _noise_frame(img: torch.Tensor, std: float, gen: RNG) -> torch.Tensor:
    """Additive Gaussian noise on one RGB frame `(3, H, W)`."""
    return (img + _randn_like(img, gen) * float(std)).clamp(0.0, 255.0)


def _line_kernel(L: int, theta: float, device, dtype) -> torch.Tensor:
    """Normalized motion-blur line kernel of length `L` at angle `theta`."""
    ker = torch.zeros(L, L, device=device, dtype=dtype)
    c = (L - 1) / 2.0
    for t in range(L):
        offset = t - c
        x = int(round(c + offset * math.cos(theta)))
        y = int(round(c + offset * math.sin(theta)))
        if 0 <= x < L and 0 <= y < L:
            ker[y, x] = 1.0
    return ker / max(ker.sum().item(), 1.0)


def _blur_frame(img: torch.Tensor, L: int, theta: float) -> torch.Tensor:
    """Directional motion blur on one RGB frame `(3, H, W)`."""
    ker = _line_kernel(L, theta, img.device, img.dtype)
    weight = ker.view(1, 1, L, L).expand(3, 1, L, L)
    x = F.conv2d(img.unsqueeze(0), weight, padding=L // 2, groups=3)
    return x.squeeze(0).clamp(0.0, 255.0)


def _occlude_frame(img: torch.Tensor, box: Tuple[int, int, int, int]) -> torch.Tensor:
    """Zero a rectangular region `box=(y0, x0, h, w)` of one RGB frame."""
    y0, x0, h, w = box
    out = img.clone()
    out[:, y0 : y0 + h, x0 : x0 + w] = 0.0
    return out


def _thin_voxel(vox: torch.Tensor, keep_frac: float, gen: RNG) -> torch.Tensor:
    """Randomly drop voxel entries, keeping a fraction `keep_frac`."""
    mask = gen.random(tuple(vox.shape)) < float(keep_frac)
    return vox * torch.from_numpy(mask.astype("float32")).to(vox.device)


def _voxel_noise(vox: torch.Tensor, std: float, gen: RNG) -> torch.Tensor:
    """Additive Gaussian noise on one event voxel `(V, H, W)`."""
    return vox + _randn_like(vox, gen) * float(std)


# Training curriculum


@dataclass
class DegradationConfig:
    """Training-degradation knobs. A strength is sampled per clip between `_lo` and the max."""

    rgb_degrade_prob: float = 0.0  # P(corrupt RGB) per clip
    event_degrade_prob: float = 0.0  # P(corrupt events) per clip; never both
    # Relative weight of each family when a modality is corrupted.
    rgb_degrade_families: Dict[str, float] = field(
        default_factory=lambda: {
            "dark": 0.4,
            "dark_ramp": 0.3,
            "noise": 0.1,
            "blur": 0.1,
            "occlude": 0.1,
        }
    )
    event_degrade_families: Dict[str, float] = field(
        default_factory=lambda: {"dropout": 0.4, "thin": 0.3, "noise": 0.3}
    )

    # RGB dark / dark_ramp
    degrade_level_lo: float = 0.5
    degrade_level_hi: float = 1.0
    max_gamma: float = _MAX_GAMMA
    min_gain: float = _MIN_GAIN
    read_noise_std: float = _READ_NOISE_STD
    read_noise_std_lo: Optional[float] = None  # None: 0.3 * read_noise_std

    # RGB noise
    rgb_noise_std: float = 35.0
    rgb_noise_lo: float = 15.0

    # Events
    event_dropout_frac: float = 0.4  # fraction of the clip zeroed
    event_dropout_frac_lo: Optional[float] = None  # None: 0.5 * event_dropout_frac
    event_thin_keep: float = 0.3  # keep fraction; lower is more aggressive
    event_thin_keep_lo: Optional[float] = None  # None: 0.5 * event_thin_keep
    event_noise_std: float = 0.5
    event_noise_std_lo: Optional[float] = None  # None: 0.3 * event_noise_std


def _u(rng: RNG, lo: float, hi: float) -> float:
    """Uniform sample in [lo, hi]; returns hi when the range is degenerate."""
    return float(rng.uniform(lo, hi)) if hi > lo else float(hi)


def _range(hi: float, lo: Optional[float], lo_frac: float = 0.3) -> Tuple[float, float]:
    """Sampling range (lo, hi); a `lo` of None means `lo_frac * hi`."""
    return (lo_frac * hi if lo is None else lo), hi


def _ramp_levels(n: int, rng: RNG, level_lo: float, level_hi: float) -> Tuple[np.ndarray, str]:
    """Per-frame darkness levels with random direction: darken / brighten / constant."""
    direction = str(rng.choice(["darken", "brighten", "constant"]))
    if direction == "constant" or n <= 1:
        lvl = float(rng.uniform(level_lo, level_hi))
        return np.full(n, lvl, dtype=np.float64), direction
    a = float(rng.uniform(level_lo, level_hi))
    b = float(rng.uniform(level_lo, level_hi))
    lo, hi = min(a, b), max(a, b)
    if direction == "darken":
        return np.linspace(lo, hi, n), direction
    return np.linspace(hi, lo, n), direction


# RGB families `_degrade_rgb_clip` implements; unknown names in a config raise.
RGB_DEGRADE_FAMILIES = ("dark", "dark_ramp", "noise", "blur", "occlude")


def _degrade_rgb_clip(
    images: torch.Tensor,
    rng: RNG,
    cfg: DegradationConfig,
) -> Tuple[torch.Tensor, str]:
    """Apply one RGB degradation family to a clip `(B, N, 3, H, W)`."""
    families = cfg.rgb_degrade_families
    unknown = sorted(set(families) - set(RGB_DEGRADE_FAMILIES))
    if unknown:
        raise ValueError(
            f"unknown rgb_degrade_families {unknown} (known: {', '.join(RGB_DEGRADE_FAMILIES)})"
        )
    fam = _weighted_choice(families, rng)
    B, N = images.shape[:2]
    out = images.clone()

    lvl_lo, lvl_hi = cfg.degrade_level_lo, cfg.degrade_level_hi

    if fam in ("dark", "dark_ramp"):
        # Read-noise std is sampled per clip.
        read_noise = _u(rng, *_range(cfg.read_noise_std, cfg.read_noise_std_lo))
        if fam == "dark":
            lvl = float(rng.uniform(lvl_lo, lvl_hi))
            levels = np.full(N, lvl)
            direction = "constant"
        else:
            levels, direction = _ramp_levels(N, rng, lvl_lo, lvl_hi)
        for b in range(B):
            for nf in range(N):
                out[b, nf] = _darken_frame(
                    out[b, nf],
                    float(levels[nf]),
                    read_noise,
                    rng,
                    max_gamma=cfg.max_gamma,
                    min_gain=cfg.min_gain,
                )
        return out, f"rgb:{fam}({direction},n={read_noise:.0f})"

    if fam == "noise":
        std = _u(rng, cfg.rgb_noise_lo, cfg.rgb_noise_std)
        for b in range(B):
            for nf in range(N):
                out[b, nf] = _noise_frame(out[b, nf], std, rng)
        return out, f"rgb:noise({std:.0f})"

    if fam == "blur":
        L = int(rng.choice([5, 7, 9, 11]))
        theta = float(rng.uniform(0.0, math.pi))
        for b in range(B):
            for nf in range(N):
                out[b, nf] = _blur_frame(out[b, nf], L, theta)
        return out, f"rgb:blur(L={L})"

    if fam == "occlude":
        H, W = images.shape[-2:]
        for b in range(B):
            for nf in range(N):
                h = int(rng.uniform(H / 8, H / 3))
                w = int(rng.uniform(W / 8, W / 3))
                y0 = int(rng.uniform(0, max(1, H - h)))
                x0 = int(rng.uniform(0, max(1, W - w)))
                out[b, nf] = _occlude_frame(out[b, nf], (y0, x0, h, w))
        return out, "rgb:occlude"

    return out, ""


def _degrade_events_clip(
    voxels: torch.Tensor,
    rng: RNG,
    cfg: DegradationConfig,
) -> Tuple[torch.Tensor, str]:
    """Apply one event degradation family to a clip `(B, N, V, H, W)`."""
    fam = _weighted_choice(cfg.event_degrade_families, rng)
    B, N = voxels.shape[:2]
    out = voxels.clone()

    if fam == "dropout":
        frac = _u(rng, *_range(cfg.event_dropout_frac, cfg.event_dropout_frac_lo, lo_frac=0.5))
        run = max(1, int(round(frac * N)))
        n0 = int(rng.uniform(0, max(1, N - run + 1)))
        out[:, n0 : n0 + run] = 0.0
        return out, f"evt:dropout([{n0},{n0 + run}))"

    if fam == "thin":
        keep = _u(rng, *_range(cfg.event_thin_keep, cfg.event_thin_keep_lo, lo_frac=0.5))
        for b in range(B):
            for nf in range(N):
                out[b, nf] = _thin_voxel(out[b, nf], keep, rng)
        return out, f"evt:thin({keep:.2f})"

    if fam == "noise":
        std = _u(rng, *_range(cfg.event_noise_std, cfg.event_noise_std_lo))
        for b in range(B):
            for nf in range(N):
                out[b, nf] = _voxel_noise(out[b, nf], std, rng)
        return out, f"evt:noise({std:.2f})"

    return out, ""


def _weighted_choice(weights: Dict[str, float], rng: RNG) -> str:
    keys = list(weights.keys())
    w = np.array([float(weights[k]) for k in keys], dtype=np.float64)
    if w.sum() <= 0:
        return keys[0]
    return str(rng.choice(keys, p=w / w.sum()))


def apply_training_degradation(
    images: torch.Tensor,
    voxels: torch.Tensor,
    mode: str,
    rng: RNG,
    cfg: DegradationConfig,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Randomly corrupt at most one modality of a `joint` clip; other modes pass through.

    `images` is `(B, N, 3, H, W)` in [0, 255], `voxels` is `(B, N, V, H, W)` raw counts.
    Returns `(images, voxels, tag)`; `tag` is "" if unchanged.
    """
    if mode != "joint":
        return images, voxels, ""
    p_rgb, p_evt = cfg.rgb_degrade_prob, cfg.event_degrade_prob
    if p_rgb <= 0.0 and p_evt <= 0.0:
        return images, voxels, ""

    u = float(rng.random()) if hasattr(rng, "random") else float(rng.random_sample())
    if u < p_rgb:
        images, tag = _degrade_rgb_clip(images, rng, cfg)
        return images, voxels, tag
    if u < p_rgb + p_evt:
        voxels, tag = _degrade_events_clip(voxels, rng, cfg)
        return images, voxels, tag
    return images, voxels, ""


# Hard-validation scenarios


class HardScenario:
    """Deterministic per-frame degradation for one sequence.

    Seeded by `(base_seed, seq_name, scenario)` with one seed per frame, so `apply(idx)`
    does not depend on call order.
    """

    def __init__(
        self,
        scenario: str,
        seq_name: str,
        base_seed: int,
        n_frames: int,
        params: Optional[Dict] = None,
    ):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choices: {SCENARIOS}")
        self.scenario = scenario
        self.n_frames = max(1, int(n_frames))
        seed = (int(base_seed) ^ stable_hash(seq_name) ^ stable_hash(scenario)) & ((1 << 63) - 1)
        gen = np.random.Generator(np.random.PCG64(seed))
        self.gen = gen
        self._frame_seeds = gen.integers(0, 2**63 - 1, size=self.n_frames, dtype=np.int64)

        p = {**HARD_DEFAULTS, **(params or {})}
        self._dark_level = float(p["dark_level"])
        self._read_noise = float(p["read_noise_std"])
        self._rgb_noise_std = float(p["rgb_noise_std"])
        self._max_gamma = float(p["max_gamma"])
        self._min_gain = float(p["min_gain"])
        _bl = int(p["blur_L"])
        self._blur_L = _bl if _bl > 0 else int(gen.choice([7, 9, 11]))
        self._blur_theta = float(gen.uniform(0.0, math.pi))
        self._occ_lo = float(p["occlude_frac_lo"])
        self._occ_hi = float(p["occlude_frac_hi"])
        # dark_rgb_ramp: clean to dark across the whole sequence.
        self._ramp = np.linspace(0.0, float(p["ramp_max_level"]), self.n_frames)
        # dead_events: zero a contiguous central run of frames.
        run = max(1, int(round(float(p["dead_events_frac"]) * self.n_frames)))
        self._dead_lo = (self.n_frames - run) // 2
        self._dead_hi = self._dead_lo + run
        self._evt_thin_keep = float(p["event_thin_keep"])
        self._evt_noise_std = float(p["event_noise_std"])

    def _frame_gen(self, idx: int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(int(self._frame_seeds[idx % self.n_frames])))

    def apply(
        self,
        frame: Optional[torch.Tensor],
        voxel: Optional[torch.Tensor],
        idx: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Degrade one `(3, H, W)` RGB frame and/or `(V, H, W)` voxel; either may be None.

        The RGB dtype is preserved (uint8 in, uint8 out).
        """
        s = self.scenario
        if s == "clean":
            return frame, voxel

        # RGB scenarios
        if frame is not None and s in (
            "dark_rgb",
            "dark_rgb_ramp",
            "noisy_rgb",
            "blur_rgb",
            "occlude_rgb",
        ):
            was_uint8 = frame.dtype == torch.uint8
            x = frame.float()
            g = self._frame_gen(idx)
            if s == "dark_rgb":
                x = _darken_frame(
                    x,
                    self._dark_level,
                    self._read_noise,
                    g,
                    max_gamma=self._max_gamma,
                    min_gain=self._min_gain,
                )
            elif s == "dark_rgb_ramp":
                x = _darken_frame(
                    x,
                    float(self._ramp[idx % self.n_frames]),
                    self._read_noise,
                    g,
                    max_gamma=self._max_gamma,
                    min_gain=self._min_gain,
                )
            elif s == "noisy_rgb":
                x = _noise_frame(x, self._rgb_noise_std, g)
            elif s == "blur_rgb":
                x = _blur_frame(x, self._blur_L, self._blur_theta)
            elif s == "occlude_rgb":
                H, W = x.shape[-2:]
                h = int(g.uniform(H * self._occ_lo, H * self._occ_hi))
                w = int(g.uniform(W * self._occ_lo, W * self._occ_hi))
                y0 = int(g.uniform(0, max(1, H - h)))
                x0 = int(g.uniform(0, max(1, W - w)))
                x = _occlude_frame(x, (y0, x0, h, w))
            frame = x.round().clamp(0, 255).to(torch.uint8) if was_uint8 else x

        # Event scenarios
        if voxel is not None and s in ("dead_events", "noisy_events"):
            g = self._frame_gen(idx)
            if s == "dead_events":
                if self._dead_lo <= (idx % self.n_frames) < self._dead_hi:
                    voxel = torch.zeros_like(voxel)
            elif s == "noisy_events":
                voxel = _voxel_noise(
                    _thin_voxel(voxel, self._evt_thin_keep, g), self._evt_noise_std, g
                )

        return frame, voxel


def apply_hard_scenario(
    frames: torch.Tensor,
    voxels: torch.Tensor,
    scenario: str,
    seq_name: str,
    base_seed: int = 1234,
    params: Optional[Dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply a `HardScenario` to short clip tensors `(N, 3, H, W)` / `(N, V, H, W)`.

    For full sequences call `HardScenario.apply` per packet instead.
    """
    n = frames.shape[0]
    sc = HardScenario(scenario, seq_name, base_seed, n, params=params)
    out_f = frames.clone()
    out_v = voxels.clone()
    for i in range(n):
        f, v = sc.apply(out_f[i], out_v[i], i)
        out_f[i] = f
        out_v[i] = v
    return out_f, out_v
