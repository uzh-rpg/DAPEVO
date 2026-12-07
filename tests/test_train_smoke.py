"""Both training recipes, run for a few steps on a tiny synthetic TartanEvent tree.

Each stage must train exactly the weights it claims to and leave the rest bit-identical.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_TRAIN = Path(__file__).resolve().parents[1] / "configs" / "train"
SEQ = "synthetic/Easy/P000"
H, W, V = 120, 160, 5  # raw frames on disk; crop_size below is smaller
N_SEQ = 32  # frames in the sequence
SHIFT_PX = 3  # per-frame image shift == the induced flow
DEPTH_M = 10.0
STEPS = 3

FUSION = ("update.gate.", "fuse_inp.")
EVT_PARTS = ("patchify_evt.fnet.", "patchify_evt.inet.", "patchify_evt.scorer.")


def _write_tree(root: Path) -> dict:
    """Write one sequence: a textured fronto-parallel plane seen by a camera sliding right."""
    from dapevo.training.dataset_tartan_event import TARTAN_INTRINSICS

    data, prevox = root / "data", root / "prevox"
    seq, vox = data / SEQ, prevox / SEQ
    for d in (seq / "image_left", seq / "depth_left", vox / "voxels"):
        d.mkdir(parents=True)

    rng = np.random.default_rng(0)
    tex = rng.uniform(0, 255, (H, W + (N_SEQ + 1) * SHIFT_PX, 3)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.5)
    frames = [tex[:, k * SHIFT_PX : k * SHIFT_PX + W] for k in range(N_SEQ + 1)]
    log_gray = [np.log1p(f.mean(-1)) for f in frames]
    ramp = np.linspace(0.2, 1.0, V, dtype=np.float32)[:, None, None]

    for i in range(N_SEQ):
        cv2.imwrite(str(seq / "image_left" / f"{i:06d}_left.png"), frames[i + 1].astype(np.uint8))
        np.save(
            seq / "depth_left" / f"{i:06d}_left_depth.npy", np.full((H, W), DEPTH_M, np.float32)
        )
        with h5py.File(vox / "voxels" / f"{i:06d}_left.h5", "w") as f:
            f["voxel"] = (ramp * (log_gray[i + 1] - log_gray[i])).astype(np.float32)

    # TartanAir NED camera-to-world: the loader maps NED y (east) onto camera x.
    poses = np.zeros((N_SEQ, 7), np.float32)
    poses[:, 1] = np.arange(N_SEQ) * SHIFT_PX * DEPTH_M / TARTAN_INTRINSICS[0]
    poses[:, 6] = 1.0
    np.savetxt(seq / "pose_left.txt", poses)

    split = root / "split.txt"
    split.write_text(SEQ + "\n")
    return {"data_root": str(data), "prevox_root": str(prevox), "split": str(split)}


def _cfg(config: str, tree: dict, out_dir: Path, **over):
    """A shipped train config shrunk to a smoke run on the synthetic tree."""
    from dapevo.training.config import load_train_config

    return load_train_config(
        _TRAIN / config,
        {
            "data_root": tree["data_root"],
            "prevox_root": tree["prevox_root"],
            "train_split": tree["split"],
            "val_split": tree["split"],
            "val_iters": 1,
            "val_num_workers": 0,
            "num_workers": 0,
            "out_dir": str(out_dir),
            "wandb": False,
            "n_frames": 10,
            "unroll_steps": 10,
            "crop_size": [96, 128],
            # Flow thresholds scaled to the synthetic motion (SHIFT_PX per frame).
            "fmin": 2.0,
            "fmax": 10.0,
            "steps": STEPS,
            "save_every": STEPS,
            **over,
        },
    )


def _net(cfg):
    """A DAPEVONet built from the same config keys the recipes read."""
    from dapevo.models.vonet import DAPEVONet

    return DAPEVONet(
        P=cfg.P,
        event_voxel_bins=cfg.event_voxel_bins,
        event_patch_selector=cfg.event_patch_selector,
        event_fnet_dim=cfg.event_fnet_dim,
    )


def _run(cfg) -> dict:
    """Dispatch a config the way scripts/train.py does and return its final checkpoint."""
    from dapevo.training.recipes import RECIPES

    torch.manual_seed(0)
    np.random.seed(0)
    RECIPES[cfg.recipe](cfg)
    out = Path(cfg.out_dir)
    assert (out / f"{cfg.name}_{STEPS:06d}.pth").is_file()
    final = out / f"{cfg.name}_final.pth"
    assert final.is_file()
    return torch.load(final, map_location="cpu", weights_only=False)


def _tensors(obj):
    """Every tensor nested anywhere in a checkpoint payload."""
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def _assert_finite_and_stepped(ckpt: dict, group: str) -> None:
    """No NaN/inf anywhere, and `group` took an optimizer step on every training step."""
    assert ckpt["steps"] == STEPS
    assert all(torch.isfinite(t).all() for t in _tensors(ckpt) if t.is_floating_point())
    opt = ckpt["optimizer_state_dict"]
    (pg,) = [g for g in opt["param_groups"] if g["name"] == group]
    stepped = {int(opt["state"][i]["step"]) if i in opt["state"] else 0 for i in pg["params"]}
    assert stepped == {STEPS}, f"{group}: optimizer step counts {stepped}, expected {STEPS}"


def _changed(a: dict, b: dict, prefixes) -> list:
    """Keys under `prefixes` whose tensors differ between two state dicts."""
    return [k for k in a if k.startswith(tuple(prefixes)) and not torch.equal(a[k], b[k])]


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> dict:
    """The synthetic TartanEvent tree, shared by every run in the module."""
    return _write_tree(tmp_path_factory.mktemp("tartan"))


@pytest.fixture(scope="module")
def stage1(tree, tmp_path_factory) -> dict:
    """Stage 1 on a fake DPVO warm start: config, initial state and final checkpoint."""
    from dapevo.training.recipes import event

    root = tmp_path_factory.mktemp("stage1")
    cfg = _cfg(
        "stage1_event.yaml",
        tree,
        root / "out",
        dpvo_ckpt=str(root / "dpvo.pth"),
        structure_only_iters=1,
        rand_voxel_aug_start_step=1,
    )

    # A DPVO release file: `module.`-prefixed `patchify.*` + `update.*`, no gate,
    # and the `update.lmbda` head the loader must drop.
    torch.manual_seed(1)
    sd = _net(cfg).state_dict()
    dpvo = {
        f"patchify.{k[len('patchify_rgb.') :]}": v
        for k, v in sd.items()
        if k.startswith("patchify_rgb.")
    }
    dpvo.update(
        {
            k: v
            for k, v in sd.items()
            if k.startswith("update.") and not k.startswith("update.gate.")
        }
    )
    torch.save(
        {f"module.{k}": v for k, v in dpvo.items()}
        | {"module.update.lmbda.0.weight": torch.zeros(1, 1)},
        cfg.dpvo_ckpt,
    )

    init = {}
    real = event.load_dpvo_warm_start

    def spy(net, path, **kw):
        n = real(net, path, **kw)
        init.update({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        return n

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(event, "load_dpvo_warm_start", spy)
        ckpt = _run(cfg)
    return {
        "cfg": cfg,
        "warm": sd,
        "dpvo_keys": dpvo.keys(),
        "init": init,
        "ckpt": ckpt,
        "final": Path(cfg.out_dir) / f"{cfg.name}_final.pth",
    }


def test_stage1_trains_only_the_event_patchifier(stage1):
    ckpt, init, warm = stage1["ckpt"], stage1["init"], stage1["warm"]
    out = ckpt["model_state_dict"]
    _assert_finite_and_stepped(ckpt, "evt_patch")

    # The warm start loaded every DPVO key; the frozen update operator (gate included)
    # and RGB patchifier are bit-identical after training.
    loaded = [
        f"patchify_rgb.{k[len('patchify.') :]}" if k.startswith("patchify.") else k
        for k in stage1["dpvo_keys"]
    ]
    assert all(torch.equal(init[k], warm[k].cpu()) for k in loaded)
    assert _changed(out, init, ("update.", "patchify_rgb.", "fuse_inp.")) == []

    # Each trainable piece of the event patchifier moved.
    for part in EVT_PARTS:
        assert _changed(out, init, [part]), f"{part}* did not train"

    res = _net(stage1["cfg"]).load_state_dict(out, strict=False)
    assert res.missing_keys == [] and res.unexpected_keys == []


def test_stage2_trains_only_the_fusion_weights(stage1, tree, tmp_path):
    cfg = _cfg(
        "stage2_fusion.yaml",
        tree,
        tmp_path / "out",
        stage1_ckpt=str(stage1["final"]),
        degrade_start_step=1,
        unfreeze_update_at=10 * STEPS,
    )
    ckpt = _run(cfg)
    s1, out = stage1["ckpt"]["model_state_dict"], ckpt["model_state_dict"]
    _assert_finite_and_stepped(ckpt, "fusion")

    assert _changed(out, s1, ("patchify_rgb.", "patchify_evt.")) == []
    for part in FUSION:
        assert _changed(out, s1, [part]), f"{part}* did not train"
    body = [k for k in _changed(out, s1, ["update."]) if not k.startswith("update.gate.")]
    assert body == [], "update body moved before unfreeze_update_at"


def test_stage2_releases_the_update_body_at_unfreeze_update_at(stage1, tree, tmp_path):
    cfg = _cfg(
        "stage2_fusion.yaml",
        tree,
        tmp_path / "out",
        stage1_ckpt=str(stage1["final"]),
        val_split=None,
        unfreeze_update_at=1,
    )
    ckpt = _run(cfg)
    s1, out = stage1["ckpt"]["model_state_dict"], ckpt["model_state_dict"]
    _assert_finite_and_stepped(ckpt, "fusion")

    assert _changed(out, s1, ("patchify_rgb.", "patchify_evt.")) == []
    body = [k for k in _changed(out, s1, ["update."]) if not k.startswith("update.gate.")]
    assert body, "update body did not train after unfreeze_update_at"
