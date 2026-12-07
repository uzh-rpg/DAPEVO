"""TartanEvent preprocessing keeps the <scene>/<level>/<P00N> layout under --out_root."""

from pathlib import Path

from dapevo.datasets.registry import load_preprocess_spec
from dapevo.training.dataset_tartan_event import TartanEventDataset


def test_out_name_keeps_scene_level_and_sequence():
    spec = load_preprocess_spec("tartan")
    root = Path("/data/TartanEvent")
    a = spec.out_name(root / "abandonedfactory" / "Easy" / "P000")
    b = spec.out_name(root / "hospital" / "Easy" / "P000")
    assert a == str(Path("abandonedfactory/Easy/P000"))
    assert a != b, "two scenes' P000 would overwrite each other"


def test_out_layout_is_what_training_discovers(tmp_path):
    """The loader globs `prevox_root/*/*/*` for a `voxels/` dir; the output must match."""
    spec = load_preprocess_spec("tartan")
    for scene in ("abandonedfactory", "hospital"):
        out = tmp_path / spec.out_name(Path("/src") / scene / "Hard" / "P001")
        (out / "voxels").mkdir(parents=True)
    ds = TartanEventDataset.__new__(TartanEventDataset)
    ds.prevox_root, ds.evt_subdir = tmp_path, "voxels"
    found = ds._discover_all_sequences()
    assert found == ["abandonedfactory/Hard/P001", "hospital/Hard/P001"]
