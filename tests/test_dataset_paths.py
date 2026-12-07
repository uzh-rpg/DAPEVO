"""Resolution of `<family>:<name>` sequence references to paths (CPU-only)."""

from __future__ import annotations

from pathlib import Path

import pytest

from dapevo.datasets import paths as dp

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "configs" / "datasets"
REGISTRIES = sorted(
    p for p in DATASETS.glob("*.yaml") if p.name not in ("roots.yaml", "roots.example.yaml")
)


@pytest.fixture()
def fake_family(tmp_path, monkeypatch):
    """A family whose registry + root are both redirected into tmp_path."""
    datasets = tmp_path / "configs" / "datasets"
    datasets.mkdir(parents=True)
    (datasets / "demo.yaml").write_text(
        'sequence_dir: "{name}_rec"\n'
        "rgb_ext: .png\n"
        "timestamps: images_timestamps_us.txt\n"
        "sequences:\n"
        "  seq_01: {start_index: 100, max_packets: 1000}\n"
        "  seq_02: {start_index: 7, max_packets: 0}\n"
    )
    monkeypatch.setattr(dp, "_DATASETS_DIR", datasets)
    monkeypatch.setattr(dp, "_ROOTS_FILE", datasets / "roots.yaml")
    monkeypatch.delenv("DAPEVO_DEMO_ROOT", raising=False)
    return datasets


def _roots(fake_family, text="demo: /data/demo_root\n"):
    (fake_family / "roots.yaml").write_text(text)


def test_a_bare_path_is_untouched(fake_family):
    cfg = {"sequence": "/abs/seq", "timestamps": "/abs/seq/ts.txt", "stride": 2}
    assert dp.resolve(dict(cfg)) == cfg


def test_reference_expands_to_paths_and_clip(fake_family):
    _roots(fake_family)

    out = dp.resolve({"sequence": "demo:seq_01"})

    assert out["sequence"] == "/data/demo_root/seq_01_rec"  # sequence_dir template
    assert out["timestamps"] == "/data/demo_root/seq_01_rec/images_timestamps_us.txt"
    assert out["rgb_ext"] == ".png"  # layout default
    assert (out["start_index"], out["max_packets"]) == (100, 1000)  # the registry row
    assert out["sequence_ref"] == "demo:seq_01"


def test_caller_overrides_the_registry(fake_family):
    _roots(fake_family)

    out = dp.resolve(
        {
            "sequence": "demo:seq_01",
            "timestamps": "custom/other_ts.txt",
            "rgb_ext": ".jpg",
            "max_packets": 42,
        }
    )

    assert out["timestamps"] == "/data/demo_root/seq_01_rec/custom/other_ts.txt"
    assert out["rgb_ext"] == ".jpg"
    assert out["max_packets"] == 42


def test_absolute_values_pass_through(fake_family):
    _roots(fake_family)

    out = dp.resolve({"sequence": "demo:seq_01", "timestamps": "/tmp/ts.txt"})

    assert out["timestamps"] == "/tmp/ts.txt"


def test_env_var_overrides_roots_file(fake_family, monkeypatch):
    _roots(fake_family)
    monkeypatch.setenv("DAPEVO_DEMO_ROOT", "/mnt/fast/demo")

    out = dp.resolve({"sequence": "demo:seq_01"})

    assert out["sequence"] == "/mnt/fast/demo/seq_01_rec"


def test_missing_roots_file_names_the_fix(fake_family):
    with pytest.raises(FileNotFoundError, match="roots.example.yaml"):
        dp.resolve({"sequence": "demo:seq_01"})


def test_family_absent_from_roots_names_the_key(fake_family):
    _roots(fake_family, "other: /data/other\n")

    with pytest.raises(KeyError, match="demo"):
        dp.resolve({"sequence": "demo:seq_01"})


def test_unknown_family_is_rejected(fake_family):
    _roots(fake_family, "nope: /data/nope\n")

    with pytest.raises(FileNotFoundError, match="Unknown dataset family"):
        dp.resolve({"sequence": "nope:seq_01"})


def test_unknown_sequence_lists_the_known_ones(fake_family):
    _roots(fake_family)

    with pytest.raises(KeyError, match="seq_01"):
        dp.resolve({"sequence": "demo:seq_99"})
