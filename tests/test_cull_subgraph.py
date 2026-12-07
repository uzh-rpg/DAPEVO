"""`keyframe_culling='subgraph'`: each candidate is measured in its own modality's subgraph.

`_cull_neighbors` is index bookkeeping, so it is tested on a stub, not a tracker run.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from dapevo.config import DAPEVOConfig
from dapevo.models.tracker import DAPEVOTracker


class _Stub:
    """Minimal stand-in carrying only the attributes `_cull_neighbors` reads."""

    _cull_neighbors = DAPEVOTracker._cull_neighbors
    _validate_culling_policy = DAPEVOTracker._validate_culling_policy

    def __init__(self, has_rgb, patch_lifetime=13):
        # `_cull_neighbors` reads the host mirror of the RGB flags.
        self.has_rgb_cpu = np.asarray(has_rgb, dtype=bool)
        self.n = len(has_rgb)
        self.cfg = DAPEVOConfig(patch_lifetime=patch_lifetime)
        # No empty event windows, so the event subgraph is the whole graph.
        self._empty_evt_seen = False
        self.has_evt_ = None
        self.has_evt_cpu = None


def _stride(n, stride, phase=0):
    """`has_rgb_` for a packet stream carrying RGB every `stride` frames."""
    return [(i + phase) % stride == 0 for i in range(n)]


# --- synchronized stream == DPVO's rule ---


def test_stride1_is_identical_to_dpvo():
    """With RGB on every frame the pair is the immediate neighbors, as in DPVO's rule."""
    s = _Stub(_stride(40, 1))
    for cand in range(1, 39):
        assert s._cull_neighbors(cand) == (cand - 1, cand + 1)


# --- modality-matched neighbors ---


def test_event_only_candidate_uses_immediate_neighbors():
    """An event-only candidate keeps its immediate neighbors: every packet has events."""
    s = _Stub(_stride(40, 3))  # RGB at 0, 3, 6, ...
    assert s._cull_neighbors(4) == (3, 5), "event-only candidate should not reach"


def test_joint_candidate_reaches_the_nearest_rgb_frames():
    s = _Stub(_stride(40, 3))  # RGB at 0, 3, 6, ...
    assert s._cull_neighbors(6) == (3, 9)


@pytest.mark.parametrize("stride", [2, 3, 4, 5, 6])
def test_joint_span_scales_with_stride(stride):
    """At stride N a joint candidate's pair spans 2N packets, so one threshold fits all N."""
    s = _Stub(_stride(80, stride))
    cand = stride * 5  # an RGB frame, clear of both ends
    lo, hi = s._cull_neighbors(cand)
    assert (lo, hi) == (cand - stride, cand + stride)
    assert hi - lo == 2 * stride


def test_irregular_rgb_stream_needs_no_stride():
    """With uneven RGB spacing a joint candidate reaches the actual nearest RGB frames."""
    has_rgb = [False] * 20
    for i in (2, 3, 9, 14):  # deliberately uneven spacing
        has_rgb[i] = True
    s = _Stub(has_rgb)
    assert s._cull_neighbors(3) == (2, 9)
    assert s._cull_neighbors(9) == (3, 14)
    assert s._cull_neighbors(7) == (6, 8), "event-only candidate should not reach"


# --- span never shrinks ---


def test_span_never_shrinks_for_any_layout():
    """The subgraph span is never narrower than DPVO's, for any RGB layout."""
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(10, 60)
        has_rgb = [rng.random() < rng.choice([0.2, 0.5, 0.9]) for _ in range(n)]
        s = _Stub(has_rgb)
        for cand in range(1, n - 1):
            pair = s._cull_neighbors(cand)
            if pair is None:
                continue
            lo, hi = pair
            assert lo <= cand - 1 and hi >= cand + 1, f"pair {pair} straddles {cand}"
            assert hi - lo >= 2, "subgraph span is narrower than the dpvo span"


# --- convergence of the forward endpoint ---


def test_forward_endpoint_reaches_past_cand_plus_one_only_when_needed():
    """The forward endpoint moves past `cand + 1` only when that frame lacks RGB."""
    compact = _Stub([True, True, True, True, True, True, True, True])
    assert compact._cull_neighbors(4) == (3, 5), "adjacent RGB should not reach forward"

    # Same candidate, but the next RGB frame is two slots newer.
    sparse = _Stub([True, True, True, True, True, False, True, True])
    assert sparse._cull_neighbors(4) == (3, 6)


# --- missing evidence keeps the frame ---


def test_no_newer_rgb_frame_returns_none():
    """With no RGB frame after the candidate the pair is None, and `keyframe()` keeps it."""
    has_rgb = [False] * 20
    has_rgb[4] = True
    s = _Stub(has_rgb)
    assert s._cull_neighbors(4) is None, "no newer RGB frame should mean 'keep'"


def test_search_is_bounded_by_patch_lifetime():
    """The search stops at `patch_lifetime`, beyond which `_motionmag_pair` finds no edges."""
    n = 60
    has_rgb = [False] * n
    has_rgb[5], has_rgb[30], has_rgb[55] = True, True, True
    s = _Stub(has_rgb, patch_lifetime=13)
    assert s._cull_neighbors(30) is None, "reached beyond patch_lifetime"

    s_wide = _Stub(has_rgb, patch_lifetime=30)
    assert s_wide._cull_neighbors(30) == (5, 55)


# --- threshold invariant ---


def _policy_stub(policy, thresh, evt_only, keyframe_index=4, optimization_window=10):
    """A stub carrying what `_validate_culling_policy` reads."""
    s = _Stub(_stride(20, 2))
    s.cfg = DAPEVOConfig(
        keyframe_culling=policy,
        keyframe_index=keyframe_index,
        optimization_window=optimization_window,
    )
    s.keyframe_thresh, s.keyframe_thresh_evt_only = thresh, evt_only
    return s


def test_subgraph_rejects_inverted_thresholds():
    """'subgraph' rejects keyframe_thresh > keyframe_thresh_evt_only."""
    s = _policy_stub("subgraph", 15.0, 5.0)
    with pytest.raises(ValueError, match="keyframe_thresh <= "):
        s._validate_culling_policy()


@pytest.mark.parametrize("thresh,evt_only", [(8.0, 13.0), (0.0, 10.0), (8.0, 8.0), (15.0, None)])
def test_subgraph_accepts_ordered_thresholds(thresh, evt_only):
    _policy_stub("subgraph", thresh, evt_only)._validate_culling_policy()


def test_dpvo_policy_does_not_check_the_invariant():
    """'original' (DPVO's rule) does not check the threshold ordering."""
    _policy_stub("original", 15.0, 5.0)._validate_culling_policy()


# --- keyframe_index cap ---


@pytest.mark.parametrize("policy", ["original", "subgraph"])
def test_keyframe_index_must_stay_inside_the_ba_window(policy):
    """keyframe_index must be below optimization_window, under every policy."""
    s = _policy_stub(policy, 8.0, 13.0, keyframe_index=10, optimization_window=10)
    with pytest.raises(ValueError, match="must be below optimization_window"):
        s._validate_culling_policy()


def test_keyframe_index_below_the_window_is_accepted():
    _policy_stub(
        "subgraph", 8.0, 13.0, keyframe_index=8, optimization_window=10
    )._validate_culling_policy()


# --- resolution scaling ---


@pytest.mark.parametrize(
    "wd, expected", [(640, (15.0, 25.0)), (346, (8.0, 13.0)), (512, (12.0, 20.0))]
)
def test_thresholds_scale_with_the_input_width(wd, expected):
    from dapevo.models.build import scale_keyframe_thresh

    assert (scale_keyframe_thresh(15.0, wd), scale_keyframe_thresh(25.0, wd)) == expected
    assert scale_keyframe_thresh(None, wd) is None


def test_thresholds_named_as_given_are_not_scaled():
    from dapevo.models.build import keyframe_thresholds

    assert keyframe_thresholds(
        DAPEVOConfig(keyframe_thresh_evt_only=25.0), 346, as_given=("keyframe_thresh",)
    ) == (15.0, 13.0)
