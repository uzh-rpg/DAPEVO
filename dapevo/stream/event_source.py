"""Raw event readers for on-the-fly voxelization.

An `EventSource` returns the events in `[t_start_us, t_end_us)`. `H5EventSource` reads
coordinates that are already rectified (Malapert, Tartan, HKU); `RectifiedH5EventSource`
(UZH-FPV, custom) and `MVSECEventSource` rectify raw sensor coordinates through a LUT.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class RawEvents:
    """One window's events, with coordinates already in the rectified image plane."""

    xs: np.ndarray  # float32 pixel x
    ys: np.ndarray  # float32 pixel y
    ts_us: np.ndarray  # float64 microseconds
    ps: np.ndarray  # int8 polarity ({0,1} or {-1,1}; to_voxel_grid maps 0 -> -1)


@runtime_checkable
class EventSource(Protocol):
    """A windowed raw-event reader with a known sensor resolution."""

    H: int
    W: int

    def events_in_window(self, t_start_us: float, t_end_us: float) -> Optional[RawEvents]: ...

    def close(self) -> None: ...


def read_cam0_kyaml(path: str | Path) -> tuple[list[float], int, int]:
    """Parse a `K.yaml` -> `([fx,fy,cx,cy], H, W)` from its `cam0` entry.

    `cam0.resolution` is stored as `[W, H]`.
    """
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        calib = yaml.safe_load(f)
    cam0 = calib["cam0"]
    intr = [float(v) for v in cam0["intrinsics"]]
    if len(intr) != 4:
        raise ValueError(f"cam0.intrinsics must be [fx,fy,cx,cy], got {intr}")
    w, h = (int(v) for v in cam0["resolution"])
    return intr, h, w


def read_rectify_map(path: str | Path) -> np.ndarray:
    """The `(H, W, 2)` float32 LUT in a `rectify_map.h5`, raw pixel -> rectified."""
    import h5py

    with h5py.File(str(path), "r") as h5:
        rmap = np.asarray(h5["rectify_map"][()], dtype=np.float32)
    if rmap.ndim != 3 or rmap.shape[2] != 2:
        raise ValueError(f"rectify_map must be (H, W, 2), got {rmap.shape} from {path}")
    return rmap


def write_rectify_map(path: str | Path, rmap: np.ndarray) -> None:
    """Write the `(H, W, 2)` LUT `read_rectify_map` reads, as float32."""
    import h5py

    with h5py.File(str(path), "w") as h5:
        h5.create_dataset("rectify_map", data=rmap, dtype="<f4")


def _h5_searchsorted(dset, value: int, lo: int = 0) -> int:
    """First index with `dset[idx] >= value`, by binary search on a sorted h5 dataset."""
    hi = len(dset)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(dset[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


class H5EventSource:
    """Windowed reader over an HDF5 event store, coordinates used as stored.

    `group` holds `x/y/t/p` (None: top level) and `time_unit` is the unit of `t`, "us"
    or "ns". `H` / `W` default to `<group>/height` and `width`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        group: Optional[str] = "events",
        time_unit: str = "us",
        warn_if_compressed: bool = True,
        H: Optional[int] = None,
        W: Optional[int] = None,
        clip_coords: bool = True,
    ) -> None:
        import h5py

        if time_unit not in ("us", "ns"):
            raise ValueError(f"time_unit must be 'us' or 'ns', got {time_unit!r}")

        self._h5 = h5py.File(str(path), "r")
        grp = self._h5[group] if group else self._h5
        if any(grp[k].id.get_create_plist().get_nfilters() for k in ("x", "y", "t", "p")):
            import hdf5plugin  # noqa: F401  registers the Blosc filter the file may use

            if warn_if_compressed:
                warnings.warn(
                    f"{path} is compressed, so reading events is slower. "
                    "Write an uncompressed copy with scripts/preprocess.py --stage "
                    "decompress_events, or python -m dapevo.preprocess.stages <in.h5> <out.h5>.",
                    stacklevel=2,
                )
        self._t = grp["t"]
        self._x = grp["x"]
        self._y = grp["y"]
        self._p = grp["p"]
        # Timestamps are read in their native unit and exposed in us.
        self._to_us = 1e-3 if time_unit == "ns" else 1.0
        self._to_native = 1.0 / self._to_us
        self.time_unit_s = self._to_us * 1e-6  # seconds per native t unit

        if H is None or W is None:
            if "height" in grp and "width" in grp:
                H = int(grp["height"][()])
                W = int(grp["width"][()])
            else:
                raise ValueError(f"H/W not given and no height/width datasets in {path}")
        self.H = int(H)
        self.W = int(W)
        self._clip = bool(clip_coords)

        self._ev_lo = 0  # monotone lower bound; windows are queried in time order
        self._last_start_us: Optional[float] = None

    def events_in_window(self, t_start_us: float, t_end_us: float) -> Optional[RawEvents]:
        if t_end_us <= t_start_us:
            return None
        # Reset the monotone cursor if a caller queries out of order.
        if self._last_start_us is not None and t_start_us < self._last_start_us:
            self._ev_lo = 0
        self._last_start_us = t_start_us

        # Truncate rather than round, so bounds match the offline voxelizer.
        t0_native = int(t_start_us * self._to_native)
        t1_native = int(t_end_us * self._to_native)
        left = _h5_searchsorted(self._t, t0_native, lo=self._ev_lo)
        right = _h5_searchsorted(self._t, t1_native, lo=left)
        self._ev_lo = left

        if (right - left) < 2:
            return None
        xs = np.asarray(self._x[left:right], dtype=np.float32)
        ys = np.asarray(self._y[left:right], dtype=np.float32)
        ts_native = np.asarray(self._t[left:right], dtype=np.float64)
        ps = np.asarray(self._p[left:right], dtype=np.int8)
        if ts_native[-1] == ts_native[0]:  # zero duration, voxel is ill-defined
            return None
        if self._clip:
            xs = np.clip(xs, 0, self.W - 1)
            ys = np.clip(ys, 0, self.H - 1)
        return RawEvents(xs, ys, ts_native * self._to_us, ps)

    def close(self) -> None:
        self._h5.close()


class RectifiedH5EventSource(H5EventSource):
    """`H5EventSource` over raw integer sensor pixels, rectified through a LUT on read.

    `rectify_map` is `(H, W, 2)`, raw pixel -> rectified pixel; its shape fixes H/W. The
    raw coordinates are not clipped, so they must lie inside the map.
    """

    def __init__(self, path: str | Path, rectify_map: np.ndarray, *, time_unit: str = "us") -> None:
        H, W = int(rectify_map.shape[0]), int(rectify_map.shape[1])
        # clip_coords=False: the lookup takes the raw integers as stored.
        super().__init__(path, group="events", time_unit=time_unit, H=H, W=W, clip_coords=False)
        self._rmap = rectify_map

    def events_in_window(self, t_start_us: float, t_end_us: float) -> Optional[RawEvents]:
        ev = super().events_in_window(t_start_us, t_end_us)
        if ev is None:
            return None
        rect = self._rmap[ev.ys.astype(np.int32), ev.xs.astype(np.int32)]  # (n, 2) float32
        return RawEvents(rect[:, 0], rect[:, 1], ev.ts_us, ev.ps)


class MVSECEventSource:
    """Windowed reader over MVSEC's published `<seq>_data.hdf5`, rectified on read.

    `davis/left/events` is one `(N, 4)` float64 block of `(x, y, t, p)`: raw sensor pixels
    and absolute Unix seconds. Events rectified to outside the frame are dropped, and
    timestamps become us relative to `t_offset_us` (from `t_offset_us.txt`).
    `rectify_map` is the path of the `rectify_map.h5` from the `undistort` stage.
    """

    _EVENTS = "davis/left/events"

    def __init__(self, path: str | Path, rectify_map: str | Path, t_offset_us: int) -> None:
        import h5py

        rmap = read_rectify_map(rectify_map)
        self.H, self.W = int(rmap.shape[0]), int(rmap.shape[1])
        self._rmap = rmap
        self._offset_us = int(t_offset_us)

        self._h5 = h5py.File(str(path), "r")
        self._ev = self._h5[self._EVENTS]
        if self._ev.ndim != 2 or self._ev.shape[1] != 4:
            raise ValueError(
                f"{path}: expected an (N, 4) '{self._EVENTS}' dataset, got {self._ev.shape}"
            )
        self._ev_lo = 0  # monotone lower bound; windows are queried in time order
        self._last_start_us: Optional[float] = None

    def _relative_us(self, t_s) -> np.ndarray:
        """Absolute epoch seconds -> sequence-relative us, as `mvsec_undistort` does."""
        return np.rint(np.asarray(t_s, dtype=np.float64) * 1e6).astype(np.int64) - self._offset_us

    def _searchsorted(self, value: int, lo: int = 0) -> int:
        """First index whose relative-us timestamp is >= `value`."""
        hi = len(self._ev)
        while lo < hi:
            mid = (lo + hi) // 2
            if int(self._relative_us(self._ev[mid, 2])) < value:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def events_in_window(self, t_start_us: float, t_end_us: float) -> Optional[RawEvents]:
        if t_end_us <= t_start_us:
            return None
        if self._last_start_us is not None and t_start_us < self._last_start_us:
            self._ev_lo = 0
        self._last_start_us = t_start_us

        left = self._searchsorted(int(t_start_us), lo=self._ev_lo)
        right = self._searchsorted(int(t_end_us), lo=left)
        self._ev_lo = left
        if (right - left) < 2:
            return None

        block = self._ev[left:right]
        ts_us = self._relative_us(block[:, 2]).astype(np.float64)
        if ts_us[-1] == ts_us[0]:  # zero duration, voxel is ill-defined
            return None

        rect = self._rmap[block[:, 1].astype(np.int32), block[:, 0].astype(np.int32)]
        inb = (
            (rect[:, 0] >= 0)
            & (rect[:, 0] <= self.W - 1)
            & (rect[:, 1] >= 0)
            & (rect[:, 1] <= self.H - 1)
        )
        if int(inb.sum()) < 2:
            return None
        return RawEvents(rect[inb, 0], rect[inb, 1], ts_us[inb], block[inb, 3].astype(np.int8))

    def close(self) -> None:
        self._h5.close()
