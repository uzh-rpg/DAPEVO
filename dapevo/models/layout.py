"""Dense gather layouts for the update operator's aggregation.

`GroupLayout` is a padded `(num_groups, max_group_size)` gather index for one grouping
of the edges. `AggLayout` bundles the two the operator needs, by patch (`kk`) and by
source/target pair (`ij`), plus the temporal neighbors (`ix` / `jx`). A layout is
built once per graph change and reused across BA iterations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GroupLayout:
    """Padded `(num_groups, max_group_size)` gather index for one grouping.

    `index[g, s]` is the edge id of member `s` of group `g` (padding points at edge 0 and
    is masked out); `inv[e]` is the group id of edge `e`.
    """

    index: torch.Tensor  # (G, Gmax) long
    mask: torch.Tensor  # (G, Gmax) bool
    inv: torch.Tensor  # (E,)      long
    uniq: torch.Tensor  # (G,)      the sorted group keys, for key -> group lookup

    @classmethod
    def build(cls, group_id: torch.Tensor) -> "GroupLayout":
        """Group edges by `group_id` into a padded rectangular index (all on GPU)."""
        device = group_id.device
        E = group_id.numel()
        uniq, inv = torch.unique(group_id, return_inverse=True)
        G = uniq.numel()
        counts = torch.bincount(inv, minlength=G)
        gmax = int(counts.max())  # one tiny sync, amortized over the BA inner loop

        order = torch.argsort(inv, stable=True)  # edges grouped contiguously
        sorted_inv = inv[order]
        offsets = torch.cumsum(counts, 0) - counts  # start of each group in `order`
        pos = torch.arange(E, device=device) - offsets[sorted_inv]  # member slot

        index = torch.zeros((G, gmax), dtype=torch.long, device=device)
        mask = torch.zeros((G, gmax), dtype=torch.bool, device=device)
        index[sorted_inv, pos] = order
        mask[sorted_inv, pos] = True
        # `uniq` lets `rows_for_keys` map a group key to its row on device.
        return cls(index=index, mask=mask, inv=inv, uniq=uniq)

    def rows_for_keys(self, keys: torch.Tensor):
        """Edge ids and validity mask of each key's group, both `(len(keys), Gmax)`.

        A key with no group comes back all-invalid.
        """
        g = torch.searchsorted(self.uniq, keys).clamp(max=self.uniq.numel() - 1)
        found = self.uniq[g] == keys
        return self.index[g], self.mask[g] & found[:, None]


def temporal_neighbors(kk: torch.Tensor, jj: torch.Tensor):
    """GPU version of DPVO's `fastba.neighbors(kk, jj)`.

    For each edge, the previous and next edge of the same patch `kk` in target-frame
    (`jj`) order, or -1 when absent.
    """
    E = kk.numel()
    device = kk.device
    order_jj = torch.argsort(jj, stable=True)
    order = order_jj[torch.argsort(kk[order_jj], stable=True)]  # (kk, jj) lexsorted
    sorted_kk = kk[order]

    same_prev = torch.zeros(E, dtype=torch.bool, device=device)
    same_next = torch.zeros(E, dtype=torch.bool, device=device)
    same_prev[1:] = sorted_kk[1:] == sorted_kk[:-1]
    same_next[:-1] = sorted_kk[:-1] == sorted_kk[1:]

    neg = torch.full((E,), -1, dtype=torch.long, device=device)
    ix_sorted = torch.where(same_prev, torch.roll(order, 1), neg)
    jx_sorted = torch.where(same_next, torch.roll(order, -1), neg)

    ix = torch.empty(E, dtype=torch.long, device=device)
    jx = torch.empty(E, dtype=torch.long, device=device)
    ix[order] = ix_sorted
    jx[order] = jx_sorted
    return ix, jx


@dataclass
class AggLayout:
    """Cached update layout: dense groupings by patch (`kk`) and by source/target
    pair (`ij`), plus the temporal-conv neighbors (`ix`/`jx`)."""

    kk: GroupLayout
    ij: GroupLayout
    ix: torch.Tensor  # (E,) prev edge of the same patch in jj order (-1 none)
    jx: torch.Tensor  # (E,) next edge of the same patch in jj order (-1 none)

    @classmethod
    def build(cls, ii: torch.Tensor, jj: torch.Tensor, kk: torch.Tensor) -> "AggLayout":
        """Build the layout for edges `(ii, jj, kk)`; `ii * 12345 + jj` keys the pair groups."""
        ix, jx = temporal_neighbors(kk, jj)
        return cls(
            kk=GroupLayout.build(kk),
            ij=GroupLayout.build(ii * 12345 + jj),
            ix=ix,
            jx=jx,
        )
