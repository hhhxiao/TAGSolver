"""Solver: split a grid into N identical shapes (rotation/mirror invariant).

When seeds are provided, all pieces are grown simultaneously (parallel),
keeping them shape-compatible at every step.
Without seeds, a BFS-radius template is grown first, then the remaining
grid is partitioned.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Set, Tuple

from grid import Coordinate, Grid

CellSet = Set[Coordinate]
ShapeKey = frozenset[Coordinate]


# ------------------------------------------------------------------ shapes --
def _norm(cs: CellSet) -> ShapeKey:
    if not cs:
        return frozenset()
    r0 = min(r for r, _ in cs)
    c0 = min(c for _, c in cs)
    return frozenset((r - r0, c - c0) for r, c in cs)


def shapes_compat(a: CellSet, b: CellSet) -> bool:
    la, lb = len(a), len(b)
    if la != lb:
        return False
    na = _norm(a)
    nb = _norm(b)
    if na == nb:
        return True
    if not na:
        return True
    R = max(r for r, _ in na)
    C = max(c for _, c in na)
    for tr in [
        lambda r, c: (c, R - r),
        lambda r, c: (R - r, C - c),
        lambda r, c: (C - c, r),
        lambda r, c: (r, C - c),
        lambda r, c: (C - c, R - r),
        lambda r, c: (R - r, c),
        lambda r, c: (c, r),
    ]:
        t = {tr(r, c) for r, c in na}
        r1 = min(r for r, _ in t)
        c1 = min(c for _, c in t)
        if frozenset((r - r1, c - c1) for r, c in t) == nb:
            return True
    return False


# --------------------------------------------------------------- neighbours --
def _build_adj(cell_set: CellSet,
               barriers: Set[Tuple[Coordinate, Coordinate]]
               ) -> dict[Coordinate, list[Coordinate]]:
    adj = {c: [] for c in cell_set}
    for (r, c) in cell_set:
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            nb = (nr, nc)
            if nb in cell_set and ((r, c), nb) not in barriers:
                adj[(r, c)].append(nb)
    return adj


# -------------------------------------------------------------------- solver --
class IdenticalSolver:

    def __init__(self, max_nodes: int = 10_000_000):
        self.max_nodes = max_nodes
        self._nodes = 0

    def solve(self, grid: Grid, n: int) -> Optional[List[Grid]]:
        all_cells = list(grid.cells)
        total = len(all_cells)
        if total % n != 0:
            return None
        k = total // n
        if k == 0:
            return None
        if n == 1:
            return [grid]

        seeds = sorted(grid.seeds)
        if len(seeds) > n:
            raise ValueError(f"Too many seeds: got {len(seeds)}, max {n}")
        for s in seeds:
            if s not in grid.cells:
                raise ValueError(f"Seed {s} is not in the grid")

        blocked: Set[Tuple[Coordinate, Coordinate]] = set()
        for a, b in grid.barriers:
            blocked.add((a, b))
            blocked.add((b, a))
        cell_set: CellSet = set(all_cells)
        adj = _build_adj(cell_set, blocked)
        self._nodes = 0
        origin = grid.origin

        if len(seeds) > 0:
            return self._parallel_grow(
                seeds, cell_set, adj, k, n, origin,
            )
        else:
            return self._template_then_split(
                cell_set, adj, k, n, origin,
            )

    # ==================================================================
    #  Parallel growth (seeded case) — grow all pieces simultaneously
    # ==================================================================
    def _parallel_grow(self, seeds, cell_set, adj, k, n, origin):
        """Grow all n pieces at once, one cell at a time, keeping them
        shape-compatible."""
        pieces = [{s} for s in seeds]
        remaining = cell_set - set(seeds)

        # Cache shape compatibility — single access per pair
        def _all_compatible(ps: list[CellSet]) -> bool:
            for i in range(n):
                for j in range(i + 1, n):
                    li, lj = len(ps[i]), len(ps[j])
                    if li == lj and li > 0:
                        if li < 4:
                            continue  # too small for meaningful comparison
                        if not shapes_compat(ps[i], ps[j]):
                            return False
            return True

        def _grow(pieces: list[CellSet], remaining: CellSet) -> Optional[List[Grid]]:
            if self._nodes >= self.max_nodes:
                return None
            self._nodes += 1

            if not remaining:
                if all(len(p) == k for p in pieces):
                    return [_make_grid(p, origin) for p in pieces]
                return None

            # Pick the smallest piece (ties broken by index)
            idx = min(range(n), key=lambda i: (len(pieces[i]), i))
            piece = pieces[idx]

            # Recompute frontier from scratch
            frontier = sorted({
                nb for c in piece
                for nb in adj[c]
                if nb in remaining and nb not in piece
            })

            for cell in frontier:
                if cell not in remaining:
                    continue

                new_piece = piece | {cell}
                new_remaining = remaining - {cell}

                new_pieces = list(pieces)
                new_pieces[idx] = new_piece

                if not _all_compatible(new_pieces):
                    continue

                result = _grow(new_pieces, new_remaining)
                if result is not None:
                    return result

            return None

        return _grow(pieces, remaining)

    # ==================================================================
    #  Template-then-split (unseeded case)
    # ==================================================================
    def _template_then_split(self, cell_set, adj, k, n, origin):
        """Grow piece-0 (BFS-radius) to k, then partition the rest."""
        start = min(cell_set)

        dist: dict[Coordinate, int] = {start: 0}
        q = deque([start])
        while q:
            c = q.popleft()
            for nb in adj[c]:
                if nb not in dist:
                    dist[nb] = dist[c] + 1
                    q.append(nb)

        visited: set[ShapeKey] = set()

        def _grow_p0(cur, front):
            if self._nodes >= self.max_nodes:
                return None
            self._nodes += 1
            if len(cur) == k:
                nf = _norm(cur)
                if nf in visited:
                    return None
                visited.add(nf)
                template = _make_grid(cur, origin)
                result = self._partition(
                    cell_set - cur, n - 1, k, adj, template, origin,
                )
                if result is not None:
                    return [template] + result
                return None

            for c in sorted(front, key=lambda x: dist.get(x, 9999)):
                nc = cur | {c}
                nf = (front - {c}) | {
                    nb for nb in adj[c] if nb in cell_set and nb not in nc
                }
                r = _grow_p0(nc, nf)
                if r is not None:
                    return r
            return None

        return _grow_p0({start}, set(adj[start]) & cell_set)

    # ------------------------------------------------------------------
    def _partition(self, cell_set, n, k, adj, template, origin,
                   remaining_seeds=None):
        if n == 1:
            if _is_connected(cell_set, adj):
                g = _make_grid(cell_set, origin)
                if g == template:
                    return [g]
            return None

        seeds_left = remaining_seeds or []
        other_seeds = set(seeds_left[1:] if seeds_left else [])

        def _grow_piece(cur, front):
            if self._nodes >= self.max_nodes:
                return None
            self._nodes += 1
            if len(cur) == k:
                g = _make_grid(cur, origin)
                if g == template:
                    rem = cell_set - cur
                    rest = self._partition(
                        rem, n - 1, k, adj, template, origin,
                        remaining_seeds=seeds_left[1:] if seeds_left else None,
                    )
                    if rest is not None:
                        return [g] + rest
                return None

            for c in sorted(front):
                if c in other_seeds:
                    continue
                nc = cur | {c}
                nf = (front - {c}) | {
                    nb for nb in adj[c] if nb in cell_set and nb not in nc
                }
                r = _grow_piece(nc, nf)
                if r is not None:
                    return r
            return None

        if seeds_left:
            start = seeds_left[0]
            return _grow_piece({start}, set(adj[start]) & cell_set)

        start = min(cell_set)
        return _grow_piece({start}, set(adj[start]) & cell_set)


# ------------------------------------------------------------------ helpers --
def _make_grid(subset: CellSet, origin: Coordinate = (0, 0)) -> Grid:
    g = Grid(origin=origin)
    g.cells = set(subset)
    return g


def _is_connected(subset, adj):
    if not subset:
        return True
    start = next(iter(subset))
    stack = [start]
    seen = {start}
    while stack:
        c = stack.pop()
        for nb in adj[c]:
            if nb in subset and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(subset)
