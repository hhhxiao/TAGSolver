"""Grid shape utility for an M x N axis-aligned grid."""

from __future__ import annotations

from typing import Iterable, Optional, Set, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

Coordinate = Tuple[int, int]
RectangleBounds = Tuple[Coordinate, Coordinate]


class Grid:
    """Represents an M x N grid with a list of square cells, barriers, a fill color, and an origin."""

    def __init__(self, color: str = "#a0c4ff", origin: Coordinate = (0, 0)) -> None:
        self.color = color
        self.origin = origin
        self.cells: Set[Coordinate] = set()
        self.barriers: Set[Tuple[Coordinate, Coordinate]] = set()
        self.seeds: Set[Coordinate] = set()

    def add_seed(self, coord: Coordinate) -> None:
        """Mark a seed cell (drawn in green)."""
        if coord not in self.cells:
            raise ValueError(f"Seed {coord} is not in the grid")
        self.seeds.add(coord)

    @property
    def rows(self) -> int:
        return (max(r for r, _ in self.cells) + 1) if self.cells else 0

    @property
    def cols(self) -> int:
        return (max(c for _, c in self.cells) + 1) if self.cells else 0

    def world_cells(self) -> Set[Coordinate]:
        return {(r + self.origin[0], c + self.origin[1]) for r, c in self.cells}

    def __repr__(self) -> str:
        return f"Grid(rows={self.rows}, cols={self.cols}, color={self.color!r})"

    def __len__(self) -> int:
        return len(self.cells)

    def _norm_cells(self) -> Set[Coordinate]:
        """Return cells translated so min row and min col become (0, 0)."""
        if not self.cells:
            return set()
        row0 = min(r for r, _ in self.cells)
        col0 = min(c for _, c in self.cells)
        return {(r - row0, c - col0) for r, c in self.cells}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        if self.barriers or other.barriers:
            raise ValueError("Grid with barriers is incomplete, cannot compare")

        a = self._norm_cells()
        b = other._norm_cells()
        if not a and not b:
            return True
        if not a or not b:
            return False

        R = max(r for r, _ in a)
        C = max(c for _, c in a)

        transforms = [
            lambda r, c: (r, c),                          # identity
            lambda r, c: (c, R - r),                      # 90° CW
            lambda r, c: (R - r, C - c),                  # 180°
            lambda r, c: (C - c, r),                      # 270° CW
            lambda r, c: (r, C - c),                      # horizontal flip
            lambda r, c: (C - c, R - r),                  # anti-diagonal flip
            lambda r, c: (R - r, c),                      # vertical flip
            lambda r, c: (c, r),                          # transpose
        ]

        for transform in transforms:
            transformed = {transform(r, c) for r, c in a}
            r0 = min(r for r, _ in transformed)
            c0 = min(c for _, c in transformed)
            normalized = {(r - r0, c - c0) for r, c in transformed}
            if normalized == b:
                return True
        return False

    def add_cell(self, coord: Coordinate) -> None:
        """Add one square cell to the grid."""
        self.cells.add(coord)

    def add_cells_by_rect(self, rect: RectangleBounds) -> None:
        """Add every square cell inside the inclusive rectangle."""
        (r1, c1), (r2, c2) = rect
        row_start, row_end = sorted((r1, r2))
        col_start, col_end = sorted((c1, c2))
        for r in range(row_start, row_end + 1):
            for c in range(col_start, col_end + 1):
                self.cells.add((r, c))

    def remove_cell(self, coord: Coordinate) -> None:
        """Remove one square cell from the grid."""
        self._validate_coord(coord)
        self.cells.discard(coord)

    def remove_cells_by_rect(self, rect: RectangleBounds) -> None:
        """Remove every square cell inside the inclusive rectangle."""
        (r1, c1), (r2, c2) = rect
        self._validate_coord((r1, c1))
        self._validate_coord((r2, c2))
        row_start, row_end = sorted((r1, r2))
        col_start, col_end = sorted((c1, c2))
        for r in range(row_start, row_end + 1):
            for c in range(col_start, col_end + 1):
                self.cells.discard((r, c))

    def normalize(self) -> None:
        """Translate the shape so its minimum row and minimum column become the origin."""
        if not self.cells and not self.barriers:
            return

        row_offset = min(r for r, _ in self.cells) if self.cells else 0
        col_offset = min(c for _, c in self.cells) if self.cells else 0

        self.cells = {(r - row_offset, c - col_offset) for r, c in self.cells}
        self.barriers = {
            self._normalize_edge((r1 - row_offset, c1 - col_offset), (r2 - row_offset, c2 - col_offset))
            for (r1, c1), (r2, c2) in self.barriers
        }

    def add_barrier(self, coord1: Coordinate, coord2: Coordinate) -> None:
        """Add a barrier between two adjacent grid cells."""
        self._validate_barrier_endpoints(coord1, coord2)
        self.barriers.add(self._normalize_edge(coord1, coord2))

    def remove_barrier(self, coord1: Coordinate, coord2: Coordinate) -> None:
        """Remove a barrier between two adjacent grid cells."""
        self._validate_barrier_endpoints(coord1, coord2)
        self.barriers.discard(self._normalize_edge(coord1, coord2))

    def show(self, ax: Optional[plt.Axes] = None, title: Optional[str] = None,
             bounds: Optional[Tuple[int, int]] = None,
             cut_edges: Optional[List[Tuple[Coordinate, Coordinate]]] = None) -> plt.Axes:
        """Draw the grid with cells and barriers.

        Parameters
        ----------
        bounds :
            Optional (rows, cols) to use as the drawing extent.
        cut_edges :
            Optional list of adjacent cell-pairs to draw as cut-lines.
        """
        if ax is None:
            fig, ax = plt.subplots()

        x_end = (bounds[0] if bounds else self.rows)
        y_end = (bounds[1] if bounds else self.cols)

        for (r, c) in self.cells:
            rect = Rectangle((r, c), 1, 1, facecolor="#a0c4ff", edgecolor="none", alpha=1.0)
            ax.add_patch(rect)

        for (r, c) in self.seeds:
            rect = Rectangle((r, c), 1, 1, facecolor="#90ee90", edgecolor="none", alpha=1.0)
            ax.add_patch(rect)

        ax.plot([0, x_end], [0, 0], color="black", linewidth=2)
        ax.plot([0, x_end], [y_end, y_end], color="black", linewidth=2)
        ax.plot([0, 0], [0, y_end], color="black", linewidth=2)
        ax.plot([x_end, x_end], [0, y_end], color="black", linewidth=2)

        for coord1, coord2 in self.barriers:
            r1, c1 = coord1
            r2, c2 = coord2
            if r1 == r2:
                y = max(c1, c2)
                x = r1
                ax.plot([x, x + 1], [y, y], color="black", linewidth=6, solid_capstyle="round")
            else:
                y = c1
                x = max(r1, r2)
                ax.plot([x, x], [y, y + 1], color="black", linewidth=6, solid_capstyle="round")

        if cut_edges:
            for coord1, coord2 in cut_edges:
                r1, c1 = coord1
                r2, c2 = coord2
                if r1 == r2:
                    y = max(c1, c2)
                    x = r1
                    ax.plot([x, x + 1], [y, y], color="black", linewidth=2, solid_capstyle="round")
                else:
                    y = c1
                    x = max(r1, r2)
                    ax.plot([x, x], [y, y + 1], color="black", linewidth=2, solid_capstyle="round")

        ax.set_aspect("equal")
        ax.set_xlim(0, x_end)
        ax.set_ylim(0, y_end)
        ax.set_xticks(range(x_end + 1))
        ax.set_yticks(range(y_end + 1))
        ax.grid(False)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        if title:
            ax.set_title(title)
        return ax

    def _validate_coord(self, coord: Coordinate) -> None:
        r, c = coord
        if not self.cells:
            raise ValueError(f"Cannot operate on empty grid: {coord}")
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise ValueError(f"Coordinate out of bounds: {coord}")

    def _validate_barrier_endpoints(self, coord1: Coordinate, coord2: Coordinate) -> None:
        self._validate_coord(coord1)
        self._validate_coord(coord2)
        r1, c1 = coord1
        r2, c2 = coord2
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            raise ValueError(f"Barrier must connect adjacent cells: {coord1}, {coord2}")

    def _normalize_edge(self, coord1: Coordinate, coord2: Coordinate) -> Tuple[Coordinate, Coordinate]:
        return tuple(sorted((coord1, coord2)))

class GridCollection:
    """A container for an ordered collection of Grid objects."""

    def __init__(self, grids: Optional[Iterable[Grid]] = None) -> None:
        self._grids: List[Grid] = list(grids) if grids is not None else []

    def add_grid(self, grid: Grid) -> None:
        self._grids.append(grid)

    def remove_grid(self, grid: Grid) -> None:
        self._grids.remove(grid)

    def __iter__(self) -> Iterator[Grid]:
        return iter(self._grids)

    def __len__(self) -> int:
        return len(self._grids)

    def __getitem__(self, index: int) -> Grid:
        return self._grids[index]

    def __repr__(self) -> str:
        return f"GridCollection({self._grids!r})"
