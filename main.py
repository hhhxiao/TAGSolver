import matplotlib.pyplot as plt

from grid import Grid
from identical_solver import IdenticalSolver


def solve_and_show(grid: Grid, n: int) -> None:
    """Solve and display the original grid with partition cut-lines overlaid."""
    solver = IdenticalSolver()
    try:
        pieces = solver.solve(grid, n)
    except ValueError as e:
        print(f"Error: {e}")
        return

    if pieces is None:
        print(f"No solution found (n={n})")
        return

    print(f"Solution found (n={n}) with {len(pieces)} pieces!")
    for i, g in enumerate(pieces):
        print(f"  Piece {i}: {sorted(g.cells)}")
    for i in range(1, len(pieces)):
        print(f"  Piece 0 == Piece {i}: {pieces[0] == pieces[i]}")

    # Compute cut-edges: adjacent cell-pairs in the original grid
    # that belong to different pieces
    piece_of: dict[tuple[int, int], int] = {}
    for i, p in enumerate(pieces):
        for rc in p.cells:
            piece_of[rc] = i

    cut_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for (r, c), pid in piece_of.items():
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (nr, nc) in piece_of:
                oid = piece_of[(nr, nc)]
                if pid < oid:
                    cut_edges.append(((r, c), (nr, nc)))
                elif oid < pid:
                    cut_edges.append(((nr, nc), (r, c)))

    # Deduplicate
    cut_edges = list(set(cut_edges))

    fig, ax = plt.subplots(figsize=(grid.rows * 0.8, grid.cols * 0.8))
    grid.show(ax=ax, title=f"Solution (n={n})", cut_edges=cut_edges)
    plt.show()


def grid1():   
    grid = Grid()
    grid.add_cells_by_rect(((0, 0), (6, 9)))
    grid.remove_cells_by_rect(((0, 0), (0, 3)))
    grid.remove_cells_by_rect(((0, 6), (0, 9)))
    grid.remove_cells_by_rect(((1, 8), (1, 9)))
    grid.remove_cells_by_rect(((3, 0), (6, 0)))
    grid.remove_cells_by_rect(((5, 0), (6, 1)))
    grid.remove_cells_by_rect(((6, 3), (6, 4)))
    grid.remove_cells_by_rect(((6, 6), (6, 9)))
    grid.remove_cells_by_rect(((3, 9), (6, 9)))
    grid.remove_cell((5,8))
    grid.add_seed((1,4))
    grid.add_seed((2,3))
    grid.add_seed((3,2))
    grid.remove_cells_by_rect(((3, 3), (4, 3)))
    return grid


if __name__ == "__main__":
    grid = grid1()
    solve_and_show(grid, n=3)

