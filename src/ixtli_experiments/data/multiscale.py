"""Tile grids at several magnifications aligned on the 20x tiles, and the hierarchy between them.

The 20x tiles of a slide lie on grids with a step of one tile, the tile's level-0 size
``size0``. TRIDENT tiles a slide from (0, 0) without overlap, so its grid is anchored at the
level-0 origin and every coordinate is a multiple of ``size0``; CLAM tiles each tissue region
from the corner of its bounding box, so each region has its own grid, anchored at the
coordinates' remainder modulo ``size0``. A grid ``f`` times coarser has cells of ``f x f``
tiles with the same anchor: a 10x tile of 256 px covers exactly 2 x 2 tiles of 256 px at 20x,
a 5x tile 4 x 4. A cell is kept when it contains at least one 20x tile, so the coarser grids
cover the same tissue as the 20x tiles and nothing else, and a cell can be partly filled.

These functions derive the cells of a coarser grid from the tile coordinates and the rows of
the children of each cell; ``scripts/multiscale_coords.py`` writes the coordinates files of
the 10x and 5x grids with them, and ``ixtli_experiments.competitors.zoommil`` builds its hierarchical bags
from them at load time.
"""
import numpy as np


def cell_of(coords, size0, cell_size0):
    """Top-left corner of the cell of side ``cell_size0`` that holds each tile of side ``size0``.

    Parameters
    ----------
    coords : ndarray of int, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners, on grids of step ``size0``.
    size0 : int
        Level-0 side of a tile.
    cell_size0 : int
        Level-0 side of a cell, a multiple of ``size0``.

    Returns
    -------
    ndarray of int64, shape (N, 2)
        The corner of each tile's cell on the tile's grid: the grid anchored at the tile's
        remainder modulo ``size0``, the origin for a grid of multiples of ``size0``.
    """
    coords = np.asarray(coords, dtype=np.int64)
    anchor = coords % int(size0)
    return anchor + (coords - anchor) // int(cell_size0) * int(cell_size0)


def coarser_grid(coords, size0, factor):
    """Cells of a grid ``factor`` times coarser than a tile grid that hold at least one tile.

    Parameters
    ----------
    coords : ndarray of int, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners, on grids of step ``size0``.
    size0 : int
        Level-0 side of a tile.
    factor : int
        Tiles per cell side.

    Returns
    -------
    cells : ndarray of int64, shape (M, 2)
        Level-0 ``(x, y)`` of the cells' top-left corners, on the tiles' grids with a step of
        ``factor * size0`` (multiples of it for tiles on a grid anchored at the origin), sorted
        by x and then y.
    parent : ndarray of int64, shape (N,)
        Row of ``cells`` that holds each tile.
    """
    cells, parent = np.unique(cell_of(coords, size0, int(size0) * int(factor)), axis=0,
                              return_inverse=True)
    return cells.astype(np.int64), parent.reshape(-1).astype(np.int64)


def child_table(cells, cell_size0, coords, size0):
    """Rows of the tiles inside each cell, by position in the cell.

    Parameters
    ----------
    cells : ndarray of int, shape (M, 2)
        Level-0 top-left corners of the cells, as ``coarser_grid`` gives them.
    cell_size0 : int
        Level-0 side of a cell.
    coords : ndarray of int, shape (N, 2)
        Level-0 top-left corners of the tiles, on grids of step ``size0``.
    size0 : int
        Level-0 side of a tile; ``cell_size0`` is a multiple of it.

    Returns
    -------
    ndarray of int64, shape (M, f * f)
        With ``f = cell_size0 // size0``, entry ``[m, dy * f + dx]`` is the row of ``coords``
        of the tile at column ``dx`` and row ``dy`` inside cell ``m`` (row-major order), and
        -1 where the cell has no tile there.

    Raises
    ------
    ValueError
        If a tile lies in no cell.
    """
    cells = np.asarray(cells, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.int64)
    f = int(cell_size0) // int(size0)
    corner = cell_of(coords, size0, cell_size0)
    width = int(max(cells[:, 1].max(), corner[:, 1].max())) + 1
    key_cells = cells[:, 0] * width + cells[:, 1]
    key_tiles = corner[:, 0] * width + corner[:, 1]
    order = np.argsort(key_cells, kind='stable')
    pos = np.searchsorted(key_cells[order], key_tiles)
    pos = np.minimum(pos, len(cells) - 1)
    if (key_cells[order][pos] != key_tiles).any():
        raise ValueError('some tiles lie in no cell')
    rows = order[pos]
    dx = (coords[:, 0] - corner[:, 0]) // size0
    dy = (coords[:, 1] - corner[:, 1]) // size0
    table = np.full((len(cells), f * f), -1, dtype=np.int64)
    table[rows, dy * f + dx] = np.arange(len(coords))
    return table


def zoom_hierarchy(coords5, coords10, coords20, size0):
    """Rows of the 10x children of each 5x cell and of the 20x children below them.

    Parameters
    ----------
    coords5, coords10, coords20 : ndarray of int, shape (N5, 2), (N10, 2), (N20, 2)
        Level-0 top-left corners of the 5x cells, the 10x cells and the 20x tiles.
    size0 : int
        Level-0 side of a 20x tile; a 10x cell is ``2 * size0`` wide, a 5x cell ``4 * size0``.

    Returns
    -------
    rows10 : ndarray of int64, shape (N5, 4)
        Row of ``coords10`` at each of the 2 x 2 positions of each 5x cell, in row-major order,
        -1 where the cell has no 10x cell there.
    rows20 : ndarray of int64, shape (N5, 16)
        Row of ``coords20`` of each 20x tile under each 5x cell, grouped by 10x child: entry
        ``[m, 4 * p + q]`` is the 20x tile at position ``q`` of the 10x cell at position ``p``
        of cell ``m``, -1 where missing. Every 5x cell holds at least one 10x cell and every
        10x cell at least one 20x tile.
    """
    rows10 = child_table(coords5, 4 * size0, coords10, 2 * size0)
    table20 = child_table(coords10, 2 * size0, coords20, size0)
    flat = rows10.reshape(-1)
    rows20 = np.where(flat[:, None] >= 0, table20[np.maximum(flat, 0)], -1)
    return rows10, rows20.reshape(len(coords5), 16)
