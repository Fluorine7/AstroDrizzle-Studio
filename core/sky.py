"""Identify background connected to the image perimeter on a coarse grid."""

from collections import deque

import numpy as np


def border_connected(mask: np.ndarray) -> np.ndarray:
    """Return the 4-connected regions of a boolean image that touch its border."""
    pending = mask.copy()
    h, w = pending.shape
    connected = np.zeros_like(pending)
    if not pending.size:
        return connected

    runs = deque()

    def visit(y: int, x: int) -> None:
        if not pending[y, x]:
            return
        row = pending[y]
        before = np.flatnonzero(~row[:x])
        after = np.flatnonzero(~row[x + 1:])
        left = int(before[-1]) + 1 if before.size else 0
        right = x + 1 + int(after[0]) if after.size else w
        row[left:right] = False
        connected[y, left:right] = True
        runs.append((y, left, right))

    for x in np.flatnonzero(pending[0] | pending[-1]):
        visit(0, int(x))
        visit(h - 1, int(x))
    for y in np.flatnonzero(pending[:, 0] | pending[:, -1]):
        visit(int(y), 0)
        visit(int(y), w - 1)
    while runs:
        y, left, right = runs.popleft()
        for neighbor in (y - 1, y + 1):
            if 0 <= neighbor < h:
                row = pending[neighbor, left:right]
                starts = np.flatnonzero(row & np.r_[True, ~row[:-1]])
                for x in starts:
                    visit(neighbor, left + int(x))
    return connected
