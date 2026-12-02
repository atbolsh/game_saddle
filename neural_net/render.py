"""Framebuffer export and a wall-layer cache for the live S1 loop.

``discreteGame.draw_walls`` allocates and rotates a surface per wall per
frame. Walls do not move during a turn, so the live loop snapshots that
layer once and redraws only the agent and the gold.

Export matches ``getData``: pygame's surface is y-down, and one vertical
flip makes a larger world-y higher in the image. The array is HxWx3 RGB.
"""

from __future__ import annotations

import math
import os
from typing import Sequence

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from game.discreteEngine import discreteGame

#: Bright vivid blue for ``[MARK]`` overlays — distinct from black walls,
#: white floor, green agent, red eye, and yellow gold.
MARK_COLOR: tuple[int, int, int] = (0, 128, 255)


def export_surface(surface: pygame.Surface) -> np.ndarray:
    """HxWx3 uint8 RGB, y-up, from an unflipped pygame surface."""
    raw = pygame.surfarray.array3d(surface)  # width, height, 3
    return np.transpose(raw[:, ::-1, :], (1, 0, 2))


def draw_mark(
    frame: np.ndarray,
    mark: Sequence[float],
    gold_r: float,
    color: tuple[int, int, int] = MARK_COLOR,
) -> np.ndarray:
    """Return a copy of ``frame`` (HxWx3 uint8, y-up) with a filled circle at ``mark``.

    ``mark`` is ``(x, y)`` in unit-square world coordinates (``y = 1`` at
    the top). Radius matches a gold piece (``gold_r * min(H, W)``, at least
    1 pixel so the dot stays visible on small boards). Does not mutate
    ``frame`` or touch ``discreteGame`` / ``WallCache``.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"draw_mark expects HxWx3 RGB frame, got {frame.shape}")
    if len(mark) != 2:
        raise ValueError(f"mark must have 2 coordinates, got {len(mark)}")
    mx = float(mark[0])
    my = float(mark[1])
    if not (math.isfinite(mx) and math.isfinite(my)):
        raise ValueError(f"mark coordinates must be finite, got {mark!r}")
    radius_norm = float(gold_r)
    if not math.isfinite(radius_norm) or radius_norm <= 0.0:
        raise ValueError(f"gold_r must be finite and > 0, got {gold_r!r}")
    out = np.array(frame, copy=True)
    h, w = int(out.shape[0]), int(out.shape[1])
    cx = mx * w
    cy = (1.0 - my) * h
    radius = max(1.0, radius_norm * min(h, w))
    r0 = max(0, int(math.floor(cy - radius - 1.0)))
    r1 = min(h, int(math.ceil(cy + radius + 1.0)))
    c0 = max(0, int(math.floor(cx - radius - 1.0)))
    c1 = min(w, int(math.ceil(cx + radius + 1.0)))
    if r0 < r1 and c0 < c1:
        yy = np.arange(r0, r1, dtype=np.float32)[:, None] + 0.5
        xx = np.arange(c0, c1, dtype=np.float32)[None, :] + 0.5
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
        out[r0:r1, c0:c1][inside] = color
    return out


def canonical_frame(
    game: discreteGame,
    *,
    mark: Sequence[float] | None = None,
) -> np.ndarray:
    """One full engine draw, then :func:`export_surface`, plus optional mark."""
    game.draw()
    frame = export_surface(game.windowSurface)
    if mark is not None:
        frame = draw_mark(frame, mark, float(game.settings.gold_r))
    return frame


class WallCache:
    """Reuse the white-and-walls layer across S1 ticks on one game."""

    def __init__(self) -> None:
        self._surface: pygame.Surface | None = None
        self._sig: tuple | None = None

    def render(self, game: discreteGame) -> np.ndarray:
        sig = (
            int(game.settings.gameSize),
            tuple(tuple(float(v) for v in wall) for wall in game.settings.walls),
        )
        if self._surface is None or self._sig != sig:
            game.draw(ignore_agent=True, ignore_gold=True)
            self._surface = game.windowSurface.copy()
            # Exact white is the board color, so the blit covers walls only.
            # Draw order matches ``draw``: agent, then walls, then gold.
            self._surface.set_colorkey(game.WHITE)
            self._sig = sig
        game.windowSurface.fill(game.WHITE)
        game.draw_agent()
        game.windowSurface.blit(self._surface, (0, 0))
        game.draw_gold()
        return export_surface(game.windowSurface)


def apply_primitive(game: discreteGame, action: str) -> int:
    """One S1 primitive without the full wall redraw ``universal_update`` does.

    ``FORWARD`` uses the same default step as ``stepForward`` (1/16 of the
    board) and the same slide and gold-pickup code. Turns add or subtract
    one ``pi/30`` step, matching ``swivel_clock`` / ``swivel_anticlock``.
    """
    if action == "noop":
        return 0
    if action == "CLOCK":
        game.settings.direction = game.mod2pi(
            game.settings.direction + math.pi / 30
        )
        return 0
    if action == "ANTICLOCK":
        game.settings.direction = game.mod2pi(
            game.settings.direction - math.pi / 30
        )
        return 0
    if action == "FORWARD":
        theta = game.settings.direction
        game._slide_move(math.sin(theta), math.cos(theta), 1.0 / 16)
        return int(game.gold_update() or 0)
    raise ValueError(f"unknown S1 action {action!r}")


def pose(game: discreteGame) -> dict[str, float]:
    settings = game.settings
    return {
        "x": float(settings.agent_x),
        "y": float(settings.agent_y),
        "theta": float(settings.direction),
    }
