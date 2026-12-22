"""Abstraksi dasar yang dipakai semua algoritma bio-inspired."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

Objective = Callable[[np.ndarray], float]


@dataclass
class Result:
    """Hasil satu kali run optimasi (meminimalkan).

    Grafik (butuh matplotlib) dipanggil hanya saat diminta:
    `plot()`, `plot_swarm()`, `animate()`.
    """

    best_x: np.ndarray
    best_f: float
    history: list[float] = field(default_factory=list)  # best_f per iterasi
    n_evals: int = 0
    history_mean: list[float] = field(default_factory=list)  # rata-rata f swarm per iterasi
    positions: np.ndarray | None = None  # (n_iter+1, n_particles, dim) jika record_positions
    bounds: np.ndarray | None = None  # (dim, 2)
    config: dict = field(default_factory=dict)
    objective: Objective | None = field(default=None, repr=False)

    def plot(self, **kw):
        """Kurva konvergensi (best_f dan rata-rata swarm)."""
        from .. import viz
        return viz.plot_convergence(self, **kw)

    def plot_swarm(self, iteration: int = -1, **kw):
        """Sebaran partikel pada satu iterasi (butuh record_positions=True)."""
        from .. import viz
        return viz.plot_swarm(self, iteration=iteration, **kw)

    def animate(self, **kw):
        """Animasi pergerakan swarm (butuh record_positions=True)."""
        from .. import viz
        return viz.animate(self, **kw)


class Optimizer(ABC):
    """Kelas dasar optimizer: meminimalkan `objective` dalam `bounds`."""

    def __init__(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        seed: int | None = None,
    ) -> None:
        b = np.asarray(bounds, dtype=float)
        if b.ndim != 2 or b.shape[1] != 2 or np.any(b[:, 0] >= b[:, 1]):
            raise ValueError("bounds harus berupa [(low, high), ...] dengan low < high")
        self.objective = objective
        self.low, self.high = b[:, 0], b[:, 1]
        self.dim = len(b)
        self.rng = np.random.default_rng(seed)
        self.n_evals = 0

    def _eval(self, x: np.ndarray) -> float:
        self.n_evals += 1
        return float(self.objective(x))

    @abstractmethod
    def run(self, n_iter: int = 100) -> Result:
        """Jalankan optimasi dan kembalikan `Result`."""
