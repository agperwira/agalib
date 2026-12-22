"""Abstraksi dasar yang dipakai semua algoritma bio-inspired."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

Objective = Callable[[np.ndarray], float]


@dataclass
class Result:
    """Hasil satu kali run optimasi (meminimalkan)."""

    best_x: np.ndarray
    best_f: float
    history: list[float] = field(default_factory=list)  # best_f per iterasi
    n_evals: int = 0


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
