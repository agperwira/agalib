"""Particle Swarm Optimization (terinspirasi kawanan burung/ikan)."""
from __future__ import annotations

import numpy as np

from ..core import Optimizer, Result


class PSO(Optimizer):
    """PSO basic (global best), meminimalkan `objective`.

    Update per iterasi, untuk tiap partikel:
        v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        x <- clip(x + v, bounds)

    Parameters
    ----------
    objective : callable
        Fungsi f(x: ndarray shape (dim,)) -> float yang diminimalkan.
    bounds : list[(low, high)]
        Batas tiap dimensi; panjangnya menentukan dimensi masalah.
    n_particles : int
        Jumlah partikel dalam swarm (default 30).
    w : float
        Bobot inersia, tetap selama run (default 0.72).
    c1, c2 : float
        Koefisien kognitif (menuju pbest) dan sosial (menuju gbest), default 1.49.
    seed : int | None
        Seed RNG untuk hasil yang bisa diulang.

    Contoh
    ------
    >>> res = PSO(lambda x: float((x**2).sum()), [(-5, 5)] * 3, seed=0).run(100)
    >>> res.best_f < 1e-3
    True
    """

    def __init__(
        self,
        objective,
        bounds,
        n_particles: int = 30,
        w: float = 0.72,
        c1: float = 1.49,
        c2: float = 1.49,
        seed: int | None = None,
    ) -> None:
        super().__init__(objective, bounds, seed)
        self.n = n_particles
        self.w, self.c1, self.c2 = w, c1, c2

    def run(self, n_iter: int = 100) -> Result:
        rng, lo, hi = self.rng, self.low, self.high
        x = rng.uniform(lo, hi, (self.n, self.dim))
        span = hi - lo
        v = rng.uniform(-span, span, x.shape) * 0.1
        f = np.array([self._eval(p) for p in x])
        pbest, pbest_f = x.copy(), f.copy()
        g = int(np.argmin(f))
        gbest, gbest_f = x[g].copy(), float(f[g])
        history = [gbest_f]

        for _ in range(n_iter):
            r1, r2 = rng.random(x.shape), rng.random(x.shape)
            v = self.w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x)
            x = np.clip(x + v, lo, hi)
            f = np.array([self._eval(p) for p in x])
            better = f < pbest_f
            pbest[better], pbest_f[better] = x[better], f[better]
            g = int(np.argmin(pbest_f))
            if pbest_f[g] < gbest_f:
                gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])
            history.append(gbest_f)

        return Result(gbest, gbest_f, history, self.n_evals)
