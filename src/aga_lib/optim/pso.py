"""Particle Swarm Optimization (terinspirasi kawanan burung/ikan)."""
from __future__ import annotations

import numpy as np

from ..core import Optimizer, Result

_BOUNDARIES = ("clip", "absorb", "reflect", "random")
_TOPOLOGIES = ("global", "ring")


class PSO(Optimizer):
    """PSO untuk meminimalkan `objective`.

    Update per iterasi, untuk tiap partikel:
        v <- w*v + c1*r1*(pbest - x) + c2*r2*(nbest - x)
        v <- clip(v, +-v_max*(high-low))        # jika v_max diberikan
        x <- x + v, lalu strategi `boundary`

    `nbest` = best terbaik dari tetangga (seluruh swarm jika topology="global").

    Parameters
    ----------
    objective : callable
        f(x: ndarray shape (dim,)) -> float yang diminimalkan.
    bounds : list[(low, high)]
        Batas tiap dimensi; panjangnya menentukan dimensi masalah.
    n_particles : int
        Jumlah partikel (default 30).
    w : float | (float, float)
        Bobot inersia. Float -> tetap. Tuple (w_start, w_end) -> turun linear
        selama run, mis. (0.9, 0.4).
    c1, c2 : float
        Koefisien kognitif dan sosial (default 1.49).
    v_max : float | None
        Batas kecepatan sebagai fraksi lebar batas per dimensi (mis. 0.2).
        None = tanpa batas.
    topology : {"global", "ring"}
        "global": semua partikel saling melihat. "ring": hanya tetangga.
    k : int
        Untuk ring: jumlah tetangga tiap sisi (k=1 -> 3 partikel termasuk diri).
    boundary : {"clip", "absorb", "reflect", "random"}
        clip: tempel ke batas. absorb: tempel dan kecepatan 0. reflect: memantul
        dan kecepatan dibalik. random: diacak ulang dalam batas.
    seed : int | None
        Seed RNG.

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
        w: float | tuple[float, float] = 0.72,
        c1: float = 1.49,
        c2: float = 1.49,
        v_max: float | None = None,
        topology: str = "global",
        k: int = 1,
        boundary: str = "clip",
        seed: int | None = None,
    ) -> None:
        super().__init__(objective, bounds, seed)
        if n_particles < 2:
            raise ValueError("n_particles minimal 2")
        if isinstance(w, (tuple, list)):
            if len(w) != 2:
                raise ValueError("w tuple harus (w_start, w_end)")
            self.w_start, self.w_end = float(w[0]), float(w[1])
        else:
            self.w_start = self.w_end = float(w)
        if v_max is not None and v_max <= 0:
            raise ValueError("v_max harus > 0")
        if topology not in _TOPOLOGIES:
            raise ValueError(f"topology harus salah satu dari {_TOPOLOGIES}")
        if boundary not in _BOUNDARIES:
            raise ValueError(f"boundary harus salah satu dari {_BOUNDARIES}")
        if topology == "ring" and (k < 1 or 2 * k + 1 > n_particles):
            raise ValueError("untuk ring diperlukan k >= 1 dan 2k+1 <= n_particles")
        self.n = n_particles
        self.c1, self.c2 = c1, c2
        self.v_max, self.topology, self.k, self.boundary = v_max, topology, k, boundary

    # -- helper ---------------------------------------------------------
    def _w_at(self, t: int, n_iter: int) -> float:
        """Bobot inersia pada iterasi t (0..n_iter-1), linear start -> end."""
        frac = t / max(n_iter - 1, 1)
        return self.w_start - (self.w_start - self.w_end) * frac

    def _neighbors(self) -> np.ndarray:
        """Indeks tetangga ring (n, 2k+1), melingkar, termasuk diri sendiri."""
        offs = np.arange(-self.k, self.k + 1)
        return (np.arange(self.n)[:, None] + offs) % self.n

    def _apply_boundary(self, x, v):
        lo, hi = self.low, self.high
        if self.boundary == "clip":
            return np.clip(x, lo, hi), v
        if self.boundary == "absorb":
            out = (x < lo) | (x > hi)
            return np.clip(x, lo, hi), np.where(out, 0.0, v)
        if self.boundary == "reflect":
            below, above = x < lo, x > hi
            x = np.where(below, 2 * lo - x, x)
            x = np.where(above, 2 * hi - x, x)
            v = np.where(below | above, -v, v)
            return np.clip(x, lo, hi), v  # clip = pengaman jika memantul > 1 kali
        out = (x < lo) | (x > hi)  # random
        x = np.where(out, self.rng.uniform(lo, hi, x.shape), x)
        return x, np.where(out, 0.0, v)

    # -- main -----------------------------------------------------------
    def run(self, n_iter: int = 100, record_positions: bool = False) -> Result:
        rng, lo, hi = self.rng, self.low, self.high
        span = hi - lo
        vmax = None if self.v_max is None else self.v_max * span

        x = rng.uniform(lo, hi, (self.n, self.dim))
        v = rng.uniform(-span, span, x.shape) * 0.1
        f = np.array([self._eval(p) for p in x])
        pbest, pbest_f = x.copy(), f.copy()
        g = int(np.argmin(f))
        gbest, gbest_f = x[g].copy(), float(f[g])
        history, history_mean = [gbest_f], [float(f.mean())]
        positions = [x.copy()] if record_positions else None
        nbr = self._neighbors() if self.topology == "ring" else None
        rows = np.arange(self.n)

        for t in range(n_iter):
            if nbr is None:
                nbest = gbest
            else:
                j = np.argmin(pbest_f[nbr], axis=1)
                nbest = pbest[nbr[rows, j]]
            r1, r2 = rng.random(x.shape), rng.random(x.shape)
            v = (self._w_at(t, n_iter) * v
                 + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (nbest - x))
            if vmax is not None:
                v = np.clip(v, -vmax, vmax)
            x, v = self._apply_boundary(x + v, v)
            f = np.array([self._eval(p) for p in x])
            better = f < pbest_f
            pbest[better], pbest_f[better] = x[better], f[better]
            g = int(np.argmin(pbest_f))
            if pbest_f[g] < gbest_f:
                gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])
            history.append(gbest_f)
            history_mean.append(float(f.mean()))
            if record_positions:
                positions.append(x.copy())

        return Result(
            best_x=gbest, best_f=gbest_f, history=history, n_evals=self.n_evals,
            history_mean=history_mean,
            positions=np.stack(positions) if record_positions else None,
            bounds=np.column_stack([lo, hi]),
            config=dict(
                algorithm="PSO", n_particles=self.n, w=(self.w_start, self.w_end),
                c1=self.c1, c2=self.c2, v_max=self.v_max, topology=self.topology,
                k=self.k, boundary=self.boundary, n_iter=n_iter,
            ),
            objective=self.objective,
        )
