"""Contoh PSO basic pada fungsi Sphere dan Rastrigin."""
import numpy as np

from aga_lib.optim import PSO


def sphere(x):
    return float(np.sum(x**2))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


for name, fn, lim in [("Sphere", sphere, 5.12), ("Rastrigin", rastrigin, 5.12)]:
    res = PSO(fn, [(-lim, lim)] * 5, n_particles=40, seed=42).run(n_iter=200)
    print(f"{name:10s} best_f={res.best_f:.3e}  evals={res.n_evals}")
    print("           best_x=", np.round(res.best_x, 4))
