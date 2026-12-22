import numpy as np
import pytest

from aga_lib.optim import PSO


def sphere(x):
    return float(np.sum(x**2))


def test_pso_converges_on_sphere():
    res = PSO(sphere, [(-5, 5)] * 3, seed=0).run(n_iter=150)
    assert res.best_f < 1e-6
    assert res.history[-1] <= res.history[0]


def test_pso_is_reproducible():
    a = PSO(sphere, [(-5, 5)] * 2, seed=1).run(30)
    b = PSO(sphere, [(-5, 5)] * 2, seed=1).run(30)
    assert a.best_f == b.best_f


def test_invalid_bounds():
    with pytest.raises(ValueError):
        PSO(sphere, [(1, 1)])


def test_result_fields_and_bounds():
    res = PSO(sphere, [(-2, 3)] * 4, n_particles=10, seed=3).run(20)
    assert res.best_x.shape == (4,)
    assert np.all(res.best_x >= -2) and np.all(res.best_x <= 3)
    assert len(res.history) == 21
    assert res.n_evals == 10 * 21
    assert all(b <= a for a, b in zip(res.history, res.history[1:]))
