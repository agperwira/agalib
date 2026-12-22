import numpy as np
import pytest

from aga_lib.optim import PSO


def sphere(x):
    return float(np.sum(x**2))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


B = [(-5, 5)] * 3


# ---- inersia menurun ----
def test_w_schedule_linear_endpoints():
    p = PSO(sphere, B, w=(0.9, 0.4))
    assert p._w_at(0, 11) == pytest.approx(0.9)
    assert p._w_at(10, 11) == pytest.approx(0.4)
    assert p._w_at(5, 11) == pytest.approx(0.65)


def test_w_constant_when_float():
    p = PSO(sphere, B, w=0.5)
    assert {p._w_at(t, 20) for t in range(20)} == {0.5}


def test_w_tuple_runs_and_recorded():
    res = PSO(sphere, B, w=(0.9, 0.4), seed=0).run(50)
    assert res.config["w"] == (0.9, 0.4)
    assert res.best_f < 1e-2


# ---- v_max ----
def test_vmax_limits_step_size():
    lim = 0.05
    res = PSO(sphere, [(-10, 10)] * 2, v_max=lim, seed=0).run(30, record_positions=True)
    steps = np.abs(np.diff(res.positions, axis=0))
    assert steps.max() <= lim * 20 + 1e-9


# ---- topologi ----
def test_ring_neighbors_wrap_around():
    p = PSO(sphere, B, n_particles=6, topology="ring", k=1)
    nb = p._neighbors()
    assert nb.shape == (6, 3)
    assert set(nb[0]) == {5, 0, 1}
    assert set(nb[5]) == {4, 5, 0}


def test_ring_validation():
    with pytest.raises(ValueError):
        PSO(sphere, B, n_particles=4, topology="ring", k=2)
    with pytest.raises(ValueError):
        PSO(sphere, B, topology="star")


def test_ring_runs_and_improves():
    res = PSO(sphere, B, topology="ring", k=2, seed=0).run(200)
    assert res.history[-1] < res.history[0]
    assert res.best_f < 1e-3


# ---- boundary ----
@pytest.mark.parametrize("boundary", ["clip", "absorb", "reflect", "random"])
def test_boundary_keeps_positions_inside(boundary):
    bounds = [(-1, 2)] * 3
    res = PSO(lambda x: float(np.sum((x - 10) ** 2)), bounds, boundary=boundary,
              seed=0).run(40, record_positions=True)
    assert res.positions.min() >= -1 - 1e-12
    assert res.positions.max() <= 2 + 1e-12
    assert res.best_x.max() <= 2


def test_boundary_invalid():
    with pytest.raises(ValueError):
        PSO(sphere, B, boundary="wrap")


# ---- result ----
def test_result_new_fields():
    res = PSO(sphere, B, n_particles=8, seed=1).run(10, record_positions=True)
    assert len(res.history_mean) == 11
    assert res.positions.shape == (11, 8, 3)
    assert res.bounds.shape == (3, 2)
    assert res.config["topology"] == "global"


def test_positions_none_by_default():
    assert PSO(sphere, B, seed=1).run(5).positions is None


def test_defaults_reproducible_all_options():
    kw = dict(w=(0.9, 0.4), v_max=0.3, topology="ring", boundary="reflect", seed=5)
    a = PSO(rastrigin, B, **kw).run(30)
    b = PSO(rastrigin, B, **kw).run(30)
    assert a.best_f == b.best_f
