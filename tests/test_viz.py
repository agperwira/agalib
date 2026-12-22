import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from aga_lib import viz
from aga_lib.optim import PSO


def sphere(x):
    return float(np.sum(x**2))


@pytest.fixture(scope="module")
def res():
    return PSO(sphere, [(-5, 5)] * 2, n_particles=10, seed=0).run(15, record_positions=True)


def test_plot_convergence(res):
    ax = res.plot()
    assert len(ax.lines) == 2
    plt.close("all")


def test_plot_swarm_with_and_without_contour(res):
    assert res.plot_swarm(iteration=3) is not None
    assert viz.plot_swarm(res, contour=False) is not None
    plt.close("all")


def test_plot_swarm_needs_positions():
    r = PSO(sphere, [(-5, 5)] * 2, seed=0).run(5)
    with pytest.raises(ValueError):
        r.plot_swarm()


def test_animate_returns_animation(res):
    anim = res.animate(step=5)
    html = anim.to_jshtml()  # render nyata, 4 frame: 0,5,10,15
    assert "<script" in html
    plt.close("all")


def test_compare_single_and_multi(res):
    runs = [[PSO(sphere, [(-5, 5)] * 2, seed=s).run(10) for s in range(3)], res]
    ax = viz.compare([runs[0], runs[0]], labels=["a", "b"])
    assert len(ax.lines) == 2
    plt.close("all")
