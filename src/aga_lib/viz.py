"""Visualisasi hasil optimasi. Butuh matplotlib (`pip install aga-lib[plot]`)."""
from __future__ import annotations

import numpy as np


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("Visualisasi butuh matplotlib: pip install aga-lib[plot]") from e
    return plt


def _ax(ax):
    return ax if ax is not None else _plt().subplots(figsize=(6.5, 4))[1]


def plot_convergence(res, ax=None, log: bool = True, show_mean: bool = True):
    """Kurva best_f (dan rata-rata swarm) per iterasi."""
    ax = _ax(ax)
    ax.plot(res.history, lw=2, label="best_f")
    if show_mean and res.history_mean:
        ax.plot(res.history_mean, lw=1, alpha=0.6, label="rata-rata swarm")
    vals = np.asarray(res.history + (res.history_mean if show_mean else []))
    if log and np.all(vals > 0):
        ax.set_yscale("log")
    ax.set_xlabel("iterasi"); ax.set_ylabel("f(x)")
    ax.set_title(f"Konvergensi (best_f akhir = {res.best_f:.3g})")
    ax.legend(); ax.grid(alpha=0.3)
    return ax


def _need_positions(res):
    if res.positions is None:
        raise ValueError("Posisi tidak direkam: jalankan run(..., record_positions=True)")


def _contour(ax, res, dims):
    """Kontur fungsi pada bidang dims; dimensi lain dipaku di best_x."""
    if res.objective is None or res.bounds is None:
        return
    i, j = dims
    xs = np.linspace(*res.bounds[i], 80)
    ys = np.linspace(*res.bounds[j], 80)
    P = np.tile(res.best_x, (len(ys) * len(xs), 1))
    gx, gy = np.meshgrid(xs, ys)
    P[:, i], P[:, j] = gx.ravel(), gy.ravel()
    Z = np.array([res.objective(p) for p in P]).reshape(gx.shape)
    ax.contourf(gx, gy, Z, levels=30, cmap="viridis", alpha=0.6)


def plot_swarm(res, iteration: int = -1, dims=(0, 1), ax=None, contour: bool = True):
    """Sebaran partikel pada satu iterasi (di atas kontur fungsi jika tersedia)."""
    _need_positions(res)
    ax = _ax(ax)
    i, j = dims
    if contour:
        _contour(ax, res, dims)
    pos = res.positions[iteration]
    it = iteration % len(res.positions)
    ax.scatter(pos[:, i], pos[:, j], c="white", edgecolors="k", s=35, label="partikel")
    ax.scatter(*res.best_x[[i, j]], marker="*", c="red", s=200, label="best akhir")
    if res.bounds is not None:
        ax.set_xlim(*res.bounds[i]); ax.set_ylim(*res.bounds[j])
    ax.set_xlabel(f"x{i}"); ax.set_ylabel(f"x{j}"); ax.set_title(f"Swarm pada iterasi {it}")
    ax.legend(loc="upper right")
    return ax


def animate(res, dims=(0, 1), step: int = 1, interval: int = 100, contour: bool = True):
    """Animasi swarm. Di notebook: `HTML(res.animate().to_jshtml())`."""
    _need_positions(res)
    plt = _plt()
    from matplotlib.animation import FuncAnimation
    i, j = dims
    fig, ax = plt.subplots(figsize=(5.5, 5))
    if contour:
        _contour(ax, res, dims)
    if res.bounds is not None:
        ax.set_xlim(*res.bounds[i]); ax.set_ylim(*res.bounds[j])
    ax.scatter(*res.best_x[[i, j]], marker="*", c="red", s=200, zorder=3)
    frames = list(range(0, len(res.positions), step))
    sc = ax.scatter(res.positions[0][:, i], res.positions[0][:, j],
                    c="white", edgecolors="k", s=35, zorder=2)
    title = ax.set_title("")

    def update(f):
        sc.set_offsets(res.positions[f][:, [i, j]])
        title.set_text(f"iterasi {f}  |  best_f = {res.history[f]:.3g}")
        return sc, title

    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    plt.close(fig)  # cegah gambar statis ganda di notebook
    return anim


def compare(runs, labels=None, ax=None, log: bool = True):
    """Bandingkan konfigurasi. `runs`: list; tiap item satu Result atau list Result
    (banyak run -> garis rata-rata dengan pita ±1 std)."""
    ax = _ax(ax)
    for n, item in enumerate(runs):
        group = item if isinstance(item, (list, tuple)) else [item]
        H = np.array([r.history for r in group])
        m, s = H.mean(0), H.std(0)
        label = labels[n] if labels else f"run {n}"
        ax.plot(m, lw=2, label=label)
        if len(group) > 1:
            ax.fill_between(range(len(m)), np.maximum(m - s, 1e-300) if log else m - s,
                            m + s, alpha=0.2)
    if log and all(np.all(np.asarray(r.history if not isinstance(r, (list, tuple)) else r[0].history) > 0)
                   for r in runs):
        ax.set_yscale("log")
    ax.set_xlabel("iterasi"); ax.set_ylabel("best_f")
    ax.set_title("Perbandingan konvergensi"); ax.legend(); ax.grid(alpha=0.3)
    return ax
