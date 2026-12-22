# aga-lib

Library Python untuk sistem *bio-inspired*, dibangun secara bertahap.

## Dokumentasi

Panduan lengkap (konsep, tutorial, parameter, visualisasi): [docs/README.md](docs/README.md).

## Struktur

```
src/aga_lib/
  core/    # abstraksi bersama (Problem, Result, Optimizer)
  optim/   # algoritma optimasi bio-inspired
  viz.py   # visualisasi (opsional, butuh matplotlib)
docs/      # dokumentasi dan tutorial (Markdown)
notebooks/ # notebook uji untuk Google Colab
```

## Roadmap

- [x] Tahap 1: kerangka + `core` + PSO (Particle Swarm Optimization)
- [x] Tahap 1b: PSO grup A (`w` menurun, `v_max`, topologi ring, strategi batas) + visualisasi
- Catatan lengkap: [CHANGELOG.md](CHANGELOG.md)
- [ ] Tahap 2: PSO untuk ML (`n_jobs`, search space, cache, callback)
- [ ] Tahap 3: Genetic Algorithm
- [ ] Tahap 4: ACO, ABC, dst.
- [ ] Tahap 5: jaringan saraf / neuroevolution, sistem imun buatan, dll.

## Pemakaian

```python
import numpy as np
from aga_lib.optim import PSO

sphere = lambda x: float(np.sum(x**2))
res = PSO(sphere, bounds=[(-5, 5)] * 3, seed=0).run()
print(res.best_x, res.best_f)
```

### Opsi PSO dan grafik

```python
res = PSO(
    f, bounds, n_particles=40,
    w=(0.9, 0.4),            # inersia menurun linear (float = tetap)
    v_max=0.2,               # batas kecepatan, fraksi lebar batas
    topology="ring", k=1,    # "global" | "ring"
    boundary="reflect",      # "clip" | "absorb" | "reflect" | "random"
    seed=0,
).run(n_iter=200, record_positions=True)

res.plot()                   # kurva konvergensi
res.plot_swarm(iteration=10) # sebaran partikel (di atas kontur fungsi)
res.animate()                # animasi; di notebook: HTML(anim.to_jshtml())

from aga_lib import viz
viz.compare([runs_a, runs_b], labels=["A", "B"])  # mean ± std banyak run
```

Grafik butuh `pip install aga-lib[plot]`.

## Pengembangan

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
