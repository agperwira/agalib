# aga-lib

Library Python untuk sistem *bio-inspired*, dibangun secara bertahap.

## Struktur

```
src/aga_lib/
  core/    # abstraksi bersama (Problem, Result, Optimizer)
  optim/   # algoritma optimasi bio-inspired
```

## Roadmap

- [x] Tahap 1: kerangka + `core` + PSO (Particle Swarm Optimization)
- [ ] Tahap 2: Genetic Algorithm
- [ ] Tahap 3: ACO, ABC, dst.
- [ ] Tahap 4: jaringan saraf / neuroevolution, sistem imun buatan, dll.

## Pemakaian

```python
import numpy as np
from aga_lib.optim import PSO

sphere = lambda x: float(np.sum(x**2))
res = PSO(sphere, bounds=[(-5, 5)] * 3, seed=0).run()
print(res.best_x, res.best_f)
```

## Pengembangan

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
