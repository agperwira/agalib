# 2. Instalasi & Mulai Cepat

## Instalasi

**Dari GitHub (untuk pemakaian, termasuk Google Colab):**

```bash
pip install "aga-lib[plot] @ git+https://github.com/agperwira/agalib.git"
```

`[plot]` memasang matplotlib untuk grafik. Tanpa itu, library inti hanya butuh `numpy`.

**Dari folder lokal (untuk pengembangan):**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Persyaratan: Python 3.10 atau lebih baru.

> Di Google Colab, tulis `!pip install ...` pada sel kode.

## PSO pertama

Cari titik yang meminimalkan `f(x) = x1² + x2² + x3²` (jawabannya `[0, 0, 0]`):

```python
import numpy as np
from aga_lib.optim import PSO

def sphere(x):                    # x adalah array berisi satu kandidat
    return float(np.sum(x**2))    # harus mengembalikan satu angka

pso = PSO(sphere, bounds=[(-5, 5)] * 3, seed=0)
res = pso.run(n_iter=100)

print("x terbaik :", res.best_x)
print("f terbaik :", res.best_f)
print("evaluasi  :", res.n_evals)
```

Penjelasan:
- `bounds=[(-5, 5)] * 3` berarti 3 dimensi, masing-masing dicari antara -5 dan 5.
- `seed=0` membuat hasil bisa diulang persis.
- `run(n_iter=100)` menjalankan 100 iterasi dan mengembalikan objek `Result`.

## Aturan fungsi objective

- Menerima **satu** array `x` berbentuk `(dim,)`.
- Mengembalikan **satu angka** (float). Semakin kecil, semakin baik.
- Untuk **memaksimalkan**, kembalikan nilai negatifnya: `return -skor`.

## Bentuk hasil (`Result`)

| Atribut | Isi |
|---|---|
| `best_x` | Solusi terbaik (array) |
| `best_f` | Nilai `f` pada solusi terbaik |
| `history` | `best_f` pada tiap iterasi (panjang `n_iter + 1`) |
| `n_evals` | Total pemanggilan fungsi objective |

Lanjut ke [Referensi Parameter](03-parameter.md) atau [Tutorial](04-tutorial.md).
