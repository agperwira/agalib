# 5. Visualisasi

Grafik **hanya dibuat saat dipanggil**, dan butuh matplotlib (`pip install "aga-lib[plot] @ git+https://github.com/agperwira/agalib.git"`).

| Pemanggilan | Menampilkan | Butuh `record_positions` |
|---|---|---|
| `res.plot()` | Kurva konvergensi | Tidak |
| `res.plot_swarm(iteration=..)` | Posisi partikel pada satu iterasi | **Ya** |
| `res.animate()` | Animasi pergerakan swarm | **Ya** |
| `viz.compare([...], labels=[...])` | Perbandingan beberapa konfigurasi | Tidak |

Semua contoh memakai persiapan berikut:

```python
import numpy as np
import matplotlib.pyplot as plt
from aga_lib import viz
from aga_lib.optim import PSO

def rastrigin(x):
    return float(10*len(x) + np.sum(x**2 - 10*np.cos(2*np.pi*x)))

res = PSO(rastrigin, [(-5.12, 5.12)] * 2, n_particles=25, seed=3).run(60, record_positions=True)
```

## 5.1 Kurva konvergensi — `res.plot()`

```python
res.plot()
plt.show()
```

- Garis tebal: `best_f` terbaik sejauh ini (tidak pernah naik).
- Garis tipis: rata-rata `f` seluruh partikel.
- Skala sumbu-y otomatis logaritmik bila semua nilai positif. Matikan dengan `res.plot(log=False)`; sembunyikan garis rata-rata dengan `res.plot(show_mean=False)`.

**Cara membaca:**
- Kurva turun terus → masih ada kemajuan, mungkin butuh iterasi lebih banyak.
- Kurva mendatar sejak awal → sudah konvergen (atau terjebak; bandingkan dengan fungsi lain).
- Garis rata-rata jauh di atas `best_f` → swarm masih menyebar; berimpit → swarm sudah mengumpul.

## 5.2 Sebaran swarm — `res.plot_swarm()`

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, it in zip(axes, [0, 10, -1]):
    res.plot_swarm(iteration=it, ax=ax)
plt.tight_layout()
plt.show()
```

- `iteration`: nomor iterasi (`0` = awal, `-1` = terakhir).
- Latar berwarna = kontur fungsi (gelap = rendah). Tampil bila dimensi masalah 2; untuk dimensi lebih tinggi, dimensi lain dipaku di nilai `best_x`.
- Bintang merah = solusi terbaik akhir.
- `dims=(0, 2)` memilih dimensi mana yang digambar; `contour=False` mematikan kontur.

## 5.3 Animasi — `res.animate()`

```python
from IPython.display import HTML        # untuk Jupyter / Colab

anim = res.animate(step=2, interval=120)
HTML(anim.to_jshtml())                  # tampil interaktif di notebook
```

Menyimpan sebagai file GIF:

```python
anim.save("swarm.gif", writer="pillow")
```

- `step`: tampilkan setiap berapa iterasi (nilai besar = lebih ringan).
- `interval`: jeda antar frame dalam milidetik.
- Untuk run yang panjang, gunakan `step` besar agar tidak berat.

## 5.4 Membandingkan konfigurasi — `viz.compare()`

```python
a = [PSO(rastrigin, [(-5.12, 5.12)] * 5, seed=s).run(100) for s in range(10)]
b = [PSO(rastrigin, [(-5.12, 5.12)] * 5, seed=s, w=(0.9, 0.4)).run(100) for s in range(10)]

viz.compare([a, b], labels=["basic", "w menurun"])
plt.show()
```

- Tiap item di list bisa **satu `Result`** atau **list `Result`** (banyak run).
- Untuk banyak run, ditampilkan garis rata-rata dengan pita ±1 standar deviasi.

## 5.5 Menyusun dan menyimpan

Semua fungsi menerima `ax=` dan mengembalikan `ax`, sehingga bisa disusun dalam subplot atau disimpan:

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
res.plot(ax=ax1)
res.plot_swarm(ax=ax2)
fig.savefig("hasil_pso.png", dpi=150)
```
