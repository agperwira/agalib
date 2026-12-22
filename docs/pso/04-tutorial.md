# 4. Tutorial Langkah demi Langkah

Semua potongan kode di bawah berurutan dan bisa dijalankan dari atas ke bawah dalam satu file atau notebook.

## Langkah 0 — Persiapan

```python
import numpy as np
import matplotlib.pyplot as plt
from aga_lib import viz
from aga_lib.optim import PSO

# Fungsi uji. Semua punya nilai minimum 0.
def sphere(x):
    return float(np.sum(x**2))                    # minimum di semua x = 0

def rastrigin(x):
    return float(10*len(x) + np.sum(x**2 - 10*np.cos(2*np.pi*x)))   # banyak optimum lokal

def rosenbrock(x):
    return float(np.sum(100*(x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2))   # lembah sempit, minimum di x = 1
```

| Fungsi | Sifat | Mengapa dipakai |
|---|---|---|
| Sphere | Satu lembah halus | Cek dasar: jika ini gagal, ada yang salah |
| Rastrigin | Banyak lembah palsu | Menguji kemampuan menghindari optimum lokal |
| Rosenbrock | Lembah sempit melengkung | Menguji kemampuan menyusuri lembah |

## Langkah 1 — PSO dasar

```python
res = PSO(sphere, [(-5.12, 5.12)] * 5, n_particles=30, seed=0).run(n_iter=200)
print("best_f =", res.best_f)             # sangat mendekati 0
print("best_x =", np.round(res.best_x, 4))
```

## Langkah 2 — Fungsi yang lebih sulit

```python
res = PSO(rastrigin, [(-5.12, 5.12)] * 10, n_particles=40, seed=1).run(n_iter=300)
print("Rastrigin 10D best_f =", res.best_f)
```

Pada Rastrigin, hasilnya biasanya **tidak nol**: swarm sering terjebak di salah satu lembah palsu. Itu normal untuk PSO dasar, dan itulah alasan fitur lanjutan ada.

## Langkah 3 — Hasil yang bisa diulang

```python
a = PSO(rastrigin, [(-5.12, 5.12)] * 3, seed=7).run(50)
b = PSO(rastrigin, [(-5.12, 5.12)] * 3, seed=7).run(50)
print(a.best_f == b.best_f)   # True: seed sama → hasil sama
```

Tanpa `seed`, tiap run berbeda. Karena PSO bersifat acak, **jangan menilai dari satu run**, jalankan banyak run dengan seed berbeda (lihat Langkah 9).

## Langkah 4 — Inersia menurun

Mulai dengan `w` besar (menjelajah) lalu mengecil (mempertajam):

```python
res = PSO(rastrigin, [(-5.12, 5.12)] * 10, n_particles=40,
          w=(0.9, 0.4), seed=1).run(300)
print("w menurun best_f =", res.best_f)
```

## Langkah 5 — Membatasi kecepatan (`v_max`)

Berguna terutama pada fungsi seperti Rosenbrock, supaya partikel tidak melompat melewati lembah sempit:

```python
bounds = [(-5, 10)] * 10
r_bebas = PSO(rosenbrock, bounds, n_particles=40, seed=0).run(500)
r_batas = PSO(rosenbrock, bounds, n_particles=40, v_max=0.2, seed=0).run(500)
print("tanpa v_max:", r_bebas.best_f)
print("v_max=0.2  :", r_batas.best_f)
```

`v_max=0.2` artinya satu langkah paling jauh 20% dari lebar batas (di sini 0,2 × 15 = 3).

## Langkah 6 — Topologi ring

```python
res = PSO(rastrigin, [(-5.12, 5.12)] * 10, n_particles=40,
          topology="ring", k=1, seed=1).run(1500)
print("ring best_f =", res.best_f)
```

Ring menjaga keragaman swarm lebih lama sehingga **butuh iterasi lebih banyak**. Pada 300 iterasi hasilnya bisa lebih buruk dari `global`; pada ribuan iterasi baru terlihat manfaatnya.

## Langkah 7 — Strategi batas

Contoh sengaja: optimum sebenarnya (`x = 10`) berada di luar batas `[-1, 2]`, sehingga partikel terus menabrak batas:

```python
def jauh(x):
    return float(np.sum((x - 10) ** 2))

for bd in ["clip", "absorb", "reflect", "random"]:
    r = PSO(jauh, [(-1, 2)] * 3, boundary=bd, seed=0).run(50)
    print(f"{bd:8s} best_x = {np.round(r.best_x, 3)}")   # semua mendekati 2 (batas atas)
```

Jawaban benar dari fungsi ini adalah menempel di batas atas (`2`). Pada masalah nyata, pilih `reflect` atau `random` bila solusi sering berada di tepi dan kamu ingin menjaga keragaman.

## Langkah 8 — Menggabungkan semua fitur

```python
res = PSO(
    rosenbrock, [(-5, 10)] * 10,
    n_particles=40,
    w=(0.9, 0.4),
    v_max=0.2,
    topology="ring", k=1,
    boundary="reflect",
    seed=0,
).run(n_iter=500)
print("kombinasi best_f =", res.best_f)
print("konfigurasi:", res.config)
```

## Langkah 9 — Membandingkan secara adil (banyak run)

Satu run tidak cukup untuk menyimpulkan. Jalankan 30 run per konfigurasi dan bandingkan mean, median, dan std:

```python
configs = {
    "basic":     {},
    "w menurun": dict(w=(0.9, 0.4)),
    "v_max=0.2": dict(v_max=0.2),
    "ring k=1":  dict(topology="ring", k=1),
}
hasil = {}
for nama, cfg in configs.items():
    hasil[nama] = [PSO(rosenbrock, [(-5, 10)] * 10, n_particles=40, seed=s, **cfg).run(300)
                   for s in range(30)]
    v = np.array([r.best_f for r in hasil[nama]])
    print(f"{nama:10s} mean={v.mean():9.3f}  median={np.median(v):8.3f}  std={v.std():8.3f}")

viz.compare(list(hasil.values()), labels=list(hasil.keys()))
plt.show()
```

Cara membaca: **median** tahan terhadap beberapa run yang sangat buruk, sedangkan **std** besar berarti hasilnya tidak stabil. Konfigurasi yang bagus punya mean dan std yang sama-sama kecil.

## Langkah 10 — Menerapkan ke masalahmu sendiri

1. Tulis fungsi `f(x)` yang mengembalikan satu angka (kecil = bagus).
2. Tentukan `bounds` untuk tiap parameter.
3. Mulai dari PSO dasar, lihat hasilnya dengan `res.plot()`.
4. Jika terjebak atau tidak stabil, coba satu fitur per kali (Langkah 4–7) dan bandingkan dengan banyak run (Langkah 9).

Contoh: mencari `a` dan `b` yang mencocokkan garis `y = a·x + b` pada data:

```python
rng = np.random.default_rng(0)
xs = np.linspace(0, 10, 50)
ys = 3.0 * xs + 2.0 + rng.normal(0, 0.5, xs.size)     # data asli: a=3, b=2, ditambah derau

def galat(p):                                          # p = [a, b]
    return float(np.mean((p[0] * xs + p[1] - ys) ** 2))

res = PSO(galat, [(-10, 10), (-10, 10)], seed=0).run(100)
print("a, b =", np.round(res.best_x, 2))               # mendekati 3 dan 2
```

Catatan: batas tiap dimensi boleh berbeda, seperti `[(-10, 10), (0, 1)]`.
