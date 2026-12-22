# 3. Referensi Parameter

## `PSO(objective, bounds, ...)`

```text
PSO(
    objective, bounds,
    n_particles=30,
    w=0.72, c1=1.49, c2=1.49,
    v_max=None,
    topology="global", k=1,
    boundary="clip",
    seed=None,
)
```

### Wajib

| Parameter | Tipe | Keterangan |
|---|---|---|
| `objective` | `callable` | `f(x) -> float`, diminimalkan. `x` berbentuk `(dim,)` |
| `bounds` | `list[(low, high)]` | Batas tiap dimensi. Panjang list = jumlah dimensi. Harus `low < high`, jika tidak `ValueError` |

### Populasi dan koefisien

| Parameter | Default | Keterangan |
|---|---|---|
| `n_particles` | `30` | Jumlah partikel (minimal 2). Lebih banyak → lebih teliti tapi lebih mahal |
| `w` | `0.72` | Bobot inersia. **Float** = tetap. **Tuple `(w_start, w_end)`** = turun linear, mis. `(0.9, 0.4)` |
| `c1` | `1.49` | Koefisien kognitif (tarikan ke `pbest`) |
| `c2` | `1.49` | Koefisien sosial (tarikan ke `nbest`) |
| `seed` | `None` | Seed RNG. Seed sama → hasil identik |

### Kendali gerak

| Parameter | Default | Keterangan |
|---|---|---|
| `v_max` | `None` | Batas kecepatan sebagai **fraksi lebar batas** per dimensi. Mis. `0.2` pada batas `[-10, 10]` → kecepatan maksimum 4. Harus `> 0` |

### Topologi

| Parameter | Default | Keterangan |
|---|---|---|
| `topology` | `"global"` | `"global"`: semua partikel saling melihat (cepat konvergen, rawan terjebak). `"ring"`: hanya melihat tetangga (lebih lambat, lebih menjelajah) |
| `k` | `1` | Khusus `ring`: jumlah tetangga tiap sisi. `k=1` → melihat 3 partikel termasuk diri sendiri. Syarat: `k ≥ 1` dan `2k+1 ≤ n_particles` |

Pada ring, partikel nomor `i` melihat `i-k … i+k` secara melingkar (partikel terakhir bertetangga dengan yang pertama).

### Strategi batas (`boundary`)

Menentukan apa yang terjadi bila partikel melewati batas:

| Nilai | Perilaku |
|---|---|
| `"clip"` | Ditempelkan ke batas (default) |
| `"absorb"` | Ditempelkan ke batas dan kecepatannya jadi 0 |
| `"reflect"` | Memantul dari batas dan kecepatannya dibalik |
| `"random"` | Diacak ulang di dalam batas |

## `.run(n_iter=100, record_positions=False)`

| Parameter | Default | Keterangan |
|---|---|---|
| `n_iter` | `100` | Jumlah iterasi |
| `record_positions` | `False` | Jika `True`, posisi semua partikel tiap iterasi disimpan di `res.positions`. Diperlukan untuk `plot_swarm` dan `animate`. Memakan memori: `(n_iter+1) × n_particles × dim` angka |

Jumlah evaluasi fungsi = `n_particles × (n_iter + 1)`.

## `Result`

| Atribut | Tipe | Keterangan |
|---|---|---|
| `best_x` | `ndarray (dim,)` | Solusi terbaik |
| `best_f` | `float` | Nilai `f` terbaik |
| `history` | `list[float]` | `best_f` per iterasi. Tidak pernah naik. Panjang `n_iter + 1` |
| `history_mean` | `list[float]` | Rata-rata `f` seluruh swarm per iterasi |
| `n_evals` | `int` | Total evaluasi fungsi |
| `positions` | `ndarray` atau `None` | `(n_iter+1, n_particles, dim)`; terisi jika `record_positions=True` |
| `bounds` | `ndarray (dim, 2)` | Batas yang dipakai |
| `config` | `dict` | Parameter yang dipakai pada run ini |
| `objective` | `callable` | Fungsi objective (dipakai untuk kontur pada grafik) |

Metode grafik: `plot()`, `plot_swarm()`, `animate()` → lihat [Visualisasi](05-visualisasi.md).

## Pesan error umum

| Pesan | Penyebab |
|---|---|
| `bounds harus berupa [(low, high), ...] dengan low < high` | Batas salah bentuk atau `low >= high` |
| `n_particles minimal 2` | Partikel kurang dari 2 |
| `topology harus salah satu dari ('global', 'ring')` | Nama topologi salah ketik |
| `boundary harus salah satu dari (...)` | Nama strategi batas salah ketik |
| `untuk ring diperlukan k >= 1 dan 2k+1 <= n_particles` | `k` terlalu besar untuk jumlah partikel |
| `v_max harus > 0` | `v_max` nol atau negatif |
| `Posisi tidak direkam: jalankan run(..., record_positions=True)` | Memanggil grafik posisi tanpa merekam posisi |
