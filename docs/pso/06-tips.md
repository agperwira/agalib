# 6. Tips & Pemecahan Masalah

## Nilai awal yang aman

| Parameter | Titik awal | Catatan |
|---|---|---|
| `n_particles` | 20–50 (atau sekitar 10 × dimensi untuk masalah kecil) | Naikkan bila hasil tidak stabil |
| `w` | `0.72` atau `(0.9, 0.4)` | `w > 1` cenderung membuat swarm meledak |
| `c1`, `c2` | `1.49` | Cukup tidak diubah dahulu |
| `n_iter` | 100–500 | Lihat `res.plot()`: bila kurva masih turun, tambah |
| `v_max` | `None`, atau `0.2` | Coba `0.1–0.3` bila fungsi berlembah sempit |

## Kapan memakai fitur apa

| Gejala | Coba |
|---|---|
| Hasil tidak stabil antar-run, kadang sangat buruk | `v_max=0.2` |
| Terjebak di optimum lokal | `topology="ring"` dengan iterasi lebih banyak, atau `w=(0.9, 0.4)`, atau tambah `n_particles` |
| Konvergen terlalu cepat lalu mendatar | `w` lebih besar atau menurun, `topology="ring"` |
| Terlalu lambat konvergen | `topology="global"`, `w` lebih kecil |
| Solusi sering menempel di tepi batas | Periksa apakah `bounds` terlalu sempit; coba `boundary="reflect"` atau `"random"` |

Ubah **satu hal per percobaan** dan bandingkan dengan banyak run (30 seed berbeda), bukan satu run.

## Kesalahan umum

1. **Menilai dari satu run.** PSO bersifat acak; selalu gunakan banyak seed.
2. **Bounds terlalu lebar.** Ruang pencarian besar butuh partikel dan iterasi jauh lebih banyak.
3. **Skala parameter berbeda jauh.** Bila satu parameter berkisar 0–1 dan yang lain 0–1.000.000, cari dalam skala log (`10**p`) atau normalisasi.
4. **Lupa bahwa library meminimalkan.** Untuk memaksimalkan skor, kembalikan `-skor` dari objective.
5. **Objective mengembalikan array, bukan float.** Pakai `float(...)`.
6. **Memanggil `plot_swarm` / `animate` tanpa `record_positions=True`.** Akan muncul `ValueError`.
7. **Membandingkan konfigurasi dengan jumlah evaluasi berbeda.** Ring dengan iterasi sama sering terlihat kalah; beri iterasi cukup.

## Hal yang perlu diketahui

- **Tidak ada jaminan optimum global.** PSO adalah metode heuristik; hasilnya perkiraan yang baik, bukan bukti.
- **Evaluasi dilakukan satu per satu** (loop Python) dan **belum ada akselerasi GPU atau paralel**. Untuk objective yang mahal, jumlah evaluasi = `n_particles × (n_iter + 1)` dan ini bisa lama. Fitur paralel dan GPU ada di roadmap.
- **Hanya variabel kontinu.** Parameter bilangan bulat atau kategorikal belum didukung langsung: bulatkan atau petakan sendiri di dalam objective (mis. `int(round(p[0]))`).
- **Dimensi tinggi** (puluhan ke atas) butuh partikel dan iterasi jauh lebih banyak.

## Gambaran hasil benchmark internal

Dari uji lokal (30 run, 10 dimensi, 40 partikel, 300 iterasi), sebagai gambaran umum, bukan jaminan:

- **Rosenbrock:** `v_max` dan ring jelas menurunkan rata-rata galat dan membuat hasil lebih stabil.
- **Rastrigin:** ring lebih buruk pada 300 iterasi, dan baru unggul tipis pada 1500 iterasi. `w` menurun hanya memberi perbaikan kecil.

Jalankan [`notebooks/pso_groupA.ipynb`](../../notebooks/pso_groupA.ipynb) untuk mereproduksi dan melihat grafiknya sendiri.

## Pengembangan dan pengujian

```bash
pytest                      # semua tes
pytest --doctest-modules src tests
```

Tes ada di `tests/`; contoh pemakaian ada di `examples/` dan `notebooks/`.
