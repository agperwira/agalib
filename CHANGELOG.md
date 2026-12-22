# Catatan Perubahan (Changelog)

Catatan pekerjaan aga-lib, diurutkan dari yang terbaru.

## Tahap 1c — Dokumentasi PSO
- Folder `docs/` berisi 6 dokumen berbahasa Indonesia: konsep, mulai cepat, referensi parameter,
  tutorial 10 langkah, visualisasi, tips dan pemecahan masalah.
- Semua blok kode Python di dokumentasi dijalankan dan terbukti berfungsi.
- README utama menautkan ke dokumentasi.

## Tahap 1b — PSO grup A + visualisasi
**Fitur PSO baru** (default sama dengan perilaku sebelumnya):
- `w=(w_start, w_end)`: inersia menurun linear. Iterasi terakhir tepat bernilai `w_end`.
- `v_max`: batas kecepatan sebagai fraksi lebar batas.
- `topology="ring"` dengan `k`: tetangga melingkar (`"global"` tetap default).
- `boundary`: `"clip"`, `"absorb"`, `"reflect"`, `"random"`.
- `run(..., record_positions=True)` merekam posisi partikel.

**`Result` diperluas:** `history_mean`, `positions`, `bounds`, `config`, `objective`.

**Visualisasi** (`aga_lib.viz`, matplotlib opsional lewat `aga-lib[plot]`):
- `res.plot()`: kurva konvergensi.
- `res.plot_swarm()`: sebaran partikel di atas kontur fungsi.
- `res.animate()`: animasi swarm.
- `viz.compare()`: perbandingan konfigurasi (mean ± std banyak run).

**Pengujian:** 24 tes unit (`tests/`) ditambah doctest. Notebook Colab `notebooks/pso_groupA.ipynb`.

**Temuan benchmark** (30 run, 10 dimensi, 40 partikel, 300 iterasi):
- Rosenbrock: `v_max` dan ring jelas menurunkan rata-rata galat dan menstabilkan hasil.
- Rastrigin: ring lebih buruk pada 300 iterasi dan baru unggul tipis pada 1500 iterasi;
  `w` menurun hanya memberi perbaikan kecil. Ring butuh iterasi lebih banyak.

## Tahap 1a — Kerangka dan PSO basic
- Struktur paket `src/aga_lib` (`core/`, `optim/`), `pyproject.toml` (hatchling, numpy),
  `.gitignore`, README, roadmap.
- `core/base.py`: kelas dasar `Optimizer` dan `Result` untuk semua algoritma berikutnya.
- `optim/pso.py`: PSO basic (gbest, `w`, `c1`, `c2` tetap, clip batas), docstring parameter, doctest.
- `examples/pso_basic.py` dan `notebooks/pso_tests.ipynb` (10 skenario uji untuk Colab).
- Repo GitHub: https://github.com/agperwira/agalib (branch `main`).

## Keputusan dan temuan
- Library meminimalkan objective. Untuk memaksimalkan, kembalikan nilai negatifnya.
- Commit memakai identitas noreply GitHub (`agperwira`) agar email pribadi tidak terbuka.
- Akselerasi GPU tidak langsung berguna: bottleneck PSO adalah evaluasi objective per partikel
  (loop Python), bukan update posisi. Untuk tuning hyperparameter ML, evaluasi paralel (`n_jobs`)
  lebih bermanfaat daripada GPU pada PSO itu sendiri.

## Belum dikerjakan (backlog)
- **Kendali run:** `tol`/`patience` (berhenti dini), `callback`, `init_pos`.
- **PSO untuk ML:** `n_jobs` (evaluasi paralel), search space (`float`, `log`, `int`, `choice`),
  cache evaluasi.
- **Kecepatan:** evaluasi vectorized, backend GPU (CuPy / PyTorch / JAX).
- **Varian:** constriction (Clerc–Kennedy), topologi von Neumann.
- **Algoritma lain:** Genetic Algorithm, ACO, ABC, neuroevolution, sistem imun buatan.
- **Administrasi:** LICENSE (belum dipilih), aturan push hanya pemilik repo
  (diatur di GitHub: Settings → Branches).
