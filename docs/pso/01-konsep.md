# 1. Konsep PSO

## Apa itu PSO?

**Particle Swarm Optimization** adalah algoritma optimasi yang terinspirasi dari perilaku kawanan burung atau ikan saat mencari makanan. Tujuannya mencari nilai `x` yang **meminimalkan** sebuah fungsi `f(x)`.

## Intuisi

Bayangkan sekawanan burung mencari titik paling subur di sebuah lembah yang tidak terlihat. Tiap burung:

1. **ingat** tempat terbaik yang pernah ia kunjungi sendiri,
2. **tahu** tempat terbaik yang ditemukan kawanannya (atau tetangganya),
3. lalu terbang dengan arah gabungan dari **kebiasaan geraknya**, **ingatannya**, dan **informasi kawanan**.

Setelah beberapa putaran, kawanan berkumpul di sekitar titik terbaik.

Dalam algoritma, satu burung = satu **partikel**: sebuah kandidat solusi.

## Istilah

| Istilah | Arti |
|---|---|
| Partikel | Satu kandidat solusi, berupa vektor `x` sebanyak `dim` angka |
| Swarm | Kumpulan seluruh partikel (`n_particles`) |
| Posisi `x` | Nilai kandidat saat ini |
| Kecepatan `v` | Arah dan besar langkah partikel pada iterasi berikutnya |
| `pbest` | Posisi terbaik yang pernah dikunjungi partikel itu sendiri |
| `gbest` | Posisi terbaik yang pernah ditemukan seluruh swarm |
| `nbest` | Posisi terbaik di antara **tetangga** partikel (sama dengan `gbest` pada topologi global) |
| Iterasi | Satu putaran: semua partikel bergerak dan dievaluasi sekali |

## Rumus update

Untuk tiap partikel, tiap dimensi, pada tiap iterasi:

```text
v  ←  w·v  +  c1·r1·(pbest − x)  +  c2·r2·(nbest − x)
x  ←  x + v
```

| Suku | Peran |
|---|---|
| `w·v` | **Inersia**: kecenderungan melanjutkan arah sebelumnya. `w` besar → menjelajah luas, `w` kecil → fokus menyempurnakan |
| `c1·r1·(pbest − x)` | **Kognitif**: tarikan ke pengalaman sendiri |
| `c2·r2·(nbest − x)` | **Sosial**: tarikan ke tetangga/kawanan terbaik |
| `r1, r2` | Bilangan acak 0–1, dibuat baru tiap dimensi dan iterasi |

## Alur algoritma

```text
1. Sebar partikel secara acak di dalam batas, beri kecepatan awal kecil
2. Hitung f(x) tiap partikel → tentukan pbest dan gbest
3. Ulangi sebanyak n_iter:
     a. Hitung kecepatan baru (rumus di atas)
     b. (opsional) Batasi kecepatan dengan v_max
     c. Gerakkan partikel, tangani yang keluar batas (boundary)
     d. Hitung ulang f(x), perbarui pbest dan gbest
4. Kembalikan gbest sebagai jawaban
```

## Keseimbangan eksplorasi vs eksploitasi

Inti pengaturan PSO adalah menyeimbangkan dua hal:

- **Eksplorasi**: menyebar luas agar tidak terjebak di lembah palsu (optimum lokal).
- **Eksploitasi**: memusat ke area bagus untuk mempertajam hasil.

Semua fitur lanjutan di aga-lib adalah alat untuk mengatur keseimbangan ini:

| Fitur | Efeknya |
|---|---|
| `w=(0.9, 0.4)` | Eksplorasi di awal, eksploitasi di akhir |
| `v_max` | Mencegah langkah terlalu liar |
| `topology="ring"` | Informasi menyebar lebih lambat → eksplorasi lebih lama |
| `boundary` | Cara partikel diperlakukan saat menabrak batas |

## Kelebihan dan keterbatasan

**Kelebihan:** sederhana, tanpa gradien (fungsi tidak perlu terdiferensialkan), sedikit parameter, cocok untuk fungsi non-linear dan berisik.

**Keterbatasan:** tidak ada jaminan menemukan optimum global, bisa terjebak di optimum lokal, dan butuh banyak evaluasi fungsi (mahal bila `f` berupa pelatihan model).
