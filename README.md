# Klasifikasi Peran Developer GitHub dengan Graph Convolutional Network

Proyek ini membandingkan **GCN (Graph Convolutional Network)** dengan **MLP** untuk klasifikasi peran developer GitHub (Web Developer vs Machine Learning Developer) pada dataset **GitHub MUSAE**. Kedua model memakai arsitektur yang sama. Perbedaannya hanya pada lapisan message passing: GCN memakai `GCNConv`, sedangkan MLP memakai `Linear`. Dengan begitu, peningkatan performa GCN dapat dikaitkan dengan informasi topologi jaringan.

Proyek ini merupakan laporan kemajuan mata kuliah **Graf Sains Data**, S1 Sains Data, Universitas Negeri Surabaya.

## Dataset

Dataset: **GitHub Social Network (MUSAE)**, dirilis oleh Stanford SNAP dan diunduh dari Kaggle. Data dikumpulkan dari API publik GitHub pada Juni 2019.

| Komponen | Keterangan |
|---|---|
| Simpul | 37.700 developer (Web 27.961, ML 9.739) |
| Busur | 289.003 relasi mutual follower (tak berarah, 578.006 entri `edge_index`) |
| Fitur | 4.005 fitur biner (lokasi, repositori berbintang, employer, e-mail) |
| Label | `ml_target`: 0 = Web, 1 = ML |

Berkas yang dipakai: `musae_git_edges.csv`, `musae_git_target.csv`, dan `musae_git_features.csv`.

Referensi dataset: Rozemberczki, Allen, & Sarkar (2021), *Multi-scale attributed node embedding*, [doi:10.1093/comnet/cnab014](https://doi.org/10.1093/comnet/cnab014).

## Metode

1. **Validasi dan EDA (ENA):** cek integritas data, distribusi kelas, sparsitas, distribusi derajat, komunitas Louvain, dan edge homophily.
2. **Praproses:** fitur biner dibentuk menjadi matriks 37.700 × 4.005. Nilai fitur duplikat dipotong menjadi 1 (`clamp(max=1)`).
3. **Pembagian data:** stratified 60/20/20 (train/validasi/uji). Bobot kelas dihitung dari data train saja.
4. **Model:**
   - Linear 4.005 → 128, BatchNorm tidak dipakai pada versi final, ReLU, Dropout 0,5
   - Dua lapisan message passing (GCNConv 128 → 64 dan 64 → 64) dengan skip connection
   - Post-proses: Dropout 0,5 dan Linear 64 → 2
5. **Pelatihan:** Adam (lr 0,01, weight decay 5e-4), weighted cross-entropy, early stopping berdasarkan Macro F1 validasi (patience 30, maksimum 300 epoch).
6. **Evaluasi:** Macro F1 (metrik utama), Accuracy, Macro Precision, Macro Recall, ROC-AUC, dan confusion matrix, dihitung pada data uji untuk 5 seed (0–4).

## Hasil

Nilai pada data uji (rata-rata ± standar deviasi, 5 seed):

| Metrik | MLP | GCN | Selisih |
|---|---|---|---|
| Macro F1 (utama) | 0,8068 ± 0,0072 | 0,8228 ± 0,0057 | +0,016 |
| Accuracy | 0,8532 ± 0,0036 | 0,8634 ± 0,0050 | +0,010 |
| Macro Precision | 0,8098 ± 0,0047 | 0,8216 ± 0,0080 | +0,012 |
| Macro Recall | 0,8045 ± 0,0125 | 0,8246 ± 0,0092 | +0,020 |
| ROC-AUC | 0,8917 ± 0,0064 | 0,9085 ± 0,0038 | +0,017 |

GCN unggul pada seluruh 5 seed. Hasil ini belum diuji signifikansi statistiknya karena jumlah seed masih terbatas.

## Struktur Repositori

```
.
├── README.md
├── notebooks/
│   └── GCN_vs_MLP_MUSAE.ipynb     # notebook lengkap (EDA, model, training, evaluasi)
├── figures/                       # gambar hasil (ENA, kurva training, metrik, confusion matrix)
└── laporan/                       # laporan kemajuan
```

## Cara Menjalankan

Notebook dirancang untuk **Google Colab** dengan GPU opsional.

1. Unggah berkas CSV dataset MUSAE ke `MyDrive/Musae/` di Google Drive.
2. Buka `notebooks/GCN_vs_MLP_MUSAE.ipynb` di Colab.
3. Jalankan sel dari atas ke bawah. Sel instalasi memasang `torch_geometric`.

Dependensi utama: `polars`, `networkx`, `scikit-learn`, `matplotlib`, `torch`, dan `torch_geometric`.

Hasil seed dan gambar disimpan di `MyDrive/Musae/`.

## Keterbatasan

- Konfigurasi hyperparameter masih default. Hyperparameter tuning direncanakan dengan data validasi saja.
- Jumlah seed (5) terbatas untuk klaim statistik.
- Pemilihan epoch terbaik pada MLP sensitif terhadap fluktuasi Macro F1 validasi.

## Referensi

- Rozemberczki, B., Allen, C., & Sarkar, R. (2021). Multi-scale attributed node embedding. *Journal of Complex Networks*. https://doi.org/10.1093/comnet/cnab014
- Wu, Z., dkk. (2021). A Comprehensive Survey on Graph Neural Networks. *IEEE TNNLS*. https://doi.org/10.1109/TNNLS.2020.2978386
- Zhou, J., dkk. (2020). Graph neural networks: A review of methods and applications. *AI Open*. https://doi.org/10.1016/j.aiopen.2021.01.001
- Ma, Y., dkk. (2023). Class-Imbalanced Learning on Graphs: A Survey. *ACM Computing Surveys*. https://doi.org/10.48550/arXiv.2304.04300

## Lisensi

Lisensi belum ditentukan.
