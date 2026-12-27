# SpillTheTruth: Deteksi Berita Hoaks Berbahasa Inggris Menggunakan BiLSTM, Transformer, dan DistilBERT dengan Explainable AI (LIME) Berbasis Web

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![Akurasi terbaik](https://img.shields.io/badge/Akurasi%20terbaik-99.26%25-brightgreen)
![Model](https://img.shields.io/badge/Model-3%20%2B%20ensemble-informational)
![Kelas](https://img.shields.io/badge/Kelas-2-informational)

Nama: Nayla Amanda Rasya
NIM: 202310370311210
Kelas: Machine Learning D

Proyek ini dibuat untuk memenuhi Ujian Akhir Praktikum Machine Learning.
Tema: **Technology**. Jenis data: **teks**. Tugas: **klasifikasi biner** (Asli atau Hoaks).

Link Web : https://fakenewsclassification-ug9iwtrsah4tfh3eb6nbtt.streamlit.app/ 

## Daftar Isi
1. [Deskripsi Proyek](#1-deskripsi-proyek)
2. [Dataset](#2-dataset)
3. [Arsitektur Model](#3-arsitektur-model)
4. [Hasil dan Analisis](#4-hasil-dan-analisis)
5. [Fitur Web](#5-fitur-web)
6. [Instalasi](#6-instalasi)
7. [Cara Menjalankan](#7-cara-menjalankan)
8. [Struktur Proyek](#9-struktur-proyek)
9. [Teknologi](#10-teknologi)
10. [Batasan dan Pengembangan Lanjutan](#11-batasan-dan-pengembangan-lanjutan)
11. [Referensi](#12-referensi)

---

## 1. Deskripsi Proyek

**SpillTheTruth** mengklasifikasikan teks berita berbahasa Inggris menjadi **Asli** atau **Hoaks**, lalu
menampilkan tingkat keyakinan model dan kata-kata yang menjadi petunjuk keputusannya.

**Urgensi.** Hoaks menyebar jauh lebih cepat daripada kemampuan orang memverifikasinya. Deteksi otomatis dapat
menjadi penyaring awal. Penjelasan dengan LIME membuat hasilnya bisa diperiksa, bukan sekadar dipercaya.

**Tujuan.**
1. Membandingkan tiga pendekatan Deep Learning untuk teks: RNN dua arah (BiLSTM), Transformer yang dilatih dari
   nol, dan model pretrained (DistilBERT), berdasarkan accuracy, precision, recall, F1-score, latensi, dan ukuran model.
2. Menguji apakah ensemble soft voting dapat mengungguli model tunggal.
3. Menyajikan hasilnya dalam aplikasi web interaktif yang dilengkapi Explainable AI.

## 2. Dataset

- **Sumber:** WELFake (Verma dkk., 2021), gabungan empat sumber berita (Kaggle, McIntire, Reuters, BuzzFeed
  Political). Kaggle: <https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification>, Zenodo:
  <https://doi.org/10.5281/zenodo.4561253>.
- **Kolom:** judul, isi berita, label.

| Tahap | Jumlah |
|---|---|
| Data mentah | 72.134 |
| Setelah membuang teks kosong | 71.351 |
| Setelah membuang duplikat | **63.101** (memenuhi syarat minimal 50.000) |
| Data latih / validasi / uji (80/10/10, stratified, seed 42) | 50.480 / 6.310 / 6.311 |

| Kelas | Label | Jumlah | Persentase | Data uji |
|---|---|---|---|---|
| Real (asli) | 0 | 34.788 | 55,1% | 3.479 |
| Fake (hoaks) | 1 | 28.313 | 44,9% | 2.832 |

Distribusi kelas cukup seimbang, sehingga tidak diperlukan class weighting atau augmentasi.

> **Catatan label.** Pada berkas CSV yang dipakai, label 0 adalah berita asli dan label 1 adalah hoaks.
> Ini kebalikan dari deskripsi di Zenodo. Pemetaan dibuktikan dengan memeriksa judul tiap label, dan
> disimpan di `src/config.py` (`LABEL_NAMES`).

**Pra-pemrosesan:** gabungkan judul dan isi, hapus URL dan tag HTML, hapus teks kosong, hapus duplikat, lalu split
stratified agar proporsi kelas sama di tiap bagian. Model tidak pernah melihat data uji saat training.

## 3. Arsitektur Model

### 3.1 BiLSTM
```
teks -> tokenisasi kata (huruf kecil) -> Embedding(128) -> BiLSTM(hidden 128) -> max-pooling -> Dropout 0,4 -> Linear(2)
```
- Kosakata maksimum 30.000 kata, panjang maksimum 300 token.
- Adam, learning rate 1e-3, cross-entropy, maksimum 6 epoch dengan early stopping pada macro-F1 validasi.
- Sekitar 4,1 juta parameter. Dipilih sebagai pembanding dasar yang ringan dan cepat.

### 3.2 Transformer (dilatih dari nol)
```
teks -> tokenisasi -> Embedding(128) + Positional Embedding -> Encoder x2 (4 head, FFN 256) -> mean-pooling -> Dropout 0,2 -> Linear(2)
```
- Adam, learning rate 5e-4, maksimum 6 epoch dengan early stopping.
- Sekitar 4,14 juta parameter. Dipilih untuk melihat kemampuan self-attention tanpa pretraining.

### 3.3 DistilBERT (pretrained, fine-tuning)
```
teks -> tokenizer WordPiece (maks. 256 token) -> distilbert-base-uncased -> kepala klasifikasi -> Linear(2)
```
- 2 epoch, learning rate 2e-5, batch 16, warmup 10%, fp16 di GPU, dilatih di Google Colab (GPU T4).
- Sekitar 67 juta parameter. Dipilih karena sudah memahami bahasa dari data besar.

### 3.4 Ensemble soft voting
```
P(kelas) = rata-rata P(kelas) dari BiLSTM, Transformer, dan DistilBERT -> ambil kelas dengan peluang tertinggi
```
Upaya peningkatan akurasi, dengan tujuan menguji apakah menggabungkan model yang berbeda cara belajarnya
memberi hasil lebih baik. Upaya lain: learning rate berbeda per arsitektur dan early stopping berdasarkan
macro-F1 validasi untuk mencegah overfitting.

## 4. Hasil dan Analisis

Evaluasi pada **6.311 artikel data uji** yang tidak pernah dilihat saat training.

### 4.1 Perbandingan keseluruhan

| Model | Accuracy | Precision | Recall | F1-score | Parameter | Latensi CPU | Waktu training |
|---|---|---|---|---|---|---|---|
| BiLSTM | 0,9564 | 0,9555 | 0,9566 | 0,9560 | 4,1 juta | 5,6 ms | 113 detik |
| Transformer (scratch) | 0,9579 | 0,9565 | 0,9589 | 0,9575 | 4,14 juta | 10,7 ms | 223 detik |
| **DistilBERT** | **0,9926** | **0,9925** | **0,9924** | **0,9925** | 66,96 juta | 244,1 ms | 945 detik |
| Ensemble (soft voting) | 0,9792 | _lihat results/comparison.md_ | _lihat results/comparison.md_ | 0,9791 | - | - | - |

Precision, recall, dan F1 adalah rata-rata kedua kelas (macro). Tabel lengkap ada di `results/comparison.md`.

![Perbandingan model](results/comparison.png)

### 4.2 Performa per kelas

Dihitung dari confusion matrix data uji.

| Model | Kelas | Precision | Recall | F1 |
|---|---|---|---|---|
| BiLSTM | Real | 0,9657 | 0,9549 | 0,9603 |
| BiLSTM | Fake | 0,9453 | 0,9583 | 0,9518 |
| Transformer | Real | 0,9743 | 0,9485 | 0,9613 |
| Transformer | Fake | 0,9388 | 0,9693 | 0,9538 |
| DistilBERT | Real | 0,9928 | 0,9937 | 0,9932 |
| DistilBERT | Fake | 0,9922 | 0,9912 | 0,9917 |

### 4.3 Analisis kesalahan

| Model | Real salah jadi Fake | Fake salah jadi Real | Total salah |
|---|---|---|---|
| BiLSTM | 157 | 118 | 275 |
| Transformer | 179 | 87 | 266 |
| DistilBERT | 22 | 25 | **47** |

| Model | Confusion matrix | Kurva training |
|---|---|---|
| BiLSTM | ![](results/bilstm_confusion_matrix.png) | ![](results/bilstm_training_curves.png) |
| Transformer | ![](results/transformer_confusion_matrix.png) | ![](results/transformer_training_curves.png) |
| DistilBERT | ![](results/distilbert_confusion_matrix.png) | ![](results/distilbert_training_curves.png) |
| Ensemble | ![](results/ensemble_confusion_matrix.png) | - |

### 4.4 Analisis

1. **DistilBERT paling akurat.** Ia hanya salah pada 47 dari 6.311 artikel, sedangkan BiLSTM dan Transformer
   masing-masing salah sekitar 270. Pretraining pada data bahasa yang besar membuat model sudah memahami bahasa
   sebelum melihat data tugas ini. Harganya: parameter sekitar 16 kali lebih banyak dan latensi CPU sekitar
   23 sampai 44 kali lebih lambat.
2. **BiLSTM dan Transformer dari nol hampir sama.** Selisih accuracy hanya sekitar 0,15 poin. Transformer tidak
   otomatis lebih baik, karena data latih hanya sekitar 50 ribu artikel dan tanpa pretraining. BiLSTM jauh lebih
   cepat (5,6 ms dibanding 10,7 ms), sehingga untuk perangkat terbatas ia pilihan yang masuk akal.
3. **Pola kesalahan model dari nol.** Keduanya lebih sering menganggap berita asli sebagai hoaks
   (157 dan 179 kasus) daripada sebaliknya (118 dan 87), terutama Transformer. Artinya keduanya cenderung
   terlalu curiga. DistilBERT seimbang di kedua arah.
4. **Ensemble tidak mengungguli DistilBERT.** Dengan bobot sama, dua model yang lebih lemah menarik hasil gabungan
   turun dari model terbaik. Perbaikan yang masuk akal adalah ensemble berbobot yang dituning pada data validasi.
5. **Explainable AI.** LIME menampilkan kata yang mendorong keputusan model. Contoh kata dominan dari percobaan:
   _isi dari hasil percobaanmu_. Bila kata dominan berupa pola sumber, bukan isi, itu tanda model memakai jalan pintas.

### 4.5 Keterbatasan hasil
- Accuracy 99% berlaku untuk data uji yang berasal dari distribusi yang sama dengan data latih. Pada berita dari
  sumber di luar dataset (misalnya siaran pers resmi), model bisa salah karena perbedaan distribusi (domain shift).
- Model mengenali pola bahasa, bukan memeriksa fakta. Karena itu aplikasi menampilkan label "Belum yakin" bila
  keyakinan di bawah 75% dan selalu mengingatkan untuk memeriksa sumber asli.
- Hanya untuk bahasa Inggris.

## 5. Fitur Web

- **Cek berita:** tempel teks, pilih model (DistilBERT, Transformer, BiLSTM), dapatkan label Hoaks, Asli, atau Belum yakin.
- **Visualisasi prediksi:** peluang tiap kelas dan keyakinan model.
- **Explainable AI (LIME):** batang kata yang jadi petunjuk dan teks dengan kata yang ditandai.
- **Ciri bahasa hoaks:** pemeriksaan aturan sederhana (huruf kapital, tanda seru, kata pancingan, penyebutan sumber).
- **Kartu hasil:** unduh hasil sebagai gambar PNG.
- **Perbandingan model:** tabel, grafik, dan confusion matrix keempat model.
- **Tentang:** ringkasan proyek, dataset, kelas, model, dan batasan.

## 6. Instalasi

Prasyarat: Python 3.10+, pip atau PDM, RAM minimal 4 GB. GPU opsional (hanya untuk training DistilBERT).

```bash
git clone <URL-REPO-INI>
cd <nama-folder-repo>

# dengan PDM
pdm install

# atau dengan pip
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### Model terlatih
- Model **BiLSTM** dan **Transformer** (ukuran kecil) ada di folder `models/` pada repo ini.
- Model **DistilBERT** (sekitar 250 MB) melebihi batas file GitHub, sehingga disimpan di Hugging Face Hub:
  <https://huggingface.co/naylamndarsya/fake-news-distilbert>. Unduh ke `models/distilbert/`, atau set variabel lingkungan
  `DISTILBERT_SOURCE=username/nama-repo` agar dimuat langsung dari Hub. Bila file model tidak ada, aplikasi
  otomatis menyembunyikan model tersebut.

## 7. Cara Menjalankan

**Menjalankan web:**
```bash
streamlit run app.py
```
Buka <http://localhost:8501>, lalu tempel teks berita bahasa Inggris, pilih model, dan tekan **Cek berita**.

```bash
# 1) taruh WELFake_Dataset.csv di folder data/
python -m src.data                               # bersihkan dan split
python -m src.train_scratch --model lstm         # BiLSTM
python -m src.train_scratch --model transformer  # Transformer dari nol
python -m src.train_distilbert                   # DistilBERT (disarankan GPU / Google Colab)
python -m src.ensemble                           # ensemble soft voting
python -m src.compare                            # tabel dan grafik perbandingan
```
Notebook `train_colab.ipynb` menjalankan seluruh langkah di Google Colab (GPU T4).

**Contoh pemakaian dari kode:**
```python
from src.scratch_models import ScratchPredictor
from pathlib import Path

model = ScratchPredictor(Path("models/bilstm"))
probs = model.predict_proba(["The central bank said on Tuesday it would keep rates unchanged."])[0]
print({"Real": probs[0], "Fake": probs[1]})
```

## 8. Struktur Proyek

```
.
├── app.py                      # aplikasi web Streamlit
├── requirements.txt
├── pyproject.toml              # konfigurasi PDM
├── train_colab.ipynb           # training di Google Colab
├── .streamlit/config.toml      # tema tampilan
├── src/
│   ├── config.py               # konstanta, label, path
│   ├── data.py                 # pembersihan dan split data
│   ├── scratch_models.py       # BiLSTM dan Transformer dari nol
│   ├── train_scratch.py        # training BiLSTM/Transformer
│   ├── train_distilbert.py     # fine-tuning DistilBERT
│   ├── distilbert_model.py     # prediktor DistilBERT
│   ├── ensemble.py             # ensemble soft voting
│   ├── compare.py              # tabel dan grafik perbandingan
│   └── utils.py                # metrik, confusion matrix, kurva training
├── models/                     # model terlatih (DistilBERT di Hugging Face Hub)
├── results/                    # metrik, tabel, dan grafik hasil evaluasi
└── data/                       # dataset (tidak di-commit)
```

## 9. Teknologi

Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy, matplotlib, LIME, Pillow, Streamlit,
Google Colab (GPU T4), PDM.

## 10. Batasan dan Pengembangan Lanjutan

- Menambah dataset dari sumber lain dan membersihkan pola sumber (misalnya nama kantor berita) agar model
  membaca isi, bukan identitas media.
- Evaluasi lintas sumber (latih di sebagian sumber, uji di sumber lain) untuk mengukur akurasi di dunia nyata.
- Ensemble berbobot yang dituning di data validasi, dan kalibrasi probabilitas (temperature scaling).
- Model yang lebih besar (misalnya RoBERTa) dan teks yang lebih panjang.
- Pencocokan klaim dengan sumber tepercaya untuk pemeriksaan fakta sungguhan.
- Dukungan bahasa Indonesia.

## 11. Referensi

- Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. (2021). WELFake: Word Embedding over Linguistic Features for
  Fake News Detection. *IEEE Transactions on Computational Social Systems*.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT. *arXiv:1910.01108*.
- Vaswani, A. dkk. (2017). Attention Is All You Need. *NeurIPS*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any
  Classifier. *KDD*.
- Dokumentasi Streamlit, PyTorch, dan Hugging Face Transformers.

