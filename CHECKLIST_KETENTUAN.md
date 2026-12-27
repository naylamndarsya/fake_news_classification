# Checklist Ketentuan Final Exam Machine Learning (modul v2.2)

Legenda: ✅ sudah disiapkan di project ini | 🟡 sebagian, perlu kamu lengkapi | ⬜ harus kamu kerjakan sendiri

## Persiapan
| Ketentuan | Status | Keterangan |
|---|---|---|
| Python 3.10+ | ✅ | `requires-python = ">=3.10"` di `pyproject.toml` |
| PDM | ✅ | `pyproject.toml` kompatibel PDM: `pdm install` (alternatif: `pip install -r requirements.txt`) |
| VS Code / IDE | ⬜ | Terserah kamu |
| Streamlit/Gradio/Flask/TF.js/Custom | ✅ | Streamlit (`app.py`) |
| pandas, numpy, scikit-learn, matplotlib, joblib | ✅ | Ada di dependensi |

## 1. Pemilihan topik
| Ketentuan | Status | Keterangan |
|---|---|---|
| Tipe data teks, **minimal 50.000 data** | 🟡 | WELFake ±72 ribu mentah. **Wajib cek** angka setelah dibersihkan dari output `python -m src.data` (ada peringatan otomatis kalau < 50.000) |
| Topik tidak boleh sama dengan peserta lain | ⬜ | **Cek ulang spreadsheet sebelum mengisi** (isi bisa berubah sejak aku membacanya) |
| Isi kolom spreadsheet (tema, judul, tipe data, link dataset) | ⬜ | Isi seperti yang kita bahas: tema Technology, Text Data |
| Baris bertanda kuning = revisi dalam 24 jam | ⬜ | Cek apakah barismu diberi tanda kuning |
| Jangan pakai baris "A topic of your own?" (maks nilai C) | ✅ | Tidak dipakai |

## 2. Pengumpulan dataset
| Ketentuan | Status | Keterangan |
|---|---|---|
| Dataset sesuai syarat | 🟡 | Lihat poin jumlah data di atas |
| Augmentasi maksimal 1:4 bila data kurang | ✅ | Tidak diperlukan selama data ≥ 50.000 |
| Sumber dataset ditulis di dokumentasi | ✅ | Ada di README (Kaggle + Zenodo) |

## 3. Model deep learning
| Ketentuan | Status | Keterangan |
|---|---|---|
| Minimal 2 model berbeda untuk tipe teks | ✅ | BiLSTM, Transformer, DistilBERT (3 model, nilai plus) |
| Bandingkan hasil + analisis metrik (accuracy, F1, dll.) | 🟡 | `python -m src.compare` membuat tabel & grafik. **Analisis tertulis harus kamu isi** di README bagian 4 |
| Jelaskan hasil ke asisten | ⬜ | Pakai `QNA_UJIAN.md` untuk latihan |

## 4. Pengembangan web yang kreatif
| Ketentuan | Status | Keterangan |
|---|---|---|
| UI/UX menarik & responsif | ✅ | Streamlit: 3 tab, layout kolom, contoh teks |
| Fitur tambahan: visualisasi hasil prediksi | ✅ | Grafik probabilitas + tabel/grafik perbandingan model |
| Fitur tambahan: XAI (SHAP/LIME/Grad-CAM) | ✅ | LIME, kata ditandai warna + grafik bobot |
| Fitur tambahan: input data interaktif | ✅ | Kolom teks, pilih model, slider sampel LIME |
| Peningkatan akurasi (tuning/ensemble/preprocessing) | ✅ | Ensemble soft-voting (`src/ensemble.py`), preprocessing (hapus URL/HTML/duplikat), early stopping, tuning `--lr` |

## 5. Deployment web
| Ketentuan | Status | Keterangan |
|---|---|---|
| Deploy dengan Flask / TF.js / Streamlit / Gradio / Custom | ⬜ | Kodenya siap, **deploy harus kamu lakukan** (lihat bagian Deploy di README) |
| Bisa diakses publik | ⬜ | Link harus bisa dibuka tanpa login |

## 6. Dokumentasi & GitHub
| Ketentuan | Status | Keterangan |
|---|---|---|
| Repo GitHub berisi seluruh file proyek | ⬜ | Buat repo, commit semua file |
| README: (1) Deskripsi proyek | ✅ | Tersedia |
| README: (2) Langkah instalasi | ✅ | Tersedia |
| README: (3) Deskripsi model + analisis performa | 🟡 | Deskripsi tersedia, **analisis isi dari hasil trainingmu** |
| README: (4) Hasil & analisis (grafik/tabel) | ⬜ | Tempel dari folder `results/` setelah training |
| README: (5) Link live demo | ⬜ | Isi setelah deploy |

## 7. Kompilasi hasil
| Ketentuan | Status | Keterangan |
|---|---|---|
| Link GitHub + link live demo di spreadsheet | ⬜ | Isi kolom "Project Link (Github)" dan link demo |
| Demo ke asisten | ⬜ | Latihan dengan `QNA_UJIAN.md` |

## Peringatan & penilaian
- **Kemiripan kode signifikan dengan mahasiswa lain → nilai maksimal D.** Kode di project ini boleh dipakai sebagai dasar, tapi ubah (nama variabel, struktur, arsitektur, hyperparameter, tampilan) dan **pahami tiap bagian**. Jangan membagikan zip ini ke teman.
- Bobot nilai: Dataset & masalah 10 · Memenuhi kriteria 10 · Program tanpa error 10 · Implementasi & analisis model 10 · **Penjelasan hasil analisis 20** · Deployment/fungsi/kreativitas web 10 · Dokumentasi & GitHub 10 · **Menjawab pertanyaan asisten 20**.
- "Program tanpa error": jalankan ulang dari awal di lingkungan bersih sebelum demo, dan pastikan link demo hidup.
