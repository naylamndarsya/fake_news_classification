# Latihan Tanya-Jawab Ujian (bobot 40 poin: penjelasan hasil + jawaban ke asisten)

Isi angka `[...]` dengan hasil trainingmu sendiri. Jawab dengan kata-katamu, jangan menghafal.

**1. Kenapa memilih topik deteksi hoaks?**
Hoaks menyebar cepat lewat media online dan media sosial, dan pemeriksaan manual tidak mampu mengimbanginya. Karena ini masalah bahasa, NLP dengan deep learning cocok untuk menyaring secara otomatis.

**2. Kenapa memakai tiga model?**
Modul meminta minimal dua. Saya membandingkan tiga pendekatan: BiLSTM (recurrent), Transformer yang dilatih dari nol (attention), dan DistilBERT (pretrained). Tujuannya melihat apakah pretraining sepadan dengan biaya komputasinya.

**3. Apa beda LSTM, Transformer, dan BERT?**
LSTM membaca kata berurutan dan menyimpan memori. Transformer memakai self-attention sehingga tiap kata bisa melihat semua kata lain sekaligus. BERT/DistilBERT adalah Transformer yang sudah dilatih dulu pada data teks sangat besar, lalu di-fine-tune untuk tugas saya.

**4. Kenapa DistilBERT, bukan BERT?**
DistilBERT lebih kecil dan lebih cepat dengan performa yang tetap dekat, sehingga lebih realistis untuk dilatih di Colab dan dipakai di web.

**5. Apa metrik yang kamu pakai dan kenapa tidak hanya akurasi?**
Accuracy, precision, recall, dan F1 (macro). Akurasi bisa menipu kalau kelas tidak seimbang, sedangkan F1 memperhatikan kesalahan di tiap kelas. Confusion matrix menunjukkan jenis kesalahannya (hoaks lolos atau berita asli salah ditandai).

**6. Model mana yang terbaik, dan kenapa?**
Hasil saya: [model] F1 [x]. Selisihnya dengan model lain [y]. Alasannya: [pretraining / ukuran / dsb]. Trade-off: [latensi ms, parameter juta, waktu training].

**7. Bagaimana kamu mencegah overfitting?**
Split train/val/test (80/10/10, stratified), dropout, early stopping berdasarkan F1 validasi, dan test set hanya dipakai di akhir.

**8. Kenapa duplikat dan teks kosong dibuang?**
Duplikat bisa muncul di train dan test sekaligus (data leakage), sehingga skor terlihat lebih tinggi dari sebenarnya. Teks kosong tidak punya informasi.

**9. Apa itu LIME dan apa yang ditunjukkannya?**
LIME menjelaskan satu prediksi: ia menghapus sebagian kata secara acak, melihat perubahan prediksi, lalu menandai kata yang paling berpengaruh. Di web saya, kata hijau mendukung prediksi dan merah melawannya.

**10. Apa yang kamu temukan dari LIME?**
[Isi dari pengamatanmu, misalnya kata-kata yang dominan.] Kalau yang dominan adalah nama sumber berita, itu tanda model mengandalkan pola sumber, bukan isi, dan itu batasan model.

**11. Apa itu ensemble soft-voting dan hasilnya?**
Rata-rata probabilitas dari tiga model, lalu ambil kelas tertinggi. Hasil: F1 [x] dibanding model terbaik tunggal [y], jadi [naik/tidak berubah/turun].

**12. Apa batasan sistemmu?**
Hanya bahasa Inggris, dilatih pada berita dari periode dan sumber tertentu sehingga bisa meleset untuk topik/gaya baru, tidak memeriksa fakta (hanya mengenali pola bahasa), dan satire bisa salah diklasifikasi.

**13. Kenapa batas panjang 300 token (model dari nol) dan 256 (DistilBERT)?**
Kompromi antara informasi yang tertangkap dan beban komputasi. Sebagian besar sinyal gaya penulisan sudah ada di awal artikel.

**14. Bagaimana alur kerja sistemmu dari awal sampai web?**
Dataset WELFake -> `data.py` (bersihkan, split) -> training tiga model -> `compare.py`/`ensemble.py` (evaluasi) -> `app.py` Streamlit memuat model, menerima teks, memprediksi, dan menampilkan penjelasan LIME.

**15. Kenapa data tidak perlu augmentasi?**
Jumlah data setelah dibersihkan [n] sudah di atas syarat 50.000, jadi augmentasi tidak diperlukan.

**16. Apa yang akan kamu perbaiki kalau ada waktu?**
Menambah data berbahasa Indonesia, menguji lintas-sumber (train di satu sumber, test di sumber lain) untuk mengukur generalisasi, dan tuning hyperparameter yang lebih luas.
