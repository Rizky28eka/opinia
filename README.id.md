<div align="right">

[English](README.md) · **Bahasa Indonesia**

</div>

# Opinia: analisis opini berbahasa Indonesia dengan sentimen, topik, tren, dan jejak eksperimen yang bisa diulang

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#tech-stack)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](#tech-stack)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#tech-stack)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](#tech-stack)

Opinia menganalisis opini berbahasa Indonesia: memberi label sentimen, menemukan topik, dan menampilkan tren dari waktu ke waktu. Data diimpor, dianonimkan, dibersihkan, diberi label di alat anotasi dengan kesepakatan yang diukur, lalu dipakai melatih beberapa model yang dibandingkan dengan satu protokol: TF-IDF dengan regresi logistik dan SVM, serta IndoBERT yang di-fine-tune. Model terbaik disajikan lewat API di CPU, dan hasilnya tampil di dasbor sentimen, topik, dan tren. Setiap angka bisa dilacak ke versi data, konfigurasi, dan seed.

**Bentuk produk:** pipeline data dan pembelajaran mesin (Python), API inferensi (FastAPI), dan dasbor analisis (Streamlit), dengan paket dokumen skripsi lengkap. Pemakainya satu tim dengan laptop tanpa GPU khusus.

## Daftar isi

- [Latar belakang](#latar-belakang)
- [Peran dan hak akses](#peran-dan-hak-akses)
- [Fitur](#fitur)
- [Manfaat](#manfaat)
- [Referensi desain](#referensi-desain)
- [Arsitektur](#arsitektur)
- [Tech stack](#tech-stack)
- [Model data](#model-data)
- [Alur utama](#alur-utama)
- [Keamanan dan keandalan](#keamanan-dan-keandalan)
- [Pengujian](#pengujian)
- [Fase pengembangan](#fase-pengembangan)
- [Penyesuaian](#penyesuaian)
- [Status](#status)
- [Memulai](#memulai)
- [Penulis](#penulis)

## Latar belakang

Mahasiswa butuh proyek AI dengan alur eksperimen yang benar: data, pelabelan, model pembanding, evaluasi, dan analisis galat. Banyak skripsi hanya menunjukkan satu angka akurasi tanpa apa pun yang bisa diperiksa di baliknya, pembagian data yang bocor, atau label dari satu orang saja. Organisasi kecil punya banyak ulasan dan komentar tetapi tidak sempat membacanya.

Bahasa Indonesia informal penuh singkatan, bahasa gaul, campur bahasa, sarkasme, dan huruf berulang, sehingga praprosesan dan evaluasi punya masalah nyata untuk dibahas. Proyek yang bisa diulang dengan perbandingan jujur lebih mudah dipertahankan. Produk ini tidak melaporkan akurasi di muka: metrik adalah apa pun yang dihasilkan eksperimen pada data berlabel milik pemesan.

## Peran dan hak akses

Satu pemesan per instalasi, bukan multi-tenant. Peran adalah kontrol akses di dalam satu proyek, dijalankan di server oleh API dan dasbor. Menyembunyikan menu bukan kontrol akses.

| Peran | Siapa | Boleh | Tidak boleh |
| --- | --- | --- | --- |
| **Admin** | Pemilik proyek | Semuanya: sumber data, impor, pengaturan anonimisasi, kelas label, pengguna, kunci API, mempromosikan model, menghapus versi data, cadangan | Menghapus log audit, mengubah label milik anotator lain secara langsung |
| **Analis** | Peneliti atau analis organisasi | Menjalankan eksperimen, membandingkan model, membuat laporan topik dan tren, melihat dan mengekspor hasil, memutuskan perbedaan label | Mengelola pengguna dan kunci, mengubah pengaturan anonimisasi, menghapus versi data |
| **Anotator** | Orang yang memberi label | Memberi label pada teks yang ditugaskan, menandai teks tidak jelas, melihat kemajuan sendiri | Melihat label anotator lain saat melabeli, melihat prediksi model pada batch-nya, mengekspor data |
| **Klien API** | Program yang memegang kunci API | Memanggil endpoint prediksi dalam batas lajunya | Apa pun di luar endpoint prediksi |

Mempromosikan model, mengubah kelas label, menghapus versi data, dan mengubah pengaturan anonimisasi ditulis ke log audit tambah-saja dengan siapa, apa, mengapa, dan kapan.

## Fitur

**Data dan pelabelan**
- Impor dari berkas CSV, dan dari API resmi hanya bila ketentuan layanan sumber data mengizinkan; sumber dan catatan lisensi disimpan bersama tiap batch.
- Pemeriksaan skema per berkas: teks, stempel waktu, sumber opsional, dan kolom penulis opsional. Teks kosong, teks di bawah panjang minimum, dan duplikat persis dilaporkan dan dibuang dengan jumlahnya, tidak pernah diam-diam.
- Deteksi hampir-duplikat (misalnya komentar salinan atau dari bot) dengan hash ternormalisasi, supaya duplikat tidak mendarat di data latih dan uji sekaligus.
- Nama, akun, nomor telepon, email, dan tautan dianonimkan sebelum disimpan; aslinya tidak disimpan. Pemeriksaan anonimisasi yang gagal memblokir batch.
- Antarmuka anotasi untuk pelabelan manual dengan halaman pedoman, opsi "tidak bisa memutuskan", dan kemajuan per anotator. Tiap teks dilabeli sedikitnya dua anotator, dan secara buta: anotator tidak melihat label satu sama lain.
- Kesepakatan antar-anotator (kappa Cohen untuk dua, alpha Krippendorff untuk lebih) dihitung per batch dan per kelas. Perbedaan masuk antrean adjudikasi; label akhir adalah hasil adjudikasi dan label mentah tetap disimpan.
- Subset emas yang dilabeli analis memeriksa mutu anotator dan pergeseran dari waktu ke waktu.

**Praprosesan bahasa Indonesia**
- Normalisasi bahasa gaul dan singkatan lewat kamus (misalnya "gk", "bgt", "yg") yang merupakan konfigurasi dan diberi versi, ditambah penggabungan huruf berulang ("baguuus").
- Penanganan emoji (dipetakan ke token bermuatan sentimen, bukan sekadar dibuang), tagar, sebutan, dan tautan; negasi ("tidak bagus") dijaga utuh untuk model.
- Penyeragaman huruf, penghapusan kata henti, dan stemming Sastrawi untuk model klasik; jalur IndoBERT memakai tokenizer-nya sendiri dengan pembersihan ringan saja, karena stemming merugikannya.
- Pemeriksaan bahasa: teks yang sebagian besar bukan bahasa Indonesia ditandai dan dikeluarkan dari pelatihan dengan jumlahnya.

**Pemodelan dan evaluasi**
- Model pembanding: TF-IDF dengan regresi logistik dan SVM linear sebagai pembanding klasik, lalu model bahasa IndoBERT yang di-fine-tune. Pembanding kelas mayoritas selalu dilaporkan.
- Pembagian latih, validasi, dan uji yang tetap dan berstrata, dibuat sekali per versi data dan disimpan; set uji hanya disentuh untuk laporan akhir.
- Validasi silang berstrata untuk penalaan, F1 makro sebagai metrik utama (akurasi saja menyembunyikan kelas minoritas), ditambah presisi dan recall per kelas serta matriks kebingungan.
- Penanganan ketidakseimbangan kelas dengan bobot kelas atau pengambilan ulang sampel, hanya di dalam lipatan latih.
- Uji signifikansi antarmodel (McNemar pada set uji yang sama, dan selang kepercayaan bootstrap untuk F1 makro).
- Analisis galat per kelas: prediksi salah dengan keyakinan tertinggi didaftar bersama teksnya, sehingga bab pembahasan bisa menyebut penyebabnya (sarkasme, bahasa gaul, sentimen campuran).
- Pemodelan topik atas korpus dengan skor koherensi, dan analisis tren sentimen dan porsi topik dari waktu ke waktu dengan jumlah minimum per periode agar periode tipis tidak dibaca berlebihan.

**Penyajian dan dasbor**
- API inferensi untuk prediksi tunggal dan massal, dengan model ONNX terkuantisasi di CPU, batas panjang masukan, batas ukuran batch, dan tag versi di setiap respons.
- Bila model ONNX tidak bisa dimuat, API menjawab dengan model klasik dan menyatakannya di respons; tidak gagal.
- Dasbor: sebaran sentimen, topik teratas, tren dari waktu ke waktu dengan tampilan mingguan dan bulanan, contoh teks per topik dan per sentimen, dan panel "kesehatan model" yang menampilkan versi model dan metrik tersimpannya.
- Laporan PDF otomatis untuk periode terpilih.
- Pemeriksaan pergeseran prediksi: bila porsi kelas prediksi pada suatu periode jauh dari sebaran data latih, dasbor menandainya agar tim melabeli ulang sampel.

**Keterulangan**
- Pelacakan eksperimen dan versi data, sehingga setiap angka di skripsi bisa dilacak lagi: versi data, pembagian, konfigurasi, versi pustaka, seed, dan metrik per jalan.
- Dua kali jalan dengan masukan sama memberi metrik sama untuk model klasik, dan jalan IndoBERT mencatat seed serta ketidakpastian yang tersisa.

**Paket dokumen skripsi:** protokol dan pedoman pelabelan, hasil kesepakatan, rancangan eksperimen, tabel perbandingan model dengan selang kepercayaan, analisis galat, dan skrip yang menghasilkan setiap grafik.

## Manfaat

**Untuk mahasiswa (penulis skripsi):** proyek AI yang dipertahankan dengan bukti: perbandingan adil, kesepakatan anotator yang terukur, galat yang dianalisis, dan eksperimen yang bisa diulang.

**Untuk organisasi:** ringkasan opini tanpa membaca ribuan komentar satu per satu, dengan contoh di balik setiap grafik agar angka bisa dicocokkan dengan teks nyata.

## Referensi desain

Acuan gaya, bukan salinan. Gambar ada di `../../refrensi-design/`.

- `web/landing-intellora-ai-support.png`: halaman pemasaran berlatar krem dengan teks hijau tua, judul besar yang padat, tombol utama gelap dengan panah dan tombol sekunder abu-abu, diagram simpul multi-sumber yang bertemu di satu ikon, grafik batang tiga kolom, dan angka masalah besar (48h, 73%). Dipakai di halaman depan Opinia: judulnya, alur dari sumber opini ke analisis, dan angka masalahnya.
- `web/dashboard/dashboard-saaslu-crm-sales.png`: sidebar biru baja, kartu KPI dengan batang mini, grafik garis dua tahun dengan tab Weekly/Monthly/Yearly, donat sebaran dengan total di tengah, dan tabel transaksi terbaru. Dipakai di dasbor analisis: kartu jumlah ulasan, tren sentimen, donat porsi topik, dan tabel ulasan terbaru.
- Mengapa dua gambar: landing Intellora memberi nada tenang, bukan tampilan SaaS biasa, untuk halaman publik, sedangkan Saaslu paling dekat dengan dasbor analitik padat yang dibutuhkan.

## Arsitektur

```mermaid
flowchart LR
    A["CSV / API"] --> B["Anonimisasi"] --> C["Praprosesan"] --> D["Anotasi"]
    D --> E["Pelatihan<br/>scikit-learn, IndoBERT<br/>MLflow, DVC"]
    E --> F["API inferensi<br/>FastAPI + ONNX"]
    F --> G["Dasbor (Streamlit)"]
    F -. "cadangan" .-> H["Model klasik"]
```

## Tech stack

Pemakainya mahasiswa yang menjalankan eksperimen di laptop biasa dan peneliti yang melihat hasil di dasbor. Pekerjaan utamanya pengolahan data dan pelatihan model, jadi ekosistem Python. Kerangka menjaga inti tetap ringan (scikit-learn, FastAPI, pandas, DuckDB) dan menaruh pustaka berat di ekstra opsional.

| Lapisan | Teknologi | Alasan |
| --- | --- | --- |
| Pengguna dan perangkat | Mahasiswa dan analis: laptop tanpa GPU khusus | Model harus terlatih dan melayani di CPU. |
| Pengolahan data | Python 3.12 dengan pandas dan DuckDB | Analisis cepat tanpa server database berat. |
| Praprosesan | Sastrawi dan aturan normalisasi sendiri | Stemming dan normalisasi bahasa Indonesia. |
| Pemodelan | scikit-learn dan Hugging Face Transformers (IndoBERT), PyTorch varian CPU | Pembanding klasik dan model bahasa terlatih. |
| Topik | BERTopic | Topik dari representasi kalimat. |
| Eksperimen dan data | MLflow dan DVC | Setiap hasil bisa dilacak dan diulang. |
| Penyajian | FastAPI dengan ONNX Runtime (terkuantisasi) | Inferensi CPU yang cepat. |
| Dasbor | Streamlit dengan Plotly | Dasbor analisis tanpa membangun UI dari nol. |
| Penyimpanan | Berkas Parquet dan DuckDB | Cukup untuk satu proyek per pemesan. Bukan multi-tenant. |
| Perkakas | uv, pytest, ruff, GitHub Actions | Lingkungan yang bisa diulang, tes dan lint di setiap push. |

## Model data

Source, ImportBatch, Document, Annotator, Label, Adjudication, Agreement, DataVersion, Split, Experiment, Model, Metric, Prediction, Topic, TrendReport, ApiKey, AuditLog.

## Alur utama

- **Pipeline:** impor, cek skema, anonimkan, hapus duplikat, praproses, beri label (dua anotator), adjudikasi, pembagian tetap, latih, evaluasi, pilih, promosikan, sajikan, dasbor. Setiap tahap menghasilkan artefak berversi.
- **Label:** `belum ditugaskan`, `dilabeli sekali`, `dilabeli dua kali`, lalu `sepakat` atau `dalam adjudikasi`, kemudian `final`.
- **Model:** `terlatih`, `dievaluasi`, `kandidat`, `dipromosikan` (disajikan), `dipensiunkan`. Promosi butuh admin dan evaluasi tersimpan pada set uji.
- **Permintaan prediksi:** periksa kunci API dan batas, praproses, prediksi dengan model terpromosi, beralih ke model klasik bila pemuatan gagal, catat versi, kembalikan.

## Keamanan dan keandalan

- Data pribadi dianonimkan sebelum disimpan atau dipakai melatih; tidak dikirim ke layanan AI tier gratis.
- Pembagian latih dan uji yang tetap per versi data agar tidak ada kebocoran, dengan tes yang memeriksanya dan hampir-duplikat dijaga di satu sisi.
- Model dan data diberi versi; eksperimen bisa diulang dengan seed acak yang sama.
- API memerlukan kunci, membatasi laju, membatasi ukuran masukan dan batch, dan tidak mencatat teks mentah melebihi yang diizinkan pengaturan masa simpan.
- Otorisasi diperiksa di server untuk setiap aksi dasbor; peran anotator tidak bisa melihat label atau prediksi lain.
- Rahasia ada di variabel lingkungan; `.env` tidak di-commit.
- Cadangan berkas DuckDB dan folder artefak dengan masa simpan, dan pemulihan yang benar-benar diuji.

## Pengujian

Tes unit untuk praprosesan (bahasa gaul, huruf berulang, emoji, negasi); tes anonimisasi dengan nama, akun, nomor telepon, dan tautan; tes bahwa pembagian data tidak bocor, termasuk hampir-duplikat; metrik kesepakatan terhadap contoh hitungan tangan; tes reproduksi (dua kali jalan, hasil sama); kinerja inferensi di CPU; tes API untuk autentikasi, batas, dan jalur cadangan; tes hak akses tiap peran; dasbor terhadap data contoh, termasuk periode kosong. Metrik yang akan dilaporkan adalah F1 makro dengan selang kepercayaan, presisi dan recall per kelas, dan matriks kebingungan; belum ada angka dan tidak ada yang diklaim.

## Fase pengembangan

1. Impor, anonimisasi, dan praprosesan.
2. Anotasi dengan kesepakatan, dan model pembanding.
3. IndoBERT, evaluasi penuh, dan analisis galat.
4. Topik, tren, API, dan dasbor.

## Penyesuaian

Nama, logo, dan warna; sumber data; kelas label; kamus normalisasi; kesepakatan minimum yang disyaratkan; masa simpan; tampilan dasbor; dan batas laju, lewat konfigurasi.

## Status

Kerangka proyek terpasang dengan tes awal, lint, dan CI yang lulus: pemuatan konfigurasi dengan validasi label, API dengan cek kesehatan, dan tes asap tumpukan klasik (TF-IDF dengan regresi logistik). Fitur belum diimplementasikan, dan belum ada model yang dilatih atau diukur.

## Memulai

### Prasyarat

- Python 3.12+ dan [uv](https://docs.astral.sh/uv/)

### Pasang dan jalankan tes

```bash
git clone https://github.com/Rizky28eka/opinia.git
cd opinia
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
uv run uvicorn opinia.api:app --port 8000    # cek kesehatan: http://127.0.0.1:8000/health
```

### Ekstra opsional

Pemasangan inti ringan. Pustaka berat bersifat opsional dan tidak diperlukan untuk tes kerangka:

```bash
uv sync --extra transformers   # Hugging Face Transformers, datasets, accelerate (IndoBERT)
uv sync --extra onnx           # ONNX Runtime dan Optimum
uv sync --extra topics         # BERTopic
uv sync --extra dashboard      # Streamlit, Plotly
uv sync --extra tracking       # MLflow, DVC
```

IndoBERT membutuhkan PyTorch versi CPU, misalnya `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`, dan bobot modelnya diunduh saat pertama dipakai. Tidak satu pun ekstra, PyTorch, atau IndoBERT yang sudah dipasang atau diuji pada kerangka.

### Penerapan

Kontainerisasi dibuat manual oleh pemilik di VPS dan bukan bagian repositori ini.

## Penulis

**Rizky Eka Haryadi**  
[GitHub](https://github.com/Rizky28eka) · [LinkedIn](https://www.linkedin.com/in/rizky28eka/) · [Portfolio](https://heyeka.io)
