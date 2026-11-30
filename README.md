# ErgoPose RULA Analyzer

Aplikasi web untuk menilai postur duduk dari foto atau video **tampak samping**. ErgoPose mendeteksi titik tubuh dengan MediaPipe Pose, menghitung sudut leher, punggung, lengan atas, dan siku, lalu mengubahnya menjadi skor *Rapid Upper Limb Assessment* (RULA) beserta saran perbaikan.

**Coba langsung:** https://ergopose-rula.streamlit.app

> Jika aplikasi sedang tidur, klik tombol untuk membangunkannya dan tunggu sebentar. Foto dan video yang diunggah ke versi daring diproses di server Streamlit.

ErgoPose adalah alat bantu pemeriksaan awal, bukan pengganti ahli ergonomi atau diagnosis medis.

## Fitur

- **Mode foto** (JPG, JPEG, PNG): menampilkan kerangka tubuh, sudut, skor, dan saran perbaikan.
- **Mode video** (MP4, AVI, MOV): menganalisis satu frame per detik dan menampilkan frame paling berisiko. Pengguna juga bisa memilih detik lain.
- **Validasi pose:** menolak masukan jika tubuh tidak terdeteksi, terlihat dari depan atau belakang, atau tidak dalam posisi duduk. Pemeriksaan posisi duduk dilewati jika lutut tidak terlihat jelas.
- **Pengaturan:** batas kepercayaan deteksi, peningkatan kontras (CLAHE), dan batas sudut tiap bagian tubuh.
- **Unduhan:** hasil analisis (CSV) dan gambar dengan kerangka tubuh (PNG).

## Cara kerja

```mermaid
flowchart TD
    A[Foto atau frame video] --> B[CLAHE, opsional]
    B --> C[MediaPipe Pose Landmarker<br/>33 titik tubuh]
    C --> D{Tubuh terdeteksi?}
    D -- Tidak --> X[Tampilkan pesan, tanpa skor]
    D -- Ya --> E[Pilih sisi tubuh yang paling jelas]
    E --> F{Tampak samping dan duduk?}
    F -- Tidak --> X
    F -- Ya --> G[Hitung 4 sudut]
    G --> H[Skor bagian tubuh<br/>lalu Tabel A, B, dan C RULA]
    H --> I[Skor akhir, kategori risiko, dan saran]
```

Pada mode video, frame yang tidak lolos pemeriksaan dilewati.

Model MediaPipe yang dipakai sudah dilatih sebelumnya (*pre-trained*). Proyek ini **tidak melatih model sendiri**, jadi tidak memiliki dataset pelatihan. Skor dan kategori risiko ditentukan oleh aturan RULA, bukan oleh model klasifikasi.

| Sudut | Cara menghitung |
| --- | --- |
| Leher | \|180° − ∠(telinga, bahu, pinggul)\| |
| Punggung | Sudut garis pinggul–bahu terhadap garis vertikal |
| Lengan atas | ∠(siku, bahu, pinggul) |
| Siku | 180° − ∠(bahu, siku, pergelangan); lengan lurus = 0° |

## Batas sudut dan skor

Batas bawaan berikut bisa diubah lewat menu **Kalibrasi batas sudut** di aplikasi.

| Bagian tubuh | Aman (1) | Waspada (2) | Berisiko (3) | Bahaya (4) |
| --- | --- | --- | --- | --- |
| Leher | 0–10° | >10–20° | >20° | – |
| Punggung | 0–10° | >10–20° | >20–60° | >60° |
| Lengan atas | 0–20° | >20–45° | >45–90° | >90° |
| Siku | 60–100° | <60° atau >100° | – | – |

| Skor akhir | Kategori |
| --- | --- |
| 1–2 | Risiko rendah |
| 3–4 | Risiko sedang, perlu perbaikan |
| 5–7 | Risiko tinggi, segera dikoreksi |

Dengan faktor yang dinilai saat ini, **skor tertinggi yang bisa dihasilkan aplikasi adalah 5**. Penjelasannya ada di bagian [Keterbatasan](#keterbatasan).

## Menjalankan di komputer sendiri

**Kebutuhan:**

- **Python 3.11** (diuji dengan 3.11.9) dan Git.
- **Internet** untuk memasang pustaka dan mengunduh model MediaPipe (sekitar 9 MB) saat analisis pertama. Model disimpan di folder `models/`, jadi tidak perlu diunduh lagi. Font antarmuka juga dimuat dari Google Fonts.

### Windows (PowerShell)

Simpan proyek di lokasi yang pendek, misalnya `D:\ErgoPose`. Jika lokasi lengkap folder proyek lebih dari sekitar 90 karakter, pemasangan Streamlit dapat gagal karena batas panjang lokasi file di Windows.

```powershell
git clone https://github.com/Aldreiva/ErgoPose.git
cd ErgoPose
python --version
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Pastikan `python --version` menampilkan **Python 3.11.x** sebelum melanjutkan.

### Linux (Debian/Ubuntu)

Langkah ini belum diuji di komputer Linux lokal. Versi daringnya berjalan di Streamlit Community Cloud (Linux) dengan pustaka sistem dari `packages.txt`. Nama paket bisa berbeda tergantung versi sistem operasi.

```bash
git clone https://github.com/Aldreiva/ErgoPose.git
cd ErgoPose
sudo apt-get update
sudo apt-get install -y $(cat packages.txt)
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Buka http://localhost:8501 jika browser tidak terbuka otomatis. Jika Streamlit meminta email di terminal, tekan **Enter** untuk melewatinya. Untuk menghentikan aplikasi, tekan **Ctrl+C**.

## Cara memakai

1. Pilih **Foto** atau **Video sesi kerja**.
2. Unggah file berukuran maksimal 50 MB.
3. Lihat kerangka tubuh, skor, dan saran perbaikannya.
4. Unduh hasilnya jika diperlukan.

Supaya hasilnya lebih baik:

- Ambil gambar tepat dari samping, dengan kamera lurus dan setinggi bahu.
- Pastikan hanya ada satu orang, serta telinga, bahu, siku, pergelangan, dan pinggulnya terlihat jelas.
- Gunakan pencahayaan yang cukup dan hindari gambar buram atau berbintik.

## Pengujian

Perintah berikut untuk Windows dan dijalankan dari folder proyek. Di Linux, ganti `.venv\Scripts\python` dengan `.venv/bin/python`.

### Tes otomatis

```powershell
.venv\Scripts\python tests/test_core.py
```

Jika berhasil, akan muncul lima baris yang diawali `OK`. Tes ini memeriksa perhitungan sudut, batas skor, contoh hasil RULA, dan validasi pose dengan titik tubuh buatan. Tes ini tidak mengukur akurasi model MediaPipe.

### Evaluasi dengan foto

Buat folder `foto_uji`, isi dengan foto duduk tampak samping (JPG, JPEG, atau PNG), lalu jalankan:

```powershell
.venv\Scripts\python tests/evaluasi_awal.py foto_uji hasil_uji
```

Hasilnya tampil di terminal dan disimpan sebagai CSV di folder `hasil_uji`. Pengujiannya meliputi:

1. Galat fungsi sudut pada 10.000 sudut acak (5 *seed*).
2. Sebaran skor akhir dari 96 kombinasi skor bagian tubuh.
3. Hasil dan waktu proses setiap foto asli.
4. Perbandingan tanpa CLAHE (*baseline*) dan dengan CLAHE pada 22 variasi gangguan untuk setiap foto, termasuk perbandingan khusus variasi yang berhasil diproses oleh kedua alur.
5. Simulasi pengaruh galat sudut terhadap skor (5 *seed*).

Folder `foto_uji` tidak ikut diunggah ke GitHub karena dapat berisi foto orang. Dapatkan persetujuan orang yang difoto sebelum memakai fotonya.

### Hasil pengujian awal

Pengujian ini memakai tiga foto dengan total 66 variasi gangguan untuk setiap alur. Fotonya diambil dari folder `images/train` di dataset Kaggle [Posture Keypoints Detection - Photos & Labels](https://www.kaggle.com/datasets/melsmm/posture-keypoints-detection) versi 4 dari Mels Makhmudov:

| Foto | Nama file |
| --- | --- |
| Citra 1 | `istockphoto-73505451-612x612.jpg` |
| Citra 2 | `istockphoto-120185409-612x612.jpg` |
| Citra 3 | `istockphoto-155433134-612x612.jpg` |

Proyek ini tidak melatih model dengan dataset tersebut, dan label datasetnya belum dipakai.

| Ukuran | Tanpa CLAHE (*baseline*) | Dengan CLAHE |
| --- | ---: | ---: |
| Variasi yang berhasil diproses | 71,2% (47/66) | 72,7% (48/66) |
| Kategori risiko tetap sama (dari 66 variasi) | 65,2% (43/66) | 66,7% (44/66) |
| Rata-rata selisih sudut* | 4,60° | 5,38° |
| Median selisih sudut* | 4,17° | 4,17° |
| Skor akhir tetap sama* | 91,3% (42/46) | 76,1% (35/46) |

\* Dihitung dari 46 variasi yang berhasil diproses oleh kedua alur.

- Setiap alur dibandingkan dengan **hasilnya sendiri pada foto asli**: tanpa CLAHE dengan tanpa CLAHE, dan dengan CLAHE dengan CLAHE. Artinya, pengujian ini mengukur **konsistensi, bukan akurasi**. Hasil aplikasi belum dibandingkan dengan pengukuran manual atau penilaian ahli.
- Pada perbandingan kategori dari 66 variasi, variasi yang gagal diproses dihitung sebagai kategori yang tidak sama.
- Semua kegagalan tanpa CLAHE terjadi pada foto yang diberi derau (*noise*). CLAHE mengurangi selisih pada foto yang digelapkan, tetapi memperbesarnya pada foto berderau, sehingga manfaatnya belum konsisten. Data tiga foto juga terlalu sedikit untuk kesimpulan umum. Di aplikasi, CLAHE tidak aktif secara bawaan.
- Waktu analisis inti sekitar 24 ms per foto pada laptop Intel Core i7-12650H. Angka ini tidak mencakup pemuatan model, pembuatan anotasi, dan tampilan web.

Ketiga foto tersebut juga dipakai saat menentukan batas validasi pose, jadi bukan data uji independen. Untuk mengulang pengujian, salin hanya ketiga file tersebut ke folder `foto_uji`. Pada laptop yang sama, pengujian ulang dengan file dari dataset memberikan hasil yang sama, kecuali waktu proses. Perangkat lain dapat memberikan hasil yang sedikit berbeda. **Tanpa foto yang sama, angka pada tabel tidak dapat direproduksi.** Pengujian 1, 2, dan simulasi galat dari literatur pada pengujian 5 tidak bergantung pada isi foto, tetapi skrip tetap membutuhkan minimal satu foto yang dapat dianalisis.

**Catatan lisensi:** halaman Kaggle mencantumkan lisensi Apache 2.0, tetapi nama ketiga file menunjukkan bahwa fotonya kemungkinan berasal dari iStock. Lisensi di Kaggle belum memastikan izin penggunaan foto aslinya, jadi foto tersebut tidak disertakan di repositori. Periksa izinnya sebelum menggunakan atau membagikan foto tersebut.

## Keterbatasan

- **Faktor yang belum dinilai:** postur dan puntiran pergelangan serta kaki diberi skor 1, sedangkan otot, beban, dan skor penyesuaian (misalnya untuk puntiran badan) diberi skor 0. Akibatnya, skor 6 dan 7 tidak mungkin muncul, dan risiko duduk lama dapat dinilai terlalu rendah.
- **Perbedaan dari RULA:**
  - Punggung 0–10° diberi skor 1, sedangkan RULA hanya memberi skor 1 untuk posisi tegak (0°).
  - Sudut tidak memiliki arah, jadi leher yang menengadah atau lengan yang bergerak ke belakang belum dapat dibedakan dari gerakan ke depan. Posisi bersandar ke belakang juga dinilai sama dengan membungkuk.
  - Nilai yang tepat berada di batas mendapat skor yang lebih rendah, sedangkan pedoman RULA menyarankan skor yang lebih tinggi.
- **Pengukuran 2D:** kemiringan kamera dapat mengubah sudut punggung. Perubahan kecil di dekat batas juga dapat mengubah skor.
- **Pengujian:** data masih sedikit. Akurasi sudut, mode video, dan penolakan foto asli yang tidak sesuai belum diuji secara kuantitatif.

## Struktur proyek

```text
ErgoPose/
├── app.py                     # Antarmuka Streamlit serta alur foto dan video
├── core/
│   ├── pose_detector.py       # Deteksi titik tubuh, pemilihan sisi, dan validasi pose
│   ├── angle_calculator.py    # Perhitungan sudut
│   └── rula_evaluator.py      # Batas sudut, tabel RULA, kategori, dan saran
├── utils/
│   ├── image_processor.py     # CLAHE dan gambar kerangka tubuh
│   └── report_generator.py    # Penyusunan hasil dan ekspor CSV
├── tests/
│   ├── test_core.py           # Tes otomatis
│   └── evaluasi_awal.py       # Evaluasi dengan foto dan simulasi
├── .streamlit/config.toml     # Tema dan batas ukuran unggahan
├── requirements.txt           # Pustaka Python dengan versi yang dikunci
├── packages.txt               # Pustaka sistem untuk Linux dan Streamlit Cloud
└── PRD aplikasi-postur-rula.md
```

PRD berisi rancangan awal, dan beberapa bagiannya sudah berubah. Misalnya, Matplotlib tidak lagi dipakai dan sudut siku kini dihitung sebagai fleksi. README ini menjelaskan versi yang sekarang.

**Teknologi utama:** Python, Streamlit, MediaPipe, OpenCV, NumPy, dan pandas. Versi setiap pustaka ada di [requirements.txt](requirements.txt).

## Deploy ke Streamlit Community Cloud

1. Salin (*fork*) repositori ini ke akun GitHub sendiri.
2. Di [Streamlit Community Cloud](https://share.streamlit.io), buat aplikasi dari hasil *fork* tersebut. Pilih branch `main` dan file `app.py`.
3. Pilih **Python 3.11** di pengaturan lanjutan, lalu klik **Deploy**.

`requirements.txt` dan `packages.txt` akan dibaca otomatis.

## Mengatasi masalah

| Masalah | Solusi |
| --- | --- |
| Pemasangan `mediapipe` gagal | Pastikan virtual environment dibuat dengan Python 3.11. |
| `[WinError 206] The filename or extension is too long` | Pindahkan proyek ke lokasi yang lebih pendek, hapus folder `.venv`, lalu ulangi dari `python -m venv .venv`. |
| Model MediaPipe gagal diunduh | Periksa koneksi internet, lalu coba lagi. Pesan error juga menampilkan tautan unduhan dan lokasi penyimpanannya. |
| `libEGL.so.1` atau pustaka serupa tidak ditemukan (Linux) | Pasang pustaka dari `packages.txt`. |
| File MP4 ditolak | Ganti jenis input ke **Video sesi kerja**. |
| Port 8501 sudah dipakai | Tambahkan `--server.port 8502` di akhir perintah Streamlit, lalu buka http://localhost:8502. |

## Referensi

- L. McAtamney dan E. N. Corlett, "RULA: A survey method for the investigation of work-related upper limb disorders," *Applied Ergonomics*, vol. 24, no. 2, 1993. [doi:10.1016/0003-6870(93)90080-S](https://doi.org/10.1016/0003-6870%2893%2990080-S)
- Ergonomics Plus, [*RULA: A Step-by-Step Guide*](https://ergo-plus.com/wp-content/uploads/RULA-A-Step-by-Step-Guide1.pdf). Nilai Tabel A, B, dan C di kode sudah dicocokkan dengan lembar kerja ini.
- L. McAtamney, [*Notes for Using RULA*](https://ergo.human.cornell.edu/OSAR%20for%20RULA.pdf), 2024.
- V. Bazarevsky dkk., [*BlazePose: On-device Real-time Body Pose Tracking*](https://arxiv.org/abs/2006.10204), 2020.
- Google, [*Pose Landmarker*](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
- P. Senorit dan P. Jongkol, *Development of a Posture Assessment Model Using Computer Vision to Analyze Musculoskeletal Injury Risk in Truck Drivers*, 2026. [doi:10.46254/AP07.20260190](https://doi.org/10.46254/AP07.20260190). Sumber nilai galat untuk simulasi 5.

## Pembuat

Aldreiva Prasetya, Program Studi Teknik Komputer, Universitas Syiah Kuala. Dibuat sebagai proyek mata kuliah Intelligent Multimedia Processing.
