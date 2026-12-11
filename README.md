# SIBI Alphabet Recognition Using Convolutional Neural Network

Pengenalan 26 alfabet **Sistem Isyarat Bahasa Indonesia (SIBI)** A–Z dari gambar tangan statis menggunakan custom CNN (TensorFlow/Keras), MediaPipe Hand Landmarker, OpenCV, dan Streamlit.

| Komponen | File |
|---|---|
| Training & evaluasi (Google Colab) | `SIBI_CNN.ipynb` |
| Real-time webcam | `sibi_camera_recognition.py` |
| Aplikasi web (snapshot, upload, performa, panduan) | `app.py` |
| Live camera di browser (TensorFlow.js, GitHub Pages) | `docs/`, `SIBI_TFJS_Conversion.ipynb`, `DEPLOY_LIVE_CAMERA.md` |
| Modul bersama | `utils/dataset_utils.py`, `utils/preprocessing.py`, `utils/prediction.py` |
| Smoke test | `smoke_test.py` |

> **Status:** source code lengkap. Model, metrik, grafik, dan gambar panduan **belum ada** sampai notebook dijalankan di Colab. Tidak ada model atau angka akurasi palsu di project ini.

---

## Struktur Project

```text
SIBI-Recognition/
├── SIBI_CNN.ipynb              # notebook Colab (30 section)
├── app.py                      # Streamlit
├── sibi_camera_recognition.py  # webcam real-time
├── smoke_test.py               # pemeriksaan cepat lokal
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/
│   ├── README.md
│   └── dataset_manifest.csv    # dibuat notebook
├── models/
│   ├── hand_landmarker.task    # sudah tersedia
│   ├── sibi_final.keras        # dibuat notebook
│   ├── sibi_final.h5           # dibuat notebook (jika lolos uji reload)
│   ├── classes_letters.json    # dibuat notebook
│   └── model_config.json       # dibuat notebook
├── utils/
├── assets/alphabet/A.jpg..Z.jpg   # dibuat notebook
├── checkpoints/                # checkpoint training (Drive)
└── results/                    # metrics.json, plot, confusion matrix, report (dibuat notebook)
```

---

## Perbaikan dari Project ASL

| Masalah pada project ASL | Perbaikan di project SIBI |
|---|---|
| `app.py` me-resize **seluruh foto** ke 28×28 tanpa deteksi tangan, padahal model dilatih dengan gambar tangan yang sudah di-crop | Semua program memakai ROI tangan MediaPipe yang sama (`utils/preprocessing.py`) |
| ROI webcam tidak persegi → tangan gepeng saat di-resize | Box persegi + padding + border replication (aspect ratio terjaga) |
| Frame di-*mirror* sebelum dikirim ke CNN | Mirror hanya untuk tampilan; CNN menerima frame asli |
| Confidence = probabilitas maksimum frame terakhir, bukan kelas hasil voting | Probability averaging; confidence milik kelas hasil smoothing |
| Buffer tidak di-reset saat tangan hilang | Buffer di-reset |
| Timestamp `time.time()` dapat berulang/mundur | Timestamp monotonic dan selalu naik |
| `steps_per_epoch = len//128` dengan batch 32 → hanya ¼ data per epoch dan warning *ran out of data* | `steps_per_epoch` tidak di-set |
| Akurasi `97.2%` di-hardcode di sidebar Streamlit | Semua angka dibaca dari `results/metrics.json` |
| `classes_letters.json` ditulis manual | Ditulis dari mapping yang dipakai saat training |
| Tidak ada threshold, error handling, maupun penutupan resource MediaPipe | Ditambahkan |

---

## A. Training menggunakan Google Colab

1. **Upload project ke Google Drive.** Upload seluruh folder `SIBI-Recognition/` ke `MyDrive/SIBI-Recognition` (minimal `SIBI_CNN.ipynb`, `utils/`, dan `models/hand_landmarker.task`).
2. **Siapkan dataset di Drive.** Contoh: `MyDrive/Capstone/archive (3).zip` dan/atau `MyDrive/Capstone/archive (3) (Unzipped Files)/`. Jika dataset dibagikan dari akun lain, buka folder tersebut → klik kanan → **Organize → Add shortcut to Drive** → pilih `MyDrive/Capstone`.
3. **Buka notebook:** klik dua kali `SIBI_CNN.ipynb` di Drive → *Open with Google Colaboratory*.
4. **Aktifkan GPU:** *Runtime → Change runtime type → T4 GPU → Save*.
5. **Jalankan Section 2** (install MediaPipe). Jika Colab meminta *Restart session*, lakukan restart lalu lanjutkan dari Section 3.
6. **Section 5 – mount Google Drive.** Izinkan akses. Jika lokasi berbeda, ubah hanya `PROJECT_DIR` dan `DATASET_ROOT`.
7. **Section 6 – dataset discovery.** Notebook otomatis: memakai salinan lokal → mengekstrak ZIP ke disk Colab (cek kapasitas dulu) → memakai folder ekstrak di Drive → fallback `gdown`.
8. **Section 7–8 – bandingkan RAW vs V02.** Baca tabel hasil (detection rate MediaPipe, leakage rate, ukuran tangan, background, pencahayaan, hubungan RAW–V02). Versi dipilih otomatis; bisa diganti lewat `SELECTED_VERSION_OVERRIDE`. **Tulis alasan pemilihan di laporan berdasarkan output tersebut.**
9. **Section 9–14 – EDA, kualitas data, leakage, preprocessing, ROI cache, verifikasi split.** ROI MediaPipe dibuat sekali dan diarsipkan ke `cache/` di Drive.
10. **Section 15–21 – training.** Checkpoint terbaik → `checkpoints/sibi_best.keras`; jika runtime terputus, jalankan ulang notebook dari atas — training **dilanjutkan** otomatis (`BackupAndRestore`). Jika `models/sibi_final.keras` sudah ada, training dilewati (set `FORCE_RETRAIN = True` untuk melatih ulang).
11. **Section 22–25 – evaluasi** (training/validation/official test/opsional extra test, report, confusion matrix 26×26, contoh prediksi).
12. **Section 27–29 – export & download.** Semua output tersimpan langsung di folder project di Drive; Section 29 juga mengunduh `SIBI_trained_outputs.zip`.
13. **Pindahkan ke project lokal:** ekstrak `SIBI_trained_outputs.zip` ke folder `SIBI-Recognition` di laptop sehingga `models/`, `results/`, `assets/alphabet/`, dan `dataset/dataset_manifest.csv` terisi.

Perkiraan waktu: scan dataset dan ROI extraction bergantung jumlah gambar (progress dan ETA ditampilkan); training dengan T4 biasanya beberapa puluh menit.

---

## B. Setup pada Windows (VS Code)

1. Install **Python 3.11 (64-bit)** dari python.org. Centang *Add python.exe to PATH*.
2. Buka folder `SIBI-Recognition` di VS Code (*File → Open Folder*), lalu buka terminal (*Terminal → New Terminal*).
3. Buat virtual environment:
   ```bash
   python -m venv .venv
   ```
4. Aktifkan (PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   Jika diblokir *execution policy*, pilih salah satu:
   - Command Prompt: `.venv\Scripts\activate.bat`
   - PowerShell sementara: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` lalu aktifkan lagi
   - Tanpa aktivasi: ganti `python` dengan `.\.venv\Scripts\python.exe` pada semua perintah.
5. Install dependency:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
6. Pastikan folder `models/` berisi `sibi_final.keras`, `classes_letters.json`, `model_config.json`, `hand_landmarker.task`.
7. Cek cepat:
   ```bash
   python smoke_test.py
   ```

---

## C. Real-Time Webcam Recognition

```bash
python sibi_camera_recognition.py
```

Opsi: `--camera 1` (webcam lain), `--threshold 0.8`, `--buffer 10`. Tekan **Q** untuk keluar.

Tampilan: bounding box, huruf + confidence (hasil smoothing 7 frame), FPS, status (*No Hand Detected* / *Unrecognized Gesture* / *Hand Detected*), serta ROI yang dikirim ke CNN di pojok kanan atas.

**Membuat independent test set (disarankan untuk laporan):** minta orang yang tidak ada di dataset memperagakan setiap huruf, lalu:
```bash
python sibi_camera_recognition.py --collect A
```
Tekan **S** untuk menyimpan ROI ke `extra_test/A/`. Ulangi untuk huruf lain, upload folder `extra_test/` ke folder project di Drive, lalu jalankan ulang Section 22 — hasilnya dilaporkan sebagai *Additional independent test*.

---

## D. Streamlit Application

```bash
python -m streamlit run app.py
```

Tab: **Camera Recognition** (snapshot, bukan streaming), **Upload Image** (top-3), **Model Performance** (dibaca dari `results/`), **SIBI Alphabet Guide** (dari `assets/alphabet/`).

---

## E. Troubleshooting

| Masalah | Solusi |
|---|---|
| Google Drive permission error | Jalankan ulang sel mount, login dengan akun pemilik/penerima share, izinkan semua akses. Untuk folder milik orang lain gunakan *Add shortcut to Drive*. |
| Dataset folder not found | Periksa `DATASET_ROOT` di Section 5; sel tersebut menampilkan isi `MyDrive` untuk membantu. |
| Incorrect nested folder path | Tidak perlu menunjuk folder terdalam. `find_dataset_versions()` menelusuri hingga 6 tingkat dan mengenali `..._V02/..._V02/training`. |
| Google Drive download quota (gdown) | Tambahkan dataset ke Drive Anda (shortcut/copy) dan gunakan jalur mount; coba gdown lagi setelah 24 jam. |
| Insufficient storage | Hapus `/content/sibi_archive.zip` atau set `USE_LOCAL_COPY = False` (baca langsung dari Drive, lebih lambat). Kosongkan Drive jika cache/checkpoint gagal disimpan. |
| Colab runtime disconnected | Jalankan ulang semua sel. Scan dan ROI diambil dari cache; training lanjut dari `checkpoints/backup`. |
| GPU out-of-memory | Ubah `BATCH_SIZE` di Section 16 menjadi 16 atau 8, lalu *Runtime → Restart session*. |
| ModuleNotFoundError | Aktifkan `.venv` lalu `python -m pip install -r requirements.txt`. Untuk `utils`, jalankan perintah dari folder `SIBI-Recognition`. |
| TensorFlow installation error | Gunakan Python 3.10–3.12 64-bit. Python 3.13 belum tentu didukung. Install *Microsoft Visual C++ Redistributable* jika muncul error DLL. |
| MediaPipe compatibility error | Gunakan `mediapipe>=0.10.14,<0.11`. Hapus `opencv-python`/`opencv-python-headless` jika terpasang bersamaan: `python -m pip uninstall opencv-python opencv-python-headless`, lalu install ulang `opencv-contrib-python`. |
| Model file not found | Salin `sibi_final.keras` (atau `.h5`) ke `models/`. Nama file harus sesuai `model_config.json`. |
| Model loading error | Samakan versi TensorFlow lokal dengan versi di Colab (`model_config.json → versions.tensorflow`), contoh `python -m pip install tensorflow==2.19.0`. Coba juga `sibi_final.h5`. |
| Input shape mismatch | `model_config.json` tidak berasal dari training yang sama dengan model. Salin ulang `models/` hasil satu run notebook. |
| Class mapping mismatch | `classes_letters.json` harus berisi 26 huruf dari run yang sama. Jangan gunakan JSON ASL (24 kelas). |
| Webcam not detected | Tutup aplikasi lain (Zoom/Teams), coba `--camera 1`, periksa *Settings → Privacy → Camera* di Windows. |
| Hand Landmarker model not found | Pastikan `models/hand_landmarker.task` ada (nama persis). |
| Low confidence prediction | Pencahayaan merata, background polos, seluruh tangan dalam frame, jarak 40–80 cm, tahan pose 1 detik. Threshold dapat diatur dengan `--threshold`. |
| Incorrect prediction | Bandingkan pose dengan tab *SIBI Alphabet Guide*; gunakan tangan yang sama dengan dataset (lihat orientasi di guide). Kumpulkan `extra_test` untuk mengukur performa nyata. |
| Model overfitting | Lihat Section 21. Gunakan augmentasi `"normal"`, kurangi epoch/patience, atau periksa leakage di Section 11. |
| Invalid test filename label | Section 10 menampilkan file test yang labelnya tidak dapat dibaca; nama harus diawali satu huruf A–Z, mis. `A (4).jpg`. File tersebut dikecualikan dan dilaporkan. |

---

## Pengujian

| Pengujian | Status |
|---|---|
| Discovery nested folder V02/RAW, parsing label test, `desktop.ini`, file rusak, duplikat & near-duplicate, re-split berbasis grup | Diuji dengan dataset tiruan kecil (bukan dataset SIBI asli) |
| Section 5–15 notebook (sampai label encoding) | Dijalankan pada dataset tiruan tersebut |
| Preprocessing ROI + MediaPipe Hand Landmarker (`hand_landmarker.task`) | Diuji (gambar tanpa tangan → fallback / *no hand*) |
| Smoothing, threshold, deteksi mismatch kelas | Diuji |
| Loop webcam (kamera & deteksi tangan disimulasikan) | Diuji tanpa kamera fisik |
| Training, evaluasi, export model (Section 16–30) | **Belum** — perlu dijalankan di Colab |
| Webcam fisik, UI Streamlit | **Uji manual** oleh pengguna |

---

## Keterbatasan

- Model mengenali **pose statis**. Pada SIBI, **J** dan **Z** melibatkan gerakan; model hanya melihat satu frame sehingga tidak memahami lintasan gerakan.
- Official test V02 hanya **1 gambar per kelas (26 gambar)**: satu kesalahan = **3,85 poin persen**.
- Dataset tidak memiliki metadata signer/sesi → evaluasi signer-independent tidak dapat dilakukan; validation bukan independent test.
- Akurasi test yang tinggi **tidak menjamin** performa pada pengguna baru, pencahayaan, atau kamera berbeda. Laporkan hasil webcam secara terpisah.
- Fokus project adalah alfabet, bukan penerjemahan kata/kalimat SIBI.
