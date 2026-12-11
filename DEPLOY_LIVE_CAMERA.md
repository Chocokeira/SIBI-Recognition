# Live Camera di Browser (TensorFlow.js) + Deploy GitHub Pages

Halaman `docs/` menjalankan **MediaPipe Hand Landmarker** dan **CNN SIBI** sepenuhnya di browser.
GitHub Pages hanya mengirim file statis (HTML, JS, model, WASM). Frame kamera **tidak pernah dikirim** ke server.
Streamlit (`app.py`) tetap dipakai untuk upload gambar, performa model, dan panduan alfabet.
`sibi_camera_recognition.py` tetap jadi demo cadangan (offline, OpenCV).

## 1. Struktur folder

```
SIBI-Recognition/
├── SIBI_TFJS_Conversion.ipynb    # BARU: konversi + verifikasi di Colab
├── DEPLOY_LIVE_CAMERA.md         # BARU: panduan ini
└── docs/                         # BARU: root situs GitHub Pages
    ├── .nojekyll
    ├── index.html                # halaman live camera
    ├── test.html                 # uji parity Python vs browser (lokal)
    ├── css/style.css
    ├── js/
    │   ├── app.js                # kamera, loop deteksi, UI
    │   ├── preprocess.js         # port 1:1 dari utils/preprocessing.py + smoothing/decide
    │   ├── model.js              # load TF.js (layers atau graph model)
    │   └── parity.js
    ├── assets/
    │   ├── model_config.json     # SALIN dari models/model_config.json
    │   ├── classes_letters.json  # SALIN dari models/classes_letters.json
    │   ├── hand_landmarker.task  # SALIN dari models/hand_landmarker.task
    │   └── parity_cases.json     # dari Colab, JANGAN di-commit (berisi gambar dataset)
    └── model/                    # dari Colab: model.json + group1-shard*.bin
```

Semua path di halaman bersifat **relatif** (`assets/...`, `model/model.json`), jadi tetap jalan di
`https://<username>.github.io/<nama-repo>/`.

> `docs/assets/model_config.json` dan `classes_letters.json` di paket ini saya susun dari isi file project
> (26 kelas A–Z, `img_size` 128, padding 0.25, threshold 0.90, buffer 7, `flip_model_input: false`).
> Agar pasti identik, **timpa dengan salinan file asli** dari folder `models/` kamu.

## 2. Konversi model (Google Colab)

1. Upload `SIBI_TFJS_Conversion.ipynb` ke Colab. Runtime CPU sudah cukup.
2. Cek variabel `PROJECT_DIR` di cell 1 (default `/content/drive/MyDrive/Capstone/SIBI-Recognition`).
   Kalau file tidak ada di sana, notebook akan minta upload `sibi_final.keras`, `model_config.json`,
   `classes_letters.json`, `hand_landmarker.task`, dan `utils/preprocessing.py`.
3. **Runtime → Run all.** Jika cell 2 menulis "TensorFlow/Keras changed", lakukan **Restart session** lalu Run all lagi.
4. Lihat cell 7: harus ada satu jalur dengan `parity = True`. Tabel menampilkan label teratas, confidence
   Python vs TF.js, dan selisih probabilitas maksimum (target ≤ 1e-3).
5. `sibi_tfjs_model.zip` terunduh otomatis. Salin `model/` → `docs/model/` dan
   `assets/parity_cases.json` → `docs/assets/`.

## 3. Tes lokal

Kamera hanya diizinkan di HTTPS atau `localhost`, jadi jangan buka `index.html` dengan double-click.

```powershell
cd C:\SIBI\docs
python -m http.server 8000
```

- `http://localhost:8000/test.html` → harus **All passed** (ROI box sama, selisih piksel ROI ≤ 2, label sama).
- `http://localhost:8000/` → tunggu status **Ready**, lalu **Start Camera**.

## 4. Commit dan deploy (dilakukan sendiri)

Tambahkan baris ini ke `.gitignore` (file dataset tidak ikut publik):

```
docs/assets/parity_cases.json
```

Commit hanya file yang baru/berubah:

```powershell
cd C:\SIBI
git status
git add docs/ SIBI_TFJS_Conversion.ipynb DEPLOY_LIVE_CAMERA.md .gitignore README.md
git status          # pastikan parity_cases.json TIDAK masuk daftar
git commit -m "Add in-browser live camera (TensorFlow.js) for GitHub Pages"
git push
```

Aktifkan Pages: repo GitHub → **Settings → Pages → Build and deployment** → Source: *Deploy from a branch*,
Branch: `main`, folder: `/docs` → **Save**. Setelah 1–3 menit situs ada di
`https://<username>.github.io/<nama-repo>/`. Repo harus **public** untuk GitHub Pages akun gratis.

Ukuran: model ±1–2 MB (CNN ±0.5 juta parameter, float32) dan `hand_landmarker.task` 7.8 MB, jauh di bawah batas 100 MB per file.

## 5. Checklist uji

| # | Uji | Laptop | HP |
|---|---|---|---|
| 1 | Situs GitHub Pages terbuka, status berubah *Loading… → Ready* (model dimuat dari URL Pages) | ☐ | ☐ |
| 2 | DevTools → Network: `model/model.json`, `*.bin`, `hand_landmarker.task` status 200, tidak ada request upload frame | ☐ | – |
| 3 | Start Camera → muncul izin kamera → video tampil (mirror) | ☐ | ☐ |
| 4 | Kotak tangan menempel di tangan saat tangan digeser kiri/kanan (mirror benar) | ☐ | ☐ |
| 5 | Tanpa tangan → **No Hand Detected** | ☐ | ☐ |
| 6 | Pose asal/ambigu → **Unrecognized Gesture** (confidence < 90%) | ☐ | ☐ |
| 7 | Huruf yang sama di Streamlit (upload foto) dan di live camera → label sama, confidence mirip | ☐ | ☐ |
| 8 | Tangan di tepi frame → kotak tetap persegi, ROI preview tidak gepeng | ☐ | ☐ |
| 9 | Stop Camera → lampu kamera mati, FPS berhenti; Start lagi berfungsi | ☐ | ☐ |
| 10 | Tolak izin kamera → pesan izin ditolak, tombol Start aktif lagi | ☐ | ☐ |
| 11 | Laptop tanpa kamera / kamera dipakai app lain → pesan "No camera" / "Camera busy" | ☐ | – |
| 12 | FPS tercatat (laptop: …, HP: …) | ☐ | ☐ |

Catatan HP: pakai kamera depan (`facingMode: "user"`). Di iPhone gunakan Safari terbaru.
Jika WebGL tidak tersedia, halaman otomatis pakai backend CPU (lebih lambat); info backend ada di footer.

## 6. Opsional: tanpa CDN

TensorFlow.js dan MediaPipe dimuat dari jsDelivr. Untuk demo offline/kampus dengan internet terbatas,
unduh `tf.min.js` 4.22.0 dan folder `@mediapipe/tasks-vision@0.10.21` (`vision_bundle.mjs` + `wasm/`) ke `docs/vendor/`
lalu ganti URL di `index.html` dan konstanta `MP_BUNDLE` / `MP_WASM` di `js/app.js`.
