# Dataset

Dataset asli **tidak** disimpan di repository ini (± 1.88 GB). Dataset tetap berada di Google Drive:

- ZIP: `archive (3).zip` (Drive file ID `1wnARNoHFalGcD_Ga6JvZ84eg_3LRSN7a`)
- Versi: `SIBI_datasets_LEMLITBANG_SIBI_R_90.10_V02` dan `SIBI_datasets_LEMLITBANG_SIBI_R_90.10_RAW`
- Struktur: `training/<A..Z>/`, `validation/<A..Z>/`, `test/` (flat, label dari nama file seperti `A (4).jpg`)

File di folder ini dibuat oleh `SIBI_CNN.ipynb`:

| File | Isi |
|---|---|
| `dataset_manifest.csv` | Setiap gambar: path relatif, label, versi, split (final & original), status duplikat, status preprocessing (ROI), alasan eksklusi, dan apakah dipakai untuk training. |

Dataset hanya dibutuhkan untuk **training dan evaluasi**. Untuk menjalankan aplikasi Streamlit dan webcam cukup folder `models/` (+ `results/` dan `assets/` untuk halaman performa dan panduan alfabet).

> Periksa lisensi / izin penggunaan dataset LEMLITBANG SIBI sebelum mempublikasikan gambar dataset (termasuk `assets/alphabet/`) di repository publik.
