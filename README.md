# Dashboard W14 – Ambil Data DHT11 & Kipas

Workshop AI Embedded · PENS

Dashboard Streamlit untuk:
- membaca data **real-time** yang di-upload Raspberry Pi ke **GitHub** (DHT11 + relay kipas 10 menit ON / 10 menit OFF, sampling 30 detik),
- mengolah data **CSV** (kalibrasi, uji t, cleaning, filter, fitur lag) sampai siap jadi input NN,
- **membandingkan** data real-time dengan data CSV (MAE, RMSE, bias, korelasi, saran kalibrasi, uji t).

## Isi repository

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `requirements.txt` | Library yang dibutuhkan |
| `logger_github.py` | Program Raspberry Pi: kipas, DHT11, simpan CSV, upload ke GitHub (DHT11 = GPIO 26, relay = GPIO 27) |
| `contoh_data_kelompok.csv` | Contoh data untuk mencoba upload |
| `.streamlit/config.toml` | Pengaturan tampilan |

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (gratis, link bisa dibuka siapa saja)

1. Buat repository baru di GitHub (mis. `dashboard-w14-ambil-data`), pilih **Public**.
2. Upload semua file di folder ini ke repository (tombol **Add file → Upload files**), termasuk folder `.streamlit`.
3. Buka https://share.streamlit.io, login dengan akun GitHub.
4. Klik **Create app → Deploy a public app from GitHub**, lalu isi:
   - Repository: `<username>/dashboard-w14-ambil-data`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: pilih nama, mis. `w14-ambil-data` → link jadi `https://w14-ambil-data.streamlit.app`
5. Klik **Deploy** dan tunggu beberapa menit.

Setiap kali file di GitHub diubah, aplikasi otomatis ikut diperbarui.

## Data real-time lewat GitHub

Alur data: **Raspberry Pi → GitHub (branch `data`) → dashboard Streamlit Cloud**.

```
main  : app.py, requirements.txt, ...   <- dibaca Streamlit Cloud untuk menjalankan aplikasi
data  : data_logger.csv                 <- di-upload Raspberry Pi tiap 30 detik
```

Data sengaja ditaruh di branch `data`, **bukan** `main`: Streamlit Cloud memperbarui aplikasi
setiap ada perubahan di branch yang di-deploy, jadi upload tiap 30 detik ke `main` akan membuat
aplikasi terus-menerus restart. Branch `data` dibuat otomatis oleh program saat pertama jalan.

### 1. Buat token untuk Raspberry Pi
GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
Generate new token**:
- Repository access: **Only select repositories** → pilih repository dashboard
- Permissions → Repository permissions → **Contents: Read and write**
- Salin token (`github_pat_...`), hanya tampil sekali.

### 2. Jalankan program di Raspberry Pi

```bash
pip install adafruit-circuitpython-dht gpiozero
export GH_TOKEN=github_pat_xxxxxxxx
export GH_REPO=username/nama-repo
python3 logger_github.py
```

Supaya tidak perlu `export` setiap kali, tambahkan dua baris `export` di atas ke `~/.bashrc`.
Data juga disimpan di `~/kel/data_logger.csv`. Bila internet putus, data tetap tercatat dan
ikut ter-upload saat upload berikutnya berhasil (yang di-upload selalu seluruh file).
Pastikan jam Raspberry Pi benar (tersinkron internet), karena dashboard memakai jam tersebut.

### 3. Hubungkan dashboard
Di sidebar pilih **Sumber real-time → GitHub (dari Raspberry Pi)** lalu isi repository
(`username/nama-repo`). Branch `data` dan file `data_logger.csv` sudah terisi otomatis.

Agar langsung tersambung untuk siapa pun, isi **Streamlit Cloud → Settings → Secrets**:

```toml
GH_REPO = "username/nama-repo"
GH_TOKEN = "github_pat_xxxxxxxx"   # token baca saja (Contents: Read-only)
```

Token di Secrets dianjurkan walau repository public: tanpa token GitHub hanya mengizinkan
60 request/jam, sedangkan dashboard membaca tiap ±30 detik. Buat token **terpisah** yang
hanya bisa membaca (Contents: Read-only); token tulis milik Raspberry Pi jangan dipakai di sini.
Alternatif tanpa Secrets: tambahkan `?gh=username/nama-repo` di belakang link dashboard.

Catatan keamanan:
- **Jangan** menulis token di file `.py` atau meng-upload-nya ke GitHub.
- Jika repository **public**, file data di branch `data` bisa dilihat siapa saja
  (isinya hanya suhu, kelembapan, dan state kipas).
- Mode **File log / URL** dan **Simulasi** tetap tersedia.
