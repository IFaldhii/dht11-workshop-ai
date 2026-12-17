"""
Logger W14 (Raspberry Pi): DHT11 + relay kipas -> CSV lokal -> GitHub
- Kipas 10 menit ON / 10 menit OFF, sampling 30 detik
- Setiap UPLOAD_EVERY sampel, seluruh CSV di-upload ke repository GitHub (branch "data")
  lewat GitHub API. Dashboard Streamlit Cloud membaca file itu.

Token TIDAK ditulis di file ini. Jalankan dengan:
    export GH_TOKEN=github_pat_xxx          # fine-grained token, Contents: Read and write
    export GH_REPO=username/nama-repo
    python3 logger_github.py
"""
import base64
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

# =========================
# KONFIGURASI
# =========================
RELAY_PIN = 27            # BCM GPIO 27
DHT_PIN_NAME = "D26"      # BCM GPIO 26

SAMPLING_TIME = 30        # detik
FAN_INTERVAL = 10 * 60    # detik
UPLOAD_EVERY = 1          # upload ke GitHub tiap N sampel (1 = tiap 30 detik)

CSV_FILE = os.path.expanduser("~/kel/data_logger.csv")

GH_TOKEN = os.environ.get("GH_TOKEN", "")
GH_REPO = os.environ.get("GH_REPO", "")                    # contoh: iqbal/dashboard-w14
GH_BRANCH = os.environ.get("GH_BRANCH", "data")            # JANGAN branch aplikasi (main)
GH_PATH = os.environ.get("GH_PATH", "data_logger.csv")     # path file di repository
GH_API = os.environ.get("GH_API", "https://api.github.com")


# =========================
# FUNGSI GITHUB
# =========================
def gh_request(method, url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {GH_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "w14-logger",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode() or "{}")


def siapkan_branch():
    """Buat branch data dari branch default bila belum ada."""
    try:
        gh_request("GET", f"{GH_API}/repos/{GH_REPO}/git/ref/heads/{GH_BRANCH}")
        return
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    default = gh_request("GET", f"{GH_API}/repos/{GH_REPO}")["default_branch"]
    sha = gh_request("GET", f"{GH_API}/repos/{GH_REPO}/git/ref/heads/{default}")["object"]["sha"]
    gh_request("POST", f"{GH_API}/repos/{GH_REPO}/git/refs", {"ref": f"refs/heads/{GH_BRANCH}", "sha": sha})
    print(f"Branch '{GH_BRANCH}' dibuat dari '{default}'.")


def sha_file():
    """SHA file di GitHub (dibutuhkan untuk menimpa file), None bila belum ada."""
    url = f"{GH_API}/repos/{GH_REPO}/contents/{urllib.parse.quote(GH_PATH)}?ref={urllib.parse.quote(GH_BRANCH)}"
    try:
        return gh_request("GET", url)["sha"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


_sha = None


def upload_github():
    """Upload seluruh CSV lokal ke GitHub. Return 'BERHASIL' / 'GAGAL'."""
    global _sha
    with open(CSV_FILE, "rb") as f:
        isi = base64.b64encode(f.read()).decode()
    url = f"{GH_API}/repos/{GH_REPO}/contents/{urllib.parse.quote(GH_PATH)}"
    for percobaan in range(2):
        body = {"message": f"data {datetime.now():%Y-%m-%d %H:%M:%S}", "content": isi, "branch": GH_BRANCH}
        if _sha:
            body["sha"] = _sha
        try:
            _sha = gh_request("PUT", url, body)["content"]["sha"]
            return "BERHASIL"
        except urllib.error.HTTPError as e:
            if e.code in (409, 422) and percobaan == 0:   # sha tidak cocok -> ambil ulang lalu coba lagi
                _sha = sha_file()
                continue
            print("GitHub: GAGAL, HTTP", e.code, e.read().decode()[:200])
            return "GAGAL"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print("GitHub: koneksi gagal:", e)
            return "GAGAL"
    return "GAGAL"


# =========================
# PROGRAM UTAMA
# =========================
def main():
    global _sha
    import adafruit_dht
    import board
    from gpiozero import OutputDevice

    if not GH_TOKEN or not GH_REPO:
        raise SystemExit("Isi dulu: export GH_TOKEN=<token> dan export GH_REPO=<username/nama-repo>")

    siapkan_branch()
    _sha = sha_file()

    relay = OutputDevice(RELAY_PIN, active_high=True, initial_value=False)
    dht = adafruit_dht.DHT11(getattr(board, DHT_PIN_NAME))

    fan_on = True             # kipas mulai ON selama 10 menit
    relay.on()
    fan_start = time.monotonic()

    os.makedirs(os.path.dirname(CSV_FILE), exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as file:
            csv.writer(file).writerow(["No", "Tanggal", "Jam", "Suhu_C", "Kelembapan_persen", "State_kipas"])
        counter = 0
    else:  # lanjutkan nomor bila file sudah ada
        with open(CSV_FILE) as file:
            counter = max(0, sum(1 for _ in file) - 1)

    print("Monitoring DHT11 + kipas dimulai. Sampling", SAMPLING_TIME, "detik.")
    print(f"Upload ke GitHub: {GH_REPO} (branch {GH_BRANCH}, file {GH_PATH}). Ctrl+C untuk berhenti.")

    try:
        while True:
            waktu_mulai = time.monotonic()

            # KONTROL KIPAS
            if waktu_mulai - fan_start >= FAN_INTERVAL:
                fan_on = not fan_on
                fan_start = waktu_mulai
                relay.on() if fan_on else relay.off()
                print("Kipas:", "ON" if fan_on else "OFF")

            # BACA SENSOR DHT11
            try:
                suhu = dht.temperature
                kelembapan = dht.humidity
                if suhu is None or kelembapan is None:
                    raise RuntimeError("Data sensor kosong")
                suhu = round(suhu, 1)
                kelembapan = round(kelembapan, 1)
            except RuntimeError as error:
                print("Pembacaan DHT11 gagal:", error)
                suhu = kelembapan = None

            # SIMPAN KE CSV (data gagal tetap dicatat kosong -> ditangani saat data cleaning)
            waktu = datetime.now()
            counter += 1
            with open(CSV_FILE, "a", newline="") as file:
                csv.writer(file).writerow([
                    counter, waktu.strftime("%d-%m-%Y"), waktu.strftime("%H:%M:%S"),
                    "" if suhu is None else suhu, "" if kelembapan is None else kelembapan,
                    "ON" if fan_on else "OFF"])

            # UPLOAD KE GITHUB (seluruh file, jadi data yang tertunda ikut terkirim)
            status_gh = "-"
            if counter % UPLOAD_EVERY == 0:
                status_gh = upload_github()

            print(waktu.strftime("%d-%m-%Y %H:%M:%S"), "| Suhu:", suhu, "| Kelembapan:", kelembapan,
                  "| Kipas:", "ON" if fan_on else "OFF", "| GitHub:", status_gh)

            time.sleep(max(0, SAMPLING_TIME - (time.monotonic() - waktu_mulai)))

    except KeyboardInterrupt:
        print("\nProgram dihentikan.")
    finally:
        relay.off()
        relay.close()
        dht.exit()
        print("GPIO dibersihkan.")


if __name__ == "__main__":
    main()
