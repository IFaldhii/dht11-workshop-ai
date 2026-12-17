"""
Dashboard W14 - Ambil Data (Workshop AI Embedded)
Real-time (logger Raspberry Pi) + data CSV, lalu dibandingkan.
Alur CSV: Ambil data -> Penggabungan & kalibrasi -> Uji statistik -> Data cleaning
      -> Filtering -> Fitur geser (lag) -> Dataset siap input NN.

Jalankan:  streamlit run app.py
"""
import io
import time
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats

ZONA = ZoneInfo("Asia/Jakarta")   # server Streamlit Cloud memakai UTC


def sekarang():
    """Waktu sekarang dalam WIB (naive), agar sama dengan timestamp logger."""
    return datetime.now(ZONA).replace(tzinfo=None)


st.set_page_config(page_title="W14 Ambil Data - Dashboard", page_icon="🌡️", layout="wide")

# Rentang kerja DHT11 (datasheet): 0-50 °C, 20-90 %RH
DHT11_T = (0.0, 50.0)
DHT11_H = (20.0, 90.0)


# ----------------------------------------------------------------------------
# Data demo: meniru hasil logger (kipas 10 menit ON / 10 menit OFF, Ts = 30 s)
# ----------------------------------------------------------------------------
def buat_data_demo(seed: int, mulai: str, durasi_menit: int, bias_t: float,
                   gain_t: float, bias_h: float, p_hilang: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = durasi_menit * 2                      # 2 sampel per menit
    t = pd.date_range(mulai, periods=n, freq="30s")
    state = ((np.arange(n) // 20) % 2 == 0)   # 20 sampel = 10 menit, mulai ON
    suhu_true, hum_true = np.empty(n), np.empty(n)
    s, h = 29.0, 70.0
    for i in range(n):
        target_s, target_h = (26.5, 62.0) if state[i] else (29.5, 72.0)
        s += (target_s - s) * 0.12 + rng.normal(0, 0.08)
        h += (target_h - h) * 0.10 + rng.normal(0, 0.6)
        suhu_true[i], hum_true[i] = s, h
    suhu = np.round(25 + (suhu_true - 25) * gain_t + bias_t + rng.normal(0, 0.15, n), 1)
    hum = np.round(hum_true + bias_h + rng.normal(0, 0.8, n), 0)
    df = pd.DataFrame({
        "Tanggal": t.strftime("%d %b %Y"),
        "Jam": t.strftime("%H:%M:%S"),
        "Suhu": suhu, "Kelembapan": hum,
        "State_kipas": np.where(state, "ON", "OFF"),
    })
    # data hilang & gangguan sensor (seperti di slide data cleaning)
    idx = rng.choice(np.arange(5, n), size=int(p_hilang * n), replace=False)
    df.loc[idx[: len(idx) // 2], "Suhu"] = np.nan
    df.loc[idx[len(idx) // 2:], "Kelembapan"] = np.nan
    glitch = rng.choice(np.arange(5, n), size=2, replace=False)
    df.loc[glitch[0], "Suhu"] = 0.0          # pembacaan gagal (nilai default)
    df.loc[glitch[1], "Kelembapan"] = 255.0  # pembacaan error
    return df


# ----------------------------------------------------------------------------
# Utilitas
# ----------------------------------------------------------------------------
def tebak_kolom(cols, kunci):
    for c in cols:
        if any(k in c.lower().replace(" ", "").replace("_", "") for k in kunci):
            return c
    return None


def standarkan(df_raw: pd.DataFrame, peta: dict, nama: str) -> pd.DataFrame:
    df = pd.DataFrame()
    if peta["waktu"]:
        waktu = pd.to_datetime(df_raw[peta["waktu"]].astype(str), errors="coerce", dayfirst=True)
    else:
        teks = df_raw[peta["tanggal"]].astype(str) + " " + \
            df_raw[peta["jam"]].astype(str).str.replace(".", ":", regex=False)
        waktu = pd.to_datetime(teks, errors="coerce", dayfirst=True, format="mixed")
    df["Waktu"] = waktu
    df["Suhu"] = pd.to_numeric(df_raw[peta["suhu"]], errors="coerce")
    df["Kelembapan"] = pd.to_numeric(df_raw[peta["hum"]], errors="coerce")
    st_raw = df_raw[peta["state"]].astype(str).str.strip().str.upper()
    df["State_kipas"] = st_raw.map({"ON": 1, "1": 1, "TRUE": 1, "1.0": 1,
                                    "OFF": 0, "0": 0, "FALSE": 0, "0.0": 0})
    df["Kelompok"] = nama
    return df.dropna(subset=["Waktu"]).sort_values("Waktu").reset_index(drop=True)


def kalibrasi_2titik(x, baca1, baca2, acuan1, acuan2):
    """Rumus slide 21-22: x_baru = acuan1 + (x - baca1) * (acuan2-acuan1)/(baca2-baca1)."""
    if baca2 == baca1:
        return x - baca1 + acuan1
    return acuan1 + (x - baca1) * (acuan2 - acuan1) / (baca2 - baca1)


def plot_series(df, judul, kolom=("Suhu", "Kelembapan")):
    fig = make_subplots(rows=len(kolom), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{k}" for k in kolom])
    warna = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2"]
    for gi, (g, d) in enumerate(df.groupby("Kelompok", sort=False)):
        for r, k in enumerate(kolom, start=1):
            fig.add_trace(go.Scatter(x=d["Waktu"], y=d[k], mode="lines+markers",
                                     marker=dict(size=3), line=dict(width=1.5, color=warna[gi % 5]),
                                     name=g, legendgroup=g, showlegend=(r == 1)), row=r, col=1)
    # arsir periode kipas ON (kelompok pertama)
    d0 = df[df["Kelompok"] == df["Kelompok"].iloc[0]]
    if d0["State_kipas"].notna().any():
        on = d0["State_kipas"].fillna(0).astype(int).values
        w = d0["Waktu"].values
        i = 0
        while i < len(on):
            if on[i] == 1:
                j = i
                while j + 1 < len(on) and on[j + 1] == 1:
                    j += 1
                for r in range(1, len(kolom) + 1):
                    fig.add_vrect(x0=w[i], x1=w[j], fillcolor="#93c5fd", opacity=0.18,
                                  line_width=0, row=r, col=1)
                i = j + 1
            else:
                i += 1
    fig.update_layout(height=230 * len(kolom) + 60, title=judul, margin=dict(t=60, b=20, l=10, r=10),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
    return fig


# ----------------------------------------------------------------------------
# Utilitas real-time & perbandingan
# ----------------------------------------------------------------------------
TS_DETIK = 30          # time sampling
N_GANTI = 20           # 20 sampel = 10 menit per state


def peta_otomatis(cols):
    tgl = tebak_kolom(cols, ["tanggal", "date"])
    jam = tebak_kolom(cols, ["jam", "time", "pukul"])
    return {
        "waktu": None if (tgl and jam) else tebak_kolom(cols, ["waktu", "timestamp", "datetime"]),
        "tanggal": tgl, "jam": jam,
        "suhu": tebak_kolom(cols, ["suhu", "temp"]),
        "hum": tebak_kolom(cols, ["lembab", "lembap", "hum", "rh"]),
        "state": tebak_kolom(cols, ["state", "kipas", "fan", "relay"]),
    }


def peta_lengkap(p):
    return all([p["suhu"], p["hum"], p["state"]]) and bool(p["waktu"] or (p["tanggal"] and p["jam"]))


def baca_tabel(sumber_file):
    """sumber_file: path lokal atau URL http(s). Return DataFrame mentah."""
    if str(sumber_file).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(sumber_file)
    return pd.read_csv(sumber_file, sep=None, engine="python")


GH_API = "https://api.github.com"


@st.cache_data(ttl=20, show_spinner=False)
def ambil_github(repo, branch, path, token):
    """Baca file CSV dari repository GitHub lewat GitHub API (tidak terkena cache 5 menit
    seperti raw.githubusercontent.com). Return DataFrame mentah."""
    url = (f"{GH_API}/repos/{repo.strip().strip('/')}/contents/"
           f"{urllib.parse.quote(path.strip().lstrip('/'))}?ref={urllib.parse.quote(branch.strip())}")
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github.raw+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "w14-dashboard",
        **({"Authorization": f"Bearer {token.strip()}"} if token and token.strip() else {}),
    })
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            isi = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError("File/branch/repository tidak ditemukan (atau repository private tanpa token).") from None
        if e.code in (401, 403):
            raise ValueError(f"Akses ditolak GitHub (HTTP {e.code}). Cek token, atau batas 60 request/jam "
                             "tanpa token sudah habis.") from None
        raise
    return pd.read_csv(io.BytesIO(isi), sep=None, engine="python")


def ambil_realtime():
    """Ambil snapshot data real-time terbaru (dari file log logger / URL / simulasi)."""
    mode = st.session_state.get("rt_mode", "Simulasi")
    if mode == "Simulasi":
        if "sim_mulai" not in st.session_state:
            st.session_state.sim_mulai = time.time()
            st.session_state.sim_df = buat_data_demo(
                11, sekarang().strftime("%Y-%m-%d %H:%M:%S"), 300, 0.6, 1.0, 2.0, 0.02)
        kecepatan = st.session_state.get("sim_speed", 2)
        n = int((time.time() - st.session_state.sim_mulai) / kecepatan) + 1
        raw = st.session_state.sim_df.head(max(1, min(n, len(st.session_state.sim_df))))
    elif mode == "GitHub":
        repo = str(st.session_state.get("gh_repo", "")).strip()
        if not repo or "/" not in repo:
            return None, "Isi repository GitHub (format: username/nama-repo) di sidebar."
        try:
            raw = ambil_github(repo, st.session_state.get("gh_branch", "data"),
                               st.session_state.get("gh_path", "data_logger.csv"), st.session_state.get("gh_token", ""))
        except Exception as e:  # noqa: BLE001
            return None, f"Gagal membaca data dari GitHub: {e}"
        if raw.empty:
            return None, "File di GitHub belum berisi data. Jalankan program di Raspberry Pi."
    else:
        lokasi = st.session_state.get("rt_path", "").strip()
        if not lokasi:
            return None, "Isi path file log atau URL di sidebar."
        try:
            raw = baca_tabel(lokasi)
        except Exception as e:  # noqa: BLE001
            return None, f"Gagal membaca data real-time: {e}"
    p = peta_otomatis(list(raw.columns))
    if not peta_lengkap(p):
        return None, f"Kolom data real-time tidak dikenali: {list(raw.columns)}"
    return standarkan(raw, p, "Real-time"), None


def tambah_fase(df):
    """Fase dalam satu siklus kipas (0–20 menit): ON 0–10, OFF 10–20."""
    d = df.sort_values("Waktu").copy()
    s = d["State_kipas"].ffill().bfill()
    blok = (s != s.shift()).cumsum()
    mulai_blok = d.groupby(blok)["Waktu"].transform("first")
    durasi = (d["Waktu"] - mulai_blok).dt.total_seconds() / 60
    d["Fase_menit"] = (durasi + np.where(s == 1, 0, N_GANTI * TS_DETIK / 60)).round(1)
    d["Fase_bin"] = (d["Fase_menit"] * 2).round() / 2
    return d


def bersihkan_ringan(df):
    d = df.copy()
    d.loc[(d["Suhu"] <= DHT11_T[0]) | (d["Suhu"] > DHT11_T[1]), "Suhu"] = np.nan
    d.loc[(d["Kelembapan"] < DHT11_H[0]) | (d["Kelembapan"] > DHT11_H[1]), "Kelembapan"] = np.nan
    return d


# ----------------------------------------------------------------------------
# Sidebar - sumber data
# ----------------------------------------------------------------------------
st.sidebar.title("🌡️ W14 Ambil Data")
st.sidebar.caption("Workshop AI Embedded · DHT11 + Relay kipas")

st.sidebar.subheader("📡 Data real-time")
# Sumber real-time default: ?src=<url> di link, atau RT_URL di secrets (Streamlit Cloud)
def _default_src():
    src = st.query_params.get("src", "")
    if not src:
        try:
            src = st.secrets.get("RT_URL", "")
        except Exception:  # noqa: BLE001  (tidak ada secrets.toml)
            src = ""
    return src


def _rahasia(nama):
    try:
        return str(st.secrets.get(nama, ""))
    except Exception:  # noqa: BLE001
        return ""


SRC_DEFAULT = _default_src()
GH_REPO_DEFAULT = st.query_params.get("gh", "") or _rahasia("GH_REPO")
OPSI_RT = ["GitHub (dari Raspberry Pi)", "Simulasi", "File log / URL"]
st.sidebar.radio("Sumber real-time", OPSI_RT,
                 index=0 if GH_REPO_DEFAULT else (2 if SRC_DEFAULT else 1), key="rt_mode_label")
st.session_state.rt_mode = {"GitHub (dari Raspberry Pi)": "GitHub", "Simulasi": "Simulasi",
                            "File log / URL": "File"}[st.session_state.rt_mode_label]
if st.session_state.rt_mode == "Simulasi":
    st.sidebar.select_slider("Kecepatan simulasi (detik nyata per sampel)", [1, 2, 5, 30], value=2,
                             key="sim_speed", help="Aslinya 30 detik per sampel. Dipercepat agar terlihat.")
    if st.sidebar.button("↺ Ulang simulasi"):
        for k in ("sim_mulai", "sim_df"):
            st.session_state.pop(k, None)
elif st.session_state.rt_mode == "GitHub":
    st.sidebar.text_input("Repository (username/nama-repo)", GH_REPO_DEFAULT, key="gh_repo")
    st.sidebar.text_input("Branch data", st.query_params.get("branch", "") or _rahasia("GH_BRANCH") or "data",
                          key="gh_branch", help="Branch tempat Raspberry Pi meng-upload CSV (bukan branch aplikasi).")
    st.sidebar.text_input("Path file CSV", st.query_params.get("path", "") or _rahasia("GH_PATH") or "data_logger.csv",
                          key="gh_path")
    if not _rahasia("GH_TOKEN"):
        st.sidebar.text_input("Token GitHub (opsional)", "", key="gh_token", type="password",
                              help="Wajib untuk repository private. Tanpa token, GitHub membatasi 60 request/jam.")
    else:
        st.session_state.gh_token = _rahasia("GH_TOKEN")
        st.sidebar.caption("🔑 Token GitHub diambil dari Secrets.")
else:
    st.sidebar.text_input("Path file log atau URL", SRC_DEFAULT or "data_W14_live.csv", key="rt_path",
                          help="Contoh lokal: data_W14_live.csv (dashboard dijalankan di Raspberry Pi). "
                               "Contoh jaringan: http://192.168.1.20:8000/data_W14_live.csv")
refresh = st.sidebar.select_slider("Refresh tampilan (detik)", [1, 2, 5, 10, 15, 30],
                                   value=30 if st.session_state.rt_mode == "GitHub" else 2,
                                   help="Data GitHub diperbarui tiap upload dari Raspberry Pi (±30 detik).")
jendela = st.sidebar.slider("Tampilkan N menit terakhir", 5, 120, 30, 5)

st.sidebar.subheader("📁 Data CSV")
sumber = st.sidebar.radio("Sumber data CSV", ["Data demo (simulasi)", "Upload CSV/Excel"])

data_kelompok = {}
if sumber == "Data demo (simulasi)":
    st.sidebar.caption("Data simulasi 2 kelompok: sensor berbeda, ada data kosong dan gangguan.")
    durasi = st.sidebar.slider("Durasi pengambilan (menit)", 40, 180, 80, 20)
    p_hilang = st.sidebar.slider("Porsi data hilang", 0.0, 0.15, 0.05, 0.01)
    hari_ini = sekarang().strftime("%Y-%m-%d")
    data_kelompok["Kelompok A"] = buat_data_demo(1, f"{hari_ini} 08:00:00", durasi, 0.0, 1.0, 0.0, p_hilang)
    data_kelompok["Kelompok B"] = buat_data_demo(2, f"{hari_ini} 08:00:00", durasi, 0.5, 1.0, 3.0, p_hilang)
else:
    files = st.sidebar.file_uploader("Upload satu file per kelompok", type=["csv", "xlsx", "xls"],
                                     accept_multiple_files=True)
    st.sidebar.caption("Kolom minimal: Tanggal + Jam (atau satu kolom waktu), Suhu, "
                       "Kelembapan, State_kipas (ON/OFF atau 1/0).")
    for f in files or []:
        try:
            if f.name.lower().endswith((".xlsx", ".xls")):
                data_kelompok[f.name.rsplit(".", 1)[0]] = pd.read_excel(f)
            else:
                raw = f.read()
                sep = ";" if raw[:2000].count(b";") > raw[:2000].count(b",") else ","
                data_kelompok[f.name.rsplit(".", 1)[0]] = pd.read_csv(io.BytesIO(raw), sep=sep)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Gagal membaca {f.name}: {e}")

frames = []
if data_kelompok:
    with st.sidebar.expander("Pemetaan kolom CSV", expanded=(sumber != "Data demo (simulasi)")):
        for nama, raw in data_kelompok.items():
            cols = list(raw.columns)
            opsi = [None] + cols
            st.markdown(f"**{nama}**")
            tebak = peta_otomatis(cols)
            peta = {
                "waktu": st.selectbox("Kolom waktu gabungan", opsi, index=opsi.index(tebak["waktu"]), key=f"w{nama}"),
                "tanggal": st.selectbox("Tanggal", opsi, index=opsi.index(tebak["tanggal"]), key=f"t{nama}"),
                "jam": st.selectbox("Jam", opsi, index=opsi.index(tebak["jam"]), key=f"j{nama}"),
                "suhu": st.selectbox("Suhu", opsi, index=opsi.index(tebak["suhu"]), key=f"s{nama}"),
                "hum": st.selectbox("Kelembapan", opsi, index=opsi.index(tebak["hum"]), key=f"h{nama}"),
                "state": st.selectbox("State kipas", opsi, index=opsi.index(tebak["state"]), key=f"k{nama}"),
            }
            if not peta_lengkap(peta):
                st.warning(f"Lengkapi pemetaan kolom untuk {nama}.")
                continue
            frames.append(standarkan(raw, peta, nama))
csv_all = pd.concat(frames, ignore_index=True) if frames else None

st.title("Dashboard W14 – Ambil Data DHT11 & Kipas")
st.caption("Program: kipas 10 menit ON / 10 menit OFF · data suhu, kelembapan, state kipas · time sampling 30 detik")

tabRT, tabCmp, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📡 Real-time", "⚖️ Real-time vs CSV", "1 · Data CSV", "2 · Penggabungan & kalibrasi",
    "3 · Data cleaning & filter", "4 · Fitur geser (lag)", "5 · Dataset siap NN"])


# ---------------------------------------------------------------- TAB REAL-TIME
@st.fragment(run_every=refresh)
def panel_realtime():
    rt, err = ambil_realtime()
    if err:
        st.warning(err)
        return
    rt_ok = bersihkan_ringan(rt)
    akhir = rt.iloc[-1]
    valid = rt_ok.dropna(subset=["Suhu", "Kelembapan"])
    s = rt["State_kipas"].ffill()
    n_state = int((s[::-1] == s.iloc[-1]).cummin().sum())
    sisa = max(0, N_GANTI - n_state) * TS_DETIK
    umur = (sekarang() - akhir["Waktu"]).total_seconds()

    k = st.columns(6)
    def delta(col):
        if len(valid) < 2:
            return None
        return round(float(valid[col].iloc[-1] - valid[col].iloc[-2]), 2)
    k[0].metric("Suhu", f"{akhir['Suhu']:.1f} °C" if pd.notna(akhir["Suhu"]) else "gagal baca", delta("Suhu"))
    k[1].metric("Kelembapan", f"{akhir['Kelembapan']:.0f} %RH" if pd.notna(akhir["Kelembapan"]) else "gagal baca",
                delta("Kelembapan"))
    k[2].metric("State kipas", "🟢 ON" if akhir["State_kipas"] == 1 else "⚪ OFF")
    k[3].metric("Ganti state dalam", f"{sisa // 60:.0f}:{sisa % 60:02.0f}")
    k[4].metric("Jumlah sampel", len(rt))
    k[5].metric("Data gagal/tidak wajar", int(rt_ok[["Suhu", "Kelembapan"]].isna().any(axis=1).sum()))

    if st.session_state.rt_mode == "Simulasi":
        st.caption(f"Mode simulasi · update terakhir {akhir['Waktu']:%H:%M:%S} (waktu simulasi)")
    elif umur > (6 if st.session_state.rt_mode == "GitHub" else 2.5) * TS_DETIK:
        st.error(f"Data terakhir {umur:.0f} detik yang lalu ({akhir['Waktu']:%H:%M:%S}). Logger berhenti?")
    else:
        st.caption(f"🟢 Terhubung · data terakhir {akhir['Waktu']:%H:%M:%S} ({umur:.0f} detik lalu)")

    batas = akhir["Waktu"] - pd.Timedelta(minutes=jendela)
    st.plotly_chart(plot_series(rt_ok[rt_ok["Waktu"] >= batas], f"Pembacaan real-time ({jendela} menit terakhir)"),
                    width="stretch", key="rt_chart")
    with st.expander("10 data terakhir"):
        st.dataframe(rt.tail(10).iloc[::-1].assign(
            State_kipas=lambda x: x["State_kipas"].map({1: "ON", 0: "OFF"})), width="stretch")
    st.download_button("⬇️ Simpan data real-time (.csv)",
                       rt.assign(Tanggal=rt["Waktu"].dt.strftime("%d %b %Y"), Jam=rt["Waktu"].dt.strftime("%H:%M:%S"),
                                 State_kipas=rt["State_kipas"].map({1: "ON", 0: "OFF"}))
                       [["Tanggal", "Jam", "Suhu", "Kelembapan", "State_kipas"]].to_csv(index=False).encode(),
                       "data_realtime_W14.csv", "text/csv")


with tabRT:
    panel_realtime()


# ---------------------------------------------------------------- TAB PERBANDINGAN
@st.fragment(run_every=refresh)
def panel_banding():
    rt, err = ambil_realtime()
    if err:
        st.warning(err)
        return
    if csv_all is None:
        st.info("Upload data CSV di sidebar (atau pakai data demo) untuk dibandingkan dengan data real-time.")
        return
    ca, cb, cc = st.columns(3)
    g = ca.selectbox("Data CSV pembanding", list(csv_all["Kelompok"].unique()), key="cmp_g")
    rt_c = bersihkan_ringan(rt)
    cs_c = bersihkan_ringan(csv_all[csv_all["Kelompok"] == g])

    overlap = (min(rt_c["Waktu"].max(), cs_c["Waktu"].max()) - max(rt_c["Waktu"].min(), cs_c["Waktu"].min()))
    ada_overlap = overlap > pd.Timedelta(minutes=2)
    mode = cb.radio("Cara menyejajarkan data",
                    ["Fase siklus kipas", "Timestamp yang sama"], index=1 if ada_overlap else 0, key="cmp_mode",
                    help="Timestamp: kedua data diambil bersamaan (mis. dua sensor di tempat yang sama). "
                         "Fase siklus: diambil di waktu berbeda, dibandingkan pada menit yang sama dalam siklus ON/OFF.")
    acuan = cc.radio("Acuan (nilai yang dianggap benar)", ["CSV", "Real-time"], key="cmp_ref", horizontal=True)

    if mode == "Timestamp yang sama":
        if not ada_overlap:
            st.warning("Rentang waktu data real-time dan CSV tidak beririsan. Pakai mode **Fase siklus kipas**.")
            return
        pas = pd.merge_asof(rt_c.sort_values("Waktu"), cs_c.sort_values("Waktu")[["Waktu", "Suhu", "Kelembapan", "State_kipas"]],
                            on="Waktu", direction="nearest", tolerance=pd.Timedelta(seconds=TS_DETIK // 2),
                            suffixes=("_RT", "_CSV"))
        x_col, x_lab = "Waktu", "Waktu"
    else:
        a = tambah_fase(rt_c).groupby("Fase_bin")[["Suhu", "Kelembapan"]].mean()
        b = tambah_fase(cs_c).groupby("Fase_bin")[["Suhu", "Kelembapan"]].mean()
        pas = a.join(b, lsuffix="_RT", rsuffix="_CSV", how="inner").reset_index()
        pas["State_kipas_RT"] = (pas["Fase_bin"] < N_GANTI * TS_DETIK / 60).astype(int)
        x_col, x_lab = "Fase_bin", "Menit dalam siklus (0–10 ON, 10–20 OFF)"

    pas = pas.dropna(subset=["Suhu_RT", "Suhu_CSV", "Kelembapan_RT", "Kelembapan_CSV"], how="all")
    if len(pas) < 3:
        st.info("Data yang bisa dipasangkan masih terlalu sedikit. Tunggu data real-time bertambah.")
        return

    ref_s, uji_s = ("_CSV", "_RT") if acuan == "CSV" else ("_RT", "_CSV")
    ringkas = []
    for var, sat in [("Suhu", "°C"), ("Kelembapan", "%RH")]:
        d = pas[[var + "_RT", var + "_CSV"]].dropna()
        if len(d) < 3:
            continue
        err_ = d[var + uji_s] - d[var + ref_s]
        slope, intercept, r, _, _ = stats.linregress(d[var + uji_s], d[var + ref_s])
        ringkas.append({"Variabel": var, "Satuan": sat, "Pasangan data": len(d),
                        "Mean RT": d[var + "_RT"].mean(), "Mean CSV": d[var + "_CSV"].mean(),
                        "Bias (uji−acuan)": err_.mean(), "MAE": err_.abs().mean(),
                        "RMSE": np.sqrt((err_ ** 2).mean()), "Korelasi r": r,
                        "Gain kalibrasi": slope, "Offset kalibrasi": intercept})
    tabel = pd.DataFrame(ringkas)

    m = st.columns(4)
    for i, row in tabel.iterrows():
        m[2 * i].metric(f"MAE {row['Variabel']}", f"{row['MAE']:.2f} {row['Satuan']}",
                        f"bias {row['Bias (uji−acuan)']:+.2f}", delta_color="off")
        m[2 * i + 1].metric(f"Korelasi {row['Variabel']}", f"{row['Korelasi r']:.3f}")

    fig = make_subplots(rows=2, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.08, vertical_spacing=0.2,
                        subplot_titles=["Suhu", "Suhu: real-time vs CSV", "Kelembapan", "Kelembapan: real-time vs CSV"])
    for r_, var in enumerate(["Suhu", "Kelembapan"], start=1):
        fig.add_trace(go.Scatter(x=pas[x_col], y=pas[var + "_CSV"], name="CSV", mode="lines+markers",
                                 marker=dict(size=3), line=dict(color="#ea580c"), legendgroup="c", showlegend=r_ == 1), r_, 1)
        fig.add_trace(go.Scatter(x=pas[x_col], y=pas[var + "_RT"], name="Real-time", mode="lines+markers",
                                 marker=dict(size=3), line=dict(color="#2563eb"), legendgroup="r", showlegend=r_ == 1), r_, 1)
        d = pas[[var + "_RT", var + "_CSV"]].dropna()
        lo, hi = float(d.min().min()), float(d.max().max())
        fig.add_trace(go.Scatter(x=d[var + "_RT"], y=d[var + "_CSV"], mode="markers", marker=dict(size=5, color="#6b7280"),
                                 showlegend=False), r_, 2)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#16a34a"),
                                 name="y = x (sama persis)", showlegend=r_ == 1), r_, 2)
        fig.update_xaxes(title_text=x_lab, row=r_, col=1)
        fig.update_xaxes(title_text="Real-time", row=r_, col=2)
        fig.update_yaxes(title_text="CSV", row=r_, col=2)
    if mode == "Fase siklus kipas":
        for r_ in (1, 2):
            fig.add_vrect(x0=0, x1=N_GANTI * TS_DETIK / 60, fillcolor="#93c5fd", opacity=0.18, line_width=0, row=r_, col=1)
    fig.update_layout(height=760, margin=dict(t=80, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, width="stretch", key="cmp_chart")

    st.markdown("**Ringkasan perbandingan**")
    st.dataframe(tabel.round(3), width="stretch", hide_index=True)
    sumber_uji = "real-time" if acuan == "CSV" else "CSV"
    for _, row in tabel.iterrows():
        st.caption(f"Saran kalibrasi {row['Variabel']}: nilai_{acuan.lower()} ≈ {row['Gain kalibrasi']:.3f} × "
                   f"nilai_{sumber_uji} {row['Offset kalibrasi']:+.3f}  (r = {row['Korelasi r']:.3f})")

    st.markdown("**Uji t per state kipas (apakah rata-ratanya sama?)**")
    rt_s, cs_s = rt_c, cs_c
    hasil = []
    for var in ["Suhu", "Kelembapan"]:
        for nama_s, v in [("ON", 1), ("OFF", 0)]:
            a = rt_s[rt_s["State_kipas"] == v][var].dropna()
            b = cs_s[cs_s["State_kipas"] == v][var].dropna()
            if len(a) > 2 and len(b) > 2:
                t, p = stats.ttest_ind(a, b, equal_var=False)
                hasil.append({"Variabel": var, "State": nama_s, "n RT": len(a), "n CSV": len(b),
                              "Mean RT": a.mean(), "Mean CSV": b.mean(), "t": t, "p-value": p,
                              "Kesimpulan (α=0.05)": "Sama ✅" if p >= 0.05 else "Berbeda ❌"})
    if hasil:
        st.dataframe(pd.DataFrame(hasil).round(4), width="stretch", hide_index=True)
    else:
        st.caption("Belum cukup data real-time untuk tiap state (minimal 3 sampel ON dan 3 sampel OFF).")
    st.download_button("⬇️ Download data perbandingan (.csv)", pas.to_csv(index=False).encode(),
                       "perbandingan_realtime_vs_csv.csv", "text/csv")


with tabCmp:
    panel_banding()

# ----------------------------------------------------------------------------
# Pipeline data CSV (tab 1–5)
# ----------------------------------------------------------------------------
if csv_all is None:
    for t in (tab1, tab2, tab3, tab4, tab5):
        t.info("Upload file data CSV di sidebar, atau pilih **Data demo** untuk mencoba.")
    st.stop()

with tab1:
    ikut_rt = st.checkbox("Ikutkan data real-time (snapshot saat ini) sebagai kelompok tambahan di tab 1–5", False,
                          help="Data real-time ditumpuk bersama data CSV untuk diproses sampai jadi dataset NN.")
df0 = csv_all
if ikut_rt:
    rt_snap, _e = ambil_realtime()
    if rt_snap is not None:
        df0 = pd.concat([csv_all, rt_snap], ignore_index=True)
kelompok = list(df0["Kelompok"].unique())

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Jumlah kelompok", len(kelompok))
    c2.metric("Total baris mentah", len(df0))
    ts = df0.groupby("Kelompok")["Waktu"].diff().dt.total_seconds().median()
    c3.metric("Time sampling (median)", f"{ts:.0f} s" if pd.notna(ts) else "-")
    c4.metric("Sel kosong", int(df0[["Suhu", "Kelembapan", "State_kipas"]].isna().sum().sum()))
    luar = ((df0["Suhu"] < DHT11_T[0]) | (df0["Suhu"] > DHT11_T[1]) | (df0["Suhu"] == 0) |
            (df0["Kelembapan"] < DHT11_H[0]) | (df0["Kelembapan"] > DHT11_H[1])).sum()
    c5.metric("Bacaan tidak wajar", int(luar))

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.plotly_chart(plot_series(df0, "Data mentah (arsiran biru = kipas ON)"), width="stretch")
    ca, cb = st.columns([2, 1])
    with ca:
        g = st.selectbox("Lihat tabel kelompok", kelompok, key="tab1g")
        st.dataframe(df0[df0["Kelompok"] == g], width="stretch", height=320)
    with cb:
        st.markdown("**Ringkasan per kelompok**")
        ring = df0.groupby("Kelompok").agg(
            baris=("Suhu", "size"), suhu_mean=("Suhu", "mean"), suhu_std=("Suhu", "std"),
            hum_mean=("Kelembapan", "mean"), hum_std=("Kelembapan", "std"),
            kosong=("Suhu", lambda s: int(s.isna().sum())),
            persen_ON=("State_kipas", lambda s: 100 * s.mean()))
        st.dataframe(ring.round(2), width="stretch")
        st.markdown("**Rata-rata per state kipas**")
        st.dataframe(df0.assign(State=df0["State_kipas"].map({1: "ON", 0: "OFF"}))
                     .groupby(["Kelompok", "State"])[["Suhu", "Kelembapan"]].mean().round(2),
                     width="stretch")

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.markdown("Bacaan dua sensor pada suhu yang sama bisa berbeda. Sebelum ditumpuk, "
                "samakan dulu dengan **kalibrasi dua titik** terhadap acuan (slide 21–22):")
    st.latex(r"x_{baru} = acuan_1 + (x - baca_1)\cdot\frac{acuan_2 - acuan_1}{baca_2 - baca_1}")
    kal = {}
    for g in kelompok:
        with st.expander(f"Kalibrasi {g}", expanded=False):
            aktif = st.checkbox("Terapkan kalibrasi", value=(sumber == "Data demo (simulasi)" and g == "Kelompok B"),
                                key=f"ka{g}")
            cs, ch = st.columns(2)
            demo_b = sumber == "Data demo (simulasi)" and g == "Kelompok B"
            with cs:
                st.markdown("Suhu (°C)")
                a1 = st.number_input("Acuan t1", value=25.0, key=f"sa1{g}")
                b1 = st.number_input("Bacaan sensor t1", value=25.5 if demo_b else 25.0, key=f"sb1{g}")
                a2 = st.number_input("Acuan t2", value=26.0, key=f"sa2{g}")
                b2 = st.number_input("Bacaan sensor t2", value=26.5 if demo_b else 26.0, key=f"sb2{g}")
            with ch:
                st.markdown("Kelembapan (%RH)")
                ha1 = st.number_input("Acuan h1", value=60.0, key=f"ha1{g}")
                hb1 = st.number_input("Bacaan sensor h1", value=63.0 if demo_b else 60.0, key=f"hb1{g}")
                ha2 = st.number_input("Acuan h2", value=70.0, key=f"ha2{g}")
                hb2 = st.number_input("Bacaan sensor h2", value=73.0 if demo_b else 70.0, key=f"hb2{g}")
            kal[g] = (aktif, (b1, b2, a1, a2), (hb1, hb2, ha1, ha2))
    df1 = df0.copy()
    for g, (aktif, ps, ph) in kal.items():
        if aktif:
            m = df1["Kelompok"] == g
            df1.loc[m, "Suhu"] = kalibrasi_2titik(df1.loc[m, "Suhu"], *ps).round(2)
            df1.loc[m, "Kelembapan"] = kalibrasi_2titik(df1.loc[m, "Kelembapan"], *ph).round(2)

    st.subheader("Uji keseragaman data (uji t dua sampel, Welch)")
    if len(kelompok) < 2:
        st.info("Butuh minimal 2 kelompok untuk uji keseragaman.")
    else:
        alpha = st.select_slider("Taraf signifikansi α", [0.01, 0.05, 0.10], value=0.05)
        ref = st.selectbox("Kelompok acuan", kelompok)
        per_state = st.checkbox("Uji terpisah per state kipas (ON dan OFF)", value=True)
        baris = []
        for g in [k for k in kelompok if k != ref]:
            for var in ["Suhu", "Kelembapan"]:
                for label, d in [("Sebelum", df0), ("Sesudah", df1)]:
                    states = [("ON", 1), ("OFF", 0)] if per_state else [("Semua", None)]
                    for sn, sv in states:
                        a = d[(d["Kelompok"] == ref) & ((d["State_kipas"] == sv) if sv is not None else True)][var].dropna()
                        b = d[(d["Kelompok"] == g) & ((d["State_kipas"] == sv) if sv is not None else True)][var].dropna()
                        if len(a) > 2 and len(b) > 2:
                            t, p = stats.ttest_ind(a, b, equal_var=False)
                            baris.append({"Pembanding": f"{ref} vs {g}", "Variabel": var, "State": sn,
                                          "Kalibrasi": label, "Mean acuan": a.mean(), "Mean pembanding": b.mean(),
                                          "Selisih": b.mean() - a.mean(), "t": t, "p-value": p,
                                          "Kesimpulan": "Seragam ✅" if p >= alpha else "Berbeda ❌"})
        if baris:
            st.dataframe(pd.DataFrame(baris).round(4), width="stretch", hide_index=True)
            st.caption("H0: rata-rata kedua kelompok sama. p ≥ α → tidak ada bukti berbeda, data layak ditumpuk.")
    st.plotly_chart(plot_series(df1, "Data setelah kalibrasi"), width="stretch")

# ---------------------------------------------------------------- TAB 3
with tab3:
    cl, cr = st.columns(2)
    with cl:
        st.markdown("**Gangguan sensor**")
        tandai = st.checkbox("Bacaan di luar rentang DHT11 (0–50 °C, 20–90 %RH) dan suhu = 0 dianggap kosong", True)
        st.markdown("**Data kosong di tengah**")
        metode = st.selectbox("Metode pengisian", [
            "Interpolasi linear (dikira-kira dari tetangga)",
            "Rata-rata sebelum & sesudah",
            "Isi nilai sebelumnya (forward fill)",
            "Mean seluruh sampel", "Median seluruh sampel", "Dinolkan",
            "Delete row"])
        maks_kosong = st.number_input("Hapus baris bila jumlah kolom kosong ≥", 1, 3, 2,
                                      help="Slide 15: baris yang hilang banyak dihapus saja.")
    with cr:
        st.markdown("**Filtering (smoothing digital)**")
        filt = st.selectbox("Filter", ["Tanpa filter", "Moving average", "Median filter", "Exponential (EMA)"])
        win = st.slider("Ukuran window / span", 2, 15, 3)
        st.caption("Filter dihitung kausal (hanya pakai data sekarang & sebelumnya) agar sama dengan yang "
                   "bisa dijalankan di perangkat embedded.")

    df2 = df1.copy()
    df2["flag_gangguan"] = 0
    if tandai:
        bad_t = (df2["Suhu"] < DHT11_T[0]) | (df2["Suhu"] > DHT11_T[1]) | (df2["Suhu"] == 0)
        bad_h = (df2["Kelembapan"] < DHT11_H[0]) | (df2["Kelembapan"] > DHT11_H[1])
        df2.loc[bad_t, "Suhu"] = np.nan
        df2.loc[bad_h, "Kelembapan"] = np.nan
    kosong = df2[["Suhu", "Kelembapan", "State_kipas"]].isna()
    df2.loc[kosong.any(axis=1), "flag_gangguan"] = 1
    n_awal = len(df2)
    df2 = df2[kosong.sum(axis=1) < maks_kosong].copy()
    # State kipas kosong: isi dari tetangga (state berubah tiap 10 menit, jadi aman)
    df2["State_kipas"] = df2.groupby("Kelompok")["State_kipas"].transform(lambda s: s.ffill().bfill())

    num = ["Suhu", "Kelembapan"]
    if metode.startswith("Delete"):
        df2 = df2.dropna(subset=num)
    else:
        for g in kelompok:
            m = df2["Kelompok"] == g
            for c in num:
                s = df2.loc[m, c]
                if metode.startswith("Interpolasi"):
                    s = s.interpolate(limit_direction="both")
                elif metode.startswith("Rata-rata"):
                    s = s.fillna((s.ffill() + s.bfill()) / 2).ffill().bfill()
                elif metode.startswith("Isi nilai"):
                    s = s.ffill().bfill()
                elif metode.startswith("Mean"):
                    s = s.fillna(s.mean())
                elif metode.startswith("Median"):
                    s = s.fillna(s.median())
                else:
                    s = s.fillna(0)
                df2.loc[m, c] = s.round(2)

    df2 = df2.reset_index(drop=True)
    df_sebelum_filter = df2.copy()
    if filt != "Tanpa filter":
        for c in num:
            gb = df2.groupby("Kelompok")[c]
            if filt == "Moving average":
                df2[c] = gb.transform(lambda s: s.rolling(win, min_periods=1).mean())
            elif filt == "Median filter":
                df2[c] = gb.transform(lambda s: s.rolling(win, min_periods=1).median())
            else:
                df2[c] = gb.transform(lambda s: s.ewm(span=win, adjust=False).mean())
            df2[c] = df2[c].round(2)

    k1, k2, k3 = st.columns(3)
    k1.metric("Baris ditandai gangguan", int(df2["flag_gangguan"].sum()))
    k2.metric("Baris dihapus", n_awal - len(df2))
    k3.metric("Sel kosong tersisa", int(df2[num + ["State_kipas"]].isna().sum().sum()))

    gsel = st.selectbox("Bandingkan sebelum/sesudah untuk", kelompok, key="tab3g")
    for c in num:
        fig = go.Figure()
        a = df1[df1["Kelompok"] == gsel]
        b = df2[df2["Kelompok"] == gsel]
        fig.add_trace(go.Scatter(x=a["Waktu"], y=a[c], mode="markers", name="Sebelum",
                                 marker=dict(size=4, color="#9ca3af")))
        fig.add_trace(go.Scatter(x=b["Waktu"], y=b[c], mode="lines", name="Sesudah",
                                 line=dict(color="#2563eb", width=2)))
        f = b[b["flag_gangguan"] == 1]
        fig.add_trace(go.Scatter(x=f["Waktu"], y=f[c], mode="markers", name="Baris diperbaiki",
                                 marker=dict(size=9, color="#dc2626", symbol="x")))
        fig.update_layout(height=300, title=f"{c} – {gsel}", margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.markdown("Satu baris = satu input NN. Agar input lebih kaya, nilai dari time sample "
                "sebelumnya digeser menjadi kolom baru (slide 7–8). Pergeseran dihitung **per kelompok** "
                "supaya data kelompok lain tidak ikut tergeser.")
    ca, cb, cc = st.columns(3)
    n_lag_t = ca.number_input("Jumlah lag suhu", 0, 20, 3)
    n_lag_h = cb.number_input("Jumlah lag kelembapan", 0, 20, 3)
    awal = cc.radio("Baris awal yang kosong", ["Diisi nilai awal", "Delete row"],
                    help="Slide 12–13: kosong di awal bisa dihapus atau diisi nilai awal.")
    st.markdown("**Fitur turunan dari state kipas** (slide 10)")
    d1, d2, d3, d4 = st.columns(4)
    f_lag_state = d1.checkbox("State_kipas_min1", True)
    f_durasi = d2.checkbox("Durasi state (menit)", True)
    f_transisi = d3.checkbox("Flag transisi", True)
    f_delta = d4.checkbox("Delta suhu & kelembapan", True)

    df3 = df2.copy()
    gb = df3.groupby("Kelompok")
    for i in range(1, n_lag_t + 1):
        df3[f"Suhu_min{i}"] = gb["Suhu"].shift(i)
    for i in range(1, n_lag_h + 1):
        df3[f"Kelembapan_min{i}"] = gb["Kelembapan"].shift(i)
    if f_lag_state:
        df3["State_kipas_min1"] = gb["State_kipas"].shift(1)
    if f_transisi:
        df3["Transisi"] = (df3["State_kipas"] != gb["State_kipas"].shift(1)).astype(int)
        df3.loc[gb.cumcount() == 0, "Transisi"] = 0
    if f_durasi:
        blok = (df3["State_kipas"] != gb["State_kipas"].shift(1)).groupby(df3["Kelompok"]).cumsum()
        df3["Durasi_state_menit"] = df3.groupby([df3["Kelompok"], blok]).cumcount() * 0.5
    if f_delta:
        df3["dSuhu"] = gb["Suhu"].diff().round(2)
        df3["dKelembapan"] = gb["Kelembapan"].diff().round(2)

    lag_cols = [c for c in df3.columns if "_min" in c or c in ("dSuhu", "dKelembapan")]
    if awal == "Delete row":
        df3 = df3.dropna(subset=lag_cols)
    else:
        for c in lag_cols:
            if c.startswith("Suhu_min"):
                df3[c] = df3[c].fillna(df3.groupby("Kelompok")["Suhu"].transform("first"))
            elif c.startswith("Kelembapan_min"):
                df3[c] = df3[c].fillna(df3.groupby("Kelompok")["Kelembapan"].transform("first"))
            elif c == "State_kipas_min1":
                df3[c] = df3[c].fillna(df3["State_kipas"])
            else:
                df3[c] = df3[c].fillna(0)
    df3 = df3.reset_index(drop=True)
    st.dataframe(df3.head(25), width="stretch", height=380)

    num_cols = [c for c in df3.columns if c not in ("Waktu", "Kelompok") and pd.api.types.is_numeric_dtype(df3[c])]
    corr = df3[num_cols].corr().round(2)
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale="RdBu", text=corr.values, texttemplate="%{text}"))
    fig.update_layout(height=520, title="Korelasi antar fitur", margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- TAB 5
with tab5:
    st.markdown("Pilih kolom input dan target. Kolom waktu dan kelompok hanya untuk identitas, "
                "bukan input NN.")
    semua = [c for c in df3.columns if c not in ("Waktu", "Kelompok")]
    target = st.selectbox("Kolom target (output NN)", semua, index=semua.index("State_kipas"))
    default_in = [c for c in semua if c != target and c != "flag_gangguan"]
    inputs = st.multiselect("Kolom input NN", [c for c in semua if c != target], default=default_in)
    normal = st.radio("Normalisasi input", ["Tanpa", "Min-Max (0–1)", "Z-score"], horizontal=True)
    ident = st.checkbox("Sertakan kolom identitas (No, Tanggal, Jam, Kelompok) di file", True)

    out = df3[inputs + [target]].copy()
    info_norm = None
    if normal != "Tanpa" and inputs:
        X = out[inputs].astype(float)
        if normal.startswith("Min-Max"):
            mn, mx = X.min(), X.max()
            out[inputs] = ((X - mn) / (mx - mn).replace(0, 1)).round(4)
            info_norm = pd.DataFrame({"min": mn, "max": mx})
        else:
            mu, sd = X.mean(), X.std()
            out[inputs] = ((X - mu) / sd.replace(0, 1)).round(4)
            info_norm = pd.DataFrame({"mean": mu, "std": sd})
    if ident:
        idn = pd.DataFrame({"No": np.arange(1, len(df3) + 1),
                            "Tanggal": df3["Waktu"].dt.strftime("%d %b %Y"),
                            "Jam": df3["Waktu"].dt.strftime("%H:%M:%S"),
                            "Kelompok": df3["Kelompok"]})
        out = pd.concat([idn, out], axis=1)

    sisa_nan = int(out[inputs + [target]].isna().sum().sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baris siap", len(out))
    m2.metric("Jumlah input", len(inputs))
    m3.metric("Sel kosong", sisa_nan)
    if target == "State_kipas":
        m4.metric("Rasio ON : OFF", f"{int((out[target]==1).sum())} : {int((out[target]==0).sum())}")
    if sisa_nan == 0:
        st.success("Semua baris lengkap, siap jadi input NN.")
    else:
        st.error("Masih ada sel kosong. Ubah metode cleaning di tab 3.")

    st.dataframe(out, width="stretch", height=380)
    if info_norm is not None:
        with st.expander("Parameter normalisasi (simpan untuk dipakai di perangkat saat inferensi)"):
            st.dataframe(info_norm.round(4), width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download dataset siap NN (.csv)", out.to_csv(index=False).encode("utf-8"),
                       "dataset_NN_W14.csv", "text/csv", type="primary")
    bersih = df2.assign(State_kipas=df2["State_kipas"].map({1: "ON", 0: "OFF"}))
    c2.download_button("⬇️ Download data gabungan bersih (.csv)", bersih.to_csv(index=False).encode("utf-8"),
                       "data_gabungan_bersih_W14.csv", "text/csv")
