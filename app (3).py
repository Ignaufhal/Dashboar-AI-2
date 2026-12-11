"""
Dashboard Rekomendasi Konsep Coffee Shop Baru
Berdasarkan data Indonesia Coffee Chain Wars 2026 dan notebook K3_analisis_coffee_chain_wars.ipynb.
File indonesia_coffee_chain_wars_enriched_2026.csv harus berada di folder yang sama dengan app.py.

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.formula.api as smf
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Rekomendasi Konsep Coffee Shop", page_icon="☕", layout="wide",
                   initial_sidebar_state="collapsed")

# ==================================================================
# DESAIN: palet warna, template grafik, dan CSS
# ==================================================================
# Tampilan dikunci ke mode terang: latar dan warna teks diatur sendiri lewat CSS di bawah,
# sehingga tetap terbaca walaupun laptop/browser/Streamlit pengguna memakai mode gelap.
GELAP = False

KOPI = {
    "espresso": "#3B2A20", "kopi": "#6F4E37", "karamel": "#9C6644", "latte": "#C9A27E",
    "krim": "#F3EBDD", "susu": "#FBF8F3", "sage": "#7A9E7E", "teal": "#3E7C87",
    "terakota": "#C8553D", "emas": "#E0A458", "abu": "#B8ADA3",
}
# Warna antarmuka per mode: semua pasangan teks/latar diuji agar kontrasnya cukup
UI = dict(
    teks="#F3EBDD", teks_lembut="#E2D4C4", sub="#BFA996", kartu="#2A211C", garis="#4A3B31",
    sidebar="#1E1713", tab="#2A211C", grid="#3A2E26", aksen="#E0A458", tepi_titik="#1A1411",
) if GELAP else dict(
    teks="#2E211A", teks_lembut="#4A3A2F", sub="#7A6553", kartu="#FFFFFF", garis="#EADFCF",
    sidebar="#F3EBDD", tab="#F3EBDD", grid="#EDE4D6", aksen="#9C6644", tepi_titik="#FFFFFF",
)
KOPI["espresso_teks"] = UI["teks"]

# Palet kategorik: kontras jelas di latar terang maupun gelap
PALET = (["#C9A27E", "#5FA8B3", "#E0A458", "#8DB892", "#E07A5F", "#B08FB0", "#D9C2A7", "#7C95B8"] if GELAP else
         ["#6F4E37", "#3E7C87", "#E0A458", "#7A9E7E", "#C8553D", "#8E6C8A", "#C9A27E", "#4A5D79"])
SKALA_URUT = [[0, "#FBF8F3"], [0.35, "#E8D3B9"], [0.7, "#B07D56"], [1, "#4A3224"]]       # sekuensial kopi
SKALA_DIV = [[0, "#3E7C87"], [0.5, "#FBF8F3"], [1, "#C8553D"]]                            # divergen teal-terakota
SKALA_PELUANG = [[0, "#C8553D"], [0.5, "#FBF8F3"], [1, "#5E8C61"]]                        # merah-hijau lembut
POSITIF, NEGATIF = ("#7FB685", "#E07A5F") if GELAP else ("#5E8C61", "#C8553D")
NETRAL = "#6B5D53" if GELAP else "#C9BFB5"

pio.templates["kopi"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=UI["teks"]),
        title=dict(font=dict(size=15, color=UI["teks"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALET,
        xaxis=dict(gridcolor=UI["grid"], zerolinecolor=UI["garis"], linecolor=UI["garis"]),
        yaxis=dict(gridcolor=UI["grid"], zerolinecolor=UI["garis"], linecolor=UI["garis"]),
        hoverlabel=dict(bgcolor=UI["kartu"], font=dict(size=12, color=UI["teks"])),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=UI["teks"])),
        coloraxis=dict(colorbar=dict(tickfont=dict(color=UI["teks"]), title=dict(font=dict(color=UI["teks"])))),
    )
)
pio.templates.default = ("plotly_dark" if GELAP else "plotly_white") + "+kopi"

st.markdown(f"""
<style>
    .block-container {{padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}}
    /* Tanpa sidebar */
    section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {{display: none !important;}}
    /* Kunci warna dasar halaman (tidak ikut mode gelap) */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background: #FBF8F3 !important;}}
    .stApp [data-testid="stMarkdownContainer"] p, .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMarkdownContainer"] h1, .stApp [data-testid="stMarkdownContainer"] h2,
    .stApp [data-testid="stMarkdownContainer"] h3, .stApp [data-testid="stMarkdownContainer"] h4,
    .stApp [data-testid="stMarkdownContainer"] h5, .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stHeadingWithActionElements"] {{color: {UI['teks']};}}
    .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{color: {UI['sub']} !important;}}
    .stApp [data-testid="stVerticalBlockBorderWrapper"] {{border-color: {UI['garis']};}}
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{background: #FFFFFF; color: {UI['teks']};}}
    /* Header hero (selalu gelap dengan teks terang, terbaca di kedua mode) */
    .hero {{background: linear-gradient(120deg, #3B2A20 0%, #6F4E37 55%, #9C6644 100%);
            border-radius: 18px; padding: 28px 32px; margin-bottom: 1.2rem;}}
    .hero h1 {{color: #FBF8F3 !important; font-size: 1.9rem; margin: 0 0 .35rem 0; line-height: 1.25;}}
    .hero p {{color: #F1E4D2 !important; margin: 0; font-size: .95rem;}}
    /* Kartu KPI */
    .kpi {{background: {UI['kartu']}; border: 1px solid {UI['garis']}; border-radius: 14px; padding: 16px 18px;
           box-shadow: 0 1px 3px rgba(0,0,0,.08); height: 100%;}}
    .kpi .label {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: {UI['sub']};}}
    .kpi .nilai {{font-size: 1.55rem; font-weight: 700; color: {UI['teks']}; margin-top: 2px;}}
    .kpi .sub {{font-size: .8rem; color: {UI['sub']};}}
    /* Kartu temuan / persona */
    .kartu {{background: {UI['kartu']}; border: 1px solid {UI['garis']}; border-left: 5px solid {KOPI['karamel']};
             border-radius: 12px; padding: 14px 18px; margin-bottom: 12px;}}
    .kartu h4 {{margin: 0 0 6px 0; font-size: 1rem; color: {UI['teks']} !important;}}
    .kartu p, .kartu li {{margin: 0; font-size: .9rem; color: {UI['teks_lembut']};}}
    .kartu b {{color: {UI['teks']};}}
    .kartu .angka {{font-weight: 700; color: {UI['aksen']};}}
    .judul-bagian {{font-size: 1.25rem; font-weight: 700; color: {UI['teks']};
                    margin: 1.6rem 0 .2rem 0; padding-bottom: .3rem; border-bottom: 2px solid {UI['garis']};}}
    .ket {{color: {UI['sub']}; font-size: .88rem; margin-bottom: .6rem;}}
    /* Tab */
    .stTabs [data-baseweb="tab-list"] {{gap: 6px; border-bottom: 1px solid {UI['garis']};}}
    .stTabs [data-baseweb="tab"] {{background: {UI['tab']}; border-radius: 10px 10px 0 0; padding: 0 16px; height: 42px;}}
    .stTabs [data-baseweb="tab"] p {{color: {UI['teks']};}}
    .stTabs [aria-selected="true"] {{background: #6F4E37 !important;}}
    .stTabs [aria-selected="true"] p {{color: #FBF8F3 !important;}}
    /* Sidebar: latar dan warna teks diatur bersamaan agar selalu kontras */
    section[data-testid="stSidebar"] {{background: {UI['sidebar']};}}
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] summary {{color: {UI['teks']};}}
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{color: {UI['sub']};}}
    div[data-testid="stExpander"] {{background: {UI['kartu']}; border-radius: 12px; border: 1px solid {UI['garis']};}}
    div[data-testid="stExpander"] summary p {{color: {UI['teks']};}}
</style>
""", unsafe_allow_html=True)

# ==================================================================
# KONSTANTA DATA (sama dengan notebook)
# ==================================================================
DATA_FILE = "indonesia_coffee_chain_wars_enriched_2026.csv"
NAMA_BARU = {
    "store_transaction_id": "id", "coffee_brand": "merek", "city_location": "kota",
    "store_format": "format", "competitor_density_500m": "pesaing", "base_price_idr": "harga",
    "discount_voucher_pct": "diskon", "order_method": "metode_pesan", "daily_cups_sold": "cangkir",
    "customer_review_rating": "rating", "coffee_beans_type": "biji", "store_amenities": "fasilitas",
    "primary_customer_segment": "segmen", "dwell_time_minutes": "durasi",
    "net_discounted_price_idr": "harga_bersih", "daily_revenue_estimate_idr": "omzet",
    "revenue_per_competitor_density": "omzet_per_pesaing", "price_competitiveness_ratio": "rasio_harga",
    "dwell_time_to_spend_ratio": "rasio_durasi", "cannibalization_risk_index": "kanibalisasi",
    "customer_price_sensitivity_score": "sensitivitas", "outlet_operating_margin_estimate_pct": "margin",
    "customer_brand_loyalty_tier": "loyalitas", "primary_brand_switch_driver": "pemicu_pindah",
    "cot_retail_dynamics_rationale": "narasi", "confidence_score": "skor_keyakinan",
}
KATEGORI = ["merek", "kota", "format", "metode_pesan", "biji", "fasilitas", "segmen", "loyalitas", "pemicu_pindah"]
NUM = ["pesaing", "harga", "diskon", "cangkir", "rating", "durasi", "kanibalisasi", "sensitivitas", "margin"]
TURUNAN = ["harga_bersih", "omzet", "omzet_per_pesaing", "rasio_harga", "rasio_durasi"]
NAMA_VAR = {
    "pesaing": "Pesaing (500 m)", "harga": "Harga dasar (Rp)", "diskon": "Diskon (%)", "cangkir": "Cangkir/hari",
    "rating": "Rating", "durasi": "Durasi nongkrong (mnt)", "kanibalisasi": "Indeks kanibalisasi",
    "sensitivitas": "Sensitivitas harga", "margin": "Margin (%)", "omzet": "Omzet/hari (Rp)",
    "harga_bersih": "Harga bersih (Rp)", "omzet_per_pesaing": "Omzet per pesaing", "rasio_harga": "Rasio harga",
    "rasio_durasi": "Rasio durasi", "format": "Format gerai", "pemicu_pindah": "Pemicu pindah merek",
    "metode_pesan": "Metode pesan", "loyalitas": "Loyalitas", "merek": "Merek", "segmen": "Segmen",
    "fasilitas": "Fasilitas", "biji": "Jenis biji", "tipe_pasar": "Tipe pasar", "kota": "Kota",
}


def nv(c):
    return NAMA_VAR.get(c, c)


# ==================================================================
# FUNGSI BANTU
# ==================================================================






def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd else s * 0


def rp(x, juta=False):
    if juta:
        return f"Rp{x / 1e6:,.1f} jt".replace(",", "#").replace(".", ",").replace("#", ".")
    return f"Rp{x:,.0f}".replace(",", ".")


def angka(x, d=0):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


POSISI_TEKS = {"Point Coffee": "bottom center", "Kopi Janji Jiwa": "top center"}


def atur_label(fig, nama=None):
    fig.for_each_trace(lambda t: t.update(textposition=POSISI_TEKS.get(t.name, "top center")))


def beri_ruang(fig, x, y, px_=0.12, py=0.18):
    """Tambah ruang di tepi sumbu agar gelembung dan label tidak terpotong."""
    rx, ry = (x.max() - x.min()) or 1, (y.max() - y.min()) or 1
    fig.update_xaxes(range=[x.min() - rx * px_, x.max() + rx * px_])
    fig.update_yaxes(range=[y.min() - ry * py, y.max() + ry * py])


def warna_map(kategori):
    return {k: PALET[i % len(PALET)] for i, k in enumerate(sorted(kategori))}


def grafik(fig, tinggi=420, legend=True):
    fig.for_each_trace(lambda t: t.update(cliponaxis=False) if t.type in ("bar", "scatter") else None)
    atas = 95 if (fig.layout.annotations and fig.layout.title.text) else 55
    fig.update_layout(height=tinggi, margin=dict(l=10, r=45, t=atas, b=10), showlegend=legend)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def judul(teks, ket=None):
    st.markdown(f'<div class="judul-bagian">{teks}</div>', unsafe_allow_html=True)
    if ket:
        st.markdown(f'<div class="ket">{ket}</div>', unsafe_allow_html=True)




def kpi(kolom, label, nilai, sub=""):
    kolom.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="nilai">{nilai}</div>'
                   f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kartu(judul_, isi, warna=None):
    gaya = f' style="border-left-color:{warna}"' if warna else ""
    st.markdown(f'<div class="kartu"{gaya}><h4>{judul_}</h4>{isi}</div>', unsafe_allow_html=True)





# ==================================================================
# MUAT DAN PREPROCESSING DATA
# ==================================================================
@st.cache_data(show_spinner="Memuat dan membersihkan data...")
def muat_data(sumber):
    raw = pd.read_csv(sumber).rename(columns=NAMA_BARU)
    df = raw.drop_duplicates().reset_index(drop=True)
    for c in KATEGORI:
        df[c] = df[c].astype(str).str.strip()
    terpotong = {}
    for c in NUM:
        if abs(df[c].skew()) > 1:
            bawah, atas = df[c].quantile([0.01, 0.99])
            terpotong[c] = int(((df[c] < bawah) | (df[c] > atas)).sum())
            df[c] = df[c].clip(bawah, atas)
    pesaing_per_kota = df.groupby("kota")["pesaing"].mean()
    kota_padat = pesaing_per_kota[pesaing_per_kota >= 5].index.tolist()
    df["tipe_pasar"] = np.where(df["kota"].isin(kota_padat), "Pasar padat", "Pasar longgar")
    df["kelas_kepadatan"] = pd.cut(df["pesaing"], [-1, 3, 6, np.inf],
                                   labels=["Rendah (0-3)", "Sedang (4-6)", "Tinggi (7+)"]).astype(str)
    df["harga_ribu"] = df["harga"] / 1000
    df["log_cangkir"] = np.log(df["cangkir"])
    df["log_durasi"] = np.log(df["durasi"])
    return raw.drop(columns="narasi"), df.drop(columns="narasi"), terpotong, kota_padat



if not os.path.exists(DATA_FILE):
    st.error(f"File data **{DATA_FILE}** tidak ditemukan. Letakkan file CSV di folder yang sama dengan app.py.")
    st.stop()
raw, df_all, terpotong, kota_padat = muat_data(DATA_FILE)
PAL = {c: warna_map(df_all[c].unique()) for c in ["segmen", "format", "merek"]}

# ==================================================================
# HEADER
# ==================================================================
st.markdown("""
<div class="hero">
  <h1>☕ Rekomendasi Konsep Coffee Shop Baru</h1>
  <p>Masukkan rencana coffee shop kamu dan dapatkan prediksi kinerja serta rekomendasi konsep
  berdasarkan pola 13.000 gerai coffee chain di 16 kota Indonesia</p>
</div>
""", unsafe_allow_html=True)

# ==================================================================
# TAB 0 — REKOMENDASI KONSEP COFFEE SHOP
# ==================================================================
FORMULA_X = ("harga_ribu + diskon + pesaing + C(format) + C(segmen) + C(metode_pesan) "
             "+ C(fasilitas) + C(biji) + C(kota)")
OPSI_DISKON = [0, 5, 10, 15, 20, 25, 30, 35, 40]
OPSI_HARGA = np.arange(10, 33, 1.0)   # ribu Rp, dalam rentang harga yang ada di data


@st.cache_resource(show_spinner="Melatih model prediksi dari 13.000 gerai...")
def latih_model(data):
    """Tiga model OLS tanpa merek (coffee shop baru belum punya merek)."""
    m_vol = smf.ols(f"log_cangkir ~ {FORMULA_X}", data=data).fit()
    m_mrg = smf.ols(f"margin ~ {FORMULA_X}", data=data).fit()
    m_kan = smf.ols(f"kanibalisasi ~ {FORMULA_X}", data=data).fit()
    smearing = float(np.mean(np.exp(m_vol.resid)))       # koreksi bias saat balik dari skala log
    dukungan = data.groupby(["format", "segmen", "metode_pesan", "fasilitas"]).size()
    return m_vol, m_mrg, m_kan, smearing, dukungan


def prediksi(konsep, model):
    """konsep: DataFrame berisi kolom input. Mengembalikan prediksi cangkir, margin, kanibalisasi, omzet, laba."""
    m_vol, m_mrg, m_kan, smearing, _ = model
    hasil = konsep.copy()
    hasil["cangkir"] = np.exp(m_vol.predict(konsep)) * smearing
    hasil["margin"] = m_mrg.predict(konsep).clip(lower=0)
    hasil["kanibalisasi"] = m_kan.predict(konsep).clip(0, 10)
    hasil["harga_bersih"] = hasil["harga_ribu"] * 1000 * (1 - hasil["diskon"] / 100)
    hasil["omzet"] = hasil["harga_bersih"] * hasil["cangkir"]
    hasil["laba"] = hasil["omzet"] * hasil["margin"] / 100
    return hasil


@st.cache_data(show_spinner="Mencari kombinasi konsep terbaik...")
def buat_grid(kota_, pesaing_, segmen_, metode_, _model, kunci_):
    """Semua kombinasi konsep untuk kota dan kepadatan pesaing tertentu; aspek yang dikunci tidak diubah."""
    _, _, _, _, dukungan = _model
    pilihan = {
        "format": sorted(df_all["format"].unique()), "segmen": [segmen_],
        "metode_pesan": [metode_], "fasilitas": sorted(df_all["fasilitas"].unique()),
        "biji": sorted(df_all["biji"].unique()), "harga_ribu": OPSI_HARGA, "diskon": OPSI_DISKON,
    }
    for k_, v_ in kunci_:
        pilihan[k_] = [v_]
    idx = pd.MultiIndex.from_product(list(pilihan.values()), names=list(pilihan.keys()))
    grid = idx.to_frame(index=False)
    # Hanya kombinasi yang benar-benar ada di data (≥ 20 gerai), supaya rekomendasi tidak mengada-ada
    kunci_dukungan = pd.MultiIndex.from_frame(grid[["format", "segmen", "metode_pesan", "fasilitas"]])
    grid["dukungan"] = dukungan.reindex(kunci_dukungan).fillna(0).values
    grid = grid[grid["dukungan"] >= 20].copy()
    # Format harus benar-benar dikunjungi segmen target (porsi segmen di format ≥ 80% porsinya secara umum)
    porsi_umum = df_all["segmen"].value_counts(normalize=True)[segmen_]
    porsi_format = pd.crosstab(df_all["format"], df_all["segmen"], normalize="index")[segmen_]
    format_cocok = porsi_format[porsi_format / porsi_umum >= 0.8].index
    if grid["format"].isin(format_cocok).any():
        grid = grid[grid["format"].isin(format_cocok)]
    grid["kota"], grid["pesaing"] = kota_, pesaing_
    return prediksi(grid, _model)


def skor_tujuan(tabel_, tujuan_):
    z = lambda s: (s - s.mean()) / (s.std() or 1)
    if tujuan_ == "Laba maksimal":
        return tabel_["laba"]
    if tujuan_ == "Volume maksimal":
        return tabel_["cangkir"]
    if tujuan_ == "Risiko kanibalisasi rendah":
        return z(tabel_["laba"]) - 2 * z(tabel_["kanibalisasi"])
    return 0.5 * z(tabel_["laba"]) + 0.25 * z(tabel_["cangkir"]) - 0.25 * z(tabel_["kanibalisasi"])


def status_ikon(s):
    return {"ok": "✅", "warn": "⚠️", "bad": "⛔"}[s]


WARNA_STATUS = {"ok": POSITIF, "warn": KOPI["emas"], "bad": NEGATIF}
NAMA_ASPEK = {"format": "Format gerai", "biji": "Jenis biji", "fasilitas": "Fasilitas",
              "harga_ribu": "Harga dasar", "diskon": "Diskon"}


def tampil_nilai(aspek, v):
    if aspek == "harga_ribu":
        return rp(v * 1000)
    if aspek == "diskon":
        return f"{v:.0f}%"
    return str(v)


model = latih_model(df_all)

judul("Rencana coffee shop kamu",
      "Isi konsep yang sedang kamu rencanakan. Dashboard akan memprediksi kinerjanya berdasarkan pola 13.000 gerai "
      "di data, menilai setiap aspek, lalu menyarankan konsep yang lebih baik.")

rata_pesaing_kota = df_all.groupby("kota")["pesaing"].mean()
with st.container(border=True):
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("**📍 Lokasi & pasar**")
        in_kota = st.selectbox("Kota", sorted(df_all["kota"].unique()),
                               index=sorted(df_all["kota"].unique()).index("Jakarta Selatan"))
        in_pesaing = st.slider("Perkiraan jumlah coffee shop pesaing dalam radius 500 m", 0, 14,
                               int(round(rata_pesaing_kota[in_kota])),
                               help=f"Rata-rata di {in_kota}: {rata_pesaing_kota[in_kota]:.1f} pesaing")
        in_segmen = st.selectbox("Segmen pelanggan yang ingin disasar", sorted(df_all["segmen"].unique()),
                                 index=sorted(df_all["segmen"].unique()).index("College Students & Gen Z"))
    with c2:
        st.markdown("**🏪 Konsep gerai**")
        in_format = st.selectbox("Format gerai", sorted(df_all["format"].unique()),
                                 index=sorted(df_all["format"].unique()).index("Standalone Shophouse / Ruko"))
        in_fasilitas = st.selectbox("Fasilitas", sorted(df_all["fasilitas"].unique()),
                                    index=sorted(df_all["fasilitas"].unique()).index("Basic Seating AC"))
        in_metode = st.selectbox("Metode pesan utama", sorted(df_all["metode_pesan"].unique()))
    with c3:
        st.markdown("**☕ Produk & harga**")
        in_biji = st.selectbox("Jenis biji kopi", sorted(df_all["biji"].unique()),
                               index=sorted(df_all["biji"].unique()).index("House Blend 70-30"))
        in_harga = st.slider("Harga dasar per cangkir (ribu Rp)", 10, 32, 20)
        in_diskon = st.slider("Rata-rata diskon / voucher (%)", 0, 40, 20, step=5)

    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1:
        tujuan = st.radio("🎯 Tujuan utama bisnismu", ["Seimbang", "Laba maksimal", "Volume maksimal",
                                                     "Risiko kanibalisasi rendah"], horizontal=True,
                          help="Seimbang = 50% laba, 25% volume, 25% risiko kanibalisasi rendah")
    with c2:
        kunci_label = st.multiselect(
            "🔒 Aspek yang sudah pasti dan tidak bisa diubah (rekomendasi tidak akan mengubahnya)",
            list(NAMA_ASPEK.values()), default=[], placeholder="Misalnya: Format gerai, Harga dasar")

input_ = dict(format=in_format, segmen=in_segmen, metode_pesan=in_metode, fasilitas=in_fasilitas,
              biji=in_biji, harga_ribu=float(in_harga), diskon=float(in_diskon))
konsep = pd.DataFrame([{**input_, "kota": in_kota, "pesaing": in_pesaing}])
hasil_saya = prediksi(konsep, model).iloc[0]

# ---------- 1. Prediksi kinerja ----------
pembanding = df_all[(df_all["kota"] == in_kota)].copy()
pembanding["laba"] = pembanding["omzet"] * pembanding["margin"] / 100
persentil = (pembanding["laba"] < hasil_saya["laba"]).mean() * 100
mirip = df_all[(df_all["format"] == in_format) & (df_all["biji"] == in_biji)
               & (df_all["harga"].between((in_harga - 2) * 1000, (in_harga + 2) * 1000))]

judul("1 · Perkiraan kinerja konsep kamu",
      f"Dibandingkan dengan {angka(len(pembanding))} gerai di {in_kota}. "
      "Laba = omzet × margin operasional (perkiraan per hari).")
kol = st.columns(5)

def selisih(nilai, acuan, persen=False):
    d = (nilai - acuan) if persen else (nilai / acuan - 1) * 100
    tanda = "▲" if d >= 0 else "▼"
    return f"{tanda} {abs(d):.1f}{' poin' if persen else '%'} vs rata-rata kota"

kpi(kol[0], "Skor potensi", f"{persentil:.0f}/100",
    f"laba lebih tinggi dari {persentil:.0f}% gerai di kota ini")
kpi(kol[1], "Cangkir / hari", angka(hasil_saya["cangkir"]), selisih(hasil_saya["cangkir"], pembanding["cangkir"].mean()))
kpi(kol[2], "Omzet / hari", rp(hasil_saya["omzet"], juta=True), selisih(hasil_saya["omzet"], pembanding["omzet"].mean()))
kpi(kol[3], "Margin", f"{angka(hasil_saya['margin'], 1)}%",
    selisih(hasil_saya["margin"], pembanding["margin"].mean(), persen=True))
kpi(kol[4], "Laba / hari", rp(hasil_saya["laba"], juta=True), selisih(hasil_saya["laba"], pembanding["laba"].mean()))
st.write("")
kan = hasil_saya["kanibalisasi"]
tingkat_kan = "tinggi" if kan > df_all["kanibalisasi"].quantile(0.75) else \
    "rendah" if kan < df_all["kanibalisasi"].quantile(0.25) else "sedang"
st.caption(f"Risiko kanibalisasi: **{kan:.1f}/10 ({tingkat_kan})**. "
           f"Ada {angka(len(mirip))} gerai di data dengan format, biji, dan harga (±Rp2 ribu) serupa; "
           f"rata-rata mereka menjual {angka(mirip['cangkir'].mean()) if len(mirip) else '-'} cangkir/hari "
           f"dengan margin {angka(mirip['margin'].mean(), 1) if len(mirip) else '-'}%. "
           "Rata-rata kesalahan prediksi volume ±94 cangkir/hari (±21%); lihat bagian 5.")

# ---------- 2. Penilaian per aspek ----------
judul("2 · Penilaian setiap aspek",
      "Untuk tiap aspek, dashboard mencoba semua pilihan lain (aspek lain tetap) dan melihat apakah laba bisa naik. "
      "✅ sudah tepat · ⚠️ bisa ditingkatkan · ⛔ sebaiknya diubah.")
penilaian = []
porsi_seg = df_all["segmen"].value_counts(normalize=True)
porsi_di_format = pd.crosstab(df_all["format"], df_all["segmen"], normalize="index")
format_sesuai = sorted(set(porsi_di_format.index[porsi_di_format[in_segmen] / porsi_seg[in_segmen] >= 0.8]) | {in_format})
for aspek in ["format", "biji", "fasilitas", "harga_ribu", "diskon"]:
    opsi = (OPSI_HARGA if aspek == "harga_ribu" else OPSI_DISKON if aspek == "diskon"
            else format_sesuai if aspek == "format" else sorted(df_all[aspek].unique()))
    uji = pd.concat([konsep.assign(**{aspek: o}) for o in opsi], ignore_index=True)
    uji = prediksi(uji, model)
    terbaik = uji.loc[uji["laba"].idxmax()]
    naik = (terbaik["laba"] / hasil_saya["laba"] - 1) * 100
    status = "ok" if naik < 3 else "warn" if naik < 15 else "bad"
    if status == "ok":
        pesan = "Sudah pilihan terbaik (atau hampir) untuk laba."
    else:
        pesan = (f"Ganti ke <b>{tampil_nilai(aspek, terbaik[aspek])}</b>: laba naik ±<b>{naik:.0f}%</b> "
                 f"(volume {(terbaik['cangkir'] / hasil_saya['cangkir'] - 1) * 100:+.0f}%, "
                 f"margin {terbaik['margin'] - hasil_saya['margin']:+.1f} poin, "
                 f"kanibalisasi {terbaik['kanibalisasi'] - hasil_saya['kanibalisasi']:+.1f}).")
    if aspek == "diskon" and status != "ok":
        pesan += " Di data, diskon hanya sedikit menaikkan volume tetapi langsung memotong margin."
    if aspek == "format" and status == "ok":
        pesan = "Sudah format terbaik di antara format yang banyak dikunjungi segmen targetmu."
    if aspek == "harga_ribu" and status == "ok":
        pesan = "Sudah dalam rentang yang baik. Lihat grafik pengaruh harga di bawah untuk titik optimalnya."
    penilaian.append((NAMA_ASPEK[aspek], tampil_nilai(aspek, input_[aspek]), status, pesan))

# Kecocokan segmen dengan format (dari pola data)
lift = porsi_di_format.loc[in_format, in_segmen] / porsi_seg[in_segmen]
format_cocok = porsi_di_format[in_segmen].idxmax()
if lift >= 1.2:
    penilaian.append(("Kecocokan segmen & format", in_segmen, "ok",
                      f"Segmen ini memang banyak dilayani format {in_format} "
                      f"({porsi_di_format.loc[in_format, in_segmen] * 100:.0f}% pelanggan format ini)."))
else:
    penilaian.append(("Kecocokan segmen & format", in_segmen, "warn" if lift >= 0.7 else "bad",
                      f"Hanya {porsi_di_format.loc[in_format, in_segmen] * 100:.0f}% pelanggan {in_format} berasal "
                      f"dari segmen ini. Segmen ini paling banyak ada di <b>{format_cocok}</b> "
                      f"({porsi_di_format.loc[format_cocok, in_segmen] * 100:.0f}%)."))

# Harga vs sensitivitas harga segmen
sens = df_all.groupby("segmen")["sensitivitas"].mean()
pemicu = df_all[df_all["segmen"] == in_segmen]["pemicu_pindah"].value_counts(normalize=True)
harga_pasar = df_all[df_all["kota"] == in_kota]["harga"].median() / 1000
if sens[in_segmen] >= 6 and in_harga > harga_pasar + 2:
    penilaian.append(("Harga vs sensitivitas segmen", f"{sens[in_segmen]:.1f}/10", "warn",
                      f"Segmen ini sensitif harga dan harga kamu di atas median kota (Rp{harga_pasar:.0f} ribu). "
                      f"Pemicu pindah utamanya: <b>{pemicu.index[0].replace('-', ' ')}</b> ({pemicu.iloc[0] * 100:.0f}%)."))
else:
    penilaian.append(("Harga vs sensitivitas segmen", f"{sens[in_segmen]:.1f}/10", "ok",
                      f"Harga masih wajar untuk segmen ini (median harga kota Rp{harga_pasar:.0f} ribu). "
                      f"Perhatikan pemicu pindah utamanya: <b>{pemicu.index[0].replace('-', ' ')}</b>."))

# Persaingan
if in_pesaing > rata_pesaing_kota[in_kota] + 2 or tingkat_kan == "tinggi":
    penilaian.append(("Kepadatan pesaing", f"{in_pesaing} gerai", "warn",
                      f"Lebih padat dari rata-rata {in_kota} ({rata_pesaing_kota[in_kota]:.1f}). "
                      "Di data, kepadatan pesaing terutama menaikkan risiko kanibalisasi, bukan menurunkan volume."))
else:
    penilaian.append(("Kepadatan pesaing", f"{in_pesaing} gerai", "ok",
                      f"Tidak lebih padat dari rata-rata {in_kota} ({rata_pesaing_kota[in_kota]:.1f})."))

kol = st.columns(3)
for i, (nama, nilai, status, pesan) in enumerate(penilaian):
    with kol[i % 3]:
        kartu(f"{status_ikon(status)} {nama}: <span style='font-weight:400'>{nilai}</span>",
              f"<p>{pesan}</p>", WARNA_STATUS[status])

# ---------- 3. Rekomendasi konsep ----------
kunci = tuple((k_, input_[k_]) for k_, lab in NAMA_ASPEK.items() if lab in kunci_label)
grid = buat_grid(in_kota, in_pesaing, in_segmen, in_metode, model, kunci)
judul("3 · Rekomendasi konsep coffee shop",
      f"Dari {angka(len(grid))} kombinasi konsep yang ada di data untuk {in_kota} "
      f"(tujuan: <b>{tujuan}</b>{', aspek terkunci: ' + ', '.join(kunci_label) if kunci_label else ''}). "
      "Ditampilkan konsep terbaik untuk tiap format gerai yang berbeda. Segmen target dan metode pesan tetap "
      "mengikuti pilihanmu (di data keduanya hampir tidak memengaruhi volume dan margin), dan hanya format yang "
      "memang banyak dikunjungi segmen targetmu yang dipertimbangkan.")
if grid.empty:
    st.warning("Tidak ada kombinasi di data yang cocok dengan aspek yang dikunci. Kurangi aspek yang dikunci.")
else:
    grid["skor"] = skor_tujuan(grid, tujuan)
    top = grid.sort_values("skor", ascending=False).drop_duplicates("format").head(3)
    kol = st.columns(3, gap="medium")
    for i, (c, (_, r)) in enumerate(zip(kol, top.iterrows())):
        beda = [f"<li>{NAMA_ASPEK[a]}: {tampil_nilai(a, input_[a])} → <b>{tampil_nilai(a, r[a])}</b></li>"
                for a in NAMA_ASPEK if r[a] != input_[a]]
        with c:
            porsi_seg_f = porsi_di_format.loc[r["format"], in_segmen] * 100
            kartu(f"{'🥇🥈🥉'[i]} Konsep {i + 1}: {r['format']}",
                  f"<p>👥 {porsi_seg_f:.0f}% pelanggan format ini adalah {r['segmen']}</p>"
                  f"<p>🪑 {r['fasilitas']} · ☕ {r['biji']}</p>"
                  f"<p>💰 {rp(r['harga_ribu'] * 1000)} · diskon {r['diskon']:.0f}%</p><hr style='margin:8px 0'>"
                  f"<p>Cangkir/hari <span class='angka'>{angka(r['cangkir'])}</span> · "
                  f"Margin <span class='angka'>{r['margin']:.1f}%</span></p>"
                  f"<p>Laba/hari <span class='angka'>{rp(r['laba'], juta=True)}</span> "
                  f"({(r['laba'] / hasil_saya['laba'] - 1) * 100:+.0f}% vs konsep kamu) · "
                  f"Kanibalisasi {r['kanibalisasi']:.1f}</p>"
                  + (f"<hr style='margin:8px 0'><p><b>Perubahan dari rencanamu:</b></p><ul style='margin:0;padding-left:18px'>"
                     f"{''.join(beda)}</ul>" if beda else "<p><b>Sama dengan rencanamu.</b></p>"),
                  [POSITIF, KOPI["teal"], KOPI["emas"]][i])

    # Perbandingan visual
    banding = pd.concat([pd.DataFrame([hasil_saya]).assign(nama="Rencana kamu"),
                         top.assign(nama=[f"Konsep {i + 1}" for i in range(len(top))])], ignore_index=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = make_subplots(rows=1, cols=3, subplot_titles=["Cangkir/hari", "Margin (%)", "Laba/hari (juta Rp)"])
        warna_b = [NETRAL] + [POSITIF, KOPI["teal"], KOPI["emas"]][:len(top)]
        for j, (kolom_, skala) in enumerate([("cangkir", 1), ("margin", 1), ("laba", 1e6)]):
            fig.add_bar(x=banding["nama"], y=banding[kolom_] / skala, marker_color=warna_b, row=1, col=j + 1,
                        text=(banding[kolom_] / skala).round(0 if kolom_ == "cangkir" else 1), textposition="outside", showlegend=False)
            fig.update_yaxes(range=[0, (banding[kolom_] / skala).max() * 1.2], row=1, col=j + 1)
        fig.update_xaxes(tickangle=-30)
        fig.update_layout(title="Rencana kamu vs konsep rekomendasi")
        grafik(fig, 400, legend=False)
    with c2:
        # Kurva harga: laba untuk konsep kamu pada berbagai harga
        kurva = prediksi(pd.concat([konsep.assign(harga_ribu=h) for h in OPSI_HARGA], ignore_index=True), model)
        h_opt = kurva.loc[kurva["laba"].idxmax(), "harga_ribu"]
        fig = go.Figure()
        fig.add_scatter(x=kurva["harga_ribu"], y=kurva["laba"] / 1e6, mode="lines", line=dict(color=PALET[0], width=3),
                        name="Perkiraan laba", hovertemplate="Rp%{x:.0f} ribu → Rp%{y:.2f} jt/hari<extra></extra>")
        fig.add_scatter(x=[in_harga], y=[hasil_saya["laba"] / 1e6], mode="markers+text", text=["Harga kamu"],
                        textposition="bottom center", marker=dict(size=13, color=NEGATIF), showlegend=False)
        fig.add_vline(h_opt, line_dash="dot", line_color=POSITIF,
                      annotation_text=f"Optimal ±Rp{h_opt:.0f} ribu", annotation_position="top")
        fig.update_layout(title="Pengaruh harga terhadap laba konsep kamu", xaxis_title="Harga dasar (ribu Rp)",
                          yaxis_title="Laba/hari (juta Rp)")
        grafik(fig, 400, legend=False)

# ---------- 4. Peta persaingan di kota ----------
judul(f"4 · Posisi harga kamu di antara merek besar di {in_kota}",
      "Ukuran gelembung = pangsa pasar (berdasarkan cangkir terjual). Bintang = rencana kamu.")
dk = df_all[df_all["kota"] == in_kota]
peta_kota = dk.groupby("merek").agg(harga=("harga", "mean"), diskon=("diskon", "mean"),
                                    cangkir=("cangkir", "sum"), rating=("rating", "mean")).reset_index()
peta_kota["pangsa"] = peta_kota["cangkir"] / peta_kota["cangkir"].sum() * 100
terdekat = peta_kota.iloc[(peta_kota["harga"] - in_harga * 1000).abs().argsort().iloc[0]]
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    fig = px.scatter(peta_kota, x="harga", y="diskon", size="pangsa", color="merek", text="merek",
                     color_discrete_map=PAL["merek"], size_max=55,
                     labels={"harga": "Harga dasar rata-rata (Rp)", "diskon": "Diskon rata-rata (%)"},
                     hover_data={"pangsa": ":.1f", "rating": ":.2f"})
    fig.update_traces(marker=dict(line=dict(color=UI["tepi_titik"], width=2), opacity=0.85))
    atur_label(fig)
    fig.add_scatter(x=[in_harga * 1000], y=[in_diskon], mode="markers+text", text=["Rencana kamu"],
                    textposition="bottom center", marker=dict(symbol="star", size=24, color=NEGATIF,
                                                              line=dict(color=UI["tepi_titik"], width=1)),
                    showlegend=False)
    beri_ruang(fig, pd.concat([peta_kota["harga"], pd.Series([in_harga * 1000])]),
               pd.concat([peta_kota["diskon"], pd.Series([float(in_diskon)])]))
    grafik(fig, 420, legend=False)
with c2:
    st.write("")
    kartu("Pesaing terdekat dari sisi harga",
          f"<p><b>{terdekat['merek']}</b> · harga rata-rata {rp(terdekat['harga'])} · diskon {terdekat['diskon']:.0f}% · "
          f"pangsa <span class='angka'>{terdekat['pangsa']:.0f}%</span> di {in_kota}.</p>")
    dominan_ = peta_kota.loc[peta_kota["pangsa"].idxmax()]
    kartu("Pemimpin pasar kota", f"<p><b>{dominan_['merek']}</b> dengan pangsa "
                                 f"<span class='angka'>{dominan_['pangsa']:.0f}%</span>. "
                                 "Bersaing langsung di harga yang sama biasanya berat; diferensiasi lebih aman.</p>",
          KOPI["emas"])
    kosong = not ((peta_kota["harga"] - in_harga * 1000).abs() < 1500).any()
    kartu("Celah harga", f"<p>{'Tidak ada merek besar dengan harga rata-rata dalam ±Rp1.500 dari harga kamu: posisi ini relatif kosong.' if kosong else 'Sudah ada merek besar di sekitar harga kamu: perlu pembeda yang jelas (kualitas, fasilitas, atau layanan).'}</p>",
          POSITIF if kosong else NEGATIF)

# ---------- 5. Keandalan model: AI vs baseline non-AI (notebook bagian 7.3) ----------
# Hasil 5-fold cross-validation dari notebook bagian 7.3 (random_state = 42, sehingga hasilnya tetap)
HASIL_CV_NOTEBOOK = pd.DataFrame([
    ("Baseline: rata-rata keseluruhan", 177.959, 39.977, -0.001),
    ("Baseline: rata-rata kota x format", 164.370, 35.240, 0.167),
    ("Baseline: rata-rata format x kelas harga", 112.272, 24.864, 0.581),
    ("AI: OLS (dipakai di dashboard)", 93.771, 20.696, 0.705),
    ("AI: Random Forest", 88.120, 19.543, 0.736),
    ("AI: Gradient Boosting", 86.365, 19.179, 0.748),
], columns=["model", "MAE", "MAPE (%)", "R2"]).set_index("model")


@st.cache_data(show_spinner="Menjalankan 5-fold cross-validation (sekitar 1-2 menit)...")
def hitung_kapabilitas(data):
    """Sama dengan notebook bagian 7.3: baseline non-AI vs model AI, 5-fold cross-validation."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import KFold

    def r2_(a_, p_):
        return 1 - ((a_ - p_) ** 2).sum() / ((a_ - a_.mean()) ** 2).sum()

    def rata_kelompok(a_, b_, kunci_):
        g = a_.groupby(kunci_, observed=True)["cangkir"].mean()
        p_ = pd.MultiIndex.from_frame(b_[kunci_]).map(g).to_numpy(dtype=float)
        return np.where(np.isnan(p_), a_["cangkir"].mean(), p_)

    fitur_kat = ["format", "segmen", "metode_pesan", "fasilitas", "biji", "kota"]
    X_ml = pd.get_dummies(data[["harga_ribu", "diskon", "pesaing"] + fitur_kat], columns=fitur_kat).astype(float)
    y_ml = data["cangkir"].values
    kelas_harga = [0, 14, 18, 22, 26, 99]
    baris = []
    for tr, te in KFold(5, shuffle=True, random_state=42).split(data):
        a_, b_ = data.iloc[tr].copy(), data.iloc[te].copy()
        a_["kelas_harga"], b_["kelas_harga"] = pd.cut(a_["harga_ribu"], kelas_harga), pd.cut(b_["harga_ribu"], kelas_harga)
        m_cv = smf.ols(f"log_cangkir ~ {FORMULA_X}", data=a_).fit()
        pred = {
            "Baseline: rata-rata keseluruhan": np.full(len(b_), a_["cangkir"].mean()),
            "Baseline: rata-rata kota x format": rata_kelompok(a_, b_, ["kota", "format"]),
            "Baseline: rata-rata format x kelas harga": rata_kelompok(a_, b_, ["format", "kelas_harga"]),
            "AI: OLS (dipakai di dashboard)": np.exp(m_cv.predict(b_)) * np.mean(np.exp(m_cv.resid)),
            "AI: Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42)
            .fit(X_ml.iloc[tr], y_ml[tr]).predict(X_ml.iloc[te]),
            "AI: Gradient Boosting": HistGradientBoostingRegressor(random_state=42)
            .fit(X_ml.iloc[tr], y_ml[tr]).predict(X_ml.iloc[te]),
        }
        aktual = b_["cangkir"].values
        for nama, p_ in pred.items():
            baris.append({"model": nama, "MAE": np.mean(np.abs(aktual - p_)),
                          "MAPE (%)": np.mean(np.abs(aktual - p_) / aktual) * 100, "R2": r2_(aktual, p_)})
    return pd.DataFrame(baris).groupby("model", sort=False).mean()


judul("5 · Seberapa andal prediksi ini? Model AI vs baseline non-AI",
      "Akurasi prediksi volume (cangkir/hari) diuji dengan 5-fold cross-validation: model dilatih pada 80% gerai "
      "dan diuji pada 20% gerai lain, diulang 5 kali. Baseline non-AI = aturan praktis memakai rata-rata gerai sejenis.")
if "kapabilitas_live" not in st.session_state:
    st.session_state["kapabilitas_live"] = None
kap = st.session_state["kapabilitas_live"] if st.session_state["kapabilitas_live"] is not None else HASIL_CV_NOTEBOOK

mae_ols = kap.loc["AI: OLS (dipakai di dashboard)", "MAE"]
mae_kf = kap.loc["Baseline: rata-rata kota x format", "MAE"]
mae_gb = kap.loc["AI: Gradient Boosting", "MAE"]
kol = st.columns(4)
kpi(kol[0], "Kesalahan model (MAE)", f"±{mae_ols:.0f} cangkir", f"MAPE {kap.loc['AI: OLS (dipakai di dashboard)', 'MAPE (%)']:.0f}% per hari")
kpi(kol[1], "R² model", f"{kap.loc['AI: OLS (dipakai di dashboard)', 'R2']:.2f}", "variasi volume yang dijelaskan")
kpi(kol[2], "Lebih akurat dari aturan praktis", f"{(1 - mae_ols / mae_kf) * 100:.0f}%", "vs rata-rata kota × format")
kpi(kol[3], "Selisih dengan model non-linear", f"{(1 - mae_gb / mae_ols) * 100:.0f}%", "Gradient Boosting vs OLS")
st.write("")

c1, c2 = st.columns([1.5, 1], gap="large")
with c1:
    urut = kap["MAE"].iloc[::-1]
    fig = go.Figure(go.Bar(
        x=urut.values, y=urut.index, orientation="h",
        marker_color=[PALET[1] if n == "AI: OLS (dipakai di dashboard)" else PALET[0] if n.startswith("AI") else NETRAL
                      for n in urut.index],
        text=[f"{v:.0f}" for v in urut.values], textposition="outside"))
    fig.update_layout(title="Rata-rata kesalahan prediksi (MAE, cangkir/hari) · makin kecil makin baik",
                      xaxis_range=[0, urut.max() * 1.15])
    grafik(fig, 380, legend=False)
with c2:
    st.write("")
    kartu("✅ Model memberi nilai tambah",
          f"<p>Aturan praktis \"lihat rata-rata gerai sejenis di kota yang sama\" meleset sekitar "
          f"<b>{mae_kf:.0f} cangkir/hari</b>. Model OLS meleset sekitar <span class='angka'>{mae_ols:.0f}</span>, "
          f"atau <b>{(1 - mae_ols / mae_kf) * 100:.0f}% lebih akurat</b>.</p>", POSITIF)
    kartu("🔍 Kenapa OLS, bukan model yang lebih rumit?",
          f"<p>Gradient Boosting hanya {(1 - mae_gb / mae_ols) * 100:.0f}% lebih akurat, tetapi tidak bisa menjelaskan "
          "alasannya. OLS dipilih karena pengaruh tiap aspek bisa dijelaskan (mis. +Rp1.000 harga ≈ −3,9% volume), "
          "dan itulah yang dipakai untuk penilaian aspek di bagian 2.</p>", PALET[1])
with st.expander("📋 Lihat tabel lengkap dan jalankan ulang perhitungan"):
    st.dataframe(kap.style.format({"MAE": "{:.1f}", "MAPE (%)": "{:.1f}", "R2": "{:.3f}"}), width="stretch")
    st.caption("Sumber: " + ("perhitungan langsung di dashboard." if st.session_state["kapabilitas_live"] is not None
                             else "hasil notebook bagian 7.3 (random_state = 42)."))
    if st.button("🔄 Hitung ulang langsung dari data (sekitar 1-2 menit)"):
        st.session_state["kapabilitas_live"] = hitung_kapabilitas(df_all)
        st.rerun()

st.info("ℹ️ Margin dan kanibalisasi diprediksi hampir sempurna (R² ≈ 1,00) karena di dataset keduanya dihitung dari "
        "format, biji, diskon, dan kepadatan pesaing. Dataset tampak diperkaya/disimulasikan, jadi gunakan hasil ini "
        "sebagai gambaran arah untuk membandingkan konsep, bukan angka pasti untuk keputusan investasi.")
