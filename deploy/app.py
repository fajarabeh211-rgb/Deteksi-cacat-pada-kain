"""
Aplikasi web deteksi cacat kain tenun (Streamlit)
Jalankan:  streamlit run app.py
Letakkan app.py satu folder dengan deteksi_cacat_kain.py dan folder dataset (carpet/)
(opsional: .streamlit/config.toml untuk tema warna)
"""
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from deteksi_cacat_kain import process_image

# Parameter tetap (tidak ditampilkan di antarmuka)
SIGMA = 14
D0 = 8
DEFAULT_THR = 5.1
EXT = (".png", ".jpg", ".jpeg", ".bmp")

NAMA_KATEGORI = {
    "color": "Cacat Warna (Color)", "cut": "Cacat Sobek (Cut)", "good": "Kain Normal (Good)",
    "hole": "Cacat Lubang (Hole)", "metal_contamination": "Kontaminasi Logam",
    "thread": "Cacat Benang (Thread)",
}

# Semua path relatif dihitung dari lokasi app.py, supaya tetap benar walau app.py berada di subfolder repositori
APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONTOH_DIR = os.path.join(APP_DIR, "contoh")
EVAL_DIR = os.path.join(APP_DIR, "hasil_eval")


def abs_root(root):
    return root if os.path.isabs(root) else os.path.join(APP_DIR, root)


# kompatibel dengan versi Streamlit lama maupun baru
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
FIT = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

st.set_page_config(page_title="Deteksi Cacat Kain Tenun", page_icon="🧵",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');
html, body, [class*="css"], .stApp { font-family:'Poppins',sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, #1b2a5e 0%, rgba(11,16,32,0) 60%), #0b1020; color:#e8ecf6; }
.block-container { padding-top:1.4rem; max-width:1240px; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#121933 0%,#0d1326 100%); border-right:1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] .block-container { padding-top:1rem; }
h1,h2,h3,h4 { font-family:'Poppins',sans-serif; letter-spacing:-.01em; }
.mono { font-family:'JetBrains Mono',monospace; }

/* --- sidebar brand & menu --- */
.brand { display:flex; gap:12px; align-items:center; margin-bottom:14px; }
.brand .logo { width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:1.4rem;
  background:linear-gradient(135deg,#2dd4bf,#8b5cf6); }
.brand .n { font-weight:700; color:#fff; font-size:1.05rem; line-height:1.2; }
.brand .s { font-size:.72rem; color:#9fb0d6; font-family:'JetBrains Mono',monospace; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { display:flex !important; flex-direction:row !important; gap:6px; background:#0b1122; padding:5px; border-radius:14px; border:1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div { flex:1; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] { width:100%; justify-content:center; padding:8px 4px; border-radius:10px; cursor:pointer; margin:0; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div { justify-content:center; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display:none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-size:.8rem; font-weight:500; color:#b6c0da; white-space:nowrap; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { background:rgba(45,212,191,.15); box-shadow:inset 0 0 0 1px rgba(45,212,191,.55); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color:#2dd4bf; font-weight:600; }
[data-testid="stSidebar"] .stButton>button { padding:.3rem .1rem; min-height:0; }
[data-testid="stSidebar"] .stButton button p { font-size:.7rem; white-space:nowrap; overflow:visible !important; text-overflow:clip !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background:#141b32; border:1px solid rgba(255,255,255,.07); border-radius:14px; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-weight:600; color:#fff; font-size:.92rem; }
.tip { font-size:.78rem; color:#b6c0da; background:rgba(255,255,255,.04); border-radius:12px; padding:10px 12px; line-height:1.65; }
.tip b { color:#fff; }
.lic { font-size:.8rem; color:#c9d2ea; line-height:1.65; }
.lic .box { background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:10px 12px; margin:8px 0; }
.lic a { color:#2dd4bf; text-decoration:none; }
.steps-s { font-size:.8rem; color:#c9d2ea; line-height:1.6; }
.steps-s b { color:#fff; }

/* --- hero --- */
.hero { position:relative; overflow:hidden; border-radius:22px; padding:34px 38px; margin-bottom:20px;
  background:linear-gradient(135deg,#1e2a5a 0%,#4c2a85 55%,#0f766e 100%); box-shadow:0 18px 40px rgba(0,0,0,.35); }
.hero::before { content:""; position:absolute; inset:0; opacity:.16;
  background-image:repeating-linear-gradient(0deg,rgba(255,255,255,.55) 0 2px,transparent 2px 14px),
                   repeating-linear-gradient(90deg,rgba(255,255,255,.55) 0 2px,transparent 2px 14px); }
.hero > * { position:relative; }
.hero h1 { margin:0 0 8px 0; font-size:2.1rem; font-weight:700; color:#fff; }
.hero p { margin:0; color:#d9e2ff; font-size:1rem; max-width:820px; line-height:1.65; }
.hero p b { color:#fff; }
.chips { margin-top:16px; display:flex; flex-wrap:wrap; gap:8px; }
.chip { padding:6px 14px; border-radius:999px; font-size:.78rem; font-weight:500; color:#fff; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); }

.sec { font-size:1.2rem; font-weight:600; margin:26px 0 12px; color:#fff; display:flex; align-items:center; gap:10px; }
.sec::after { content:""; flex:1; height:1px; background:linear-gradient(90deg,rgba(255,255,255,.18),transparent); }
.pill { font-family:'JetBrains Mono',monospace; font-size:.74rem; background:rgba(255,255,255,.08); border-radius:999px; padding:3px 12px; color:#c9d2ea; font-weight:500; }
.panel { background:#121a31; border:1px solid rgba(255,255,255,.07); border-radius:20px; padding:22px 24px; margin-bottom:18px; }
.ph { display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; gap:12px; flex-wrap:wrap; }
.ph .t { font-size:1.08rem; font-weight:700; color:#fff; }
.ph .sub { font-size:.8rem; color:#9fb0d6; }
.badge { padding:5px 14px; border-radius:999px; font-size:.78rem; font-weight:700; }
.badge.ok { color:#4ade80; background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.45); }
.badge.bad { color:#fb7185; background:rgba(244,63,94,.12); border:1px solid rgba(244,63,94,.45); }

.grid4 { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }
.step { background:#141b32; border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:16px 16px 18px; }
.step .no { width:32px; height:32px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-weight:700; color:#0b1020; background:linear-gradient(135deg,#2dd4bf,#8b5cf6); margin-bottom:10px; }
.step h4 { margin:0 0 5px; font-size:.95rem; color:#fff; }
.step p { margin:0; font-size:.82rem; color:#b6c0da; line-height:1.55; }
.step .tag { display:inline-block; margin-top:9px; font-size:.68rem; font-weight:600; color:#2dd4bf; background:rgba(45,212,191,.12); padding:3px 10px; border-radius:999px; }
.note { font-size:.82rem; color:#b6c0da; background:rgba(45,212,191,.07); border:1px solid rgba(45,212,191,.2); border-radius:12px; padding:10px 14px; margin-top:14px; }
.note b { color:#fff; }

.verdict { border-radius:18px; padding:20px 16px; text-align:center; }
.verdict.bad { background:linear-gradient(160deg,rgba(244,63,94,.22),rgba(244,63,94,.07)); border:1px solid rgba(244,63,94,.5); }
.verdict.ok { background:linear-gradient(160deg,rgba(34,197,94,.22),rgba(34,197,94,.07)); border:1px solid rgba(34,197,94,.5); }
.verdict .ico { font-size:1.9rem; line-height:1; }
.verdict .t { font-weight:700; font-size:1rem; margin-top:8px; color:#fff; }
.verdict .s { font-size:.78rem; color:#c9d2ea; margin-top:2px; }
.stats { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px; }
.stat { background:#141b32; border:1px solid rgba(255,255,255,.07); border-radius:14px; padding:11px 14px; }
.stat .k { font-size:.72rem; color:#9fb0d6; }
.stat .v { font-size:1.4rem; font-weight:700; color:#fff; }
.stat .v small { font-size:.7rem; font-weight:500; color:#9fb0d6; }
.stat .d { font-size:.72rem; color:#6ee7d4; margin-top:2px; }
.stat .df { font-size:.68rem; color:#8fa0c8; margin-top:6px; line-height:1.4; }
.kpi { display:grid; grid-template-columns:repeat(5,1fr); gap:14px; margin-bottom:18px; }
.kpi .stat { padding:16px 18px; border-radius:16px; }
.kpi .v { font-size:1.9rem; font-family:'JetBrains Mono',monospace; }
.g { color:#4ade80 !important; } .p { color:#a78bfa !important; } .r { color:#fb7185 !important; } .a { color:#fbbf24 !important; }

.cm { width:100%; border-collapse:separate; border-spacing:6px; }
.cm th { font-size:.78rem; color:#9fb0d6; font-weight:600; padding:6px; }
.cm td.lab { font-size:.82rem; color:#fff; font-weight:600; width:26%; }
.cm td.c { text-align:center; border-radius:12px; padding:14px 6px; }
.cm td.c .n { font-size:1.5rem; font-weight:700; font-family:'JetBrains Mono',monospace; }
.cm td.c .l { font-size:.7rem; opacity:.85; }
.cm .good { background:rgba(34,197,94,.14); color:#4ade80; } .cm .badc { background:rgba(244,63,94,.14); color:#fb7185; }
.cat { background:#141b32; border:1px solid rgba(255,255,255,.07); border-radius:14px; padding:12px 14px; }
.cat .top { display:flex; justify-content:space-between; font-weight:600; color:#fff; font-size:.88rem; }
.cat .bar { height:7px; border-radius:99px; background:rgba(255,255,255,.08); margin:8px 0 6px; overflow:hidden; }
.cat .bar > div { height:100%; border-radius:99px; }
.cat .bt { display:flex; justify-content:space-between; font-size:.72rem; color:#9fb0d6; font-family:'JetBrains Mono',monospace; }
.catgrid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:18px; }

[data-testid="stImage"] img { border-radius:14px; border:1px solid rgba(255,255,255,.08); }
[data-testid="stFileUploaderDropzone"] { background:#121a31; border:2px dashed rgba(45,212,191,.45); border-radius:18px; padding:26px; }
[data-testid="stExpander"] { border-radius:14px; }
.stButton>button, .stDownloadButton>button { border-radius:12px; border:1px solid rgba(45,212,191,.5); background:rgba(45,212,191,.1); color:#2dd4bf; font-weight:600; }
.stButton>button:hover, .stDownloadButton>button:hover { background:#2dd4bf; color:#0b1020; border-color:#2dd4bf; }
.foot { margin-top:34px; padding:16px 4px 6px; border-top:1px solid rgba(255,255,255,.08); font-size:.76rem; color:#8fa0c8; }
.foot a { color:#2dd4bf; text-decoration:none; }
@media (max-width:1000px){ .grid4,.kpi{grid-template-columns:1fr 1fr;} .two,.catgrid{grid-template-columns:1fr;} .hero h1{font-size:1.6rem;} }
</style>
"""


def html(s):
    st.markdown("\n".join(l.strip() for l in s.splitlines()), unsafe_allow_html=True)


html(CSS)


# ------------------------------------------------------------------ Util gambar
def to_u8(a):
    a = np.asarray(a, dtype=np.float32)
    a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
    return (a * 255).astype(np.uint8)


def heat(z):
    return cv2.cvtColor(cv2.applyColorMap(to_u8(np.clip(z, 0, 10)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def annotate(res):
    """Gambar bounding box + label 'Cacat #n (skor)' di atas kotak."""
    out = res["bgr"].copy()
    cnts, _ = cv2.findContours(res["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=lambda c: cv2.boundingRect(c)[1])
    for i, c in enumerate(cnts, 1):
        x, y, w, h = cv2.boundingRect(c)
        sc = float(res["z"][y:y + h, x:x + w].max())
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 4)
        txt = f"Cacat #{i} ({sc:.1f})"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        ty = y - 8 if y - th - 14 > 0 else y + th + 14
        cv2.rectangle(out, (x, ty - th - 8), (x + tw + 12, ty + 8), (20, 20, 20), -1)
        cv2.putText(out, txt, (x + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ Dataset
def test_dir(root):
    """Folder citra uji: <root>/test, atau folder contoh/ (sampel kecil) jika dataset lengkap tidak ada."""
    t = os.path.join(abs_root(root), "test")
    if os.path.isdir(t):
        return t
    if root == "carpet" and os.path.isdir(CONTOH_DIR):
        return CONTOH_DIR
    return None


def list_test_categories(root):
    t = test_dir(root)
    if not t:
        return []
    return sorted(d for d in os.listdir(t) if os.path.isdir(os.path.join(t, d)))


def cached_evals():
    """Daftar hasil evaluasi tersimpan: (ambang, jumlah citra, path)."""
    out = []
    if os.path.isdir(EVAL_DIR):
        for f in os.listdir(EVAL_DIR):
            m = re.match(r"app_eval_thr([0-9.]+)_n(\d+)\.csv$", f)
            if m:
                out.append((float(m.group(1)), int(m.group(2)), os.path.join(EVAL_DIR, f)))
    return out


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))


@st.cache_resource
def _eval_store():
    return {}


def run_evaluation(root, thr):
    cats = list_test_categories(root)
    jobs = [(c, f) for c in cats for f in list_images(os.path.join(test_dir(root), c))]
    bar = st.progress(0.0, text="Mengevaluasi dataset ...")
    rows = []
    for i, (c, f) in enumerate(jobs, 1):
        bgr = cv2.imread(os.path.join(test_dir(root), c, f))
        res = process_image(bgr, d0=D0, sigma=SIGMA, thr=thr)
        rows.append({"Kategori": c, "File": f, "Label Aktual": "GOOD" if c == "good" else "DEFECT",
                     "Prediksi Model": res["label"], "Skor Anomali": round(res["score"], 2)})
        bar.progress(i / len(jobs), text=f"Mengevaluasi {i}/{len(jobs)}: {c}/{f}")
    bar.empty()
    df = pd.DataFrame(rows)
    df["Status Keputusan"] = np.where(df["Label Aktual"] == df["Prediksi Model"], "Tepat", "Keliru")
    return df


# ------------------------------------------------------------------ Sidebar
st.session_state.setdefault("thr", DEFAULT_THR)
st.session_state.setdefault("sample", None)


def set_thr(v):
    st.session_state["thr"] = v


with st.sidebar:
    html('<div class="brand"><div class="logo">🧵</div><div><div class="n">Deteksi Cacat Kain</div>'
         '<div class="s">Contrast Stretching + FFT HP</div></div></div>')
    mode = st.radio("Menu", ["🔍 Inspeksi Citra", "📊 Evaluasi MVTec"], horizontal=True,
                    label_visibility="collapsed")

    with st.expander("⚙️ Pengaturan Deteksi", expanded=True):
        st.slider("Ambang deteksi (thr)", 3.0, 8.0, step=0.1, key="thr")
        html('<div style="font-size:.78rem;color:#9fb0d6;margin:2px 0 4px">Preset sensitivitas</div>')
        p1, p2, p3 = st.columns(3)
        p1.button("4.2", on_click=set_thr, args=(4.2,), key="p1", help="Sensitif", **FIT)
        p2.button("5.1", on_click=set_thr, args=(5.1,), key="p2", help="Standar", **FIT)
        p3.button("6.2", on_click=set_thr, args=(6.2,), key="p3", help="Toleran", **FIT)
        html('<div style="display:flex;justify-content:space-between;font-size:.68rem;color:#9fb0d6;margin:-6px 6px 8px">'
             '<span>Sensitif</span><span>Standar</span><span>Toleran</span></div>')
        html('<div class="tip">• Kain <b>good</b> keliru cacat → <b>naikkan</b> ambang.<br>'
             '• Cacat tipis terlewat → <b>turunkan</b> ambang.<br>• Nilai awal: <b>5.1</b></div>')

    with st.expander("📁 Dataset & Sampel", expanded=False):
        ds_root = st.text_input("Folder dataset (carpet)", value="carpet", key="ds_root")
        cats = list_test_categories(ds_root)
        if cats:
            c_sel = st.selectbox("Kategori", cats, format_func=lambda c: NAMA_KATEGORI.get(c, c), key="c_sel")
            files_sel = list_images(os.path.join(test_dir(ds_root), c_sel))
            f_sel = st.selectbox("File", files_sel, key="f_sel")
            if st.button("Uji sampel ini →", key="use_sample", **FIT):
                st.session_state["sample"] = os.path.join(test_dir(ds_root), c_sel, f_sel)
            if st.session_state["sample"] and st.button("Hapus sampel", key="clr_sample", **FIT):
                st.session_state["sample"] = None
        else:
            html('<div class="tip">Folder <b>carpet/test</b> tidak ditemukan. Jalankan aplikasi dari folder '
                 'proyek yang berisi <b>carpet</b>, atau isi path lengkapnya.</div>')

    with st.expander("🧩 Tahapan Pengolahan Citra"):
        html("""<div class="steps-s">
<b>1. Grayscale</b> — citra warna diubah ke skala abu-abu.<br>
<b>2. Contrast Stretching</b> — rentang intensitas dilebarkan (persentil 1–99). <i>Point Operation</i><br>
<b>3. Spektrum FFT</b> — citra diubah ke domain frekuensi.<br>
<b>4. Highpass + Notch</b> — frekuensi rendah dan puncak pola anyaman dibuang. <i>Transform Operation</i><br>
<b>5. Inverse FFT</b> — kembali ke citra; pola anyaman hilang, anomali tersisa.<br>
<b>6. Peta anomali</b> — energi lokal diubah menjadi z-score robust (MAD).<br>
<b>7. Threshold</b> — hysteresis threshold dan morfologi menghasilkan mask.<br>
<b>8. Hasil</b> — kotak hijau pada wilayah cacat.</div>""")

    with st.expander("📄 Lisensi & Sumber Dataset"):
        html("""<div class="lic">Dataset acuan: <b>MVTec Anomaly Detection (MVTec AD)</b><br>
Kategori: <b>carpet</b> (kain tenun)<br>Dirilis oleh <b>MVTec Software GmbH</b>, memuat 5.354 citra dari 15 kategori objek &amp; tekstur.
<div class="box"><b>Ketentuan lisensi:</b><br><span style="color:#2dd4bf;font-weight:600">CC BY-NC-SA 4.0</span><br>
<span style="font-size:.75rem">Non-komersial, atribusi wajib, share-alike.</span></div>
<b>Sitasi ilmiah:</b><br><i>P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for
Unsupervised Anomaly Detection," CVPR 2019; IJCV 129(4), 2021.</i><br><br>
<a href="https://www.mvtec.com/company/research/datasets/mvtec-ad" target="_blank">mvtec.com/company/research/datasets/mvtec-ad ↗</a></div>""")

thr = float(st.session_state["thr"])

# ------------------------------------------------------------------ Hero
html("""
<div class="hero"><h1>Deteksi Cacat Permukaan Kain Tenun</h1>
<p>Aplikasi pengolahan citra otomatis untuk menemukan cacat pada kain tenun dan menandai lokasinya.
Menggabungkan dua teknik peningkatan kualitas citra: <b>Contrast Stretching</b> (Point Operation) dan
<b>FFT Highpass &amp; Notch Filtering</b> (Transform Operation).</p>
<div class="chips"><span class="chip">Contrast Stretching</span><span class="chip">FFT Highpass &amp; Notch</span>
<span class="chip">Dataset MVTec AD (Carpet)</span><span class="chip">Robust Z-Score (MAD)</span></div></div>
""")


# ================================================================== TAB: INSPEKSI
def tab_inspeksi():
    files = st.file_uploader("Unggah citra kain tenun (PNG, JPG, BMP; boleh banyak sekaligus)",
                             type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    items = [(f.name, f.read()) for f in files]
    sp = st.session_state.get("sample")
    if sp and os.path.isfile(sp):
        parts = sp.replace("\\", "/").split("/")
        with open(sp, "rb") as fh:
            items.insert(0, (f"{parts[-2]}/{parts[-1]}", fh.read()))

    if not items:
        html("""
<div class="sec">Cara kerja</div>
<div class="grid4">
<div class="step"><div class="no">1</div><h4>Unggah citra</h4><p>Pilih foto permukaan kain, atau ambil sampel dari dataset lewat sidebar.</p><span class="tag">Input</span></div>
<div class="step"><div class="no">2</div><h4>Contrast Stretching</h4><p>Rentang intensitas dilebarkan agar cacat dan kain normal lebih terpisah.</p><span class="tag">Point Operation</span></div>
<div class="step"><div class="no">3</div><h4>FFT Highpass Filtering</h4><p>Frekuensi rendah dan pola anyaman yang berulang dibuang; yang tidak beraturan menonjol.</p><span class="tag">Transform Operation</span></div>
<div class="step"><div class="no">4</div><h4>Deteksi lokasi</h4><p>Peta anomali diberi ambang, lalu wilayah cacat ditandai kotak hijau.</p><span class="tag">Hasil</span></div>
</div>
<div class="note">ℹ️ Penjelasan tahapan dan lisensi dataset ada di <b>menu sidebar</b>. Hasil evaluasi pada seluruh dataset
tersedia di tab <b>Evaluasi MVTec</b>.</div>""")
        return

    rows = []
    html(f'<div class="sec">Hasil Inspeksi Citra <span class="pill">{len(items)} citra diproses</span></div>')
    for idx, (name, data) in enumerate(items):
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            st.error(f"{name}: file tidak bisa dibaca.")
            continue
        with st.spinner(f"Memproses {name} ..."):
            res = process_image(bgr, d0=D0, sigma=SIGMA, thr=thr)
        rows.append({"File": name, "Prediksi": res["label"], "Skor Max (Z)": round(res["score"], 2),
                     "Wilayah Cacat": res["n_regions"], "Ambang": thr})
        bad = res["label"] == "DEFECT"
        html(f'<div class="panel" style="margin-bottom:0;border-bottom-left-radius:0;border-bottom-right-radius:0;padding-bottom:6px">'
             f'<div class="ph"><div class="t">📄 {name}</div>'
             f'<span class="badge {"bad" if bad else "ok"}">{"CACAT TERDETEKSI" if bad else "KAIN BAIK"}</span></div></div>')
        c1, c2, c3 = st.columns([1, 1, 0.62], gap="medium")
        c1.image(rgb(res["bgr"]), caption="Citra Asli (Kain Tenun)", **FIT)
        ann = annotate(res)
        c2.image(rgb(ann), caption=f"Hasil Deteksi (Kotak Hijau) · {res['n_regions']} wilayah", **FIT)
        with c3:
            if bad:
                html('<div class="verdict bad"><div class="ico">⚠️</div><div class="t">CACAT TERDETEKSI</div>'
                     '<div class="s">Lokasi ditandai kotak hijau</div></div>')
            else:
                html('<div class="verdict ok"><div class="ico">✅</div><div class="t">KAIN BAIK (NORMAL)</div>'
                     '<div class="s">Tidak ada wilayah cacat</div></div>')
            html(f'<div class="stats"><div class="stat"><div class="k">Skor Anomali Max</div><div class="v">{res["score"]:.2f}</div></div>'
                 f'<div class="stat"><div class="k">Wilayah Cacat</div><div class="v">{res["n_regions"]}</div></div>'
                 f'<div class="stat" style="grid-column:span 2"><div class="k">Ambang Deteksi Aktif</div>'
                 f'<div class="v g">{thr:.1f} <small>atur di sidebar</small></div></div></div>')
            ok, png = cv2.imencode(".png", ann)
            st.download_button("⬇ Unduh Citra Hasil (PNG)", png.tobytes(),
                               file_name=f"deteksi_{os.path.splitext(os.path.basename(name))[0]}.png",
                               mime="image/png", key=f"dl_{idx}", **FIT)
        with st.expander("Tahapan Pengolahan Citra (Visualisasi 8 Langkah Nyata)"):
            r1 = st.columns(4)
            r1[0].image(to_u8(res["gray"]), caption="1. Grayscale", **FIT)
            r1[1].image(to_u8(res["stretched"]), caption="2. Contrast Stretching", **FIT)
            r1[2].image(to_u8(res["spectrum"]), caption="3. Spektrum FFT", **FIT)
            r1[3].image(to_u8(res["spectrum_hp"]), caption="4. Spektrum setelah Highpass + Notch", **FIT)
            r2 = st.columns(4)
            r2[0].image(to_u8(np.abs(res["hp"])), caption="5. Hasil filter (inverse FFT)", **FIT)
            r2[1].image(heat(res["z"]), caption="6. Peta anomali", **FIT)
            r2[2].image(res["mask"], caption="7. Mask threshold", **FIT)
            r2[3].image(rgb(ann), caption="8. Hasil akhir", **FIT)
        html('<div style="height:14px"></div>')

    if rows:
        df = pd.DataFrame(rows)
        n_def = int((df["Prediksi"] == "DEFECT").sum())
        html('<div class="panel"><div class="ph"><div><div class="t">Ringkasan Inspeksi Batch</div>'
             '<div class="sub">Daftar keputusan klasifikasi dan nilai anomali seluruh citra</div></div></div>'
             f'<div class="stats" style="grid-template-columns:repeat(3,1fr);margin-top:0">'
             f'<div class="stat"><div class="k">Total Citra Diinspeksi</div><div class="v">{len(df)}</div></div>'
             f'<div class="stat"><div class="k">Terdeteksi Cacat</div><div class="v r">{n_def}</div></div>'
             f'<div class="stat"><div class="k">Kain Baik (Normal)</div><div class="v g">{len(df) - n_def}</div></div></div></div>')
        st.dataframe(df, hide_index=True, **FIT)
        st.download_button("⬇ Unduh Ringkasan (CSV)", df.to_csv(index=False).encode(),
                           file_name="ringkasan_inspeksi.csv", mime="text/csv")


# ================================================================== TAB: EVALUASI
def tab_evaluasi():
    root = st.session_state.get("ds_root", "carpet")
    cats = list_test_categories(root)
    sample_mode = test_dir(root) == CONTOH_DIR
    cached = cached_evals()
    thr_e = thr
    df = None

    if cats and not sample_mode:
        # dataset lengkap tersedia: evaluasi otomatis, hasil disimpan
        n_img = sum(len(list_images(os.path.join(test_dir(root), c))) for c in cats)
        store = _eval_store()
        key = (abs_root(root), round(thr, 2), n_img)
        if key not in store:
            cache_file = os.path.join(EVAL_DIR, f"app_eval_thr{thr:.1f}_n{n_img}.csv")
            if os.path.isfile(cache_file):
                store[key] = pd.read_csv(cache_file)          # tampil instan
            else:
                store[key] = run_evaluation(root, thr)         # otomatis, sekali saja
                os.makedirs(EVAL_DIR, exist_ok=True)
                store[key].to_csv(cache_file, index=False)
        df = store[key]
    elif cached:
        # dataset tidak ada di server ini: tampilkan hasil evaluasi tersimpan
        thr_e, n_c, path = min(cached, key=lambda c: (abs(c[0] - thr), -c[1]))
        df = pd.read_csv(path)
        extra = "" if abs(thr_e - thr) < 1e-6 else f" Ambang di sidebar ({thr:.1f}) berbeda dengan hasil tersimpan."
        html(f'<div class="note">ℹ️ Menampilkan hasil evaluasi tersimpan (ambang <b>{thr_e:.1f}</b>, {n_c} citra uji). '
             f'Dataset lengkap tidak tersedia di server ini, sehingga evaluasi tidak dijalankan ulang.{extra}</div>')
    else:
        html(f'<div class="ph"><div><div class="t" style="font-size:1.3rem">📊 Tolok Ukur &amp; Evaluasi Dataset MVTec AD</div></div></div>')
        html('<div class="note">Hasil evaluasi belum tersedia. Jalankan aplikasi di komputer yang memiliki folder <b>carpet/test</b> '
             'sekali, lalu bawa berkas <b>hasil_eval/app_eval_*.csv</b> ke server.</div>')
        return

    cats = sorted(df["Kategori"].unique())
    html(f'<div class="ph"><div><div class="t" style="font-size:1.3rem">📊 Tolok Ukur &amp; Evaluasi Dataset MVTec AD</div>'
         f'<div class="sub">Hasil evaluasi pada citra uji kategori <i>carpet</i> dengan parameter ambang {thr_e:.1f}</div></div></div>')

    pos, neg = df[df["Label Aktual"] == "DEFECT"], df[df["Label Aktual"] == "GOOD"]
    tp = int((pos["Prediksi Model"] == "DEFECT").sum()); fn = len(pos) - tp
    tn = int((neg["Prediksi Model"] == "GOOD").sum()); fp = len(neg) - tn
    n = len(df)
    acc = (tp + tn) / max(n, 1) * 100
    rec = tp / max(len(pos), 1) * 100
    spec = tn / max(len(neg), 1) * 100
    prec = tp / max(tp + fp, 1) * 100
    f1 = 2 * prec * rec / max(prec + rec, 1e-9) / 100

    html(f"""<div class="kpi">
<div class="stat"><div class="k">Akurasi Total</div><div class="v">{acc:.1f}%</div><div class="d">{tp + tn} / {n} benar</div><div class="df">Seluruh keputusan yang tepat</div></div>
<div class="stat"><div class="k">Recall Cacat</div><div class="v g">{rec:.1f}%</div><div class="d">{tp} / {len(pos)} cacat terdeteksi</div><div class="df">Cacat yang berhasil ditemukan</div></div>
<div class="stat"><div class="k">Spesifisitas (Good)</div><div class="v g">{spec:.1f}%</div><div class="d">{tn} / {len(neg)} kain baik lolos</div><div class="df">Kain baik yang tidak salah ditandai</div></div>
<div class="stat"><div class="k">Presisi Deteksi</div><div class="v p">{prec:.1f}%</div><div class="d">F1-Score: {f1:.3f}</div><div class="df">Dari yang ditandai cacat, yang benar cacat</div></div>
<div class="stat"><div class="k">Total Sampel Uji</div><div class="v">{n}</div><div class="d">{len(cats)} kategori MVTec</div><div class="df">Citra uji kategori carpet</div></div></div>""")

    # confusion matrix + per kategori
    cm = f"""<div class="panel"><div class="t" style="font-weight:700;color:#fff">Confusion Matrix (Baris = Aktual, Kolom = Prediksi)</div>
<div class="sub" style="color:#9fb0d6;font-size:.8rem;margin-bottom:8px">Perbandingan keputusan model dengan label kebenaran dasar</div>
<table class="cm"><tr><th>Aktual \\ Prediksi</th><th class="g">Pred: GOOD</th><th class="r">Pred: DEFECT</th></tr>
<tr><td class="lab">Aktual: GOOD ({len(neg)})</td>
<td class="c good"><div class="n">{tn}</div><div class="l">True Negative ({spec:.1f}%)</div></td>
<td class="c badc"><div class="n">{fp}</div><div class="l">False Alarm</div></td></tr>
<tr><td class="lab">Aktual: DEFECT ({len(pos)})</td>
<td class="c badc"><div class="n">{fn}</div><div class="l">Terlewat (Miss)</div></td>
<td class="c good"><div class="n">{tp}</div><div class="l">True Positive ({rec:.1f}%)</div></td></tr></table>
<div class="note">• Ambang <b>{thr_e:.1f}</b> mendeteksi <b>{tp} dari {len(pos)}</b> cacat ({rec:.1f}%) dengan
<b>{fp} false alarm</b> dari {len(neg)} kain baik.</div></div>"""

    bars = ""
    for c in cats:
        d = df[df["Kategori"] == c]
        ok = int((d["Status Keputusan"] == "Tepat").sum()); tot = len(d)
        pct = ok / max(tot, 1) * 100
        color = "#2dd4bf" if pct >= 90 else ("#8b5cf6" if pct >= 75 else "#f59e0b")
        bars += (f'<div class="cat"><div class="top"><span>{NAMA_KATEGORI.get(c, c)}</span><span class="mono">{pct:.1f}%</span></div>'
                 f'<div class="bar"><div style="width:{pct:.1f}%;background:{color}"></div></div>'
                 f'<div class="bt"><span>{ok}/{tot} benar</span><span>skor {d["Skor Anomali"].mean():.2f}</span></div></div>')
    percat = (f'<div class="panel"><div class="t" style="font-weight:700;color:#fff">Performa Deteksi Per Kategori</div>'
              f'<div class="sub" style="color:#9fb0d6;font-size:.8rem;margin-bottom:10px">Akurasi algoritma pada masing-masing jenis kategori</div>'
              f'<div class="catgrid">{bars}</div></div>')
    html(f'<div class="two">{cm}{percat}</div>')

    # ringkasan temuan (otomatis dari angka)
    stats_cat = []
    for c in cats:
        d = df[df["Kategori"] == c]
        stats_cat.append((c, (d["Status Keputusan"] == "Tepat").mean() * 100, len(d)))
    defect_cats = [x for x in stats_cat if x[0] != "good"]
    best = [x for x in defect_cats if x[1] >= max(y[1] for y in defect_cats) - 1e-9]
    worst = min(defect_cats, key=lambda x: x[1]) if defect_cats else None
    CATATAN = {
        "metal_contamination": "benda logam kecil dan tipis sehingga energinya lemah dibanding pola anyaman",
        "thread": "benang yang menyatu dengan anyaman, kontrasnya rendah di beberapa citra",
        "color": "perubahan warna yang halus, hampir tidak mengubah tekstur",
        "cut": "robekan yang kecil dan sulit dibedakan dari variasi anyaman",
        "hole": "lubang menghancurkan pola anyaman sehingga paling mudah terlihat di domain frekuensi",
    }
    nama = lambda c: NAMA_KATEGORI.get(c, c)
    poin = []
    if best:
        poin.append(f"<b>Terbaik:</b> {', '.join(nama(x[0]) for x in best)} ({best[0][1]:.1f}%). "
                    f"{CATATAN.get(best[0][0], '') + '.' if len(best) == 1 else ''}")
    if worst and (not best or worst[0] != best[0][0]):
        poin.append(f"<b>Terlemah:</b> {nama(worst[0])} ({worst[1]:.1f}%). Kemungkinan penyebab: "
                    f"{CATATAN.get(worst[0], 'cacat sulit dibedakan dari tekstur normal')}.")
    poin.append(f"<b>Kain baik:</b> {tn} dari {len(neg)} lolos, hanya {fp} false alarm. Sistem jarang salah menuduh kain normal.")
    poin.append("<b>Trade-off ambang:</b> menaikkan ambang mengurangi false alarm tetapi lebih banyak cacat terlewat; "
                "menurunkannya menemukan lebih banyak cacat tetapi false alarm bertambah.")
    html('<div class="panel"><div class="t" style="font-weight:700;color:#fff;margin-bottom:8px">💡 Ringkasan Temuan</div>'
         '<div class="lic" style="font-size:.88rem;line-height:1.8">' + "<br>".join("• " + p for p in poin) + '</div></div>')

    # tabel lengkap
    html(f'<div class="sec">Data Evaluasi Lengkap ({n} Citra)</div>')
    f1c, f2c, f3c = st.columns([1.2, 1, 1.4])
    cat_f = f1c.selectbox("Kategori", ["Semua Kategori"] + cats,
                          format_func=lambda c: c if c == "Semua Kategori" else NAMA_KATEGORI.get(c, c))
    st_f = f2c.selectbox("Status", ["Semua Status", "Tepat", "Keliru"])
    q = f3c.text_input("Cari file / kategori", placeholder="mis. 011 atau thread")
    v = df.copy()
    if cat_f != "Semua Kategori":
        v = v[v["Kategori"] == cat_f]
    if st_f != "Semua Status":
        v = v[v["Status Keputusan"] == st_f]
    if q:
        v = v[v["File"].str.contains(q, case=False) | v["Kategori"].str.contains(q, case=False)]
    st.caption(f"Menampilkan {len(v)} dari {n} citra uji")

    def warna(x):
        return {"DEFECT": "color:#fb7185;font-weight:700", "GOOD": "color:#4ade80;font-weight:700",
                "Tepat": "color:#4ade80;font-weight:600", "Keliru": "color:#fb7185;font-weight:600"}.get(x, "")
    sty = v.style.format({"Skor Anomali": "{:.2f}"})
    sty = (sty.map if hasattr(sty, "map") else sty.applymap)(
        warna, subset=["Label Aktual", "Prediksi Model", "Status Keputusan"])
    st.dataframe(sty, hide_index=True, height=420, **FIT)
    st.download_button("⬇ Unduh Evaluasi (CSV)", df.to_csv(index=False).encode(),
                       file_name="evaluasi_dataset.csv", mime="text/csv")


if mode.startswith("🔍"):
    tab_inspeksi()
else:
    tab_evaluasi()

html('<div class="foot">Dataset: <a href="https://www.mvtec.com/company/research/datasets/mvtec-ad" target="_blank">MVTec AD</a> '
     '© MVTec Software GmbH (CC BY-NC-SA 4.0) · Bergmann et al., CVPR 2019 &amp; IJCV 2021</div>')
