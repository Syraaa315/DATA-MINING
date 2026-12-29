"""
SKILLPATH - app.py
Langkah 2: aplikasi web Streamlit.

Cara menjalankan (dari folder SKILLPATH, setelah train_model.py):
    streamlit run app.py
"""
from pathlib import Path
import time
import joblib
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
MODEL_FILE = FOLDER / "skillpath_model.pkl"

st.set_page_config(page_title="SkillPath - Career Prediction", page_icon="📈", layout="centered")

# =================================================================
# 1. TAMPILAN (CSS): biru-putih, aksen cyan, card membulat
# =================================================================
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.stApp {background: linear-gradient(180deg, #f4f8ff 0%, #ffffff 60%);}
.block-container {padding-top: 1.2rem; max-width: 900px;}
h1, h2, h3, p, li, label {color: #0b2a5b;}
.logo {font-size: 1.5rem; font-weight: 800; color: #0b2a5b;}
.logo span {color: #1e5bd8;}
.card {background: #ffffff; border: 1px solid #e3ecfb; border-radius: 18px;
       padding: 1.3rem 1.5rem; box-shadow: 0 4px 18px rgba(30,91,216,.07); margin-bottom: 1rem;}
.hero-title {font-size: 3.2rem !important; font-weight: 800; color: #0b2a5b; line-height: 1.05; margin: 0;}
.hero-sub {font-size: 1.7rem !important; font-weight: 700; color: #0b2a5b; margin: .2rem 0 .8rem;}
.tag {display: inline-block; background: #e7f1fb; color: #1e5bd8; border-radius: 99px;
      padding: .15rem .7rem; margin-right: .3rem; font-size: .85rem;}
.main-result {background: linear-gradient(135deg, #e7f1fb, #dff7fb); border-radius: 18px;
              padding: 1.4rem 1.6rem; border: 1px solid #cfe2fa;}
.main-result .career {font-size: 2rem; font-weight: 800; color: #1e5bd8; margin: 0;}
.main-result .prob {font-size: 1.3rem; font-weight: 700; color: #0b2a5b;}
.bar-bg {background: #e3ecfb; border-radius: 99px; height: 10px; width: 100%;}
.bar {background: linear-gradient(90deg, #1e5bd8, #22c3d6); border-radius: 99px; height: 10px;}
.note {background: #fff8e6; border-left: 4px solid #f5a524; border-radius: 10px;
       padding: .8rem 1rem; font-size: .9rem; color: #5a4300;}
.dots {display: flex; justify-content: center; gap: .5rem; margin: 1rem 0;}
.dots div {width: 14px; height: 14px; border-radius: 50%; background: #1e5bd8;
           animation: blink 1.2s infinite ease-in-out;}
.dots div:nth-child(2) {animation-delay: .2s;} .dots div:nth-child(3) {animation-delay: .4s;}
@keyframes blink {0%, 80%, 100% {opacity: .25;} 40% {opacity: 1;}}
.stButton > button {border-radius: 99px; font-weight: 600;}
.st-key-nav [data-testid="stHorizontalBlock"] {flex-wrap: nowrap; gap: .4rem; align-items: center;}
.st-key-nav [data-testid="stColumn"] {min-width: 0 !important;}
.st-key-nav button {padding: .2rem .4rem; font-size: .85rem;}
@media (max-width: 640px) {
  .logo {font-size: 1.05rem;}
  .st-key-nav button {font-size: .7rem; padding: .1rem .2rem; min-height: 2rem;}
  .hero-title {font-size: 2.4rem !important;}
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {background: #1e5bd8; border: none; color: #fff !important;}
.stButton > button[kind="primary"] p, .stFormSubmitButton > button p {color: #fff !important;}
.stButton > button[kind="primary"]:hover {background: #1747ad;}
</style>
""", unsafe_allow_html=True)

# =================================================================
# 2. DATA KARIER (untuk halaman Detail)
# =================================================================
KARIER = {
    "Data Scientist": {
        "icon": "📊",
        "deskripsi": "Mengolah dan menganalisis data dalam jumlah besar untuk menemukan pola, membuat model prediksi, dan membantu pengambilan keputusan.",
        "skill": ["Python", "SQL", "Data Analysis", "Machine Learning", "Statistika"],
        "profesi": "Data Scientist, Data Analyst, Machine Learning Analyst",
        "bidang": "E-commerce, perbankan, kesehatan, riset, dan perusahaan teknologi.",
    },
    "AI Engineer": {
        "icon": "🤖",
        "deskripsi": "Merancang, melatih, dan menerapkan sistem kecerdasan buatan seperti model machine learning, computer vision, dan pemrosesan bahasa.",
        "skill": ["Python", "Machine Learning", "Deep Learning", "Cloud Computing"],
        "profesi": "AI Engineer, Machine Learning Engineer, NLP Engineer",
        "bidang": "Startup AI, otomasi industri, layanan digital, dan riset teknologi.",
    },
    "Cybersecurity Expert": {
        "icon": "🛡️",
        "deskripsi": "Melindungi sistem, jaringan, dan data dari serangan siber melalui pengamanan, pemantauan, dan penanganan insiden.",
        "skill": ["Cybersecurity", "Jaringan Komputer", "Python", "Linux"],
        "profesi": "Security Analyst, Penetration Tester, SOC Analyst",
        "bidang": "Perbankan, pemerintahan, telekomunikasi, dan konsultan keamanan.",
    },
    "Cloud Architect": {
        "icon": "☁️",
        "deskripsi": "Merancang dan mengelola infrastruktur cloud agar aplikasi berjalan aman, cepat, dan mudah dikembangkan.",
        "skill": ["Cloud Computing", "Jaringan", "Linux", "DevOps", "Keamanan"],
        "profesi": "Cloud Architect, Cloud Engineer, DevOps Engineer",
        "bidang": "Penyedia layanan cloud, perusahaan teknologi, dan transformasi digital.",
    },
    "Software Developer": {
        "icon": "💻",
        "deskripsi": "Membuat, menguji, dan memelihara aplikasi atau perangkat lunak untuk web, mobile, maupun desktop.",
        "skill": ["Java", "Python", "SQL", "Pemrograman Web", "Git"],
        "profesi": "Software Engineer, Web Developer, Mobile Developer",
        "bidang": "Software house, startup, perusahaan teknologi, dan instansi.",
    },
    "Business Analyst": {
        "icon": "📈",
        "deskripsi": "Menjembatani kebutuhan bisnis dan tim teknologi dengan menganalisis proses, data, dan kebutuhan sistem.",
        "skill": ["Data Analysis", "SQL", "Komunikasi", "Pemodelan Proses Bisnis"],
        "profesi": "Business Analyst, System Analyst, Product Analyst",
        "bidang": "Konsultan, perbankan, ritel, dan perusahaan berbasis data.",
    },
}

# =================================================================
# 3. MODEL: dimuat sekali saja (tidak training ulang)
# =================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


if not MODEL_FILE.exists():
    st.error("File skillpath_model.pkl belum ada. Jalankan dulu:  python train_model.py")
    st.stop()

paket = load_model()
model, SKILLS, KOLOM, LEVEL_MAP = paket["model"], paket["skills"], paket["kolom"], paket["level_map"]


def prediksi_top3(skills_dipilih, level):
    """Preprocessing input (aturan sama dengan training) -> predict -> predict_proba -> Top 3."""
    baris = [1 if s in skills_dipilih else 0 for s in SKILLS] + [LEVEL_MAP[level.lower()]]
    X = pd.DataFrame([baris], columns=KOLOM)
    utama = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    urut = sorted(zip(model.classes_, proba), key=lambda t: t[1], reverse=True)
    return utama, urut[:3]


# =================================================================
# 4. NAVIGASI (pakai session_state)
# =================================================================
if "page" not in st.session_state:
    st.session_state.page = "home"


def go(page):
    st.session_state.page = page


nav = st.container(key="nav")
nav_logo, nav1, nav2, nav3 = nav.columns([2.2, 1.2, 1.2, 1.2])
nav_logo.markdown('<div class="logo">📈 Skill<span>Path</span></div>', unsafe_allow_html=True)
nav1.button("Home", on_click=go, args=("home",), width="stretch")
nav2.button("Prediksi", on_click=go, args=("assessment",), width="stretch")
nav3.button("Tentang", on_click=go, args=("about",), width="stretch")
st.divider()

page = st.session_state.page

# =================================================================
# 5. HALAMAN
# =================================================================
# ---------- HOME ----------
if page == "home":
    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.markdown('<div class="hero-title">SkillPath</div><div class="hero-sub">Career Prediction System</div>',
                    unsafe_allow_html=True)
        st.subheader("Temukan Potensi Karier Terbaikmu")
        st.write("Kenali kemampuan teknismu dan temukan kategori karier yang sesuai "
                 "berdasarkan analisis Machine Learning (Random Forest Classifier).")
        st.button("Mulai Prediksi →", type="primary", on_click=go, args=("assessment",))
        st.markdown('<span class="tag">AI</span><span class="tag">Skills</span><span class="tag">Career</span>',
                    unsafe_allow_html=True)
    with kanan:
        # Ilustrasi sederhana: laptop dengan grafik batang (SVG)
        st.markdown("""
        <svg viewBox="0 0 240 200" width="100%">
          <circle cx="125" cy="95" r="90" fill="#e7f1fb"/>
          <rect x="45" y="45" width="150" height="95" rx="8" fill="#1e5bd8"/>
          <rect x="53" y="53" width="134" height="79" rx="4" fill="#ffffff"/>
          <rect x="75" y="100" width="16" height="25" rx="2" fill="#22c3d6"/>
          <rect x="99" y="85" width="16" height="40" rx="2" fill="#1e5bd8"/>
          <rect x="123" y="72" width="16" height="53" rx="2" fill="#22c3d6"/>
          <rect x="147" y="60" width="16" height="65" rx="2" fill="#1e5bd8"/>
          <path d="M30 140 H210 L198 156 H42 Z" fill="#0b2a5b"/>
        </svg>""", unsafe_allow_html=True)

# ---------- SKILL ASSESSMENT + LOADING ----------
elif page == "assessment":
    layar = st.empty()          # satu "slot" layar: nanti diganti animasi loading
    with layar.container():
        st.title("📋 Skill Assessment")
        st.write("Masukkan informasi kemampuan teknismu untuk mendapatkan prediksi karier.")

        with st.form("form_assessment"):
            nama = st.text_input("1. Nama", value=st.session_state.get("nama", ""), placeholder="Nama Anda")

            st.markdown("**2. Technical Skills** (boleh pilih lebih dari satu)")
            kol = st.columns(2)
            dipilih = []
            for i, skill in enumerate(SKILLS):      # pilihan skill diambil dari dataset
                if kol[i % 2].checkbox(skill, key=f"cb_{skill}"):
                    dipilih.append(skill)

            level = st.radio("3. Level Kemampuan", ["Rendah", "Sedang", "Tinggi"], index=None, horizontal=True)
            kirim = st.form_submit_button("Proses Prediksi →", type="primary")

        # VALIDASI INPUT
        error = []
        if kirim:
            if not nama.strip():
                error.append("Nama wajib diisi.")
            if not dipilih:
                error.append("Pilih minimal satu Technical Skill.")
            if level is None:
                error.append("Pilih Level Kemampuan.")
            for e in error:
                st.warning(e)

    if kirim and not error:
        # LOADING: ganti form dengan animasi, lalu jalankan model
        layar.markdown("""
        <div class="card" style="text-align:center;">
            <div style="font-size:4rem;">🧠</div>
            <h2>Sedang Menganalisis</h2>
            <p>Sistem sedang memproses profil keterampilan teknismu menggunakan algoritma Random Forest.</p>
            <div class="dots"><div></div><div></div><div></div></div>
            <p style="color:#5b6b85;">Mohon tunggu sebentar.</p>
        </div>""", unsafe_allow_html=True)
        utama, top3 = prediksi_top3(dipilih, level)
        time.sleep(1.5)  # supaya animasi loading terlihat
        st.session_state.update(nama=nama.strip(), skills=dipilih, level=level,
                                utama=utama, top3=top3, page="result")
        st.rerun()

# ---------- HASIL PREDIKSI ----------
elif page == "result":
    if "top3" not in st.session_state:
        go("assessment")
        st.rerun()
    top3 = st.session_state.top3
    karier1, prob1 = top3[0]

    st.title("🏆 Hasil Prediksi")
    st.write(f"### Halo, {st.session_state.nama}!")
    st.write("Berdasarkan pola pada dataset, kategori karier yang paling sesuai untukmu adalah:")

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.markdown(f"""
        <div class="main-result">
            <div style="font-size:2.5rem;">🎯</div>
            <p class="career">{karier1}</p>
            <p class="prob">Probabilitas model: {prob1*100:.0f}%</p>
            <div class="bar-bg"><div class="bar" style="width:{prob1*100:.0f}%"></div></div>
        </div>""", unsafe_allow_html=True)
    with kanan:
        html = '<div class="card"><b>Alternatif kategori karier:</b><br><br>'
        for i, (k, p) in enumerate(top3[1:], start=2):
            html += (f'{i}. {k} — <b>{p*100:.0f}%</b>'
                     f'<div class="bar-bg" style="margin:.3rem 0 .9rem;"><div class="bar" style="width:{p*100:.0f}%"></div></div>')
        st.markdown(html + "</div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><b>Profil input:</b><ul>'
                + "".join(f"<li>{s}</li>" for s in st.session_state.skills)
                + f"<li>Level: {st.session_state.level}</li></ul></div>", unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    if b1.button("Lihat Detail Kategori →", type="primary", width="stretch"):
        st.session_state.detail = karier1
        go("detail")
        st.rerun()
    if b2.button("Coba Lagi", width="stretch"):
        for k in ["nama", "skills", "level", "top3", "utama"] + [f"cb_{s}" for s in SKILLS]:
            st.session_state.pop(k, None)
        go("assessment")
        st.rerun()

    st.markdown(f"""<div class="note"><b>Catatan:</b> Hasil ini adalah prediksi berdasarkan pola dataset,
    bukan jaminan kecocokan karier. Pada pengujian, akurasi model hanya
    {paket['akurasi_test']*100:.0f}% (tebakan acak untuk 6 kategori sekitar 17%), karena hubungan antara skill
    dan label karier di dataset sangat lemah. Angka probabilitas di atas berasal langsung dari model
    dan cenderung terlalu tinggi, jadi gunakan hanya sebagai bahan pertimbangan.</div>""",
                unsafe_allow_html=True)

# ---------- DETAIL KARIER ----------
elif page == "detail":
    pilihan = list(KARIER)
    awal = st.session_state.get("detail", pilihan[0])
    nama_karier = st.selectbox("Pilih kategori karier", pilihan, index=pilihan.index(awal))
    info = KARIER[nama_karier]

    kiri, kanan = st.columns([1, 3])
    kiri.markdown(f'<div style="font-size:6rem;text-align:center;">{info["icon"]}</div>', unsafe_allow_html=True)
    with kanan:
        st.title(nama_karier)
        st.markdown(f"**Profil Pekerjaan**  \n{info['deskripsi']}")
        st.markdown(f"**Contoh Pekerjaan**  \n{info['profesi']}")
        st.markdown(f"**Bidang Pekerjaan**  \n{info['bidang']}")
        st.markdown("**Keterampilan Relevan**  \n" + "  \n".join(f"✅ {s}" for s in info["skill"]))

    if "top3" in st.session_state:
        st.button("← Kembali ke Hasil", on_click=go, args=("result",))

# ---------- TENTANG ----------
elif page == "about":
    st.title("ℹ️ Tentang Kami")
    tabel = pd.DataFrame(paket["tabel"])
    st.markdown(f"""
**Apa itu SkillPath?**  
SkillPath adalah aplikasi berbasis Machine Learning yang memprediksi kategori karier
berdasarkan Technical Skills dan tingkat kemampuan pengguna.

**Tujuan**  
Membantu mahasiswa mengenali kemungkinan kategori karier berdasarkan keterampilan teknis yang dimiliki.

**Metode Machine Learning**
- Pendekatan: Supervised Learning
- Algoritma: **Random Forest Classifier** (300 pohon keputusan, kedalaman maksimum 10)
- Fitur input: {len(SKILLS)} Technical Skills ({', '.join(SKILLS)}) dan Level (Rendah / Sedang / Tinggi)
- Output: 6 kategori karier ({', '.join(KARIER)})

**Proses Machine Learning**
1. Data cleaning: hapus kolom kosong, buang Career Interest (sama dengan label, mencegah data leakage), rapikan teks.
2. Encoding: Multi-Hot untuk skill (1/0) dan Ordinal untuk Level (1/2/3).
3. Split data 80:20 stratified (400 training, 100 testing).
4. Membandingkan 5 algoritma dengan 5-fold cross-validation.
5. Model disimpan, lalu dipakai aplikasi untuk `predict()` dan `predict_proba()` (Top 3).
""")
    st.markdown("**Hasil pengujian model (data testing)**")
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.caption("Semua angka berasal dari eksperimen nyata. Akurasi rendah menunjukkan bahwa pada dataset ini "
               "skill dan level hampir tidak berhubungan dengan label karier.")
