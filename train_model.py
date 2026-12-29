"""
SKILLPATH - train_model.py
Langkah 1: bersihkan data, ubah jadi angka, uji 5 algoritma, simpan model.

Cara menjalankan (dari folder SKILLPATH):
    python train_model.py
Hasil: file skillpath_model.pkl di folder yang sama.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

FOLDER = Path(__file__).parent            # folder tempat file ini berada
DATASET = FOLDER / "dataset.xlsx"         # dataset harus ada di folder yang sama
LEVEL_MAP = {"rendah": 1, "sedang": 2, "tinggi": 3}

# ---------------------------------------------------------------
# 1. BACA DATA
# ---------------------------------------------------------------
if not DATASET.exists():
    raise SystemExit(f"File {DATASET} tidak ditemukan. Taruh dataset.xlsx di folder yang sama dengan train_model.py")

df = pd.read_excel(DATASET)
df.columns = df.columns.str.strip()
print("Data mentah:", df.shape[0], "baris,", df.shape[1], "kolom")

# ---------------------------------------------------------------
# 2. CLEANING
# ---------------------------------------------------------------
# Column1 berisi tingkat kemampuan -> ganti nama jadi LEVEL
df = df.rename(columns={"Column1": "LEVEL"})

# Cek leakage: Career Interest sama dengan OUTPUT? -> jangan dipakai
sama = (df["OUTPUT"].str.strip() == df["Career Interest"].str.strip()).sum()
print(f"Career Interest sama dengan OUTPUT di {sama} baris -> dibuang (data leakage)")

# Ambil kolom yang dipakai saja (Name hanya identitas, tidak jadi fitur)
df = df[["Technical Skills", "LEVEL", "OUTPUT"]].dropna()

# Rapikan teks: hapus spasi, huruf kecil untuk LEVEL, medium -> sedang
df["LEVEL"] = df["LEVEL"].str.strip().str.lower().replace({"medium": "sedang"})
df["OUTPUT"] = df["OUTPUT"].str.strip()
df["Technical Skills"] = df["Technical Skills"].apply(
    lambda teks: [s.strip() for s in teks.split(",") if s.strip()])
print("Data bersih:", len(df), "baris")

# ---------------------------------------------------------------
# 3. ENCODING
#    Multi-Hot  : 1 kolom per skill, isi 1 kalau punya, 0 kalau tidak
#    Ordinal    : LEVEL rendah=1, sedang=2, tinggi=3
# ---------------------------------------------------------------
SKILLS = sorted({s for daftar in df["Technical Skills"] for s in daftar})
print("Daftar skill:", SKILLS)


def ubah_ke_angka(daftar_skill, level):
    """Dipakai saat training DAN di app.py supaya aturannya sama."""
    baris = [1 if s in daftar_skill else 0 for s in SKILLS]
    baris.append(LEVEL_MAP[level])
    return baris


KOLOM = SKILLS + ["LEVEL"]
X = pd.DataFrame([ubah_ke_angka(s, l) for s, l in zip(df["Technical Skills"], df["LEVEL"])], columns=KOLOM)
y = pd.Series(df["OUTPUT"].tolist(), dtype=object)   # label karier

# ---------------------------------------------------------------
# 4. SPLIT 80:20 (stratified: proporsi tiap karier tetap sama)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Training:", len(X_train), "| Testing:", len(X_test))

# ---------------------------------------------------------------
# 5. BANDINGKAN 5 ALGORITMA
# ---------------------------------------------------------------
models = {
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

hasil = []
for nama, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()   # 5-fold CV di data training
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    hasil.append({
        "Model": nama,
        "CV 5-fold": round(cv, 3),
        "Akurasi Train": round(accuracy_score(y_train, model.predict(X_train)), 3),
        "Akurasi Test": round(accuracy_score(y_test, pred), 3),
        "F1 Macro": round(f1_score(y_test, pred, average="macro"), 3),
    })

tabel = pd.DataFrame(hasil)
print("\n=== PERBANDINGAN MODEL ===")
print(tabel.to_string(index=False))
print("Tebakan acak untuk 6 kelas kira-kira = 0.167")

# ---------------------------------------------------------------
# 6. EVALUASI DETAIL RANDOM FOREST (model utama)
# ---------------------------------------------------------------
rf = models["Random Forest"]
pred_rf = rf.predict(X_test)
print("\n=== RANDOM FOREST: laporan per kelas ===")
print(classification_report(y_test, pred_rf, zero_division=0))
print("Confusion matrix (baris = asli, kolom = prediksi):")
print(pd.DataFrame(confusion_matrix(y_test, pred_rf, labels=rf.classes_),
                   index=rf.classes_, columns=rf.classes_).to_string())

# ---------------------------------------------------------------
# 7. SIMPAN MODEL (semua dalam 1 file)
# ---------------------------------------------------------------
paket = {
    "model": rf,
    "skills": SKILLS,
    "kolom": KOLOM,
    "level_map": LEVEL_MAP,
    "akurasi_test": float(accuracy_score(y_test, pred_rf)),
    "f1_test": float(f1_score(y_test, pred_rf, average="macro")),
    "tabel": hasil,
}
joblib.dump(paket, FOLDER / "skillpath_model.pkl")
print("\nModel tersimpan: skillpath_model.pkl")
print("SELESAI. Sekarang jalankan:  streamlit run app.py")
