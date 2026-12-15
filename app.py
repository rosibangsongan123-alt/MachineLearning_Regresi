"""Aplikasi Streamlit - Prediksi Harga Rumah dengan Regresi Linear Berganda.
Mengikuti alur notebook: split 75/25, random_state=0, LinearRegression, MAE/MSE/RMSE/R2.
Jalankan: streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠", layout="wide")

FITUR = ["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"]
TARGET = "harga_juta"
LABEL = {
    "luas_m2": "Luas rumah (m²)",
    "kamar": "Jumlah kamar",
    "kamar_mandi": "Jumlah kamar mandi",
    "usia_rumah": "Usia rumah (tahun)",
    "jarak_kota_km": "Jarak dari pusat kota (km)",
    "harga_juta": "Harga (juta Rp)",
}


def rupiah(juta: float) -> str:
    """Format angka juta rupiah menjadi teks yang mudah dibaca."""
    if juta >= 1000:
        return f"Rp {juta / 1000:,.2f} miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {juta:,.0f} juta".replace(",", ".")


@st.cache_data
def muat_data(sumber) -> pd.DataFrame:
    return pd.read_excel(sumber, sheet_name=0)


@st.cache_resource
def latih_model(df: pd.DataFrame, test_size: float, seed: int):
    x = df[FITUR].values
    y = df[TARGET].values
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, random_state=seed)
    model = LinearRegression().fit(x_tr, y_tr)
    y_hat = model.predict(x_te)
    metrik = {
        "MAE": mean_absolute_error(y_te, y_hat),
        "MSE": mean_squared_error(y_te, y_hat),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, y_hat))),
        "R²": r2_score(y_te, y_hat),
    }
    return model, metrik, x_tr, x_te, y_tr, y_te, y_hat


# ---------------------------------------------------------------- Sidebar
st.sidebar.title("⚙️ Pengaturan")
upload = st.sidebar.file_uploader("Ganti dataset (.xlsx)", type=["xlsx"])
try:
    df = muat_data(upload if upload else "DatasetHargaRumah.xlsx")
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

kurang = [c for c in FITUR + [TARGET] if c not in df.columns]
if kurang:
    st.error(f"Kolom tidak ditemukan di dataset: {', '.join(kurang)}")
    st.stop()
df = df[FITUR + [TARGET]].dropna()

test_pct = st.sidebar.slider("Porsi data uji (%)", 10, 40, 25, 5)
seed = st.sidebar.number_input("random_state", 0, 9999, 0)
st.sidebar.caption("Default (25% dan 0) sama dengan notebook.")

model, metrik, x_tr, x_te, y_tr, y_te, y_hat = latih_model(df, test_pct / 100, int(seed))

# ---------------------------------------------------------------- Header
st.title("🏠 Prediksi Harga Rumah")
st.caption(
    "Regresi Linear Berganda · 5 fitur → harga rumah · "
    f"{len(df):,} data ({len(x_tr):,} latih / {len(x_te):,} uji)".replace(",", ".")
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Prediksi", "📊 Eksplorasi Data", "📏 Evaluasi Model", "🧮 Koefisien & Rumus"]
)

# ---------------------------------------------------------------- Tab 1
with tab1:
    kiri, kanan = st.columns([1, 1.2], gap="large")
    with kiri:
        st.subheader("Masukkan data rumah")
        d = df[FITUR]
        luas = st.number_input(LABEL["luas_m2"], int(d.luas_m2.min()), int(d.luas_m2.max()), 120)
        kamar = st.number_input(LABEL["kamar"], int(d.kamar.min()), int(d.kamar.max()), 3)
        km = st.number_input(LABEL["kamar_mandi"], int(d.kamar_mandi.min()), int(d.kamar_mandi.max()), 2)
        usia = st.number_input(LABEL["usia_rumah"], int(d.usia_rumah.min()), int(d.usia_rumah.max()), 15)
        jarak = st.number_input(
            LABEL["jarak_kota_km"], float(d.jarak_kota_km.min()), float(d.jarak_kota_km.max()), 12.0, step=0.1
        )
        st.caption("Nilai dibatasi sesuai rentang data latih agar prediksi tetap andal.")

    nilai = np.array([[luas, kamar, km, usia, jarak]])
    pred = float(model.predict(nilai)[0])
    rmse = metrik["RMSE"]

    with kanan:
        st.subheader("Hasil estimasi")
        st.metric("Perkiraan harga", rupiah(pred))
        st.write(f"≈ **{pred:,.0f} juta rupiah**".replace(",", "."))
        st.info(
            f"Dengan galat tipikal model (RMSE ≈ {rmse:.0f} juta), kisaran wajarnya "
            f"**{rupiah(max(pred - rmse, 0))} – {rupiah(pred + rmse)}**."
        )

        st.markdown("**Kontribusi tiap fitur terhadap harga**")
        kontrib = pd.DataFrame(
            {
                "komponen": ["Intersep"] + [LABEL[f] for f in FITUR],
                "juta": [model.intercept_] + list(model.coef_ * nilai[0]),
            }
        )
        fig = px.bar(
            kontrib, x="juta", y="komponen", orientation="h",
            color=kontrib["juta"] >= 0,
            color_discrete_map={True: "#2a9d8f", False: "#e76f51"},
            labels={"juta": "Kontribusi (juta Rp)", "komponen": ""},
        )
        fig.update_layout(showlegend=False, height=320, margin=dict(l=0, r=0, t=10, b=0))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("Prediksi massal dari file")
    st.caption("Unggah Excel dengan kolom: " + ", ".join(FITUR))
    batch = st.file_uploader("File Excel untuk diprediksi", type=["xlsx"], key="batch")
    if batch:
        b = pd.read_excel(batch)
        if all(c in b.columns for c in FITUR):
            b["prediksi_harga_juta"] = model.predict(b[FITUR].values).round(1)
            st.dataframe(b, width="stretch")
            st.download_button("⬇️ Unduh hasil (CSV)", b.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")
        else:
            st.error("Kolom tidak lengkap. Dibutuhkan: " + ", ".join(FITUR))

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Cuplikan & ringkasan data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(df):,}".replace(",", "."))
    c2.metric("Baris duplikat", int(df.duplicated().sum()))
    c3.metric("Nilai kosong", int(df.isna().sum().sum()))
    st.dataframe(df.head(20), width="stretch")
    st.dataframe(df.describe().round(2), width="stretch")

    st.subheader("Hubungan fitur dengan harga")
    pilih = st.selectbox("Pilih fitur", FITUR, format_func=lambda f: LABEL[f])
    fig = px.scatter(df, x=pilih, y=TARGET, opacity=0.5, labels=LABEL)
    a, b = np.polyfit(df[pilih], df[TARGET], 1)
    xs = np.array([df[pilih].min(), df[pilih].max()])
    fig.add_scatter(x=xs, y=a * xs + b, mode="lines", line=dict(color="#e63946", width=3), name="Garis tren")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Korelasi")
    cor = df.corr().round(2)
    fig = px.imshow(cor, text_auto=True, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Performa pada data uji")
    m = st.columns(4)
    m[0].metric("MAE", f"{metrik['MAE']:.2f}", help="Rata-rata selisih mutlak (juta Rp)")
    m[1].metric("MSE", f"{metrik['MSE']:.2f}", help="Rata-rata kuadrat selisih")
    m[2].metric("RMSE", f"{metrik['RMSE']:.2f}", help="Akar MSE, satuan juta Rp")
    m[3].metric("R²", f"{metrik['R²']:.4f}", help="Proporsi variasi harga yang dijelaskan model")
    st.success(
        f"Model menjelaskan sekitar **{metrik['R²'] * 100:.1f}%** variasi harga; "
        f"rata-rata meleset sekitar **{metrik['MAE']:.0f} juta**."
    )

    g1, g2 = st.columns(2)
    batas = [min(y_te.min(), y_hat.min()), max(y_te.max(), y_hat.max())]
    with g1:
        fig = go.Figure()
        fig.add_scatter(x=y_te, y=y_hat, mode="markers", marker=dict(color="#2a9d8f", opacity=0.6), name="Data uji")
        fig.add_scatter(x=batas, y=batas, mode="lines", line=dict(color="#e63946"), name="Prediksi sempurna")
        fig.update_layout(title="Aktual vs Prediksi", xaxis_title="Harga aktual (juta)",
                          yaxis_title="Harga prediksi (juta)", height=420)
        st.plotly_chart(fig, width="stretch")
    with g2:
        resid = y_te - y_hat
        fig = px.histogram(x=resid, nbins=30, labels={"x": "Selisih (aktual − prediksi)"}, title="Distribusi residual")
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Tabel aktual vs prediksi**")
    tabel = pd.DataFrame({"Actual Value": y_te, "Predicted Value": y_hat.round(2), "Difference": (y_te - y_hat).round(2)})
    st.dataframe(tabel, width="stretch", height=300)

# ---------------------------------------------------------------- Tab 4
with tab4:
    st.subheader("Koefisien model")
    koef = pd.DataFrame({"fitur": FITUR, "koefisien": model.coef_.round(4)})
    st.write(f"**Intersep:** {model.intercept_:.4f}")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.dataframe(koef, width="stretch", hide_index=True)
    with c2:
        fig = px.bar(koef, x="koefisien", y="fitur", orientation="h",
                     color=koef["koefisien"] >= 0,
                     color_discrete_map={True: "#2a9d8f", False: "#e76f51"})
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Rumus regresi**")
    suku = " ".join(f"{c:+.4f}·{f}" for f, c in zip(FITUR, model.coef_))
    st.code(f"harga_juta = {model.intercept_:.4f} {suku}", language="text")

    st.markdown("**Cara membaca**")
    for f, c in zip(FITUR, model.coef_):
        arah = "naik" if c > 0 else "turun"
        st.write(f"- Setiap +1 pada **{f}**, harga rata-rata {arah} sekitar **{abs(c):.2f} juta** (fitur lain tetap).")
