import altair as alt
import pandas as pd
import streamlit as st

from model import LABEL_FITUR, NAMA_SPESIES, latih_model

st.set_page_config(page_title="Klasifikasi Bunga Iris", page_icon="🌸", layout="wide")


@st.cache_resource(show_spinner="Melatih model...")
def muat():
    return latih_model()


M = muat()
FITUR = M["fitur"]
STAT = M["statistik"]


# ---------- Fungsi bantu ----------
def nilai_awal():
    return {f: round(float(STAT.loc[f, "mean"]), 1) for f in FITUR}


def reset_slider():
    for f, v in nilai_awal().items():
        st.session_state[f"s_{f}"] = v


def muat_contoh(kelas):
    for f in FITUR:
        st.session_state[f"s_{f}"] = round(float(M["rata_per_kelas"].loc[kelas, f]), 1)


# ---------- Header ----------
st.title("🌸 Klasifikasi Spesies Bunga Iris")
st.caption("Mini Project Machine Learning · Dataset: Iris · Model: Random Forest")
st.info("Aplikasi ini dibuat untuk keperluan pembelajaran.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Performa Model", "ℹ️ Tentang"])

# ---------- Tab 1: Prediksi ----------
with tab1:
    st.subheader("Masukkan ukuran bunga")
    st.write("Geser slider atau pilih contoh. Nilai awal adalah rata-rata dataset.")

    cols = st.columns(len(FITUR))
    nilai = {}
    for kol, f in zip(cols, FITUR):
        key = f"s_{f}"
        if key not in st.session_state:
            st.session_state[key] = nilai_awal()[f]
        nilai[f] = kol.slider(
            LABEL_FITUR[f],
            min_value=float(STAT.loc[f, "min"]),
            max_value=float(STAT.loc[f, "max"]),
            step=0.1,
            key=key,
        )

    st.write("Atau coba contoh:")
    c = st.columns(5)
    for i, nama in enumerate(NAMA_SPESIES):
        c[i].button(f"Contoh {nama}", on_click=muat_contoh, args=(i,), use_container_width=True)
    c[3].button("Reset", on_click=reset_slider, use_container_width=True)

    if st.button("Prediksi", type="primary", use_container_width=True):
        X_baru = pd.DataFrame([nilai], columns=FITUR)
        proba = M["model"].predict_proba(X_baru)[0]
        idx = int(proba.argmax())
        st.success(f"Prediksi: **{NAMA_SPESIES[idx]}** · probabilitas {proba[idx]:.1%}")

        m = st.columns(len(NAMA_SPESIES))
        for i, nama in enumerate(NAMA_SPESIES):
            m[i].metric(nama, f"{proba[i]:.1%}")

        df = pd.DataFrame({"Spesies": NAMA_SPESIES, "Probabilitas": proba})
        grafik = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("Spesies:N", axis=alt.Axis(labelAngle=0), title=None),
                y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.condition(
                    alt.datum.Spesies == NAMA_SPESIES[idx],
                    alt.value("#c53548"),
                    alt.value("#c9ccd1"),
                ),
                tooltip=["Spesies", alt.Tooltip("Probabilitas:Q", format=".1%")],
            )
        )
        st.altair_chart(grafik, use_container_width=True)

# ---------- Tab 2: Performa Model ----------
with tab2:
    st.subheader("Evaluasi pada data uji")
    a, b, c3 = st.columns(3)
    a.metric("Akurasi", f"{M['akurasi']:.1%}")
    b.metric("Data latih", M["jumlah_latih"])
    c3.metric("Data uji", M["jumlah_uji"])

    st.write("**Precision, recall, dan F1-score**")
    st.dataframe(M["laporan"], use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        st.write("**Confusion matrix**")
        cm = pd.DataFrame(M["cm"], index=NAMA_SPESIES, columns=NAMA_SPESIES)
        long = cm.reset_index(names="Aktual").melt("Aktual", var_name="Prediksi", value_name="Jumlah")
        dasar = alt.Chart(long).encode(
            x=alt.X("Prediksi:N", axis=alt.Axis(labelAngle=0)), y="Aktual:N"
        )
        peta = dasar.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="reds"), legend=None))
        teks = dasar.mark_text(fontSize=16).encode(text="Jumlah:Q")
        st.altair_chart(peta + teks, use_container_width=True)
    with kanan:
        st.write("**Fitur paling berpengaruh**")
        imp = M["pentingnya_fitur"].rename(index=LABEL_FITUR).sort_values().reset_index()
        imp.columns = ["Fitur", "Kepentingan"]
        st.altair_chart(
            alt.Chart(imp).mark_bar(color="#c53548").encode(
                x="Kepentingan:Q", y=alt.Y("Fitur:N", sort="-x", title=None)
            ),
            use_container_width=True,
        )

# ---------- Tab 3: Tentang ----------
with tab3:
    st.subheader("Tentang project")
    st.markdown(
        """
**Tujuan:** memprediksi spesies bunga iris (Setosa, Versicolor, Virginica) dari empat ukuran kelopak.

**Dataset:** Iris (Fisher, 1936), 150 sampel, 4 fitur, 3 kelas seimbang (masing-masing 50).

**Model:** Random Forest (200 pohon). Data dibagi 80:20 dengan stratifikasi.

**Teknologi:** Python, scikit-learn, pandas, Altair, dan Streamlit.

**Keterbatasan:** data kecil dan relatif mudah dipisahkan, jadi akurasi tinggi
belum tentu berlaku pada data nyata yang lebih rumit.
"""
    )
