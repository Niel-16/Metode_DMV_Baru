"""
Antarmuka Streamlit untuk analisis_otomatis.py
Jalankan:  streamlit run app.py
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import threading
import zipfile

import pandas as pd
import streamlit as st

import analisis_otomatis as ao

# skrip asli memakai variabel global OUT dan sys.argv -> jalankan satu per satu
KUNCI = threading.Lock()

MODE_LABEL = {
    "auto": "Otomatis (tebak dari data)",
    "cluster": "Clustering (K-Means / K-Medoids / K-Modes / K-Prototypes)",
    "nb": "Naive Bayes (klasifikasi)",
    "assoc": "Association Rules (Apriori / FP-Growth)",
    "fs": "Feature Selection (Filter + Wrapper + Embedded)",
}


def simpan_upload(berkas, folder):
    path = os.path.join(folder, berkas.name)
    with open(path, "wb") as f:
        f.write(berkas.getbuffer())
    return path


def jalankan(argv, folder_hasil):
    """Jalankan ao.main() dengan argumen tertentu, tangkap log teksnya."""
    buf = io.StringIO()
    galat = None
    with KUNCI:
        lama = sys.argv
        sys.argv = ["analisis_otomatis.py"] + argv
        try:
            with contextlib.redirect_stdout(buf):
                ao.main()
        except SystemExit as e:
            galat = f"Argumen tidak valid (kode {e.code})."
        except Exception as e:  # tampilkan ke pengguna, jangan crash
            galat = f"{type(e).__name__}: {e}"
        finally:
            sys.argv = lama
            ao.OUT = "hasil"
    return buf.getvalue(), galat


def buat_zip(folder):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for nm in sorted(os.listdir(folder)):
            z.write(os.path.join(folder, nm), nm)
    return mem.getvalue()


def halaman_otomatis():
    # ------------------------------------------------------------------ sidebar
    st.title("📊 Analisis Data Mining Otomatis")
    st.caption("Upload data (CSV/Excel), pilih mode, lalu klik **Jalankan analisis**.")

    with st.sidebar:
        st.header("Pengaturan")
        berkas = st.file_uploader("File data", type=["csv", "txt", "xlsx", "xls"])
        mode = st.selectbox("Mode analisis", list(MODE_LABEL), format_func=MODE_LABEL.get)

        kolom = []
        if berkas is not None and mode in ("auto", "nb", "fs", "cluster"):
            try:
                tmp = tempfile.mkdtemp()
                p = simpan_upload(berkas, tmp)
                kolom = list(ao.baca_data(p).columns)
                shutil.rmtree(tmp, ignore_errors=True)
            except Exception:
                kolom = []

        target = None
        if mode in ("nb", "fs") or (mode == "auto" and kolom):
            opsi = ["(otomatis: kolom terakhir)" if mode in ("nb", "fs") else "(tidak ada)"] + kolom
            pilih = st.selectbox("Kolom target", opsi,
                                 help="Dipakai untuk Naive Bayes dan Feature Selection. "
                                      "Pada mode Otomatis, mengisi target akan memilih Naive Bayes.")
            target = None if pilih == opsi[0] else pilih

        argv_opsi = []
        if mode in ("cluster", "auto"):
            with st.expander("Opsi clustering"):
                k = st.number_input("Jumlah cluster K (0 = otomatis)", 0, 50, 0)
                kmax = st.number_input("K maksimum yang dicoba", 3, 30, 8)
                metode = st.selectbox("Metode (data numerik)", ["auto", "kmeans", "kmedoids"])
                no_scale = st.checkbox("Jangan standarisasi data numerik")
            if k:
                argv_opsi += ["--k", str(int(k))]
            argv_opsi += ["--kmax", str(int(kmax)), "--method", metode]
            if no_scale:
                argv_opsi.append("--no-scale")

        if mode in ("assoc", "auto"):
            with st.expander("Opsi association rules"):
                ms = st.slider("Minimum support", 0.001, 0.5, 0.05, 0.001, format="%.3f")
                mc = st.slider("Minimum confidence", 0.05, 1.0, 0.5, 0.05)
                ml = st.number_input("Panjang itemset maksimum", 2, 6, 3)
                algo = st.selectbox("Algoritma", ["apriori", "fpgrowth"],
                                    help="FP-Growth butuh library mlxtend.")
            argv_opsi += ["--min-support", str(ms), "--min-conf", str(mc),
                          "--max-len", str(int(ml)), "--algo", algo]

        berkas_baru = None
        if mode in ("nb", "auto"):
            with st.expander("Prediksi data baru (Naive Bayes)"):
                berkas_baru = st.file_uploader("File data baru", type=["csv", "txt", "xlsx", "xls"], key="baru")

        jalan = st.button("▶ Jalankan analisis", type="primary", disabled=berkas is None)

    if berkas is None:
        st.info("Mulai dengan meng-upload file CSV atau Excel di panel kiri.")
        return

    # ------------------------------------------------------------------ eksekusi
    if jalan:
        kerja = tempfile.mkdtemp(prefix="analisis_")
        keluar = os.path.join(kerja, "hasil")
        try:
            path = simpan_upload(berkas, kerja)
            argv = [path, "--mode", mode, "--out", keluar] + argv_opsi
            if target:
                argv += ["--target", target]
            if berkas_baru is not None:
                sub = os.path.join(kerja, "baru")
                os.makedirs(sub, exist_ok=True)
                argv += ["--predict", simpan_upload(berkas_baru, sub)]
            with st.spinner("Sedang menganalisis..."):
                log, galat = jalankan(argv, keluar)
            gambar, tabel = {}, {}
            if os.path.isdir(keluar):
                for nm in sorted(os.listdir(keluar)):
                    fp = os.path.join(keluar, nm)
                    if nm.endswith(".png"):
                        gambar[nm] = open(fp, "rb").read()
                    elif nm.endswith(".csv"):
                        tabel[nm] = pd.read_csv(fp)
                zip_bytes = buat_zip(keluar)
            else:
                zip_bytes = None
            st.session_state["hasil"] = dict(log=log, galat=galat, gambar=gambar,
                                             tabel=tabel, zip=zip_bytes)
        finally:
            shutil.rmtree(kerja, ignore_errors=True)

    # ------------------------------------------------------------------ tampilan hasil
    h = st.session_state.get("hasil")
    if not h:
        st.info("Atur opsi di panel kiri, lalu klik **Jalankan analisis**.")
        return

    if h["galat"]:
        st.error(f"Analisis gagal: {h['galat']}")
    if not h["gambar"] and not h["tabel"] and not h["galat"]:
        st.warning("Tidak ada file hasil. Lihat log di bawah untuk penjelasannya.")

    tab_log, tab_gbr, tab_tbl = st.tabs(["📝 Ringkasan (log)", f"🖼️ Grafik ({len(h['gambar'])})",
                                         f"📄 Tabel ({len(h['tabel'])})"])
    with tab_log:
        st.code(h["log"] or "(kosong)", language=None)
    with tab_gbr:
        if h["gambar"]:
            kol = st.columns(2)
            for i, (nm, data) in enumerate(h["gambar"].items()):
                with kol[i % 2]:
                    st.image(data, caption=nm)
        else:
            st.write("Tidak ada grafik.")
    with tab_tbl:
        if h["tabel"]:
            for nm, df in h["tabel"].items():
                st.subheader(nm)
                st.dataframe(df)
                st.download_button(f"Unduh {nm}", df.to_csv(index=False).encode("utf-8"),
                                   file_name=nm, mime="text/csv", key=f"dl_{nm}")
        else:
            st.write("Tidak ada tabel.")

    if h["zip"]:
        st.divider()
        st.download_button("⬇ Unduh semua hasil (ZIP)", h["zip"], file_name="hasil_analisis.zip",
                           mime="application/zip")



# ================================================================== HALAMAN CLUSTERING + ELBOW
import clustering_lanjut as cl
from notebook_builder import buat_notebook, kode_dari_notebook


@st.cache_data(show_spinner=False)
def _muat_bytes(nama, isi):
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, nama)
        with open(p, "wb") as f:
            f.write(isi)
        return ao.baca_data(p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@st.cache_data(show_spinner=False)
def _muat_url(url):
    return cl.baca_url(url)


def _tampil_fig(fig):
    st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)


def halaman_cluster():
    st.title("🎯 Clustering dengan Elbow Method")
    st.caption("Alur: **1)** pilih data & algoritma → **2)** hitung Elbow untuk menentukan K → "
               "**3)** jalankan clustering → **4)** evaluasi → **5)** salin kode notebook (.ipynb).")

    # ---------------- sidebar: data & pengaturan
    with st.sidebar:
        st.header("Data & algoritma")
        sumber = st.radio("Sumber data", ["Upload file", "URL (CSV/Excel)"], key="cl_src", horizontal=True)
        df, id_data, ref_data = None, None, None
        try:
            if sumber == "Upload file":
                b = st.file_uploader("File data", type=["csv", "txt", "xlsx", "xls"], key="cl_up")
                if b is not None:
                    df, id_data, ref_data = _muat_bytes(b.name, b.getvalue()), (b.name, b.size), b.name
            else:
                url = st.text_input("URL data", key="cl_url",
                                    placeholder="https://drive.google.com/uc?id=...",
                                    help="Link Google Drive 'uc?id=...' atau link share biasa. Tanda < > otomatis dibuang.")
                if url.strip():
                    df, id_data, ref_data = _muat_url(url), url.strip(), cl.perbaiki_url(url)
        except Exception as e:
            st.error(f"Gagal membaca data: {e}")
        if df is None:
            st.info("Muat data terlebih dahulu.")
            return

        algo = st.selectbox("Algoritma", list(cl.NAMA), format_func=cl.NAMA.get, key="cl_algo")
        kolom = list(df.columns)
        num_all = df.select_dtypes(include="number").columns.tolist()
        kat_all = [c for c in kolom if c not in num_all]
        with contextlib.redirect_stdout(io.StringIO()):
            bersih = list(ao.buang_kolom_id(df).columns)       # buang kolom ID dari saran awal
        num_def = [c for c in num_all if c in bersih]
        kat_def = [c for c in kat_all if c in bersih]

        num, kat = [], []
        if algo in cl.NUMERIK:
            num = st.multiselect("Fitur numerik", num_all, default=num_def[:6], key=f"cl_num_{algo}")
        elif algo == "kmodes":
            kat = st.multiselect("Fitur kategorik", kolom, default=kat_def or [c for c in bersih], key="cl_kat_kmodes")
        else:
            num = st.multiselect("Fitur numerik", num_all, default=num_def[:4], key="cl_num_kp")
            kat = st.multiselect("Fitur kategorik", [c for c in kolom if c not in num],
                                 default=[c for c in kat_def if c not in num], key="cl_kat_kp")
        scale = True
        if algo in cl.NUMERIK or (algo == "kprototypes" and num):
            scale = st.checkbox("Standarisasi fitur numerik", True, key="cl_scale")
        kmax = st.number_input("K maksimum untuk Elbow" if algo != "dbscan" else "(tidak dipakai DBSCAN)",
                               3, 20, 8, key="cl_kmax", disabled=(algo == "dbscan"))
        min_samples = 5
        if algo == "dbscan":
            min_samples = st.number_input("min_samples", 2, 50, 5, key="cl_ms")

    # validasi pilihan fitur
    if algo in cl.NUMERIK and len(num) < 2:
        st.warning("Pilih minimal 2 fitur numerik di panel kiri.")
        return
    if algo == "kmodes" and len(kat) < 1:
        st.warning("Pilih minimal 1 fitur kategorik di panel kiri.")
        return
    if algo == "kprototypes" and (len(num) < 1 or len(kat) < 1):
        st.warning("K-Prototypes butuh minimal 1 fitur numerik dan 1 fitur kategorik.")
        return
    if algo == "kmedoids" and len(df) > 4000:
        st.warning("K-Medoids menghitung matriks jarak n×n; data > 4000 baris bisa lambat / berat memori.")

    # reset hasil bila konfigurasi berubah
    tanda = (id_data, algo, tuple(num), tuple(kat), scale, int(kmax), int(min_samples))
    if st.session_state.get("cl_tanda") != tanda:
        st.session_state["cl_tanda"] = tanda
        st.session_state.pop("cl_elbow", None)
        st.session_state.pop("cl_hasil", None)

    with st.expander("Pratinjau data", expanded=False):
        st.write(f"{df.shape[0]} baris × {df.shape[1]} kolom")
        st.dataframe(df.head(20))

    d = cl.siapkan(df, algo, num, kat, scale)

    # ---------------- LANGKAH 1: ELBOW
    st.header("1️⃣ Elbow Method")
    st.info(f"**{cl.NAMA[algo]}** — {cl.PENJELASAN[algo]}")
    if st.button("📉 Hitung Elbow", type="primary", key="cl_btn_elbow"):
        with st.spinner("Menghitung Elbow untuk setiap K..."):
            st.session_state["cl_elbow"] = cl.hitung_elbow(d, int(kmax), int(min_samples))
            st.session_state.pop("cl_hasil", None)
    el = st.session_state.get("cl_elbow")
    if el is None:
        st.caption("Klik **Hitung Elbow** untuk melihat grafik dan tabel perhitungannya.")
        return

    k_pilih = None
    eps = 0.5
    c1, c2, c3 = st.columns(3)
    if algo == "dbscan":
        c1.metric("Saran eps (tikungan k-distance)", el["saran"])
        c2.metric("min_samples", int(min_samples))
        c3.metric("Jumlah titik", len(d["df"]))
        _tampil_fig(cl.fig_elbow(el, algo))
        with st.expander("Tabel k-distance"):
            st.dataframe(el["tabel"])
        eps = st.number_input("Nilai eps yang dipakai", 0.01, 50.0, float(el["saran"]), 0.01, key="cl_eps")
    else:
        met = cl.METRIK[algo]
        c1.metric("Saran K (titik siku / BIC)", el["saran"])
        c2.metric("Saran K (Silhouette tertinggi)", el["saran_silhouette"] if el["saran_silhouette"] else "–")
        c3.metric(f"{met} pada K saran", f"{el['tabel'].loc[el['tabel']['K'] == el['saran'], met].iloc[0]:,.2f}")
        k_default = int(el["saran"]) if el["saran"] >= 2 else 2
        k_pilih = st.number_input("Jumlah cluster (K) yang dipakai" if algo != "gmm" else "Jumlah komponen yang dipakai",
                                  1 if algo == "gmm" else 2, int(el["tabel"]["K"].max()), k_default, key=f"cl_k_{tanda[1]}_{k_default}")
        _tampil_fig(cl.fig_elbow(el, algo, int(k_pilih)))
        st.dataframe(el["tabel"].round(4), hide_index=True)
        st.caption("Garis putus-putus abu-abu = saran K; garis merah titik-titik = K yang Anda pilih. "
                   "Jika saran siku dan Silhouette berbeda, pertimbangkan keduanya beserta makna bisnisnya.")

    # ---------------- LANGKAH 2: CLUSTERING
    st.header("2️⃣ Jalankan clustering")
    if st.button(f"▶ Jalankan {cl.NAMA[algo]}", type="primary", key="cl_btn_run"):
        with st.spinner("Menjalankan clustering..."):
            f = cl.fit_model(d, int(k_pilih) if k_pilih else None, eps=eps, min_samples=int(min_samples))
            hasil = dict(f=f, k=int(k_pilih) if k_pilih else None, eps=eps, ms=int(min_samples),
                         eval=cl.evaluasi(d, f["label"]), ukuran=cl.ukuran_cluster(f["label"]),
                         profil=cl.profil(d, f["label"]))
            if algo in ("kmeans", "kmedoids"):
                hasil["banding"] = cl.bandingkan_kmeans_kmedoids(d, int(k_pilih))
            st.session_state["cl_hasil"] = hasil
    h = st.session_state.get("cl_hasil")
    if h is None:
        st.caption("Pilih K lalu klik tombol di atas.")
        _blok_notebook(algo, ref_data, num, kat, scale, kmax, k_pilih, eps, min_samples)
        return

    _dashboard(d, algo, h, df)
    _blok_notebook(algo, ref_data, num, kat, scale, kmax, h["k"], h["eps"], h["ms"])


def _dashboard(d, algo, h, df):
    f = h["f"]
    label = f["label"]
    st.header("3️⃣ Dashboard hasil")
    n_cl = len(set(label)) - (1 if -1 in label else 0)
    m = st.columns(4)
    m[0].metric("Jumlah data", len(label))
    m[1].metric("Jumlah cluster", n_cl)
    if algo == "dbscan":
        m[2].metric("Titik noise", int((label == -1).sum()))
    else:
        nm = {"kmeans": "Inertia", "kmedoids": "Inertia", "kmodes": "Cost", "kprototypes": "Cost", "gmm": "BIC"}[algo]
        m[2].metric(nm, f"{f['metrik_model']:,.2f}")
    sil = next((v for k, v in h["eval"].items() if k.startswith("Silhouette")), None)
    m[3].metric("Silhouette", f"{sil:.3f}" if sil is not None else "–")
    if algo == "kmedoids":
        st.caption(f"Mesin K-Medoids: {f['mesin']}")
    if algo == "dbscan" and n_cl < 2:
        st.warning("DBSCAN menghasilkan < 2 cluster. Ubah eps / min_samples (lihat grafik k-distance) lalu jalankan ulang.")

    t_vis, t_eval, t_prof, t_data = st.tabs(["📈 Visualisasi", "🧪 Evaluasi", "👥 Profil cluster", "📄 Data hasil"])
    with t_vis:
        a, b = st.columns(2)
        with a:
            _tampil_fig(cl.fig_ukuran(label, algo))
        with b:
            if d["num"]:
                nums = d["num"]
                x = st.selectbox("Sumbu X", nums, 0, key="cl_x")
                y = st.selectbox("Sumbu Y", nums, 1 if len(nums) > 1 else 0, key="cl_y")
                _tampil_fig(cl.fig_scatter(d, label, f["pusat"], x, y))
            else:
                kk = st.selectbox("Fitur kategorik", d["kat"], key="cl_kv")
                _tampil_fig(cl.fig_kategori(d, label, kk))
        if algo == "kprototypes" and d["kat"]:
            kk = st.selectbox("Komposisi fitur kategorik", d["kat"], key="cl_kv2")
            _tampil_fig(cl.fig_kategori(d, label, kk))
        if algo in ("kmeans", "kmedoids") and "banding" in h:
            tb, (d1, f1), (d2, f2) = h["banding"]
            st.subheader("Perbandingan K-Means vs K-Medoids (K sama)")
            ca, cb = st.columns(2)
            nums = d["num"]
            with ca:
                _tampil_fig(cl.fig_scatter(d1, f1["label"], f1["pusat"], nums[0], nums[1], "K-Means (X = centroid)"))
            with cb:
                _tampil_fig(cl.fig_scatter(d2, f2["label"], f2["pusat"], nums[0], nums[1], "K-Medoids (P = medoid)"))
            st.dataframe(tb.round(4), hide_index=True)
    with t_eval:
        st.subheader("Evaluasi Hasil Clustering")
        if h["eval"]:
            ev = pd.DataFrame({"Metrik": list(h["eval"]), "Nilai": [round(v, 4) for v in h["eval"].values()]})
            st.dataframe(ev, hide_index=True)
            st.caption("Silhouette mendekati 1 = cluster rapat & terpisah baik. Davies-Bouldin makin kecil makin baik. "
                       "Calinski-Harabasz makin besar makin baik. Gunakan untuk membandingkan K, bukan sebagai kebenaran mutlak.")
        else:
            st.write("Metrik evaluasi tidak tersedia untuk konfigurasi ini (mis. hanya 1 cluster).")
        st.subheader("Ukuran cluster")
        st.dataframe(h["ukuran"], hide_index=True)
    with t_prof:
        if f["pusat"] is not None:
            st.subheader({"kmeans": "Centroid", "kmedoids": "Medoid (titik data asli)", "gmm": "Pusat komponen",
                          "kmodes": "Centroid (modus)", "kprototypes": "Prototipe"}[algo] + " tiap cluster")
            st.dataframe(f["pusat"].round(3))
        st.subheader("Profil rata-rata / modus per cluster")
        st.dataframe(h["profil"])
    with t_data:
        out = df.copy()
        out["Cluster"] = label
        if f.get("probabilitas") is not None:
            for i in range(f["probabilitas"].shape[1]):
                out[f"P(cluster {i})"] = f["probabilitas"][:, i].round(4)
        st.dataframe(out)
        st.download_button("⬇ Unduh data + label cluster (CSV)", out.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_cluster.csv", mime="text/csv", key="cl_dl")


def _blok_notebook(algo, ref_data, num, kat, scale, kmax, k, eps, ms):
    st.header("4️⃣ Cara pengerjaan di notebook (.ipynb)")
    cfg = dict(algo=algo, sumber=ref_data, num=num, kat=kat, scale=scale, kmax=int(kmax),
               k=int(k) if k else 3, eps=eps, min_samples=int(ms))
    nb = buat_notebook(cfg)
    st.caption("Kode di bawah dibuat sesuai pilihan Anda (data, kolom, K). Unduh `.ipynb` lalu buka di Jupyter / Google Colab. "
               "Jika data berasal dari upload, ganti nama file pada sel pertama dengan lokasi file Anda.")
    st.download_button("⬇ Unduh notebook (.ipynb)", nb.encode("utf-8"),
                       file_name=f"clustering_{algo}.ipynb", mime="application/x-ipynb+json", key="cl_nb")
    with st.expander("Lihat kode lengkap"):
        st.code(kode_dari_notebook(nb), language="python")


# ================================================================== NAVIGASI
st.set_page_config(page_title="Analisis Data Mining", page_icon="📊", layout="wide")
with st.sidebar:
    halaman = st.radio("Halaman", ["🎯 Clustering + Elbow", "🔎 Analisis Otomatis"], key="halaman")
    st.divider()
if halaman.startswith("🎯"):
    halaman_cluster()
else:
    halaman_otomatis()
