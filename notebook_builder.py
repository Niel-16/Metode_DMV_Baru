"""Membuat notebook .ipynb (cara pengerjaan) sesuai pilihan di app."""
import json
import textwrap

NAMA = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "kmodes": "K-Modes",
        "kprototypes": "K-Prototypes", "dbscan": "DBSCAN", "gmm": "Gaussian Mixture Model (GMM)"}


def _md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(t).strip().splitlines(True)}


def _code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": textwrap.dedent(t).strip().splitlines(True)}


def _isi(t, **kw):
    t = textwrap.dedent(t)
    for k, v in kw.items():
        t = t.replace(f"@{k}@", str(v))
    return t


KNEE = '''
def titik_siku(ks, nilai):
    """Titik terjauh dari garis lurus antara titik awal dan akhir kurva (saran K di 'siku')."""
    x, y = np.array(ks, float), np.array(nilai, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    dx, dy = xn[-1] - xn[0], yn[-1] - yn[0]
    jarak = np.abs(dx * (yn[0] - yn) - (xn[0] - xn) * dy) / np.hypot(dx, dy)
    return int(x[int(np.argmax(jarak))])
'''

EVAL_NUM = '''
# Evaluasi hasil clustering (pada data yang dipakai model)
mask = labels != -1            # DBSCAN: abaikan noise (-1)
if len(set(labels[mask])) >= 2:
    print("Silhouette Score     :", round(silhouette_score(X_model[mask], labels[mask]), 4), "(makin tinggi makin baik)")
    print("Davies-Bouldin Index :", round(davies_bouldin_score(X_model[mask], labels[mask]), 4), "(makin rendah makin baik)")
    print("Calinski-Harabasz    :", round(calinski_harabasz_score(X_model[mask], labels[mask]), 2), "(makin tinggi makin baik)")
else:
    print("Evaluasi butuh minimal 2 cluster (di luar noise). Ubah parameter (eps / K) lalu jalankan ulang.")
'''


def buat_notebook(cfg):
    """cfg: algo, sumber, num, kat, scale, kmax, k, eps, min_samples"""
    algo, num, kat = cfg["algo"], list(cfg["num"]), list(cfg["kat"])
    scale, kmax, k = cfg["scale"], int(cfg["kmax"]), int(cfg.get("k") or 3)
    eps, ms = cfg.get("eps", 0.5), int(cfg.get("min_samples", 5))
    sumber = cfg["sumber"]
    if sumber.lower().split("?")[0].endswith((".xlsx", ".xls")):
        baca = f"pd.read_excel({sumber!r})"
    else:
        baca = f"pd.read_csv({sumber!r}, sep=None, engine='python')"
    nama = NAMA[algo]
    c = []
    c.append(_md(f"""
        # {nama} — Penentuan K dengan Elbow Method
        Notebook ini dibuat otomatis oleh aplikasi. Urutan kerja:
        1. Muat data & pilih fitur  2. **Elbow Method** untuk menentukan K  3. Jalankan {nama} dengan K terpilih
        4. Visualisasi  5. **Evaluasi hasil clustering**  6. Profil tiap cluster & simpan hasil
    """))
    pip = {"kmedoids": "!pip install scikit-learn-extra\n", "kmodes": "!pip install kmodes\n",
           "kprototypes": "!pip install kmodes\n"}.get(algo, "")
    c.append(_code(pip + textwrap.dedent("""
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
        import warnings
        warnings.filterwarnings("ignore")
    """)))
    c.append(_md("## 1. Muat data & pilih fitur"))
    c.append(_code(f"""
        # Di Google Colab, upload file lewat panel kiri atau: from google.colab import files; files.upload()
        df = {baca}
        df.head(5)
    """))
    fit_lines = f"fitur_num = {num!r}\nfitur_kat = {kat!r}\n" if algo == "kprototypes" else \
        (f"fitur = {kat!r}\n" if algo == "kmodes" else f"fitur = {num!r}\n")
    allf = "fitur_num + fitur_kat" if algo == "kprototypes" else "fitur"
    c.append(_code(fit_lines + _isi("""
        # Isi nilai kosong: numerik -> median, kategorik -> modus
        for c in @ALL@:
            if df[c].isna().any():
                df[c] = df[c].fillna(df[c].median() if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode().iloc[0])
        df[@ALL@].describe(include='all')
    """, ALL=allf)))
    if algo in ("kmeans", "kmedoids", "dbscan", "gmm"):
        sc = ("scaler = StandardScaler()\nX_model = scaler.fit_transform(df[fitur])   # standarisasi" if scale
              else "scaler = None\nX_model = df[fitur].values.astype(float)")
        c.append(_code(sc + "\nplt.scatter(df[fitur[0]], df[fitur[1]])\nplt.xlabel(fitur[0]); plt.ylabel(fitur[1]); plt.show()"))
    elif algo == "kmodes":
        c.append(_code("X_model = df[fitur].astype(str)\nX_model.head()"))
    else:
        sc = ("scaler = StandardScaler()\nX_model[fitur_num] = scaler.fit_transform(X_model[fitur_num])"
              if scale else "scaler = None")
        c.append(_code("X_model = df[fitur_num + fitur_kat].copy()\n" + sc +
                       "\nfor col in fitur_kat:\n    X_model[col] = X_model[col].astype(str)\n"
                       "kategorik = [X_model.columns.get_loc(col) for col in fitur_kat]   # posisi kolom kategorik\n"
                       "X_model.head()"))

    # ---------------- ELBOW
    c.append(_md("## 2. Elbow Method — menentukan jumlah cluster"))
    if algo == "dbscan":
        c.append(_md("DBSCAN tidak memakai K. Parameter **eps** dipilih dari tikungan grafik *k-distance* "
                     "(jarak tiap titik ke tetangga ke-`min_samples`)."))
        c.append(_code(_isi("""
            from sklearn.neighbors import NearestNeighbors
            MIN_SAMPLES = @MS@
            jarak, _ = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_model).kneighbors(X_model)
            kdist = np.sort(jarak[:, -1])
            plt.figure(figsize=(7, 4))
            plt.plot(kdist, color='steelblue')
            plt.title('Grafik k-distance untuk memilih eps')
            plt.xlabel('Titik (terurut)'); plt.ylabel('Jarak ke tetangga ke-%d' % MIN_SAMPLES)
            plt.show()
        """, MS=ms) + KNEE + "\nprint('Saran eps (tikungan kurva):', round(float(kdist[titik_siku(range(len(kdist)), kdist)]), 3))"))
    elif algo == "gmm":
        c.append(_code(_isi("""
            from sklearn.mixture import GaussianMixture
            bic, aic = [], []
            K_range = range(1, @KMAX@ + 1)
            for k in K_range:
                model = GaussianMixture(n_components=k, random_state=42).fit(X_model)
                bic.append(model.bic(X_model))
                aic.append(model.aic(X_model))

            plt.figure(figsize=(7, 4))
            plt.plot(K_range, bic, marker='o', color='darkorange', label='BIC')
            plt.plot(K_range, aic, marker='s', color='gray', label='AIC')
            plt.title('BIC / AIC untuk Menentukan Jumlah Komponen')
            plt.xlabel('Jumlah komponen'); plt.ylabel('Nilai'); plt.legend()
            plt.show()
            print('K dengan BIC terendah:', list(K_range)[int(np.argmin(bic))])
        """, KMAX=kmax)))
    else:
        if algo == "kmeans":
            loop = ("    model = KMeans(n_clusters=k, random_state=42, n_init='auto')\n"
                    "    model.fit(X_model)\n    nilai.append(model.inertia_)")
            imp, met, ylab = "from sklearn.cluster import KMeans", "Inertia", "Inertia"
        elif algo == "kmedoids":
            loop = ("    model = KMedoids(n_clusters=k, random_state=42)\n"
                    "    model.fit(X_model)\n    nilai.append(model.inertia_)")
            imp, met, ylab = "from sklearn_extra.cluster import KMedoids", "Inertia", "Inertia"
        elif algo == "kmodes":
            loop = ("    model = KModes(n_clusters=k, random_state=42, n_init=3)\n"
                    "    model.fit(X_model)\n    nilai.append(model.cost_)")
            imp, met, ylab = "from kmodes.kmodes import KModes", "Cost", "Cost"
        else:
            loop = ("    model = KPrototypes(n_clusters=k, random_state=42, n_init=3)\n"
                    "    model.fit(X_model, categorical=kategorik)\n    nilai.append(model.cost_)")
            imp, met, ylab = "from kmodes.kprototypes import KPrototypes", "Cost", "Cost"
        warna = {"kmeans": "purple", "kmedoids": "purple", "kmodes": "teal", "kprototypes": "crimson"}[algo]
        attr = "model.inertia_" if met == "Inertia" else "model.cost_"
        c.append(_code(_isi("""
            @IMP@
            nilai = []                      # @ATTR@ untuk tiap K
            K_range = range(1, @KMAX@ + 1)
            for k in K_range:
            @LOOP@

            plt.figure(figsize=(7, 4))
            plt.plot(K_range, nilai, marker='o', color='@WARNA@')
            plt.title('Elbow Method untuk Menentukan K Optimal')
            plt.xlabel('Nilai K')
            plt.ylabel('@YLAB@')
            plt.show()
        """, IMP=imp, ATTR=attr, KMAX=kmax, WARNA=warna, YLAB=ylab).replace("@LOOP@", loop)))
        c.append(_code(_isi("""
            elbow = pd.DataFrame({'K': list(K_range), '@MET@': nilai})
            elbow['Penurunan (%)'] = (-elbow['@MET@'].pct_change() * 100).round(2)
            display(elbow)
        """, MET=met) + KNEE + "\nprint('Saran K (titik siku):', titik_siku(list(K_range), nilai))"))

    # ---------------- MODEL AKHIR
    c.append(_md(f"## 3. Jalankan {nama} dengan parameter terpilih"))
    if algo == "kmeans":
        c.append(_code(_isi("""
            K_OPTIMAL = @K@     # ganti sesuai hasil elbow
            kmeans = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init='auto')
            df['Cluster'] = kmeans.fit_predict(X_model)
            labels = df['Cluster'].values
            pusat = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_) if scaler else kmeans.cluster_centers_, columns=fitur)
            pusat
        """, K=k)))
    elif algo == "kmedoids":
        c.append(_code(_isi("""
            K_OPTIMAL = @K@     # ganti sesuai hasil elbow
            kmed_model = KMedoids(n_clusters=K_OPTIMAL, random_state=42)
            df['Cluster'] = kmed_model.fit_predict(X_model)
            labels = df['Cluster'].values
            pusat = df[fitur].iloc[kmed_model.medoid_indices_].reset_index(drop=True)   # medoid = titik data asli
            pusat
        """, K=k)))
    elif algo == "kmodes":
        c.append(_code(_isi("""
            K_OPTIMAL = @K@     # ganti sesuai hasil elbow
            kmodes = KModes(n_clusters=K_OPTIMAL, random_state=42, n_init=3)
            df['Cluster'] = kmodes.fit_predict(X_model)
            labels = df['Cluster'].values
            centroids_kmodes = pd.DataFrame(kmodes.cluster_centroids_, columns=fitur)
            print(centroids_kmodes)
        """, K=k)))
    elif algo == "kprototypes":
        c.append(_code(_isi("""
            K_OPTIMAL = @K@     # ganti sesuai hasil elbow
            kp = KPrototypes(n_clusters=K_OPTIMAL, random_state=42, n_init=3)
            df['Cluster'] = kp.fit_predict(X_model, categorical=kategorik)
            labels = df['Cluster'].values
            prototype_centroids = pd.DataFrame(kp.cluster_centroids_, columns=fitur_num + fitur_kat)
            if scaler:   # kembalikan kolom numerik ke skala asli
                prototype_centroids[fitur_num] = scaler.inverse_transform(prototype_centroids[fitur_num].astype(float))
            print(prototype_centroids)
        """, K=k)))
    elif algo == "gmm":
        c.append(_code(_isi("""
            K_OPTIMAL = @K@     # ganti sesuai BIC terendah
            gmm = GaussianMixture(n_components=K_OPTIMAL, random_state=42)
            df['Cluster'] = gmm.fit_predict(X_model)
            labels = df['Cluster'].values
            probabilitas = gmm.predict_proba(X_model)       # peluang tiap data pada tiap komponen
            pusat = pd.DataFrame(scaler.inverse_transform(gmm.means_) if scaler else gmm.means_, columns=fitur)
            pusat['bobot'] = gmm.weights_
            pusat
        """, K=k)))
    else:
        c.append(_code(_isi("""
            from sklearn.cluster import DBSCAN
            dbscan = DBSCAN(eps=@EPS@, min_samples=@MS@)
            df['Cluster'] = dbscan.fit_predict(X_model)
            labels = df['Cluster'].values
            print('Jumlah cluster :', len(set(labels)) - (1 if -1 in labels else 0))
            print('Jumlah noise   :', int((labels == -1).sum()))
        """, EPS=eps, MS=ms)))

    # ---------------- VISUAL
    c.append(_md("## 4. Visualisasi"))
    if algo in ("kmeans", "kmedoids", "dbscan", "gmm"):
        marker = {"kmeans": ("X", "Centroid"), "kmedoids": ("P", "Medoid"), "gmm": ("X", "Pusat komponen")}.get(algo)
        extra = (f"plt.scatter(pusat[fitur[0]], pusat[fitur[1]], c='red', s=150, marker='{marker[0]}', "
                 f"edgecolors='black', label='{marker[1]}')\n") if marker else ""
        c.append(_code(f"""
plt.figure(figsize=(7, 5))
sns.scatterplot(x=fitur[0], y=fitur[1], hue='Cluster', data=df, palette='viridis')
{extra}plt.title('Hasil {nama}')
plt.legend()
plt.show()
"""))
    elif algo == "kprototypes":
        c.append(_code("""
plt.figure(figsize=(7, 5))
sns.scatterplot(x=fitur_num[0], y=fitur_num[1] if len(fitur_num) > 1 else fitur_num[0], hue='Cluster', data=df, palette='viridis')
plt.title('Hasil K-Prototypes')
plt.show()
df['Cluster'].value_counts().sort_index().plot.bar(color='crimson'); plt.title('Ukuran cluster'); plt.show()
"""))
    else:
        c.append(_code("df['Cluster'].value_counts().sort_index().plot.bar(color='teal')\n"
                       "plt.title('Ukuran tiap cluster'); plt.xlabel('Cluster'); plt.ylabel('Jumlah'); plt.show()"))
    if algo == "kmedoids":
        c.append(_md("Perbandingan dengan K-Means pada K yang sama (centroid = rata-rata, medoid = titik data asli):"))
        c.append(_code("""
from sklearn.cluster import KMeans
km_model = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init='auto')
label_km = km_model.fit_predict(X_model)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(df[fitur[0]], df[fitur[1]], c=label_km, cmap='viridis', alpha=0.6)
c_km = scaler.inverse_transform(km_model.cluster_centers_) if scaler else km_model.cluster_centers_
ax[0].scatter(c_km[:, 0], c_km[:, 1], c='red', s=150, marker='X', label='Centroid'); ax[0].set_title('K-Means'); ax[0].legend()
ax[1].scatter(df[fitur[0]], df[fitur[1]], c=labels, cmap='viridis', alpha=0.6)
ax[1].scatter(pusat[fitur[0]], pusat[fitur[1]], c='red', s=150, marker='P', label='Medoid'); ax[1].set_title('K-Medoids'); ax[1].legend()
plt.show()
print('Silhouette K-Means  :', round(silhouette_score(X_model, label_km), 4))
print('Silhouette K-Medoids:', round(silhouette_score(X_model, labels), 4))
"""))

    # ---------------- EVALUASI
    c.append(_md("## 5. Evaluasi hasil clustering"))
    if algo in ("kmeans", "kmedoids", "dbscan", "gmm"):
        ev = EVAL_NUM
        if algo == "kmeans":
            ev += "print('Inertia (SSE)         :', round(kmeans.inertia_, 4))\n"
        if algo == "kmedoids":
            ev += "print('Inertia               :', round(kmed_model.inertia_, 4))\n"
        if algo == "gmm":
            ev += "print('BIC                   :', round(gmm.bic(X_model), 2), '| AIC:', round(gmm.aic(X_model), 2))\n"
        c.append(_code(ev))
    elif algo == "kmodes":
        c.append(_code("""
from sklearn.preprocessing import OrdinalEncoder
print('Cost model            :', kmodes.cost_)
E = OrdinalEncoder().fit_transform(X_model)
print('Silhouette (Hamming)  :', round(silhouette_score(E, labels, metric='hamming'), 4))
"""))
    else:
        c.append(_code("""
print('Cost model            :', kp.cost_)
Xn = X_model[fitur_num].astype(float).values
print('Silhouette (numerik)  :', round(silhouette_score(Xn, labels), 4))
print('Davies-Bouldin        :', round(davies_bouldin_score(Xn, labels), 4))
print('Calinski-Harabasz     :', round(calinski_harabasz_score(Xn, labels), 2))
"""))

    # ---------------- PROFIL
    c.append(_md("## 6. Profil tiap cluster & simpan hasil"))
    prof = []
    if algo == "kmodes":
        prof.append("display(df.groupby('Cluster')[fitur].agg(lambda s: s.mode().iloc[0]))")
    elif algo == "kprototypes":
        prof.append("display(df.groupby('Cluster')[fitur_num].mean().round(3))")
        prof.append("display(df.groupby('Cluster')[fitur_kat].agg(lambda s: s.mode().iloc[0]))")
    else:
        prof.append("display(df.groupby('Cluster')[fitur].mean().round(3))")
    prof.append("display(df['Cluster'].value_counts().sort_index().rename('Jumlah'))")
    prof.append("df.to_csv('hasil_cluster.csv', index=False)   # unduh dari panel file")
    c.append(_code("\n".join(prof)))

    nb = {"cells": c, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    return json.dumps(nb, ensure_ascii=False, indent=1)


def kode_dari_notebook(nb_json):
    """Gabungan sel kode (untuk ditampilkan di app)."""
    nb = json.loads(nb_json)
    out = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            out.append("# " + "".join(cell["source"]).strip().replace("\n", "\n# "))
        else:
            out.append("".join(cell["source"]).strip())
    return "\n\n".join(out)
