"""
Logika clustering + Elbow Method (dipakai app.py).
Algoritma: K-Means, K-Medoids, K-Modes, K-Prototypes, DBSCAN, Gaussian Mixture.
"""
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analisis_otomatis as ao

warnings.filterwarnings("ignore")
SEED = 42

NAMA = {
    "kmeans": "K-Means",
    "kmedoids": "K-Medoids",
    "kmodes": "K-Modes",
    "kprototypes": "K-Prototypes",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture Model (GMM)",
}
NUMERIK = ("kmeans", "kmedoids", "dbscan", "gmm")
# metrik yang diplot pada Elbow (sesuai catatan: inertia_ untuk K-Means/K-Medoids, cost_ untuk K-Modes/K-Prototypes)
METRIK = {
    "kmeans": "Inertia", "kmedoids": "Inertia",
    "kmodes": "Cost", "kprototypes": "Cost",
    "gmm": "BIC", "dbscan": "k-distance",
}
PENJELASAN = {
    "kmeans": "Elbow memakai `model.inertia_` (jumlah kuadrat jarak titik ke centroid). Pilih K di tikungan kurva.",
    "kmedoids": "Elbow memakai `model.inertia_` (jumlah jarak titik ke medoid). Pilih K di tikungan kurva.",
    "kmodes": "Elbow memakai `model.cost_` (total ketidakcocokan kategori terhadap modus cluster).",
    "kprototypes": "Elbow memakai `model.cost_` (gabungan jarak numerik + ketidakcocokan kategori).",
    "gmm": "GMM tidak punya inertia; jumlah komponen dipilih dari BIC/AIC terendah.",
    "dbscan": "DBSCAN tidak memakai K. Parameter `eps` dipilih dari tikungan grafik k-distance.",
}
WARNA = {"kmeans": "purple", "kmedoids": "purple", "kmodes": "teal",
         "kprototypes": "crimson", "gmm": "darkorange", "dbscan": "steelblue"}


# ------------------------------------------------------------------ data
def perbaiki_url(url):
    """Buang <> pembungkus & ubah link share Google Drive menjadi link unduh langsung."""
    url = url.strip().strip("<>").strip()
    m = re.search(r"drive\.google\.com/file/d/([\w-]+)", url)
    if m:
        return f"https://drive.google.com/uc?id={m.group(1)}"
    return url


def baca_url(url):
    url = perbaiki_url(url)
    if url.lower().split("?")[0].endswith((".xlsx", ".xls")):
        return pd.read_excel(url)
    return pd.read_csv(url, sep=None, engine="python")


def titik_siku_umum(ks, nilai):
    """Titik terjauh dari garis lurus titik-awal -> titik-akhir (kurva naik/turun)."""
    x = np.array(ks, float)
    y = np.array(nilai, float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.max() == x.min() or y.max() == y.min():
        return int(ks[0])
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    dx, dy = xn[-1] - xn[0], yn[-1] - yn[0]
    jarak = np.abs(dx * (yn[0] - yn) - (xn[0] - xn) * dy) / np.hypot(dx, dy)
    return int(x[int(np.argmax(jarak))])


def siapkan(df, algo, num, kat, scale=True):
    """Bersihkan kolom terpilih & bentuk matriks sesuai algoritma."""
    num = list(num) if algo in NUMERIK + ("kprototypes",) else []
    kat = list(kat) if algo in ("kmodes", "kprototypes") else []
    kerja = df[num + kat].copy()
    for c in kerja.columns:
        if kerja[c].isna().any():
            if c in num:
                kerja[c] = kerja[c].fillna(kerja[c].median())
            else:
                kerja[c] = kerja[c].fillna(kerja[c].mode().iloc[0])
    d = dict(algo=algo, num=num, kat=kat, scale=scale, scaler=None, df=kerja)
    from sklearn.preprocessing import StandardScaler
    if algo in NUMERIK:
        X = kerja[num].astype(float).values
        if scale:
            d["scaler"] = StandardScaler().fit(X)
            X = d["scaler"].transform(X)
        d["X"] = X
    elif algo == "kmodes":
        d["Xk"] = kerja[kat].astype(str)
    else:  # kprototypes: numerik dulu, kategorik sesudahnya
        Xp = kerja[num + kat].copy()
        if scale and num:
            d["scaler"] = StandardScaler().fit(Xp[num].astype(float))
            Xp[num] = d["scaler"].transform(Xp[num].astype(float))
        for c in kat:
            Xp[c] = Xp[c].astype(str)
        d["Xp"] = Xp
        d["cat_idx"] = list(range(len(num), len(num) + len(kat)))
    return d


# ------------------------------------------------------------------ model
def _kmedoids(X, k):
    try:
        from sklearn_extra.cluster import KMedoids
        m = KMedoids(n_clusters=k, random_state=SEED).fit(X)
        return m.labels_, np.asarray(m.medoid_indices_), float(m.inertia_), "scikit-learn-extra"
    except Exception:
        lab, med = ao.kmedoids_sendiri(X, k)
        inertia = float(np.abs(X - X[med[lab]]).sum())
        return lab, np.asarray(med), inertia, "K-Medoids bawaan skrip (jarak Manhattan)"


def _balik(d, arr):
    """Kembalikan nilai numerik terstandarisasi ke skala asli."""
    return d["scaler"].inverse_transform(arr) if d["scaler"] is not None else arr


def fit_model(d, k=None, eps=0.5, min_samples=5):
    """Fit model akhir. Hasil: dict(label, pusat(DataFrame), metrik_model, mesin, probabilitas)."""
    algo = d["algo"]
    res = dict(probabilitas=None, mesin="scikit-learn")
    if algo == "kmeans":
        from sklearn.cluster import KMeans
        m = KMeans(n_clusters=k, random_state=SEED, n_init="auto").fit(d["X"])
        res.update(label=m.labels_, metrik_model=m.inertia_,
                   pusat=pd.DataFrame(_balik(d, m.cluster_centers_), columns=d["num"]))
    elif algo == "kmedoids":
        lab, med, ine, mesin = _kmedoids(d["X"], k)
        res.update(label=lab, metrik_model=ine, mesin=mesin,
                   pusat=d["df"][d["num"]].iloc[med].reset_index(drop=True))
    elif algo == "kmodes":
        from kmodes.kmodes import KModes
        m = KModes(n_clusters=k, random_state=SEED, n_init=3).fit(d["Xk"])
        res.update(label=m.labels_, metrik_model=m.cost_, mesin="kmodes",
                   pusat=pd.DataFrame(m.cluster_centroids_, columns=d["kat"]))
    elif algo == "kprototypes":
        from kmodes.kprototypes import KPrototypes
        m = KPrototypes(n_clusters=k, random_state=SEED, n_init=3).fit(d["Xp"], categorical=d["cat_idx"])
        pu = pd.DataFrame(m.cluster_centroids_, columns=d["num"] + d["kat"])
        if d["num"]:
            nilai = pu[d["num"]].astype(float).values
            pu[d["num"]] = _balik(d, nilai)
        res.update(label=m.labels_, metrik_model=m.cost_, mesin="kmodes", pusat=pu)
    elif algo == "gmm":
        from sklearn.mixture import GaussianMixture
        m = GaussianMixture(n_components=k, random_state=SEED).fit(d["X"])
        pu = pd.DataFrame(_balik(d, m.means_), columns=d["num"])
        pu["bobot"] = m.weights_
        res.update(label=m.predict(d["X"]), metrik_model=m.bic(d["X"]), pusat=pu,
                   probabilitas=m.predict_proba(d["X"]))
    elif algo == "dbscan":
        from sklearn.cluster import DBSCAN
        m = DBSCAN(eps=eps, min_samples=int(min_samples)).fit(d["X"])
        res.update(label=m.labels_, metrik_model=np.nan, pusat=None)
    res["label"] = np.asarray(res["label"])
    return res


# ------------------------------------------------------------------ elbow
def k_distance(d, min_samples=5):
    from sklearn.neighbors import NearestNeighbors
    n = min(int(min_samples), len(d["X"]))
    jarak, _ = NearestNeighbors(n_neighbors=n).fit(d["X"]).kneighbors(d["X"])
    return np.sort(jarak[:, -1])


def hitung_elbow(d, kmax=8, min_samples=5):
    """DataFrame elbow (K, metrik, penurunan, silhouette) + saran K."""
    from sklearn.metrics import silhouette_score
    algo = d["algo"]
    n = len(d["df"])
    if algo == "dbscan":
        kd = k_distance(d, min_samples)
        saran = float(kd[titik_siku_umum(list(range(len(kd))), kd)])
        tab = pd.DataFrame({"urutan_titik": np.arange(1, len(kd) + 1), "k-distance": kd})
        return dict(tabel=tab, saran=round(saran, 3), saran_silhouette=None)
    kmax = int(min(kmax, n - 1))
    ks = list(range(1, kmax + 1))
    baris = []
    for k in ks:
        r = {"K": k}
        try:
            if algo == "gmm":
                from sklearn.mixture import GaussianMixture
                m = GaussianMixture(n_components=k, random_state=SEED).fit(d["X"])
                r["BIC"], r["AIC"] = m.bic(d["X"]), m.aic(d["X"])
                lab = m.predict(d["X"])
            else:
                f = fit_model(d, k)
                r[METRIK[algo]] = f["metrik_model"]
                lab = f["label"]
            if algo in NUMERIK and k >= 2 and len(set(lab)) >= 2:
                r["Silhouette"] = silhouette_score(d["X"], lab)
        except Exception:
            r[METRIK[algo]] = np.nan
        baris.append(r)
    tab = pd.DataFrame(baris)
    met = METRIK[algo]
    if algo != "gmm":
        tab["Penurunan (%)"] = (-tab[met].pct_change() * 100).round(2)
    if algo == "gmm":
        saran = int(tab.loc[tab["BIC"].idxmin(), "K"])
    else:
        saran = titik_siku_umum(tab["K"].tolist(), tab[met].tolist())
    sil = None
    if "Silhouette" in tab and tab["Silhouette"].notna().any():
        sil = int(tab.loc[tab["Silhouette"].idxmax(), "K"])
    return dict(tabel=tab, saran=saran, saran_silhouette=sil)


# ------------------------------------------------------------------ evaluasi & profil
def evaluasi(d, label):
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    algo, lab = d["algo"], np.asarray(label)
    mask = lab != -1
    out = {}
    try:
        if algo in NUMERIK:
            X, l = d["X"][mask], lab[mask]
            if len(set(l)) >= 2 and len(X) > len(set(l)):
                out["Silhouette (makin tinggi makin baik, -1..1)"] = silhouette_score(X, l)
                out["Davies-Bouldin (makin rendah makin baik)"] = davies_bouldin_score(X, l)
                out["Calinski-Harabasz (makin tinggi makin baik)"] = calinski_harabasz_score(X, l)
        elif algo == "kmodes" and len(set(lab)) >= 2:
            from sklearn.preprocessing import OrdinalEncoder
            E = OrdinalEncoder().fit_transform(d["Xk"])
            out["Silhouette (jarak Hamming)"] = silhouette_score(E, lab, metric="hamming")
        elif algo == "kprototypes" and d["num"] and len(set(lab)) >= 2:
            Xn = d["Xp"][d["num"]].astype(float).values
            out["Silhouette (fitur numerik saja)"] = silhouette_score(Xn, lab)
            out["Davies-Bouldin (fitur numerik saja)"] = davies_bouldin_score(Xn, lab)
            out["Calinski-Harabasz (fitur numerik saja)"] = calinski_harabasz_score(Xn, lab)
    except Exception:
        pass
    return out


def ukuran_cluster(label):
    s = pd.Series(label).value_counts().sort_index()
    t = pd.DataFrame({"Cluster": [("Noise (-1)" if v == -1 else str(int(v))) for v in s.index],
                      "Jumlah": s.values})
    t["Persen (%)"] = (t["Jumlah"] / t["Jumlah"].sum() * 100).round(2)
    return t


def profil(d, label):
    df = d["df"].copy()
    df["Cluster"] = label
    bagian = []
    if d["num"]:
        bagian.append(df.groupby("Cluster")[d["num"]].mean().round(3))
    if d["kat"]:
        bagian.append(df.groupby("Cluster")[d["kat"]].agg(lambda s: s.mode().iloc[0]))
    return pd.concat(bagian, axis=1) if bagian else pd.DataFrame()


# ------------------------------------------------------------------ grafik
def fig_elbow(hasil, algo, k_pilih=None):
    tab = hasil["tabel"]
    if algo == "dbscan":
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(tab["urutan_titik"], tab["k-distance"], color=WARNA[algo])
        ax.axhline(hasil["saran"], ls="--", color="gray", label=f"saran eps ≈ {hasil['saran']}")
        ax.set(title="Grafik k-distance untuk memilih eps", xlabel="Titik (terurut)", ylabel="Jarak ke tetangga ke-k")
        ax.legend()
        return fig
    met = METRIK[algo]
    ada_sil = "Silhouette" in tab and tab["Silhouette"].notna().any()
    fig, axs = plt.subplots(1, 2 if ada_sil else 1, figsize=(11 if ada_sil else 7, 4), squeeze=False)
    ax = axs[0, 0]
    ax.plot(tab["K"], tab[met], marker="o", color=WARNA[algo], label=met)
    if algo == "gmm":
        ax.plot(tab["K"], tab["AIC"], marker="s", color="gray", label="AIC")
        ax.legend()
    ax.axvline(hasil["saran"], ls="--", color="gray")
    ax.set(title=f"Elbow Method untuk Menentukan K Optimal ({NAMA[algo]})",
           xlabel="Nilai K" if algo != "gmm" else "Jumlah komponen", ylabel=met)
    if k_pilih:
        ax.axvline(k_pilih, ls=":", color="red")
    if ada_sil:
        a2 = axs[0, 1]
        a2.plot(tab["K"], tab["Silhouette"], marker="o", color="seagreen")
        a2.set(title="Silhouette per K", xlabel="Nilai K", ylabel="Silhouette")
    fig.tight_layout()
    return fig


def fig_scatter(d, label, pusat, x, y, judul=""):
    df = d["df"]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    lab = np.asarray(label)
    for c in sorted(set(lab)):
        m = lab == c
        if c == -1:
            ax.scatter(df[x][m], df[y][m], c="lightgray", s=25, label="Noise")
        else:
            ax.scatter(df[x][m], df[y][m], s=30, alpha=0.75, label=f"Cluster {c}")
    if pusat is not None and x in pusat.columns and y in pusat.columns:
        marker = "P" if d["algo"] == "kmedoids" else "X"
        nm = "Medoid" if d["algo"] == "kmedoids" else "Centroid"
        ax.scatter(pusat[x], pusat[y], c="red", s=170, marker=marker, edgecolors="black", label=nm)
    ax.set(xlabel=x, ylabel=y, title=judul or f"Hasil {NAMA[d['algo']]}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_ukuran(label, algo):
    t = ukuran_cluster(label)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.bar(t["Cluster"].astype(str), t["Jumlah"], color=WARNA[algo])
    ax.set(title="Ukuran tiap cluster", xlabel="Cluster", ylabel="Jumlah data")
    for i, v in enumerate(t["Jumlah"]):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


def fig_kategori(d, label, kolom):
    ct = pd.crosstab(d["df"][kolom].astype(str), np.asarray(label), normalize="columns") * 100
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ct.T.plot.bar(stacked=True, ax=ax, colormap="viridis")
    ax.set(title=f"Komposisi '{kolom}' per cluster (%)", xlabel="Cluster", ylabel="%")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


def bandingkan_kmeans_kmedoids(d, k):
    """Jalankan K-Means & K-Medoids pada data yang sama (seperti contoh perbandingan)."""
    d1 = dict(d, algo="kmeans")
    d2 = dict(d, algo="kmedoids")
    f1, f2 = fit_model(d1, k), fit_model(d2, k)
    baris = []
    for nm, dd, f in (("K-Means", d1, f1), ("K-Medoids", d2, f2)):
        e = evaluasi(dd, f["label"])
        baris.append({"Metode": nm, "Inertia": f["metrik_model"], **e})
    return pd.DataFrame(baris), (d1, f1), (d2, f2)
