#!/usr/bin/env python3
"""
ANALISIS DATA MINING OTOMATIS
Upload data (CSV/Excel) -> langsung keluar hasil di folder `hasil/`.

Mode:
  cluster : K-Means / K-Medoids / K-Modes / K-Prototypes (dipilih otomatis dari tipe data)
  nb      : Naive Bayes (Gaussian / Categorical, otomatis)
  assoc   : Association Rules (Apriori / FP-Growth), format biner ATAU basket
  fs      : Feature Selection (Filter + Wrapper + Embedded, lalu voting)
  auto    : tebak otomatis (default)

Contoh:
  python analisis_otomatis.py data.csv
  python analisis_otomatis.py data.csv --mode nb --target Status
  python analisis_otomatis.py market.csv --mode assoc --min-support 0.05 --min-conf 0.5
  python analisis_otomatis.py data.csv --mode fs --target Status
  python analisis_otomatis.py data.csv --mode cluster --k 4
  python analisis_otomatis.py train.csv --mode nb --target Status --predict data_baru.csv

Di Google Colab: jalankan tanpa argumen, nanti muncul tombol upload file.

Library: pip install pandas numpy scikit-learn matplotlib seaborn openpyxl
Opsional: scikit-learn-extra (K-Medoids), kmodes (K-Modes/K-Prototypes),
          mlxtend (Apriori/FP-Growth), networkx (graf asosiasi)
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
OUT = "hasil"
SEED = 42


# ----------------------------------------------------------------- utilitas
def info(msg=""):
    print(msg, flush=True)


def judul(teks):
    info("\n" + "=" * 70 + f"\n{teks}\n" + "=" * 70)


def simpan_df(df, nama, index=False):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, nama)
    df.to_csv(path, index=index)
    info(f"  [disimpan] {path}")


def simpan_fig(nama):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, nama)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    info(f"  [disimpan] {path}")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close()


def baca_data(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, sep=None, engine="python")  # deteksi ; , tab otomatis
    except Exception:
        return pd.read_csv(path, sep=";")


def buang_kolom_id(df, simpan=()):
    """Buang kolom ID (nama 'id/no/kode' atau semua nilainya unik bertipe teks)."""
    hapus = []
    for c in df.columns:
        if c in simpan:
            continue
        nama = str(c).lower().strip()
        unik_semua = df[c].nunique() == len(df)
        if nama in ("id", "no", "no.", "kode", "index", "unnamed: 0") or nama.endswith("_id"):
            hapus.append(c)
        elif unik_semua and df[c].dtype == object:
            hapus.append(c)
    if hapus:
        info(f"  Kolom ID dibuang: {hapus}")
    return df.drop(columns=hapus)


def bersihkan(df):
    """Isi missing value: numerik -> median, kategorik -> modus."""
    df = df.copy()
    for c in df.columns:
        if df[c].isna().any():
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].median())
            else:
                df[c] = df[c].fillna(df[c].mode().iloc[0])
    return df


def kolom_tipe(df):
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    kat = [c for c in df.columns if c not in num]
    return num, kat


def titik_siku(ks, nilai):
    """Elbow: titik terjauh dari garis lurus antara titik awal dan akhir."""
    x = np.array(ks, float)
    y = np.array(nilai, float)
    if len(x) < 3 or y.max() == y.min():
        return ks[0]
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    jarak = np.abs(xn + yn - 1) / np.sqrt(2)  # garis dari (0,1) ke (1,0) pada kurva turun
    return int(ks[int(np.argmax(jarak))])



# ----------------------------------------------------------------- IMPLEMENTASI CADANGAN (tanpa library tambahan)
def kmedoids_sendiri(X, k, seed=SEED, n_restart=10, max_iter=100):
    """K-Medoids (alternating/Voronoi iteration). Pusat = titik data asli, jarak Manhattan."""
    from scipy.spatial.distance import cdist
    D = cdist(X, X, metric="cityblock")
    rng = np.random.default_rng(seed)
    terbaik = (np.inf, None, None)
    for _ in range(n_restart):
        med = rng.choice(len(X), k, replace=False)
        for _ in range(max_iter):
            label = D[:, med].argmin(axis=1)
            baru = med.copy()
            for c in range(k):
                idx = np.where(label == c)[0]
                if len(idx):
                    baru[c] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
            if np.array_equal(np.sort(baru), np.sort(med)):
                break
            med = baru
        label = D[:, med].argmin(axis=1)
        cost = D[np.arange(len(X)), med[label]].sum()
        if cost < terbaik[0]:
            terbaik = (cost, label, med)
    return terbaik[1], terbaik[2]


def apriori_sendiri(B, min_support, max_len):
    """Apriori sederhana pada DataFrame boolean. Hasil: DataFrame [support, itemsets]."""
    from itertools import combinations
    M = B.values
    n = len(B)
    nama = list(B.columns)
    sup = M.mean(axis=0)
    level = {frozenset([i]): s for i, s in enumerate(sup) if s >= min_support}
    semua = dict(level)
    k = 2
    while level and k <= max_len:
        items = sorted({i for s in level for i in s})
        kandidat = set()
        for s in level:
            for i in items:
                if i not in s:
                    c = s | {i}
                    # sifat Apriori: semua subset harus frequent
                    if len(c) == k and all(frozenset(sub) in level for sub in combinations(c, k - 1)):
                        kandidat.add(c)
        level = {}
        for c in kandidat:
            s = M[:, list(c)].all(axis=1).mean()
            if s >= min_support:
                level[c] = s
        semua.update(level)
        k += 1
    df = pd.DataFrame({"support": list(semua.values()),
                       "itemsets": [frozenset(nama[i] for i in s) for s in semua]})
    return df


def buat_aturan(fi, min_conf):
    """Bentuk aturan X->Y dari frequent itemset. Metrik sesuai rumus materi."""
    from itertools import combinations
    sup = {s: v for s, v in zip(fi["itemsets"], fi["support"])}
    baris = []
    for s, sxy in sup.items():
        if len(s) < 2:
            continue
        for r in range(1, len(s)):
            for a in combinations(sorted(s), r):
                a = frozenset(a)
                c = s - a
                if a not in sup or c not in sup:
                    continue
                conf = sxy / sup[a]
                if conf < min_conf:
                    continue
                lift = conf / sup[c]
                conv = np.inf if conf >= 1 else (1 - sup[c]) / (1 - conf)
                baris.append({"antecedents": a, "consequents": c, "support": sxy, "confidence": conf,
                              "lift": lift, "leverage": sxy - sup[a] * sup[c], "conviction": conv})
    return pd.DataFrame(baris, columns=["antecedents", "consequents", "support", "confidence",
                                        "lift", "leverage", "conviction"])

# ----------------------------------------------------------------- CLUSTER
def mode_cluster(df, args):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    judul("CLUSTERING")
    df = buang_kolom_id(df)
    if args.target and args.target in df.columns:
        df = df.drop(columns=[args.target])
    df = bersihkan(df)
    num, kat = kolom_tipe(df)
    info(f"  Numerik : {num}\n  Kategorik: {kat}")
    n = len(df)
    kmax = min(args.kmax, max(2, n - 1))
    ks = list(range(2, kmax + 1))
    hasil = df.copy()

    if num and not kat:
        X = df[num].values
        if not args.no_scale:
            X = StandardScaler().fit_transform(X)
        # deteksi outlier (IQR)
        q1, q3 = np.percentile(X, 25, axis=0), np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        outlier = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).any(axis=1).mean()
        info(f"  Baris dengan outlier (IQR): {outlier:.1%}")
        metode = args.method
        if metode == "auto":
            metode = "kmedoids" if outlier > 0.02 else "kmeans"
        inertia, sil = [], []
        for k in ks:
            m = KMeans(n_clusters=k, random_state=SEED, n_init="auto").fit(X)
            inertia.append(m.inertia_)
            sil.append(silhouette_score(X, m.labels_))
        k = args.k or ks[int(np.argmax(sil))]
        info(f"  K terpilih = {k} (silhouette tertinggi={max(sil):.3f}; siku elbow={titik_siku(ks, inertia)})")
        plt.figure(figsize=(6, 3.5))
        plt.plot(ks, inertia, "o-", color="purple")
        plt.xlabel("K"); plt.ylabel("Inertia (SSE)"); plt.title("Elbow Method")
        simpan_fig("cluster_elbow.png")
        if metode == "kmedoids":
            try:
                from sklearn_extra.cluster import KMedoids
                label = KMedoids(n_clusters=k, random_state=SEED).fit(X).labels_
                info("  Metode: K-Medoids (scikit-learn-extra; ada outlier, pusat = titik asli)")
            except Exception as e:
                info(f"  scikit-learn-extra tidak bisa dipakai ({type(e).__name__}); "
                     "pakai K-Medoids bawaan skrip (jarak Manhattan).")
                label, _ = kmedoids_sendiri(X, k)
        else:
            model = KMeans(n_clusters=k, random_state=SEED, n_init="auto").fit(X)
            label = model.labels_
            info("  Metode: K-Means")
        info(f"  Silhouette akhir: {silhouette_score(X, label):.3f}")
        Z = PCA(n_components=2).fit_transform(X) if X.shape[1] > 2 else X
        xl = "PC1" if X.shape[1] > 2 else num[0]
        yl = "PC2" if X.shape[1] > 2 else (num[1] if len(num) > 1 else "")
        plt.figure(figsize=(6, 4.5))
        plt.scatter(Z[:, 0], Z[:, 1] if Z.shape[1] > 1 else np.zeros(len(Z)), c=label, cmap="viridis", alpha=0.7)
        plt.xlabel(xl); plt.ylabel(yl); plt.title(f"Hasil cluster ({metode}, K={k})")
        simpan_fig("cluster_scatter.png")

    elif kat:
        try:
            from kmodes.kmodes import KModes
            from kmodes.kprototypes import KPrototypes
        except ImportError:
            info("  Data kategorik butuh library kmodes. Install: pip install kmodes")
            return
        if not num:
            metode = "kmodes"
            X = df[kat].astype(str)
            costs = [KModes(n_clusters=k, init="Huang", n_init=3, random_state=SEED).fit(X).cost_ for k in ks]
            k = args.k or titik_siku(ks, costs)
            model = KModes(n_clusters=k, init="Huang", n_init=5, random_state=SEED)
            label = model.fit_predict(X)
            info(f"  Metode: K-Modes, K={k}")
        else:
            metode = "kprototypes"
            Xn = StandardScaler().fit_transform(df[num]) if not args.no_scale else df[num].values
            X = np.column_stack([np.asarray(Xn, dtype=float).astype(object), df[kat].astype(str).values.astype(object)])
            idx = list(range(len(num), len(num) + len(kat)))
            costs = [KPrototypes(n_clusters=k, init="Cao", n_init=1, random_state=SEED).fit(X, categorical=idx).cost_
                     for k in ks]
            k = args.k or titik_siku(ks, costs)
            model = KPrototypes(n_clusters=k, init="Cao", n_init=1, random_state=SEED)
            label = model.fit_predict(X, categorical=idx)
            info(f"  Metode: K-Prototypes (campuran), K={k}")
        plt.figure(figsize=(6, 3.5))
        plt.plot(ks, costs, "o-", color="teal")
        plt.xlabel("K"); plt.ylabel("Cost"); plt.title("Elbow (cost)")
        simpan_fig("cluster_elbow.png")
        pd.Series(label).value_counts().sort_index().plot.bar(color="teal")
        plt.xlabel("Cluster"); plt.ylabel("Jumlah"); plt.title("Ukuran cluster")
        simpan_fig("cluster_ukuran.png")
    else:
        info("  Tidak ada kolom yang bisa dicluster.")
        return

    hasil["Cluster"] = label
    simpan_df(hasil, "cluster_hasil.csv")
    judul("PROFIL TIAP CLUSTER")
    info(hasil["Cluster"].value_counts().sort_index().to_string())
    if num:
        prof = hasil.groupby("Cluster")[num].mean().round(2)
        info("\nRata-rata numerik:\n" + prof.to_string())
        simpan_df(prof, "cluster_profil_numerik.csv", index=True)
    if kat:
        modus = hasil.groupby("Cluster")[kat].agg(lambda s: s.mode().iloc[0])
        info("\nModus kategorik:\n" + modus.to_string())
        simpan_df(modus, "cluster_profil_kategorik.csv", index=True)


# ----------------------------------------------------------------- NAIVE BAYES
class PrepNB:
    """Encode kategori -> angka; numerik di-bin jika data campuran."""

    def fit(self, X):
        from sklearn.preprocessing import KBinsDiscretizer
        self.num, self.kat = kolom_tipe(X)
        self.gauss = len(self.kat) == 0
        self.cats = {c: sorted(X[c].astype(str).unique()) for c in self.kat}
        if self.num and not self.gauss:
            self.kb = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile", subsample=None)
            self.kb.fit(X[self.num])
        self.min_cat = None
        return self

    def transform(self, X):
        if self.gauss:
            return X[self.num].values.astype(float)
        cols = []
        for c in self.kat:
            peta = {v: i for i, v in enumerate(self.cats[c])}
            cols.append(X[c].astype(str).map(lambda v: peta.get(v, len(peta))).values)  # kategori baru -> kode ekstra
        if self.num:
            b = self.kb.transform(X[self.num]).astype(int)
            cols += [b[:, i] for i in range(b.shape[1])]
        return np.column_stack(cols)

    def min_categories(self):
        m = [len(self.cats[c]) + 1 for c in self.kat]
        m += [4 + 1] * len(self.num) if self.num else []
        return np.array(m)


def mode_nb(df, args):
    from sklearn.naive_bayes import GaussianNB, CategoricalNB
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    judul("NAIVE BAYES")
    target = args.target or df.columns[-1]
    if target not in df.columns:
        info(f"  Kolom target '{target}' tidak ada. Kolom tersedia: {list(df.columns)}")
        return
    info(f"  Target: {target}")
    df = bersihkan(buang_kolom_id(df, simpan=(target,)))
    y = df[target].astype(str)
    X = df.drop(columns=[target])
    prep = PrepNB().fit(X)
    Xe = prep.transform(X)
    tipe = "GaussianNB (semua fitur numerik)" if prep.gauss else "CategoricalNB (alpha=1 / Laplace smoothing)"
    info(f"  Model: {tipe}")

    def buat():
        return GaussianNB() if prep.gauss else CategoricalNB(alpha=1.0, min_categories=prep.min_categories())

    # prior
    prior = y.value_counts(normalize=True).round(4)
    info("\nPrior P(Y):\n" + prior.to_string())

    # tabel frekuensi (bahan likelihood)
    if not prep.gauss:
        tab = []
        Xl = X.copy()
        for c in prep.num:
            Xl[c] = pd.qcut(X[c], 4, duplicates="drop").astype(str)
        for c in Xl.columns:
            t = pd.crosstab(Xl[c], y).reset_index()
            t.insert(0, "Fitur", c)
            t = t.rename(columns={c: "Kategori"})
            tab.append(t)
        simpan_df(pd.concat(tab, ignore_index=True), "nb_tabel_frekuensi.csv")

    # evaluasi
    n = len(y)
    kelas_min = y.value_counts().min()
    if n >= 40 and kelas_min >= 2:
        Xtr, Xte, ytr, yte = train_test_split(Xe, y, test_size=0.2, random_state=SEED, stratify=y)
        pred = buat().fit(Xtr, ytr).predict(Xte)
        info(f"\nEvaluasi: hold-out 80/20 (data uji = {len(yte)})")
    elif kelas_min >= 2:
        k = int(min(5, kelas_min))
        pred = cross_val_predict(buat(), Xe, y, cv=StratifiedKFold(k, shuffle=True, random_state=SEED))
        yte = y
        info(f"\nEvaluasi: Stratified {k}-fold cross-validation (data kecil, n={n})")
    else:
        pred = buat().fit(Xe, y).predict(Xe)
        yte = y
        info("\nEvaluasi pada data latih (ada kelas dengan < 2 data)")
    info(f"Akurasi: {accuracy_score(yte, pred):.4f}")
    info(classification_report(yte, pred, zero_division=0))
    labels = sorted(y.unique())
    cm = pd.DataFrame(confusion_matrix(yte, pred, labels=labels), index=labels, columns=labels)
    info("Confusion matrix (baris=aktual, kolom=prediksi):\n" + cm.to_string())
    simpan_df(cm, "nb_confusion_matrix.csv", index=True)
    try:
        import seaborn as sns
        plt.figure(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Prediksi"); plt.ylabel("Aktual")
        simpan_fig("nb_confusion_matrix.png")
    except ImportError:
        pass

    model = buat().fit(Xe, y)
    out = X.copy()
    out["Prediksi"] = model.predict(Xe)
    pr = pd.DataFrame(model.predict_proba(Xe), columns=[f"P({c})" for c in model.classes_]).round(4)
    simpan_df(pd.concat([out.reset_index(drop=True), pr], axis=1), "nb_prediksi_data.csv")

    if args.predict:
        baru = bersihkan(baca_data(args.predict))
        kolom = [c for c in X.columns if c in baru.columns]
        if len(kolom) != len(X.columns):
            info(f"  File prediksi kurang kolom: {set(X.columns) - set(baru.columns)}")
            return
        Xb = prep.transform(baru[X.columns])
        hasil = baru.copy()
        hasil["Prediksi"] = model.predict(Xb)
        pb = pd.DataFrame(model.predict_proba(Xb), columns=[f"P({c})" for c in model.classes_]).round(4)
        hasil = pd.concat([hasil.reset_index(drop=True), pb], axis=1)
        info("\nPrediksi data baru:\n" + hasil.head(20).to_string())
        simpan_df(hasil, "nb_prediksi_data_baru.csv")


# ----------------------------------------------------------------- ASSOCIATION RULES
def muat_transaksi(path):
    """Kembalikan DataFrame boolean (baris=transaksi, kolom=item). Terima format biner atau basket."""
    raw = open(path, encoding="utf-8-sig").read().strip().splitlines() if not path.lower().endswith(("xlsx", "xls")) else None
    if raw is not None:
        sep = max([";", ",", "\t"], key=lambda s: raw[0].count(s))
        baris = [[v.strip() for v in r.split(sep) if v.strip() != ""] for r in raw]
        kepala = baris[0]
        isi = baris[1:]
        biner = all(len(r) == len(kepala) and set(r) <= {"0", "1", "0.0", "1.0"} for r in isi[:200] if r)
        if biner and len(kepala) > 1:
            df = pd.DataFrame([[float(v) for v in r] for r in isi if len(r) == len(kepala)], columns=kepala)
            return df.astype(bool)
        # kolom pertama bisa jadi ID transaksi di format biner
        if all(len(r) == len(kepala) and set(r[1:]) <= {"0", "1"} for r in isi[:200] if r) and len(kepala) > 2:
            df = pd.DataFrame([[float(v) for v in r[1:]] for r in isi if len(r) == len(kepala)], columns=kepala[1:])
            return df.astype(bool)
        # format basket: tiap baris = daftar item (baris pertama dianggap data juga bila bukan header)
        trx = [r for r in baris if r]
        items = sorted({i for r in trx for i in r})
        data = [{i: (i in set(r)) for i in items} for r in trx]
        return pd.DataFrame(data)
    df = pd.read_excel(path)
    num = [c for c in df.columns if set(df[c].dropna().unique()) <= {0, 1, True, False}]
    return df[num].astype(bool)


def mode_assoc(path, args):
    try:
        from mlxtend.frequent_patterns import apriori, fpgrowth
        ada_mlxtend = True
    except ImportError:
        ada_mlxtend = False
        info("  mlxtend tidak ada -> memakai Apriori bawaan skrip (pip install mlxtend untuk FP-Growth).")
    judul("ASSOCIATION RULES (MARKET BASKET)")
    B = muat_transaksi(path)
    info(f"  Transaksi: {len(B)} | Item: {B.shape[1]}")
    freq = B.sum().sort_values(ascending=False)
    simpan_df(freq.rename("jumlah_muncul").to_frame(), "assoc_frekuensi_item.csv", index=True)
    info("  10 item terlaris:\n" + freq.head(10).to_string())
    plt.figure(figsize=(7, 4))
    freq.head(15).iloc[::-1].plot.barh(color="steelblue")
    plt.xlabel("Jumlah transaksi"); plt.title("Item paling sering dibeli")
    simpan_fig("assoc_frekuensi_item.png")

    if ada_mlxtend:
        algo = fpgrowth if args.algo == "fpgrowth" else apriori
    else:
        algo = lambda D, min_support, use_colnames, max_len: apriori_sendiri(D, min_support, max_len)
    ms = args.min_support
    fi = pd.DataFrame()
    for _ in range(6):  # turunkan support otomatis bila tidak ada hasil
        fi = algo(B, min_support=ms, use_colnames=True, max_len=args.max_len)
        if len(fi) > 0 and (fi["itemsets"].map(len) >= 2).any():
            break
        info(f"  Support {ms:.3f} belum menghasilkan kombinasi >= 2 item, diturunkan.")
        ms /= 2
    info(f"  Algoritma: {args.algo} | min_support={ms:.4f} | frequent itemset = {len(fi)}")
    fi = fi.sort_values("support", ascending=False)
    fi_out = fi.copy()
    fi_out["itemsets"] = fi_out["itemsets"].map(lambda s: ", ".join(sorted(s)))
    simpan_df(fi_out, "assoc_frequent_itemset.csv")
    if (fi["itemsets"].map(len) < 2).all():
        info("  Tidak ada kombinasi >= 2 item; aturan tidak dapat dibentuk.")
        return
    rules = buat_aturan(fi, args.min_conf)  # rumus support/confidence/lift/leverage/conviction (sama dengan materi)
    rules = rules[rules["lift"] > 1].sort_values("lift", ascending=False)
    info(f"  Aturan (confidence >= {args.min_conf}, lift > 1): {len(rules)}")
    if rules.empty:
        info("  Tidak ada aturan. Coba turunkan --min-conf atau --min-support.")
        return
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    r = rules[cols].copy()
    for c in ("antecedents", "consequents"):
        r[c] = r[c].map(lambda s: ", ".join(sorted(s)))
    r = r.round(4)
    simpan_df(r, "assoc_rules.csv")
    info("\nTop 10 aturan (urut Lift):\n" + r.head(10).to_string(index=False))
    plt.figure(figsize=(6, 4.5))
    sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis")
    plt.colorbar(sc, label="Lift"); plt.xlabel("Support"); plt.ylabel("Confidence")
    plt.title("Scatter plot aturan asosiasi")
    simpan_fig("assoc_scatter.png")
    try:
        import networkx as nx
        G = nx.DiGraph()
        for _, row in rules.head(15).iterrows():
            for a in row["antecedents"]:
                for c in row["consequents"]:
                    G.add_edge(a, c, weight=row["lift"])
        plt.figure(figsize=(7, 5))
        nx.draw(G, with_labels=True, node_color="lightblue", node_size=1800, font_size=8, arrows=True)
        plt.title("Graf aturan (top 15 lift)")
        simpan_fig("assoc_graf.png")
    except ImportError:
        pass
    top = r.iloc[0]
    info(f"\nInterpretasi aturan teratas: pembeli [{top['antecedents']}] cenderung membeli [{top['consequents']}] "
         f"(support {top['support']:.1%}, confidence {top['confidence']:.1%}, lift {top['lift']:.2f}x lebih besar "
         "dari peluang acak). Ini keterkaitan, bukan sebab-akibat.")


# ----------------------------------------------------------------- FEATURE SELECTION
def mode_fs(df, args):
    from sklearn.feature_selection import (f_classif, f_regression, mutual_info_classif,
                                           mutual_info_regression, RFECV)
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression, LassoCV
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    judul("FEATURE SELECTION")
    target = args.target or df.columns[-1]
    if target not in df.columns:
        info(f"  Kolom target '{target}' tidak ada. Kolom tersedia: {list(df.columns)}")
        return
    info(f"  Target: {target}")
    df = bersihkan(buang_kolom_id(df, simpan=(target,)))
    y_raw = df[target]
    klasifikasi = (not pd.api.types.is_numeric_dtype(y_raw)) or y_raw.nunique() <= 10
    y = LabelEncoder().fit_transform(y_raw.astype(str)) if klasifikasi else y_raw.values.astype(float)
    info(f"  Jenis masalah: {'klasifikasi' if klasifikasi else 'regresi'}")
    X = pd.get_dummies(df.drop(columns=[target]), dtype=float)
    cols = X.columns
    Xs = StandardScaler().fit_transform(X)
    p = X.shape[1]
    info(f"  Jumlah fitur (setelah one-hot): {p}")
    hasil = pd.DataFrame(index=cols)

    # FILTER
    f, pv = (f_classif if klasifikasi else f_regression)(Xs, y)
    hasil["Filter_F"] = np.nan_to_num(f)
    hasil["Filter_pvalue"] = pv
    hasil["Filter_MI"] = (mutual_info_classif if klasifikasi else mutual_info_regression)(Xs, y, random_state=SEED)
    korelasi = X.corr().abs()
    pasangan = [(a, b, korelasi.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if korelasi.loc[a, b] > 0.9]
    if pasangan:
        info("  Pasangan fitur berkorelasi > 0.9 (multikolinearitas):")
        for a, b, v in pasangan[:10]:
            info(f"    {a} ~ {b}: {v:.2f}")
    v_filter = hasil["Filter_MI"] >= hasil["Filter_MI"].median()

    # WRAPPER (RFECV)
    n_cv = 5 if len(y) >= 25 else 3
    est = LogisticRegression(max_iter=2000) if klasifikasi else LinearRegression()
    try:
        rf_sel = RFECV(est, step=1, cv=n_cv, scoring="accuracy" if klasifikasi else "r2", min_features_to_select=1).fit(Xs, y)
        hasil["Wrapper_RFE_rank"] = rf_sel.ranking_
        v_wrap = pd.Series(rf_sel.support_, index=cols)
        info(f"  RFECV memilih {int(rf_sel.support_.sum())} fitur")
    except Exception as e:
        info(f"  RFECV dilewati: {e}")
        v_wrap = pd.Series(False, index=cols)

    # EMBEDDED
    rf = (RandomForestClassifier if klasifikasi else RandomForestRegressor)(n_estimators=300, random_state=SEED).fit(Xs, y)
    hasil["Embedded_RF_importance"] = rf.feature_importances_
    v_rf = hasil["Embedded_RF_importance"] >= hasil["Embedded_RF_importance"].mean()
    if klasifikasi:
        lm = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=2000).fit(Xs, y)
        coef = np.abs(lm.coef_).max(axis=0)
    else:
        coef = np.abs(LassoCV(cv=n_cv, random_state=SEED).fit(Xs, y).coef_)
    hasil["Embedded_Lasso_coef"] = coef
    v_lasso = pd.Series(coef > 1e-6, index=cols)

    hasil["Suara"] = v_filter.astype(int) + v_wrap.astype(int) + v_rf.astype(int) + v_lasso.astype(int)
    hasil["Rekomendasi"] = np.where(hasil["Suara"] >= 2, "PERTAHANKAN", "kandidat dibuang")
    hasil = hasil.sort_values(["Suara", "Embedded_RF_importance"], ascending=False).round(5)
    info("\nHasil (Suara = berapa metode dari 4 yang memilih fitur ini):\n" + hasil.to_string())
    simpan_df(hasil, "fs_hasil.csv", index=True)
    plt.figure(figsize=(7, max(3, 0.3 * min(p, 25))))
    hasil["Embedded_RF_importance"].head(25).iloc[::-1].plot.barh(color="seagreen")
    plt.xlabel("Importance (Random Forest)"); plt.title("Kepentingan fitur")
    simpan_fig("fs_importance.png")
    info("\nFitur dipertahankan: " + ", ".join(hasil.index[hasil["Suara"] >= 2]))


# ----------------------------------------------------------------- MAIN
def deteksi_mode(path, df, args):
    """assoc jika data biner (0/1) atau format basket (jumlah item per baris berbeda-beda)."""
    if df is None:
        return "assoc"
    if df.shape[1] >= 3:
        biner = df.apply(lambda s: set(s.dropna().unique()) <= {0, 1, 0.0, 1.0}).sum()
        if biner >= max(3, 0.8 * df.shape[1]):
            return "assoc"
    return "nb" if args.target else "cluster"


def main():
    ap = argparse.ArgumentParser(description="Analisis data mining otomatis")
    ap.add_argument("file", nargs="?", help="CSV/Excel (kosong = upload di Colab)")
    ap.add_argument("--mode", default="auto", choices=["auto", "cluster", "nb", "assoc", "fs"])
    ap.add_argument("--target", help="kolom target (nb, fs). Default: kolom terakhir")
    ap.add_argument("--k", type=int, help="jumlah cluster (default otomatis)")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--method", default="auto", choices=["auto", "kmeans", "kmedoids"])
    ap.add_argument("--no-scale", action="store_true", help="jangan standarisasi data numerik")
    ap.add_argument("--min-support", type=float, default=0.05)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=3)
    ap.add_argument("--algo", default="apriori", choices=["apriori", "fpgrowth"])
    ap.add_argument("--predict", help="file data baru untuk diprediksi (mode nb)")
    ap.add_argument("--out", default="hasil", help="folder hasil")
    args, _ = ap.parse_known_args()
    global OUT
    OUT = args.out

    path = args.file
    if not path:
        try:
            from google.colab import files
            up = files.upload()
            path = list(up.keys())[0]
        except ImportError:
            ap.error("Berikan nama file data, contoh: python analisis_otomatis.py data.csv")
    info(f"File: {path}")
    mode = args.mode
    if mode == "assoc":
        return mode_assoc(path, args)
    raw_ragged = False
    if not path.lower().endswith((".xlsx", ".xls")):
        baris = [r for r in open(path, encoding="utf-8-sig").read().splitlines() if r.strip()]
        if baris:
            sep = max([";", ",", "\t"], key=lambda t: baris[0].count(t))
            raw_ragged = len({r.count(sep) for r in baris}) > 1
    if mode == "auto" and raw_ragged:
        info("\nFormat basket terdeteksi (jumlah item per baris berbeda).")
        return mode_assoc(path, args)
    df = baca_data(path)
    info(f"Ukuran data: {df.shape[0]} baris x {df.shape[1]} kolom\n{df.head().to_string()}")
    if mode == "auto":
        mode = deteksi_mode(path, df, args)
        info(f"\nMode terdeteksi otomatis: {mode}")
    if mode == "assoc":
        mode_assoc(path, args)
    elif mode == "cluster":
        mode_cluster(df, args)
    elif mode == "nb":
        mode_nb(df, args)
    elif mode == "fs":
        mode_fs(df, args)
    info(f"\nSelesai. Semua file hasil ada di folder '{OUT}/'.")


if __name__ == "__main__":
    main()
