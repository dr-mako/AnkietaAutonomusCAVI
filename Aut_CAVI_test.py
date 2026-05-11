import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
import scikit_posthocs as sp
import matplotlib as mpl
mpl.rcParams['axes.unicode_minus'] = True

# wywołanie python Aut_CAVI_test.py                                                       

# =========================================================
# ETAP 1 — Wczytanie danych (nagłówki wielopoziomowe)
# =========================================================

df = pd.read_excel("dane.xlsx", header=[0,1])

# =========================================================
# ETAP 2 — Spłaszczenie kolumn
# =========================================================

df.columns = [
    f"{col[0]}_{col[1]}".strip().replace("  ", " ").replace("__", "_")
    if col[1] != "" else col[0]
    for col in df.columns
]

df.columns = [col.strip().lower() for col in df.columns]

# =========================================================
# ETAP 3 — Wybór zmiennych (bez metryczki)
# =========================================================

features = [
    col for col in df.columns
    if not col.startswith("zmienne metryczkowe")
    and not col.startswith("lp.")
]

X = df[features].copy()

# =========================================================
# ETAP 4 — Czyszczenie i przygotowanie danych
# =========================================================

# mapowanie binarne
binary_map = {"TAK": 1, "NIE": 0, "tak": 1, "nie": 0}
X = X.replace(binary_map)

# puste → NaN
X = X.replace("", np.nan)

# konwersja do liczbowych
X = X.apply(pd.to_numeric, errors="coerce")

# imputacja (lepsza dla ankiet)
X_clean = X.fillna(X.mean())

# >>> NOWE — dane do testów PCA (BEZ standaryzacji respondentowej)
X_pca_input = X_clean.copy()

# standaryzacja per respondent (KLUCZOWE)
mean = X_clean.mean(axis=1)
std = X_clean.std(axis=1)

X_clean = X_clean.sub(mean, axis=0)
X_clean = X_clean.div(std.replace(0, 1), axis=0)
X_clean = X_clean.fillna(0)


# =========================================================
# ETAP 4.0 — RELIABILITY ANALYSIS (CRONBACH ALPHA)
# =========================================================

print("\n=== RELIABILITY ANALYSIS ===")

# ---------------------------------------------------------
# FUNCTION
# ---------------------------------------------------------

def cronbach_alpha(df_subset):

    df_subset = df_subset.dropna(axis=1)

    item_variances = df_subset.var(axis=0, ddof=1)

    total_score = df_subset.sum(axis=1)

    total_variance = total_score.var(ddof=1)

    n_items = df_subset.shape[1]

    alpha = (

        n_items / (n_items - 1)

    ) * (

        1 - item_variances.sum() / total_variance

    )

    return alpha

# ---------------------------------------------------------
# SCALE DEFINITIONS
# ---------------------------------------------------------

scales = {

    "Benefits": [

        col for col in X_pca_input.columns

        if "korzyści wynikające" in col
    ],

    "Barriers": [

        col for col in X_pca_input.columns

        if "przeszkody dla rozwoju" in col
    ],

    "Implementation Challenges": [

        col for col in X_pca_input.columns

        if "koszty i wyzwania" in col
    ],

    "Infrastructure Readiness": [

        col for col in X_pca_input.columns

        if "wymagania dotyczące infrastruktury" in col
    ]
}

# ---------------------------------------------------------
# CALCULATE
# ---------------------------------------------------------

alpha_results = []

for scale_name, cols in scales.items():

    subset = X_pca_input[cols].copy()

    subset = subset.apply(
        pd.to_numeric,
        errors="coerce"
    )

    subset = subset.fillna(
        subset.mean()
    )

    alpha = cronbach_alpha(subset)

    alpha_results.append({

        "Scale": scale_name,

        "Cronbach_alpha": round(alpha, 4),

        "Items": len(cols)
    })

# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

alpha_df = pd.DataFrame(
    alpha_results
)

print("\nCronbach alpha results:")
print(alpha_df)

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

alpha_df.to_csv(

    "cronbach_alpha_results.csv",

    index=False,

    encoding="utf-8"
)

print(
    "\nSaved: cronbach_alpha_results.csv"
)

# =========================================================
# ETAP 4.1 — KMO + Bartlett (sprawdzenie zasadności PCA)
# =========================================================

#from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

# kopiujemy dane (BEZ standaryzacji respondentowej)
X_kmo = X_pca_input.copy()

# minimalne czyszczenie (tylko to, co konieczne numerycznie)
X_kmo = X_kmo.replace([np.inf, -np.inf], np.nan)
X_kmo = X_kmo.dropna(axis=1)

# usunięcie kolumn o zerowej wariancji (konieczne dla KMO)
X_kmo = X_kmo.loc[:, X_kmo.std() > 0]

# --- KMO ---
kmo_all, kmo_model = calculate_kmo(X_kmo)
print("KMO overall:", kmo_model)

# --- Bartlett ---
chi_square_value, p_value = calculate_bartlett_sphericity(X_kmo)
print("Bartlett test: chi2 =", chi_square_value, "p =", p_value)

# =========================================================
# ETAP 5 — PCA
# =========================================================

pca = PCA()
X_pca = pca.fit_transform(X_clean)

# =========================================================
# ETAP 5.1 — Eigenvalues + selection criteria
# =========================================================

# eigenvalues (wartości własne)
eigenvalues = pca.explained_variance_

# wariancja wyjaśniona
explained = pca.explained_variance_ratio_

# wariancja skumulowana
cumulative = np.cumsum(explained)

# tabela podsumowująca
pca_summary = pd.DataFrame({
    "Component": np.arange(1, len(eigenvalues) + 1),
    "Eigenvalue": eigenvalues,
    "Explained variance": explained,
    "Cumulative variance": cumulative
})

print("\nPCA summary (first 10 components):")
print(pca_summary.head(10).round(4))

# =========================================================
# Kaiser criterion (eigenvalue > 1)
# =========================================================

kaiser_components = (eigenvalues > 1).sum()
print("\nNumber of components (Kaiser criterion, eigenvalue > 1):", kaiser_components)

# =========================================================
# Threshold cumulative variance (np. 70%)
# =========================================================

threshold = 0.70
n_components_70 = np.argmax(cumulative >= threshold) + 1
print(f"Number of components to reach {int(threshold*100)}% variance:", n_components_70)

# wariancja
print("Explained variance:", pca.explained_variance_ratio_)
print("Cumulative:", np.cumsum(pca.explained_variance_ratio_))

# macierz ładunków
loadings = pd.DataFrame(
    pca.components_,
    columns=X_clean.columns,
    index=[f"PC{i+1}" for i in range(len(X_clean.columns))]
)

loadings_3 = loadings.iloc[:3]

'''
# =========================================================
# ETAP 5.1 — Skracanie nazw (DO WIZUALIZACJI)
# =========================================================

name_map = {
    "koszty wypadków": "Koszty wypadków",
    "zużycie energii": "Zużycie energii",
    "cybernetycznego": "Cyberbezpieczeństwo",
    "ochrony danych": "Ochrona danych",
    "koszt wdrożenia": "Koszt wdrożenia",
    "szkoleń": "Szkolenia",
    "marketing": "Marketing",
    "mobilności": "Mobilność",
    "parkowanie": "Parkowanie",
    "infrastruktury lokalnej": "Infrastruktura lokalna",
    "łączność v2x": "Łączność V2X"
}

def short_name(col):
    text = col.lower()
    for key, val in name_map.items():
        if key in text:
            return val
    return col.split("_")[-1][:30]
'''

# =========================================================
# ETAP 5.1 — English labels for visualizations
# =========================================================

name_map_en = {
    "koszty wypadków": "Accident costs",
    "zużycie energii (w tym paliw)": "Fuel use",
    "zużycie energii": "Energy use",
    "cybernetycznego": "Cybersecurity",
    "cyberbezpieczeń": "Cybersecurity",
    "ochrony danych": "Data protection",
    "zapewnienie wystarczającej ochrony": "Data protection",
    "zapewnienie bezpieczeństwa konsument": "Consumer safety",
    "bezpieczeństwa konsument": "Consumer safety",
    "koszt wdrożenia": "Implementation cost",
    "koszt": "Cost",
    "szkoleń": "Training requirements",
    "marketing": "Marketing",
    "mobilności": "Mobility",
    "parkowanie": "Parking",
    "infrastruktury lokalnej": "Local infrastructure",
    "istniejącej infrastruktury": "Infrastructure use",
    "lepsze wykorzystanie istniejącej in": "Infrastructure use",
    "łączność v2x": "V2X connectivity",
    "regulacje": "Liability regulations",
    "odpowiedzial": "Liability regulations",
    "etycznych": "Ethical standards",
    "skrócenie czasu": "Travel time reduction",
    "wolny czas": "Free time",
    "negatywnego wpływu": "Reduced environmental impact",
    "wizerunku": "Corporate image",
    "zapotrzebowanie na energię": "Energy demand"
}

def short_name_en(col):
    text = col.lower()
    for key, val in name_map_en.items():
        if key in text:
            return val
    return col.split("_")[-1][:30]

# ETAP 5.1.1 — Scree plot (osuwisko) + wariancja skumulowana

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

components = np.arange(1, len(explained) + 1)

'''
plt.figure(figsize=(8,5))

# wykres słupkowy (wariancja pojedyncza)
plt.bar(components, explained, alpha=0.6, label="Wariancja wyjaśniona")

# linia skumulowana
plt.plot(components, cumulative, marker='o', label="Wariancja skumulowana")

plt.xlabel("Komponent")
plt.ylabel("Wariancja wyjaśniona")
plt.title("Rys. 1. Skumulowana wariancja wyjaśniona przez kolejne komponenty PCA")

plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
#plt.show()
'''

# ETAP 5.1.1 — Scree plot + cumulative explained variance (VERSION A)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

components = np.arange(1, len(explained) + 1)

plt.figure(figsize=(5.2, 3.4))

plt.bar(
    components,
    explained,
    alpha=0.6,
    label="Explained variance"
)

plt.plot(
    components,
    cumulative,
    marker='o',
    label="Cumulative explained variance"
)

plt.xlabel("Component", fontsize=10)
plt.ylabel("Explained variance", fontsize=10)

plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.22),
    ncol=2,
    fontsize=9,
    frameon=False
)

plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig("figure_1_scree_plot_vA.jpg", dpi=300, bbox_inches="tight")
plt.show()

'''
# ETAP 5.1.1 — Scree plot + cumulative explained variance (VERSION B)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

components = np.arange(1, len(explained) + 1)

plt.figure(figsize=(6.0, 3.0))

plt.bar(
    components,
    explained,
    alpha=0.6,
    label="Explained variance"
)

plt.plot(
    components,
    cumulative,
    marker='o',
    label="Cumulative explained variance"
)

plt.xlabel("Component", fontsize=10)
plt.ylabel("Explained variance", fontsize=10)

plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

plt.legend(
    loc="center left",
    bbox_to_anchor=(0.95, 0.5),
    fontsize=9,
    frameon=False
)

plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig("figure_1_scree_plot_vB.jpg", dpi=300, bbox_inches="tight")
plt.show()
'''

'''
# =========================================================
# ETAP 5.2 — Heatmapa PCA
# =========================================================

top_n = 8
selected = set()

for pc in loadings_3.index:
    selected.update(
        loadings.loc[pc].abs().sort_values(ascending=False).head(top_n).index
    )

loadings_top = loadings.loc[loadings_3.index, list(selected)]

# sortowanie
loadings_top = loadings_top.loc[
    :, loadings_top.abs().max().sort_values(ascending=False).index
]

# próg istotności
loadings_top = loadings_top.where(abs(loadings_top) >= 0.2)

# skracanie nazw
loadings_top.columns = [short_name(col) for col in loadings_top.columns]

# English labels for visualization
loadings_top.columns = [short_name_en(col) for col in loadings_top.columns]

# heatmapa
plt.figure(figsize=(8,12))
sns.heatmap(loadings_top.T, cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("PCA loadings (top variables)")
plt.tight_layout()
'''

# =========================================================
# ETAP 5.2 — PCA heatmap
# =========================================================

top_n = 8
selected = set()

for pc in loadings_3.index:
    selected.update(
        loadings.loc[pc].abs().sort_values(ascending=False).head(top_n).index
    )

loadings_top = loadings.loc[loadings_3.index, list(selected)]

# sortowanie
loadings_top = loadings_top.loc[
    :, loadings_top.abs().max().sort_values(ascending=False).index
]

# próg istotności
loadings_top = loadings_top.where(abs(loadings_top) >= 0.2)

def short_name_en(col):
    text = col.lower()
    for key, val in name_map_en.items():
        if key in text:
            return val
    return col.replace("_", " ").strip().title()[:35]

loadings_top.columns = [short_name_en(col) for col in loadings_top.columns]

# transpose + remove empty rows
heatmap_data = loadings_top.T.dropna(how="all")

# optional cleanup
if "Free time" in heatmap_data.index:
    heatmap_data = heatmap_data.drop(index="Free time")

plt.figure(figsize=(4.8, 6.5))

annot_labels = heatmap_data.copy()

for col in annot_labels.columns:
    annot_labels[col] = annot_labels[col].map(
        lambda x: f"{x:.2f}".replace("-", "−") if pd.notnull(x) else ""
    )

sns.heatmap(
    heatmap_data,
    cmap="coolwarm",
    center=0,
    annot=annot_labels,
    fmt="",
    cbar_kws={"label": "Loading"}
)

plt.xlabel("Principal component", fontsize=10)
plt.ylabel("Variable", fontsize=10)
plt.xticks(fontsize=10, rotation=0)
plt.yticks(fontsize=10, rotation=0)
plt.title("PCA loadings (top variables)", fontsize=10)

plt.tight_layout()
plt.savefig("figure_2_pca_loadings.jpg", format="jpg", dpi=300, bbox_inches="tight")
plt.show()

# =========================================================
# ETAP 6 — Dobór liczby klastrów
# =========================================================

X_cluster = X_pca[:, :3]

inertia = []
silhouette = []

for k in range(2, 10):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_cluster)
    inertia.append(kmeans.inertia_)
    silhouette.append(silhouette_score(X_cluster, labels))

print(list(zip(range(2,10), silhouette)))

# =========================================================
# ETAP 6.2 — Detailed silhouette analysis + stability
# =========================================================

print("\nDetailed silhouette scores:")
for k, s in zip(range(2,10), silhouette):
    print(f"k = {k}: silhouette = {s:.3f}")

# =========================================================
# Stability analysis (różne losowania)
# =========================================================

stability_results = []

seeds = [0, 10, 42, 99, 123]

for seed in seeds:
    kmeans = KMeans(n_clusters=4, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(X_cluster)
    score = silhouette_score(X_cluster, labels)
    stability_results.append(score)

print("\nSilhouette stability for k=4 (different seeds):")
for seed, score in zip(seeds, stability_results):
    print(f"seed={seed}: {score:.3f}")

print("\nMean silhouette (k=4):", np.mean(stability_results))
print("Std silhouette (k=4):", np.std(stability_results))

# =========================================================
# ETAP 6.1 — Cluster selection plots
# =========================================================

plt.figure(figsize=(6.4, 2.8))

# panel 1: elbow
plt.subplot(1, 2, 1)
plt.plot(range(2, 10), inertia, marker='o')
plt.title("Elbow method", fontsize=10)
plt.xlabel("Number of clusters", fontsize=10)
plt.ylabel("Inertia", fontsize=10)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

# panel 2: silhouette
plt.subplot(1, 2, 2)
plt.plot(range(2, 10), silhouette, marker='o')
plt.title("Silhouette score", fontsize=10)
plt.xlabel("Number of clusters", fontsize=10)
plt.ylabel("Score", fontsize=10)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

plt.tight_layout()
plt.savefig("figure_3_cluster_selection.jpg", format="jpg", dpi=300, bbox_inches="tight")
plt.show()

# =========================================================
# ETAP 7 — Klasteryzacja
# =========================================================

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_cluster)

df_clean = df.copy()
df_clean["cluster"] = clusters

# =========================================================
# ETAP 8 — Profile klastrów
# =========================================================

df_profiles = X.copy()
df_profiles["cluster"] = clusters

# średnie w klastrach
cluster_profiles = df_profiles.groupby("cluster").mean()

# różnice względem średniej globalnej
cluster_diff = cluster_profiles - cluster_profiles.mean()

# =========================================================
# ETAP 7.5 — Kruskal-Wallis (test różnic między klastrami)
# =========================================================

from scipy.stats import kruskal

kw_results = []

for col in X.columns:
    groups = [
        df_profiles[df_profiles["cluster"] == k][col].dropna()
        for k in sorted(df_profiles["cluster"].unique())
    ]
    
    if all(len(g) > 0 for g in groups):
        stat, p = kruskal(*groups)
        kw_results.append((col, stat, p))

kw_df = pd.DataFrame(kw_results, columns=["Variable", "H", "p_value"])

# sortujemy po istotności
kw_df = kw_df.sort_values("p_value")

print("\nKruskal-Wallis results (top 15):")
print(kw_df.head(15).round(4))

# =========================================================
# ETAP 7.6 — Dunn post-hoc (Šidák correction)
# =========================================================

dunn_results = {}

for col in kw_df["Variable"].head(10):  # tylko top zmienne
    try:
        posthoc = sp.posthoc_dunn(
            df_profiles,
            val_col=col,
            group_col="cluster",
            p_adjust="sidak"
        )
        dunn_results[col] = posthoc
    except:
        continue

# przykład: pokaż dla pierwszej zmiennej
first_var = list(dunn_results.keys())[0]
print(f"\nDunn post-hoc (Šidák) for: {first_var}")
print(dunn_results[first_var].round(4))

# =========================================================
# ETAP 7.8 — Boxplots (top variables)
# =========================================================

# =========================================================
# ETAP 7.8 — Boxplots (2x2 figure for publication)
# =========================================================

# wybór 4 zmiennych (tu wstaw swoje top zmienne)
top_vars = kw_df["Variable"].head(4)

# krótkie etykiety (EDYTUJ jeśli chcesz)
labels = [
    "Energy reduction",
    "Implementation costs",
    "Operational benefits",
    "Development barriers"
]

fig, axes = plt.subplots(2, 2, figsize=(7, 6))

axes = axes.flatten()

for i, var in enumerate(top_vars):
    sns.boxplot(
        data=df_profiles,
        x="cluster",
        y=var,
        ax=axes[i]
    )
    
    axes[i].set_title(labels[i], fontsize=10)
    axes[i].set_xlabel("Cluster", fontsize=9)
    axes[i].set_ylabel("Response")
    axes[i].tick_params(labelsize=8)

plt.tight_layout()

# zapis do pliku
plt.savefig("figure_boxplots_clusters.jpg", dpi=300, bbox_inches="tight")

plt.show()

# =========================================================
# ETAP 7.7 — liczba istotnych zmiennych
# =========================================================

alpha = 0.05
significant_vars = kw_df[kw_df["p_value"] < alpha]

print("\nNumber of significant variables:", len(significant_vars))

# =========================================================
# ETAP 8.1 — WYBÓR ZMIENNYCH
# =========================================================

top_n = 12

top_vars = (
    cluster_diff.abs()
    .max(axis=0)
    .sort_values(ascending=False)
    .head(top_n)
    .index
)

cluster_diff_top = cluster_diff[top_vars]

'''
# =========================================================
# ETAP 8.2 — SKRÓCENIE NAZW
# =========================================================

def short_cluster(col):
    core = col.split("_")[-1]

    keywords = [
        "bezpieczeń", "koszt", "energia", "czas",
        "emisj", "wypad", "regul", "infrastr",
        "technolog", "zauf", "komfort"
    ]

    for k in keywords:
        if k in core.lower():
            return k

    return core[:25]

cluster_diff_top.columns = [short_cluster(c) for c in cluster_diff_top.columns]
'''

# =========================================================
# ETAP 8.2 — ENGLISH LABELS FOR CLUSTER HEATMAP
# =========================================================

cluster_label_map_en = {
    "zmniejszenie zużycie ener": "Reduced energy use",
    "zużycie energii": "Energy use",
    "zużycie energii (w tym pa": "Fuel use",
    "zapotrzebowanie na energi": "Energy demand",
    "bezpieczeń": "Safety",
    "zapewnienie wystarczające": "Data protection",
    "technolog": "Technology",
    "parkowanie pojazdów": "Parking",
    "redukcja negatywnego wpły": "Reduced environmental impact",
    "czas": "Time efficiency",
    "koszt": "Cost",
    "zapewnienie szkoleń dla k": "Training requirements"
}

def short_cluster_en(col):
    text = col.lower()
    for key, val in cluster_label_map_en.items():
        if key in text:
            return val
    return col.replace("_", " ").strip().title()[:35]

cluster_diff_top.columns = [short_cluster_en(c) for c in cluster_diff_top.columns]

'''
# =========================================================
# ETAP 8.3 — HEATMAPA (POPRAWIONA)
# =========================================================

plt.figure(figsize=(10,8))

sns.heatmap(
    cluster_diff_top.T,
    cmap="coolwarm",
    center=0,
    cbar_kws={"label": "Odchylenie od średniej"}
)

plt.title("Rys. X. Różnice klastrów względem średniej")

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()
'''

# =========================================================
# ETAP 8.3 — CLUSTER PROFILING HEATMAP
# =========================================================

import matplotlib as mpl
mpl.rcParams['axes.unicode_minus'] = True

plt.figure(figsize=(5.2, 6.2))

sns.heatmap(
    cluster_diff_top.T,
    cmap="coolwarm",
    center=0,
    cbar_kws={"label": "Deviation from mean"}
)

plt.xlabel("Cluster", fontsize=10)
plt.ylabel("Variable", fontsize=10)
plt.xticks(fontsize=10, rotation=0)
plt.yticks(fontsize=10, rotation=0)

plt.tight_layout()
plt.savefig("figure_4_cluster_profiles.jpg", format="jpg", dpi=300, bbox_inches="tight")
plt.show()

# =========================================================
# ETAP 9 — Profil metryczkowy
# =========================================================

def profile_cat(var):
    return pd.crosstab(df_clean[var], df_clean["cluster"], normalize='columns') * 100

# KLUCZOWE zmienne
table_final = pd.concat([
    profile_cat("zmienne metryczkowe_płeć"),
    profile_cat("zmienne metryczkowe_wykształcenie"),
    profile_cat("zmienne metryczkowe_rynek")
])

# zmienne ilościowe
num = df_clean.groupby("cluster")[[
    "zmienne metryczkowe_wiek",
    "zmienne metryczkowe_staz_pracy_ w_organizacja"
]].mean()

table_final = pd.concat([table_final, num])

print(table_final.round(2))

# =========================================================
# ETAP 10 — Wizualizacje
# =========================================================

# PCA scatter
plt.figure(figsize=(6,5))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters)
plt.title("Respondenci w przestrzeni PCA")

# struktura rynku
profile_cat("zmienne metryczkowe_rynek").plot(kind="bar", figsize=(10,5))
plt.title("Struktura rynku w klastrach")
plt.show()

# w celu integracji z fuzzy

# =========================================================
# ETAP X — SAVE PCA RESULTS FOR FUZZY INTEGRATION
# =========================================================

print("\nSaving PCA integration files...")

# ---------------------------------------------------------
# PCA LOADINGS
# ---------------------------------------------------------

loadings.to_csv(
    "pca_loadings.csv",
    encoding="utf-8"
)

print("Saved: pca_loadings.csv")

# ---------------------------------------------------------
# PCA SCORES (RESPONDENTS IN LATENT SPACE)
# ---------------------------------------------------------

pca_scores = pd.DataFrame(

    X_pca[:, :3],

    columns=[
        "PC1",
        "PC2",
        "PC3"
    ]
)

pca_scores.to_csv(

    "pca_scores.csv",

    index=False,

    encoding="utf-8"
)

print("Saved: pca_scores.csv")

# ---------------------------------------------------------
# CLUSTER PROFILES
# ---------------------------------------------------------

cluster_diff.to_csv(

    "cluster_profiles.csv",

    encoding="utf-8"
)

print("Saved: cluster_profiles.csv")

# ---------------------------------------------------------
# PCA SUMMARY
# ---------------------------------------------------------

pca_summary.to_csv(

    "pca_summary.csv",

    index=False,

    encoding="utf-8"
)

print("Saved: pca_summary.csv")

# ---------------------------------------------------------
# SEMANTIC BRIDGE TABLE
# IMPORTANT:
# EDIT MANUALLY LATER
# ---------------------------------------------------------

semantic_bridge = {

    "autonomous_operation":
        "korzyści wynikające z użytkowania pojazdów autonomicznych_autonomiczna jazda",

    "operational_efficiency":
        "korzyści wynikające z użytkowania pojazdów autonomicznych_efektywność operacyjna",

    "traffic_efficiency":
        "korzyści wynikające z użytkowania pojazdów autonomicznych_poprawa płynności ruchu",

    "implementation_cost":
        "koszty i wyzwania związane z wprowadzaniem pojazdów autonomicznych_koszt wdrożenia",

    "investment_requirements":
        "koszty i wyzwania związane z wprowadzaniem pojazdów autonomicznych_inwestycje",

    "fuel_consumption":
        "korzyści wynikające z użytkowania pojazdów autonomicznych_zmniejszenie zużycie energii (w tym paliw)",

    "social_acceptance":
        "przeszkody dla rozwoju cav w ciągu najbliższych 10 lat_akceptacja społeczna",

    "technological_maturity":
        "przeszkody dla rozwoju cav w ciągu najbliższych 10 lat_niedojrzałość technologii",

    "regulatory_procedures":
        "przeszkody dla rozwoju cav w ciągu najbliższych 10 lat_regulacje prawne",

    "research_support":
        "koszty i wyzwania związane z wprowadzaniem pojazdów autonomicznych_wsparcie badawcze",

    "training_requirements":
        "koszty i wyzwania związane z wprowadzaniem pojazdów autonomicznych_szkolenia",

    "supporting_infrastructure":
        "przeszkody dla rozwoju cav w ciągu najbliższych 10 lat_infrastruktura"
}

bridge_df = pd.DataFrame.from_dict(

    semantic_bridge,

    orient="index",

    columns=["survey_variable"]
)

bridge_df.index.name = "semantic_construct"

bridge_df.to_csv(

    "semantic_bridge.csv",

    encoding="utf-8"
)

print("Saved: semantic_bridge.csv")

# =========================================================
# END
# =========================================================

print("\nPCA integration export completed.")

