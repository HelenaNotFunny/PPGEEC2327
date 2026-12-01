import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import preprocessing as prep
import ast

depth = np.asarray(prep.depth)

df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

def plotar_comparacao(
    dfs,
    metrica,
    titulo,
    ylabel
):
    plt.figure(figsize=(9, 5))

    for nome, df in dfs.items():
        resumo = (
            df.groupby("alpha")[metrica]
            .agg(["mean", "std"])
            .round(4)
        )

        plt.errorbar(
            resumo.index,
            resumo["mean"],
            yerr=resumo["std"],
            marker="o",
            capsize=4,
            label=nome
        )

    plt.xlabel("Alpha")
    plt.ylabel(ylabel)
    plt.title(titulo)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

algoritmos = {
    "K-Means": df_kmeans,
    "Fuzzy C-Means": df_fuzzy,
    "SOM": df_som
}

'''
plotar_comparacao(
    algoritmos,
    "silhouette",
    "Silhouette em função da intensidade do ruído",
    "Silhouette"
)

plotar_comparacao(
    algoritmos,
    "ari_lithology",
    "ARI da litologia em função do ruído",
    "ARI"
)

plotar_comparacao(
    algoritmos,
    "transition_rate",
    "Taxa de transição em função do ruído",
    "Taxa de transição"
)

plotar_comparacao(
    algoritmos,
    "ari_baseline",
    "Estabilidade dos agrupamentos em função do ruído",
    "ARI de estabilidade"
)'''

def plotar_clusters(
    profundidade,
    labels,
    titulo,
    ax=None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 10))

    ax.scatter(
        labels,
        profundidade,
        c=labels,
        cmap="tab10",
        s=8,
        marker="s"
    )

    ax.set_title(titulo)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Profundidade (m)")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)

    return ax
