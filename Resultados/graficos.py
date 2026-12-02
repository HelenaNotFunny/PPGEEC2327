
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import preprocessing as prep
import ast

depth = np.asarray(prep.depth)

df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

# Três cores espaçadas da paleta flare
cores = sns.color_palette("flare", n_colors=8)
paleta_algoritmos = {
    "K-Means": cores[0],
    "Fuzzy C-Means": cores[3],
    "SOM": cores[6]
}


def plotar_comparacao(
    dfs,
    metrica,
    titulo,
    ylabel
):
    dados = []

    for nome, df in dfs.items():

        resumo = (
            df.groupby("alpha")[metrica]
            .agg(["mean", "std"])
            .reset_index()
        )

        resumo["Algoritmo"] = nome

        # Conversão de alpha para SNR
        resumo["SNR"] = np.where(
            resumo["alpha"] == 0,
            np.inf,
            -20 * np.log10(resumo["alpha"])
        )

        resumo["SNR_label"] = resumo["SNR"].map(
            lambda x: "Baseline" if np.isinf(x) else f"{x:g}"
        )

        dados.append(resumo)

    dados = pd.concat(dados, ignore_index=True)

    # Ordena do baseline para o menor SNR
    ordem = ["Baseline", "20", "15", "10", "5", "2.5"]

    dados["SNR_label"] = pd.Categorical(
        dados["SNR_label"],
        categories=ordem,
        ordered=True
    )

    dados = dados.sort_values("SNR_label")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=dados,
        x="SNR",
        y="mean",
        hue="Algoritmo",
        hue_order=list(dfs.keys()),
        palette=paleta_algoritmos,
        marker="o",
        markersize=8,
        linewidth=2.2,
        errorbar=None,
        ax=ax
    )

    # Barras de erro: média ± desvio-padrão
    for nome, subset in dados.groupby("Algoritmo", observed=True):

        ax.errorbar(
            x=subset["SNR"],
            y=subset["mean"],
            yerr=subset["std"],
            fmt="none",
            color=paleta_algoritmos[nome],
            capsize=4,
            linewidth=1.2,
            alpha=0.8
        )

    # Baseline aparece à direita, separado dos valores finitos
    ax.set_xticks([0, 2.5, 5, 10, 15, 20])
    ax.set_xticklabels(["Baseline", "2.5", "5", "10", "15", "20"])

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)

    ax.legend(title="Algoritmo")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{metrica}.png")
    plt.show()


algoritmos = {
    "K-Means": df_kmeans,
    "Fuzzy Clustering": df_fuzzy,
    "Self-Organing Map": df_som
}


plotar_comparacao(
    algoritmos,
    "silhouette",
    "Silhouette em função do SNR",
    "Silhouette"
)

plotar_comparacao(
    algoritmos,
    "ari_lithology",
    "Correspondência da litologia em função do SNR",
    "ARI"
)

plotar_comparacao(
    algoritmos,
    "transition_rate",
    "Taxa de transição em função do SNR",
    "Taxa de transição"
)

plotar_comparacao(
    algoritmos,
    "ari_baseline",
    "Estabilidade dos agrupamentos em função do SNR",
    "ARI de estabilidade"
)
