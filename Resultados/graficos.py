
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
    "Fuzzy Clustering": cores[3],
    "Self-Organizing Map": cores[6]
}



def plotar_comparacao(
    dfs,
    metrica,
    titulo,
    ylabel
):
    dados = []

    for nome, df in dfs.items():

        # Agrupa por nível de ruído
        resumo = (
            df.groupby("alpha")[metrica]
            .agg(["mean", "std"])
            .reset_index()
        )

        resumo["Algoritmo"] = nome

        # Converte alpha para SNR
        resumo["SNR"] = np.where(
            resumo["alpha"] == 0,
            np.inf,
            -20 * np.log10(resumo["alpha"])
        )

        # Cria posição artificial para o eixo X
        # Baseline = 0; demais valores = SNR
        resumo["x"] = np.where(
            np.isinf(resumo["SNR"]),
            0,
            resumo["SNR"]
        )

        resumo["SNR_label"] = np.where(
            resumo["x"] == 0,
            "Baseline",
            resumo["SNR"].map(lambda x: f"{x:g}")
        )

        dados.append(resumo)

    dados = pd.concat(dados, ignore_index=True)

    ordem = ["Baseline", "20", "15", "10", "5", "2.5"]

    posicoes = {
        "Baseline": 0,
        "20": 1,
        "15": 2,
        "10": 3,
        "5": 4,
        "2.5": 5
    }

    dados["x"] = dados["SNR_label"].map(posicoes)
    dados = dados.sort_values("x")

    fig, ax = plt.subplots(figsize=(9, 5))

    # Gráfico de linhas
    sns.lineplot(
        data=dados,
        x="x",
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

    # Barras de erro
    for nome, subset in dados.groupby("Algoritmo"):

        subset = subset.sort_values("x")

        ax.errorbar(
            x=subset["x"],
            y=subset["mean"],
            yerr=subset["std"],
            fmt="none",
            color=paleta_algoritmos[nome],
            capsize=4,
            linewidth=1.2,
            alpha=0.8
        )

    # Eixo X: baseline primeiro, depois SNR crescente
    ax.set_xticks(range(6))
    ax.set_xticklabels(ordem)

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)

    ax.legend(title="Algoritmo")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{metrica}.png", dpi=300)
    plt.show()


algoritmos = {
    "K-Means": df_kmeans,
    "Fuzzy Clustering": df_fuzzy,
    "Self-Organizing Map": df_som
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
