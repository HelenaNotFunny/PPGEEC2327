
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import preprocessing as prep
import ast

# Configuração visual
sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="flare"
)

# Carregar os CSVs
df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

# Profundidade
depth = np.asarray(prep.depth)

# Semente escolhida para os experimentos com ruído
SEED_ESCOLHIDA = 42

# Níveis de ruído
ALPHAS = [0.0, 0.1, 0.316228, 0.749894]

SNRS = [
    "Baseline",
    "20 dB",
    "10 dB",
    "2.5 dB"
]


def converter_labels(valor):
    if isinstance(valor, str):
        return np.array(ast.literal_eval(valor))

    return np.asarray(valor)


def plotar_comparacao_ruido(
    df,
    algoritmo,
    depth,
    seed
):

    # Quantidade de painéis conforme os níveis de ruído
    n_paineis = len(ALPHAS)

    fig, axes = plt.subplots(
        1,
        n_paineis,
        figsize=(4 * n_paineis, 10),
        sharey=True
    )

    # Garante que axes seja iterável
    axes = np.atleast_1d(axes)

    # Seleciona o baseline independentemente da seed
    baseline = df[
        np.isclose(df["alpha"], 0.0)
    ]

    if baseline.empty:
        raise ValueError(
            f"Baseline não encontrado para {algoritmo}."
        )

    # Seleciona a execução de ruído pela seed escolhida
    resultados_ruido = df[
        (df["alpha"] > 0) &
        (df["seed_ruido"] == seed)
    ]

    # Percorrer os níveis de ruído
    for i, (alpha, snr) in enumerate(zip(ALPHAS, SNRS)):

        ax = axes[i]

        # Seleção independente do baseline
        if np.isclose(alpha, 0.0):
            resultado = baseline

        else:
            resultado = resultados_ruido[
                np.isclose(resultados_ruido["alpha"], alpha)
            ]

        if resultado.empty:
            print(
                f"Não encontrado: {algoritmo}, "
                f"alpha={alpha}, seed={seed}"
            )
            ax.set_title(f"{snr}\nNão encontrado")
            continue

        # Recuperar labels
        labels = converter_labels(
            resultado.iloc[0]["labels"]
        )

        if len(labels) != len(depth):
            raise ValueError(
                f"{algoritmo}: quantidade de labels "
                f"({len(labels)}) diferente da profundidade "
                f"({len(depth)})."
            )

        # Plotar classificação
        sns.scatterplot(
            x=labels,
            y=depth,
            hue=labels,
            palette="flare",
            legend=False,
            marker="s",
            s=12,
            linewidth=0,
            ax=ax
        )

        ax.set_title(
            f"{snr}\nα = {alpha:.3f}"
            if alpha > 0
            else "Baseline"
        )

        ax.set_xlabel("Cluster")
        ax.set_xticks(np.unique(labels))
        ax.grid(alpha=0.2)

        if i == 0:
            ax.set_ylabel("Profundidade (m)")
        else:
            ax.set_ylabel("")

    # Profundidade crescente para baixo
    axes[0].invert_yaxis()

    fig.suptitle(
        f"{algoritmo} - Classificação dos clusters "
        f"(seed = {seed})",
        fontsize=14
    )

    plt.tight_layout()
    plt.savefig(f"{algoritmo}.png")
    plt.show()


# Gerar gráficos
plotar_comparacao_ruido(
    df_kmeans,
    "K-Means",
    depth,
    SEED_ESCOLHIDA
)

plotar_comparacao_ruido(
    df_fuzzy,
    "Fuzzy Clustering",
    depth,
    SEED_ESCOLHIDA
)

plotar_comparacao_ruido(
    df_som,
    "Self-Organizing Map",
    depth,
    SEED_ESCOLHIDA
)
