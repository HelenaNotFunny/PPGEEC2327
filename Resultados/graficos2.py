import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import preprocessing as prep
import ast

# Carregar os CSVs
df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

# Profundidade
depth = np.asarray(prep.depth)

# Semente escolhida
SEED_ESCOLHIDA = 42

# Níveis de ruído
ALPHAS = [0.0, 0.1, 0.177828, 0.316228, 0.562341, 0.749894]

SNRS = [
    "Baseline",
    "20 dB",
    "15 dB",
    "10 dB",
    "5 dB",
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
    fig, axes = plt.subplots(
        1, 6,
        figsize=(18, 10),
        sharey=True
    )

    for i, (alpha, snr) in enumerate(zip(ALPHAS, SNRS)):

        # Selecionar a execução correspondente
        resultado = df[
            (np.isclose(df["alpha"], alpha)) &
            (df["seed_ruido"] == seed)
        ]

        if resultado.empty:
            print(
                f"Não encontrado: {algoritmo}, "
                f"alpha={alpha}, seed={seed}"
            )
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

        ax = axes[i]

        # Plotar classificação
        ax.scatter(
            labels,
            depth,
            c=labels,
            cmap="tab10",
            marker="s",
            s=5
        )

        ax.set_title(f"{snr}\nα = {alpha:.3f}")
        ax.set_xlabel("Cluster")
        ax.set_xticks(np.unique(labels))
        ax.grid(alpha=0.2)

        if i == 0:
            ax.set_ylabel("Profundidade (m)")

    axes[0].invert_yaxis()

    fig.suptitle(
        f"{algoritmo} — Classificação dos clusters "
        f"(seed = {seed})",
        fontsize=14
    )

    plt.tight_layout()
    plt.show()

plotar_comparacao_ruido(
    df_kmeans,
    "K-Means",
    depth,
    SEED_ESCOLHIDA
)

plotar_comparacao_ruido(
    df_fuzzy,
    "Fuzzy C-Means",
    depth,
    SEED_ESCOLHIDA
)

plotar_comparacao_ruido(
    df_som,
    "SOM",
    depth,
    SEED_ESCOLHIDA
)