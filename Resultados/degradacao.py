
import pandas as pd
import numpy as np

df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")


def calcular_degradacao(df, nome):

    baseline = df[df["alpha"] == 0.0].iloc[0]

    # Identifica o maior nível de ruído
    maior_alpha = df["alpha"].max()

    # Resultados individuais das seeds no pior cenário
    pior_cenario = df[df["alpha"] == maior_alpha].copy()

    metricas = [
        "silhouette",
        "ari_lithology",
        "transition_rate"
    ]

    resultado = {}

    for metrica in metricas:

        valor_baseline = baseline[metrica]

        # Degradação individual para cada seed
        degradacoes = (
            (pior_cenario[metrica] - valor_baseline)
            / abs(valor_baseline)
        ) * 100

        # Média e desvio-padrão entre as seeds
        resultado[f"{metrica}_media"] = degradacoes.mean()
        resultado[f"{metrica}_std"] = degradacoes.std(ddof=1)

    # ARI de estabilidade no pior cenário
    resultado["ari_baseline_media"] = pior_cenario["ari_baseline"].mean()
    resultado["ari_baseline_std"] = pior_cenario["ari_baseline"].std(ddof=1)

    return pd.Series(resultado, name=nome)


tabela_degradacao = pd.DataFrame([
    calcular_degradacao(df_kmeans, "K-Means"),
    calcular_degradacao(df_fuzzy, "Fuzzy C-Means"),
    calcular_degradacao(df_som, "SOM")
])

# Renomeia as colunas
tabela_degradacao = tabela_degradacao.rename(columns={
    "silhouette_media": "Silhouette média (%)",
    "silhouette_std": "Silhouette desvio (%)",

    "ari_lithology_media": "ARI litologia média (%)",
    "ari_lithology_std": "ARI litologia desvio (%)",

    "transition_rate_media": "Transição média (%)",
    "transition_rate_std": "Transição desvio (%)",

    "ari_baseline_media": "ARI estabilidade média",
    "ari_baseline_std": "ARI estabilidade desvio"
})

print(tabela_degradacao.round(2))

tabela_degradacao.to_csv(
    "Resultados/degradacao.csv",
    index=True,
    index_label="algoritmo"
)
