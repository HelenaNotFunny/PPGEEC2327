import pandas as pd

df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

def calcular_degradacao(df, nome):
    baseline = df[df["alpha"] == 0.0].iloc[0]
    pior_cenario = df[df["alpha"] == df["alpha"].max()]

    # Média das cinco seeds no pior cenário
    pior_cenario = pior_cenario.mean(numeric_only=True)

    metricas = [
        "silhouette",
        "ari_lithology",
        "transition_rate"
    ]

    resultado = {}

    for metrica in metricas:
        valor_baseline = baseline[metrica]
        valor_ruidoso = pior_cenario[metrica]

        variacao = (
            (valor_ruidoso - valor_baseline)
            / abs(valor_baseline)
        ) * 100

        resultado[metrica] = variacao

    # ARI de estabilidade no pior cenário
    resultado["ari_baseline"] = pior_cenario["ari_baseline"]

    return pd.Series(resultado, name=nome)

tabela_degradacao = pd.DataFrame([
    calcular_degradacao(df_kmeans, "K-Means"),
    calcular_degradacao(df_fuzzy, "Fuzzy C-Means"),
    calcular_degradacao(df_som, "SOM")
])

tabela_degradacao = tabela_degradacao.rename(columns={
    "silhouette": "Silhouette (%)",
    "ari_lithology": "ARI litologia (%)",
    "transition_rate": "Taxa de transição (%)",
    "ari_baseline": "ARI estabilidade"
})

print(tabela_degradacao.round(2))

tabela_degradacao.to_csv(
    "Resultados/degradacao.csv",
    index=True,
    index_label="algoritmo"
)