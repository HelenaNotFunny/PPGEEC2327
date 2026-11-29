import pandas as pd

df_kmeans = pd.read_csv("Resultados/kmeans.csv")
df_fuzzy = pd.read_csv("Resultados/fuzzy_cmeans.csv")
df_som = pd.read_csv("Resultados/som.csv")

metricas = [
    "silhouette",
    "ari_lithology",
    "transition_rate",
    "ari_baseline"
]

# Cálucular média e desvio padrão para cada métrica
def resumir_resultados(df):
    resumo = (
        df.groupby("alpha")[metricas]
        .agg(["mean", "std"])
        .round(4)
    )

    return resumo

def calcular_variacoes(df, metricas):

    resumo = resumir_resultados(df)
    baseline = resumo.loc[0.0]

    for metrica in metricas:
        media = resumo[(metrica, "mean")]
        media_baseline = baseline[(metrica, "mean")]

        # Diferença absoluta em relação ao baseline
        resumo[(metrica, "delta")] = (
            media - media_baseline
        )

        # Variação percentual
        if media_baseline != 0:
            resumo[(metrica, "variacao_pct")] = (
                (media - media_baseline)
                / abs(media_baseline)
            ) * 100

    return resumo.round(4)

variacao_kmeans = calcular_variacoes(df_kmeans, metricas)
variacao_fuzzy = calcular_variacoes(df_fuzzy, metricas)
variacao_som = calcular_variacoes(df_som, metricas)

print("Variação Percentual - K-Means")
print(variacao_kmeans)
print("\nVariação Percentual - Fuzzy C-Means")
print(variacao_fuzzy)           
print("\nVariação Percentual - SOM")
print(variacao_som)

'''
variacao_kmeans.to_csv(
    "Resultados/variacao_kmeans.csv",
    index=True,
    index_label="alpha"
)

variacao_fuzzy.to_csv(
    "Resultados/variacao_fuzzy.csv",
    index=True,
    index_label="alpha"
)

variacao_som.to_csv(
    "Resultados/variacao_som.csv",
    index=True,
    index_label="alpha"
)'''