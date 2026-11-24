from Algoritmos.som import som_clustering
import numpy as np
import preprocessing as prep
import pandas as pd

X = prep.X_tensor.numpy()

resultado = som_clustering(
    X=X,
    K=6,
    grid_x=5,
    grid_y=5,
    iterations=10000,
    n_init=10,
    seed=42,
    learning_rate=0.1
)

clusters = resultado["clusters"]

print("Função objetivo:", resultado["objective"])
print("Erro topográfico:", resultado["topographic_error"])
print("Formato dos clusters:", clusters.shape)

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

# Silhouette
silhouette = silhouette_score(
    X,
    clusters
)

# ARI
y = np.asarray(prep.y_lithology)
mask = ~np.isnan(y)

ari = adjusted_rand_score(
    y[mask],
    clusters[mask]
)

# Taxa de transição
depth = np.asarray(prep.depth)

ordem = np.argsort(depth)
depth = depth[ordem]
clusters_ordenados = clusters[ordem]

ddepth = np.diff(depth)

pares_validos = ddepth <= 0.152 * 1.10

transicoes = (
    clusters_ordenados[1:] != clusters_ordenados[:-1]
)

taxa_transicao = (
    np.sum(transicoes & pares_validos)
    / np.sum(pares_validos)
)
print('-------------------------')
print(f"Silhouette: {silhouette:.4f}")
print(f"ARI (litologia): {ari:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")
print(f"Erro de quantização: {resultado['objective']:.4f}")

print('-------------------------')
comparacao = pd.crosstab(
    pd.Series(y[mask], name="Litologia"),
    pd.Series(clusters[mask], name="Cluster"),
    normalize="columns"
)
print(comparacao.round(4))