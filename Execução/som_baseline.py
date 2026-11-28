from Funções.som import som_clustering
import numpy as np
import preprocessing as prep
import pandas as pd
from Funções.metricas import metricas

X = prep.X_tensor.numpy()
y = np.asarray(prep.y_lithology)
depth = np.asarray(prep.depth)

baseline = som_clustering(
    X=X,
    K=6,
    grid_x=5,
    grid_y=5,
    iterations=10000,
    n_init=10,
    seed=42,
    learning_rate=0.1
)

clusters = baseline["clusters"]

print("Função objetivo:", baseline["objective"])
print("Erro topográfico:", baseline["topographic_error"])
print("Formato dos clusters:", clusters.shape)

silhouette = baseline["silhouette"]

# Métricas de avaliação: ARI e taxa de transição vertical
ari, taxa_transicao, mask, comparacao = metricas(clusters, y, depth)

print('-------------------------')
print(f"Silhouette: {silhouette:.4f}")
print(f"ARI (litologia): {ari:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")
print(f"Erro de quantização: {baseline['objective']:.4f}")

print('-------------------------')
print(comparacao.round(4))