
import numpy as np
from Funções.metricas import metricas
import preprocessing as prep
from Funções.fuzzyc import fuzzy_clustering as fuzzyc
import pandas as pd

from sklearn.metrics import adjusted_rand_score, silhouette_score

X = prep.X_tensor.numpy()
y = np.asarray(prep.y_lithology)
depth = np.asarray(prep.depth)

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42 
TOLERANCIA = 0.0001

baseline = fuzzyc(
    X=X,
    K=K_ESCOLHIDO,
    m=1.25,
    seed=42,
    error = TOLERANCIA,
    n_init = N_REPETICOES, 
)

clusters = baseline["clusters"]
membership = baseline["membership"]

print("Número de iterações:", baseline["iterations"])
print("FPC:", baseline["fpc"])
print("Formato dos pertencimentos:", membership.shape)
print("Formato dos clusters:", clusters.shape)


# Métricas de avaliação: ARI e taxa de transição vertical
ari, taxa_transicao, mask, comparacao = metricas(clusters, y, depth)

print('-------------------------')
print(f"Silhouette: {baseline['silhouette']:.4f}")
print(f"ARI: {ari:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")


print('-------------------------')
print(comparacao.round(4))