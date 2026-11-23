
import numpy as np
import preprocessing as prep
from Algoritmos.fuzzyc import fuzzyc
from sklearn.metrics import adjusted_rand_score, silhouette_score

X = prep.X_tensor.numpy()
y = np.asarray(prep.y_lithology)
depth = np.asarray(prep.depth)

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42 
TOLERANCIA = 0.0001

resultado = fuzzyc(
    X=X,
    K=K_ESCOLHIDO,
    m=2.0,
    seed=42,
    error = TOLERANCIA,
    n_init = N_REPETICOES, 
)

clusters_fcm = resultado["clusters"]
membership = resultado["membership"]

print("Número de iterações:", resultado["iterations"])
print("FPC:", resultado["fpc"])
print("Formato dos pertencimentos:", membership.shape)
print("Formato dos clusters:", clusters_fcm.shape)


# Silhouette: qualidade geométrica dos clusters
silhouette = silhouette_score(X, clusters_fcm)

# ARI: concordância com as litofácies de referência
mask = ~np.isnan(y)

ari = adjusted_rand_score(
    y[mask],
    clusters_fcm[mask]
)

# Taxa de transição vertical
diferencas_depth = np.diff(depth)

# Considerando o espaçamento esperado de aproximadamente 0.152 m
pares_validos = diferencas_depth <= 0.152 * 1.10

transicoes = clusters_fcm[1:] != clusters_fcm[:-1]

taxa_transicao = (
    np.sum(transicoes & pares_validos)
    / np.sum(pares_validos)
)

print(f"Silhouette: {silhouette:.4f}")
print(f"ARI: {ari:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")
print(f"FPC: {resultado['fpc']:.4f}")