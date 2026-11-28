import preprocessing as prep
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from Funções.metricas import metricas
from Funções.kmeans import kmeans_clustering as KMeans

from sklearn.metrics import adjusted_rand_score, silhouette_score

# Dados preparados
X = prep.X_tensor.numpy()
y = np.asarray(prep.y_lithology)
depth = np.asarray(prep.depth)

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42
TOLERANCIA = 0.0001

# Treinamento do K-Means
baseline = KMeans(
    X = X,
    K=K_ESCOLHIDO,
    n_init=N_REPETICOES,
    max_iter=300,
    tol=TOLERANCIA,
    seed=SEED
)

clusters = baseline["clusters"]
inercia = baseline["objective"]
silhouette = baseline["silhouette"]

# Métricas do baseline
ari, taxa_transicao, mask, comparacao = metricas(clusters, y, depth)

print(f"Inércia: {inercia:.4f}")
print('-------------------------')
print(f"Silhouette: {silhouette:.4f}")
print(f"ARI (litologia): {ari:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")

print('-------------------------')
print(comparacao.round(4))

'''
fig, axes = plt.subplots(1, 2, figsize=(10, 10))

# Clusters encontrados pelo K-Means
axes[0].scatter(
    clusters,
    depth,
    c=clusters,
    cmap="tab10",
    s=3
)
axes[0].set_title("K-Means")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Profundidade (m)")
axes[0].invert_yaxis()

# Litologia real
axes[1].scatter(
    y,
    depth,
    c=y,
    cmap="tab20",
    s=3
)
axes[1].set_title("Litologia FORCE-2020")
axes[1].set_xlabel("Classe litológica")
axes[1].set_ylabel("Profundidade (m)")
axes[1].invert_yaxis()

plt.tight_layout()
plt.show()

comparacao = pd.crosstab(
    pd.Series(y[mask], name="Litologia"),
    pd.Series(clusters[mask], name="Cluster"),
    normalize="columns"
)

print('-------------------------')
print(comparacao.round(4))
'''