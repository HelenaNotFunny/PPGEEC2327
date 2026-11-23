import preprocessing as prep
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Dados preparados
X = prep.X_tensor.numpy()
depth = np.asarray(prep.depth)

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42
TOLERANCIA = 0.0001

# Treinamento do K-Means
kmeans = KMeans(
    n_clusters=K_ESCOLHIDO,
    random_state=SEED,
    n_init=N_REPETICOES,
    tol = TOLERANCIA
)

clusters = kmeans.fit_predict(X)

# Métricas do baseline
silhouette = silhouette_score(X, clusters)

y = np.asarray(prep.y_lithology)
mask = ~np.isnan(y)

ari_litologia = adjusted_rand_score(
    y[mask],
    clusters[mask]
)

# TAXA DE TRANSIÇÃO

# Diferenças de profundidade
diferencas = np.diff(depth)

# Considerar apenas intervalos regulares
espacamento_esperado = 0.152
tolerancia = 0.10

pares_validos = (
    diferencas <= espacamento_esperado * (1 + tolerancia)
)

# Verificar mudança de cluster somente nos pares válidos
mudancas = clusters[1:] != clusters[:-1]

transicoes = np.sum(mudancas & pares_validos)

total_pares_validos = np.sum(pares_validos)

taxa_transicao = transicoes / total_pares_validos


print(f"K: {K_ESCOLHIDO}")
print(f"Inércia: {kmeans.inertia_:.4f}")
print(f"Silhouette: {silhouette:.4f}")
print(f"ARI (litologia): {ari_litologia:.4f}")
print(f"Taxa de transição: {taxa_transicao:.4f}")
print(f"Taxa percentual: {taxa_transicao * 100:.2f}%")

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

print(comparacao.round(3))

