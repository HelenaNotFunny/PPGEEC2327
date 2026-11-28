import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def kmeans_clustering(
    X,
    K=6,
    n_init=10,
    max_iter=300,
    tol=1e-4,
    seed=42
):
    X = np.asarray(X, dtype=np.float64)

    melhor_resultado = None
    melhor_objetivo = np.inf

    for i in range(n_init):

        seed_atual = seed + i

        kmeans = KMeans(
            n_clusters=K,
            random_state=seed_atual,
            n_init=1,  # Cada execução é independente
            max_iter=max_iter,
            tol=tol
        )

        clusters = kmeans.fit_predict(X)

        # Calcular a função objetivo do K-Means:
        # soma das distâncias quadradas dentro do cluster (inertia)
        objetivo = kmeans.inertia_

        # Selecionar a melhor execução
        if objetivo < melhor_objetivo:

            melhor_objetivo = objetivo

            # Cálculo de métricas
            silhouette = silhouette_score(X, clusters)

            melhor_resultado = {
                "kmeans": kmeans,
                "clusters": clusters,
                "centers": kmeans.cluster_centers_,
                "objective": objetivo,
                "seed": seed_atual,
                "silhouette": silhouette,
                "iterations": kmeans.n_iter_
            }

    return melhor_resultado