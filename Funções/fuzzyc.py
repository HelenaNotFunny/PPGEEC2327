import numpy as np
import skfuzzy as fuzz
from sklearn.metrics import silhouette_score

def fuzzy_clustering(
    X,
    K,
    m=2.0,
    maxiter=1000,
    error=1e-5,
    n_init=5,
    seed=42
):
    X = np.asarray(X, dtype=np.float64)
    X_fcm = X.T

    melhor_resultado = None
    melhor_objetivo = np.inf

    for i in range(n_init):

        centers, u, u0, distances, jm, n_iter, fpc = fuzz.cluster.cmeans(
            data=X_fcm,
            c=K,
            m=m,
            error=error,
            maxiter=maxiter,
            seed=seed + i
        )

        # Selecionar a execução com menor função objetivo final
        objetivo_final = jm[-1]

        if objetivo_final < melhor_objetivo:

            melhor_objetivo = objetivo_final
            clusters = np.argmax(u, axis=0)

            # Cálculo de métricas
            silhouette = silhouette_score(X, clusters)

            melhor_resultado = {
                "centers": centers,
                "membership": u,
                "clusters": clusters,
                "iterations": n_iter,
                "fpc": fpc,
                "objective": jm,
                "seed": seed + i,
                "silhouette": silhouette
            }

    return melhor_resultado