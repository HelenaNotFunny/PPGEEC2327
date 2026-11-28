import numpy as np

def adicionar_ruido(X, alpha, seed):
    rng = np.random.default_rng(seed)

    ruido = rng.normal(
        loc=0.0,
        scale=1.0,
        size=X.shape
    )

    X_ruidoso = X + alpha * ruido

    return X_ruidoso