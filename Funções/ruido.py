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

def calcular_snr(X_original, X_ruidoso):
    ruido = X_ruidoso - X_original

    potencia_sinal = np.mean(X_original ** 2)
    potencia_ruido = np.mean(ruido ** 2)

    return 10 * np.log10(potencia_sinal / potencia_ruido)