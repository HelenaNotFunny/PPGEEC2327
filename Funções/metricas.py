import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

def metricas(clusters, y, depth):
    # ARI: concordância com as litofácies de referência
    mask = ~np.isnan(y)

    ari = adjusted_rand_score(
        y[mask],
        clusters[mask]
    )

    # Taxa de transição vertical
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

    # Tabela de Comparação
    comparacao = pd.crosstab(
        pd.Series(y[mask], name="Litologia"),
        pd.Series(clusters[mask], name="Cluster"),
        normalize="columns"
    )

    return ari, taxa_transicao, mask, comparacao