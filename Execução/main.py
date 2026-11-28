import numpy as np
import pandas as pd
import preprocessing as prep
from Funções.ruido import adicionar_ruido
from Funções.ruido import calcular_snr
from Funções.fuzzyc import fuzzy_clustering as fuzzyc
from Funções.som import som_clustering
from Funções.kmeans import kmeans_clustering as KMeans
from Funções.metricas import metricas

import time
start_time = time.time()

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42 # Seed inicial
TOLERANCIA = 0.0001

# Dados preparados
X = prep.X_tensor.numpy()
y = np.asarray(prep.y_lithology)
depth = np.asarray(prep.depth)


SNRS = [20, 15, 10, 5, 2.5]
ALPHAS = [
    10 ** (-snr / 20)
    for snr in SNRS
]
SEEDS_RUIDO = [42, 123, 456, 789, 1010]

# Definir colunas comuns para os DataFrames de resultados
colunas_comuns = [
    "alpha",
    "seed_ruido",
    "silhouette",
    "ari_lithology",
    "transition_rate",
    "iteracoes",
    "snr"
]

# Criar DataFrames para armazenar os resultados de cada algoritmo
df_kmeans = pd.DataFrame(columns=colunas_comuns + [
    "inertia",
])

df_fuzzy = pd.DataFrame(columns=colunas_comuns + [
    "fpc",
    "objective",
])

df_som = pd.DataFrame(columns=colunas_comuns + [
    "quantization_error",
    "topographic_error",
])

for alpha in ALPHAS:

    for seed in SEEDS_RUIDO:

        X_ruidoso = adicionar_ruido(
            X,
            alpha=alpha,
            seed=seed
        )

        snr = calcular_snr(X, X_ruidoso)

        # Executar K-Means
        kmeans = KMeans(
            X = X_ruidoso,
            K=K_ESCOLHIDO,
            n_init=N_REPETICOES,
            max_iter=300,
            tol=TOLERANCIA,
            seed=SEED
        )

        clusters_kmeans = kmeans["clusters"]

        # Métricas K-Means
        silhouette_kmeans = kmeans["silhouette"]
        inertia_kmeans = kmeans["objective"]
        iteracoes_kmeans = kmeans["iterations"]
        ari_kmeans, transition_kmeans, mask, comparacao_kmeans = metricas(clusters_kmeans, y, depth)

        df_kmeans.loc[len(df_kmeans)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_kmeans,
            "ari_lithology": ari_kmeans,
            "transition_rate": transition_kmeans,
            "iteracoes": iteracoes_kmeans,
            "inertia": inertia_kmeans,
            "snr": snr
        }

        # Executar Fuzzy C-Means
        fuzzy = fuzzyc(
            X=X_ruidoso,
            K=K_ESCOLHIDO,
            m=1.25,
            seed=42,
            error = TOLERANCIA,
            n_init = N_REPETICOES, 
        )

        # Métricas Fuzzy C-Means
        silhouette_fuzzy = fuzzy["silhouette"]
        clusters_fuzzy = fuzzy["clusters"]
        membership_fuzzy = fuzzy["membership"]
        iteracoes_fuzzy = fuzzy["iterations"]
        fpc = fuzzy["fpc"]
        objective_fuzzy = fuzzy["objective"][-1]  # Último valor do objetivo
        ari_fuzzy, transition_fuzzy, mask, comparacao_fuzzy = metricas(fuzzy["clusters"], y, depth)

        df_fuzzy.loc[len(df_fuzzy)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_fuzzy,
            "ari_lithology": ari_fuzzy,
            "transition_rate": transition_fuzzy,
            "iteracoes": iteracoes_fuzzy,
            "fpc": fpc,
            "objective": objective_fuzzy,
            "snr": snr
        }

        # Executar SOM
        som = som_clustering(
            X=X_ruidoso,
            K=6,
            grid_x=5,
            grid_y=5,
            iterations=10000,
            n_init=10,
            seed=42,
            learning_rate=0.1
        )

        clusters_som = som["clusters"]
        silhouette_som = som["silhouette"]
        te = som["topographic_error"]
        qe = som["objective"]
        iteracoes_som = som["iterations"]
        ari_som, transition_som, mask, comparacao_som = metricas(clusters_som, y, depth)

        df_som.loc[len(df_som)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_som,
            "ari_lithology": ari_som,
            "transition_rate": transition_som,
            "iteracoes": iteracoes_som,
            "quantization_error": qe,
            "topographic_error": te,
            "snr": snr
        }


df_kmeans.to_csv(
    "Resultados/kmeans.csv",
    index=False
)

df_fuzzy.to_csv(
    "Resultados/fuzzy_cmeans.csv",
    index=False
)

df_som.to_csv(
    "Resultados/som.csv",
    index=False
)

print("--- %s seconds ---" % (time.time() - start_time))