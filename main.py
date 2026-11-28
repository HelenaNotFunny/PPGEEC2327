import numpy as np
import pandas as pd
import preprocessing as prep
from Execução.ruido import adicionar_ruido
from Algoritmos.fuzzyc import fuzzyc
from Algoritmos.som import som_clustering
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42
TOLERANCIA = 0.0001

# Dados preparados
X = prep.X_tensor.numpy()
depth = np.asarray(prep.depth)

ALPHAS = [0.10, 0.20, 0.35, 0.50, 0.75]
SEEDS_RUIDO = [42, 123, 456, 789, 1010]

# Definir colunas comuns para os DataFrames de resultados
colunas_comuns = [
    "alpha",
    "seed_ruido",
    "silhouette",
    "ari_lithology",
    "transition_rate",
    "iteracoes",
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

y = np.asarray(prep.y_lithology)
mask = ~np.isnan(y)
# Calcular as diferenças de profundidade para determinar os pares válidos
diferencas = np.diff(depth)
# Considerar apenas intervalos regulares
espacamento_esperado = 0.152
tolerancia = 0.10
pares_validos = (
    diferencas <= espacamento_esperado * (1 + tolerancia)
)

for alpha in ALPHAS:

    for seed in SEEDS_RUIDO:

        X_ruidoso = adicionar_ruido(
            X,
            alpha=alpha,
            seed=seed
        )

        # Executar K-Means
        kmeans = KMeans(
            n_clusters=K_ESCOLHIDO,
            random_state=SEED,
            n_init=N_REPETICOES,
            tol = TOLERANCIA
        )

        clusters_kmeans = kmeans.fit_predict(X_ruidoso)

        # Métricas K-Means
        silhouette_kmeans = silhouette_score(X_ruidoso, clusters_kmeans)
        ari_kmeans = adjusted_rand_score(
            y[mask],
            clusters_kmeans[mask]
        )
        # Verificar mudança de cluster somente nos pares válidos
        mudancas = clusters_kmeans[1:] != clusters_kmeans[:-1]
        transicoes = np.sum(mudancas & pares_validos)
        total_pares_validos = np.sum(pares_validos)
        transition_kmeans = transicoes / total_pares_validos
        inertia_kmeans = kmeans.inertia_
        iteracoes_kmeans = kmeans.n_iter_

        df_kmeans.loc[len(df_kmeans)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_kmeans,
            "ari_lithology": ari_kmeans,
            "transition_rate": transition_kmeans,
            "iteracoes": iteracoes_kmeans,
            "inertia": inertia_kmeans,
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
        silhouette_fuzzy = silhouette_score(X_ruidoso, fuzzy["clusters"])
        ari_fuzzy = adjusted_rand_score(
            y[mask],
            fuzzy["clusters"][mask]
        )
        clusters_fuzzy = fuzzy["clusters"]
        membership_fuzzy = fuzzy["membership"]
        mudancas = clusters_fuzzy[1:] != clusters_fuzzy[:-1]
        transicoes = np.sum(mudancas & pares_validos)
        total_pares_validos = np.sum(pares_validos)
        transition_fuzzy = transicoes / total_pares_validos
        iteracoes_fuzzy = fuzzy["iterations"]
        fpc = fuzzy["fpc"]
        objective_fuzzy = fuzzy["objective"][-1]  # Último valor do objetivo

        df_fuzzy.loc[len(df_fuzzy)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_fuzzy,
            "ari_lithology": ari_fuzzy,
            "transition_rate": transition_fuzzy,
            "iteracoes": iteracoes_fuzzy,
            "fpc": fpc,
            "objective": objective_fuzzy,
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
        silhouette_som = silhouette_score(X_ruidoso, som["clusters"])
        ari_som = adjusted_rand_score(
            y[mask],
            som["clusters"][mask]
        )
        mudancas = clusters_som[1:] != clusters_som[:-1]
        transicoes = np.sum(mudancas & pares_validos)
        total_pares_validos = np.sum(pares_validos)
        transition_som = transicoes / total_pares_validos   
        te = som["topographic_error"]
        qe = som["objective"]
        iteracoes_som = som["iterations"]

        df_som.loc[len(df_som)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_som,
            "ari_lithology": ari_som,
            "transition_rate": transition_som,
            "iteracoes": iteracoes_som,
            "quantization_error": qe,
            "topographic_error": te,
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