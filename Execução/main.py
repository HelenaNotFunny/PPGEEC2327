import numpy as np
import pandas as pd
import preprocessing as prep
from Funções.ruido import adicionar_ruido
from Funções.ruido import calcular_snr
from Funções.fuzzyc import fuzzy_clustering as fuzzyc
from Funções.som import som_clustering
from Funções.kmeans import kmeans_clustering as KMeans
from Funções.metricas import metricas
from sklearn.metrics import adjusted_rand_score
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
    "ari_baseline",
    "transition_rate",
    "iteracoes",
    "snr",
    "labels"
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

# ----------
# BASELINE
# ----------
alpha = 0.0
snr = np.inf  # Sem ruído, SNR infinito
seed = 0  # Seed para o baseline

# Treinamento do K-Means
baseline_kmeans = KMeans(
    X = X,
    K=K_ESCOLHIDO,
    n_init=N_REPETICOES,
    max_iter=300,
    tol=TOLERANCIA,
    seed=SEED
)
clusters_kmeans_baseline = baseline_kmeans["clusters"]
inertia_kmeans = baseline_kmeans["objective"]
silhouette_kmeans = baseline_kmeans["silhouette"]
iteracoes_kmeans = baseline_kmeans["iterations"]
ari_kmeans, transition_kmeans, mask_kmeans, comparacao_kmeans = metricas(clusters_kmeans_baseline, y, depth)

# Classificação dos resultados do K-Means baseline
ari_baseline_kmeans = adjusted_rand_score(
    clusters_kmeans_baseline[mask_kmeans],
    clusters_kmeans_baseline[mask_kmeans]
)

df_kmeans.loc[len(df_kmeans)] = {
    "alpha": alpha,
    "seed_ruido": seed,
    "silhouette": silhouette_kmeans,
    "ari_lithology": ari_kmeans,
    "ari_baseline": ari_baseline_kmeans,
    "transition_rate": transition_kmeans,
    "iteracoes": iteracoes_kmeans,
    "inertia": inertia_kmeans,
    "snr": snr,
    "labels": clusters_kmeans_baseline
}

# Treinamento Fuzzy C-Means
baseline_fuzzy = fuzzyc(
    X=X,
    K=K_ESCOLHIDO,
    m=1.25,
    seed=42,
    error = TOLERANCIA,
    n_init = N_REPETICOES, 
)
silhouette_fuzzy = baseline_fuzzy["silhouette"]
clusters_fuzzy_baseline = baseline_fuzzy["clusters"]
membership_fuzzy = baseline_fuzzy["membership"]
iteracoes_fuzzy = baseline_fuzzy["iterations"]
fpc = baseline_fuzzy["fpc"]
objective_fuzzy = baseline_fuzzy["objective"][-1]  # Último valor do objetivo
ari_fuzzy, transition_fuzzy, mask, comparacao_fuzzy = metricas(baseline_fuzzy["clusters"], y, depth)

# Classificação dos resultados do Fuzzy C baseline
ari_baseline_fuzzy = adjusted_rand_score(
    clusters_fuzzy_baseline[mask],
    clusters_fuzzy_baseline[mask]
)

df_fuzzy.loc[len(df_fuzzy)] = {
    "alpha": alpha,
    "seed_ruido": seed,
    "silhouette": silhouette_fuzzy,
    "ari_lithology": ari_fuzzy,
    "ari_baseline": ari_baseline_fuzzy,
    "transition_rate": transition_fuzzy,
    "iteracoes": iteracoes_fuzzy,
    "fpc": fpc,
    "objective": objective_fuzzy,
    "snr": snr,
    "labels": clusters_fuzzy_baseline
}

# Treinamento SOM baseline
baseline_som = som_clustering(
    X=X,
    K=6,
    grid_x=5,
    grid_y=5,
    iterations=10000,
    n_init=10,
    seed=42,
    learning_rate=0.1
)

clusters_som_baseline = baseline_som["clusters"]
silhouette_som = baseline_som["silhouette"]
te = baseline_som["topographic_error"]
qe = baseline_som["objective"]
iteracoes_som = baseline_som["iterations"]
ari_som, transition_som, mask, comparacao_som = metricas(clusters_som_baseline, y, depth)

# Classificação dos resultados do SOM baseline
ari_baseline_som = adjusted_rand_score(
    clusters_som_baseline[mask],
    clusters_som_baseline[mask]
)

df_som.loc[len(df_som)] = {
    "alpha": alpha,
    "seed_ruido": seed,
    "silhouette": silhouette_som,
    "ari_lithology": ari_som,
    "ari_baseline": ari_baseline_som,
    "transition_rate": transition_som,
    "iteracoes": iteracoes_som,
    "quantization_error": qe,
    "topographic_error": te,
    "snr": snr,
    "labels": clusters_som_baseline
}


# Loop para cada valor de alpha e seed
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
        ari_baseline_kmeans = adjusted_rand_score(
            clusters_kmeans_baseline[mask_kmeans],
            clusters_kmeans[mask_kmeans]
        )

        df_kmeans.loc[len(df_kmeans)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_kmeans,
            "ari_lithology": ari_kmeans,
            "ari_baseline": ari_baseline_kmeans,
            "transition_rate": transition_kmeans,
            "iteracoes": iteracoes_kmeans,
            "inertia": inertia_kmeans,
            "snr": snr,
            "labels": clusters_kmeans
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
        ari_baseline_fuzzy = adjusted_rand_score(
            clusters_fuzzy_baseline[mask],
            clusters_fuzzy[mask]
        )

        df_fuzzy.loc[len(df_fuzzy)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_fuzzy,
            "ari_lithology": ari_fuzzy,
            "ari_baseline": ari_baseline_fuzzy,
            "transition_rate": transition_fuzzy,
            "iteracoes": iteracoes_fuzzy,
            "fpc": fpc,
            "objective": objective_fuzzy,
            "snr": snr,
            "labels": clusters_fuzzy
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
        ari_baseline_som = adjusted_rand_score(
            clusters_som_baseline[mask],
            clusters_som[mask]
        )

        df_som.loc[len(df_som)] = {
            "alpha": alpha,
            "seed_ruido": seed,
            "silhouette": silhouette_som,
            "ari_lithology": ari_som,
            "ari_baseline": ari_baseline_som,
            "transition_rate": transition_som,
            "iteracoes": iteracoes_som,
            "quantization_error": qe,
            "topographic_error": te,
            "snr": snr,
            "labels": clusters_som
        }

df_kmeans["labels"] = df_kmeans["labels"].apply(lambda x: x.tolist())
df_kmeans.to_csv(
    "Resultados/kmeans.csv",
    index=False
)

df_fuzzy["labels"] = df_fuzzy["labels"].apply(lambda x: x.tolist())
df_fuzzy.to_csv(
    "Resultados/fuzzy_cmeans.csv",
    index=False
)

df_som["labels"] = df_som["labels"].apply(lambda x: x.tolist())
df_som.to_csv(
    "Resultados/som.csv",
    index=False
)

print("--- %s seconds ---" % (time.time() - start_time))