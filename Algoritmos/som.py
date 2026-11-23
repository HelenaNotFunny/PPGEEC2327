import numpy as np
from minisom import MiniSom
from sklearn.cluster import KMeans

# VALORES CONSTANTES ENTRE OS ALGORITMOS
K_ESCOLHIDO = 6 # K escolhido com base no silhouette score e o cotovelo
N_REPETICOES = 10 # Repetições por experimento
SEED = 42

def som_clustering(
    X,
    K=K_ESCOLHIDO,
    grid_x=5,
    grid_y=5,
    iterations=10000,
    sigma=1.0,
    learning_rate=0.5,
    n_init=N_REPETICOES,
    seed=SEED
):
    X = np.asarray(X, dtype=np.float64)

    melhor_resultado = None
    melhor_objetivo = np.inf

    for i in range(n_init):

        seed_atual = seed + i

        # Criar e treinar o SOM
        som = MiniSom(
            x=grid_x,
            y=grid_y,
            input_len=X.shape[1],
            sigma=sigma,
            learning_rate=learning_rate,
            random_seed=seed_atual
        )

        som.random_weights_init(X)

        som.train_random(
            X,
            num_iteration=iterations
        )

        # Calcular a função objetivo do SOM:
        # erro médio de quantização
        objetivo = som.quantization_error(X)

        # Selecionar a melhor execução
        if objetivo < melhor_objetivo:

            melhor_objetivo = objetivo

            # Extrair os pesos dos neurônios
            weights = som.get_weights()

            # Transformar o mapa em uma matriz de vetores
            weights_flat = weights.reshape(
                grid_x * grid_y,
                X.shape[1]
            )

            # Agrupar os neurônios em K clusters
            kmeans = KMeans(
                n_clusters=K,
                random_state=seed_atual,
                n_init=10
            )

            neuron_clusters = kmeans.fit_predict(
                weights_flat
            )

            # Identificar o neurônio vencedor de cada amostra
            bmus = np.array([
                som.winner(x) for x in X
            ])

            # Converter coordenadas dos neurônios em índices
            neuron_indices = (
                bmus[:, 0] * grid_y + bmus[:, 1]
            )

            # Atribuir cada amostra ao cluster do seu neurônio
            clusters = neuron_clusters[neuron_indices]

            melhor_resultado = {
                "som": som,
                "weights": weights,
                "neuron_clusters": neuron_clusters,
                "bmus": bmus,
                "clusters": clusters,
                "iterations": iterations,
                "objective": objetivo,
                "topographic_error": som.topographic_error(X),
                "seed": seed_atual
            }

    return melhor_resultado
