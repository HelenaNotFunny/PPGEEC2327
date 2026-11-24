import preprocessing as prep
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

X = prep.X_tensor.numpy()
y = prep.y_lithology

valores_k = range(2, 15)

inercia = []
ari_scores = []
silhouette_scores = []

for k in valores_k:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
        tol = 0.0001
    )

    clusters = kmeans.fit_predict(X)

    inercia.append(kmeans.inertia_)
    #ari_scores.append(adjusted_rand_score(y, clusters))
    silhouette_scores.append(silhouette_score(X, clusters))

# Gráfico do método do cotovelo
plt.figure(figsize=(8, 5))
plt.plot(valores_k, inercia, marker='o')
plt.xticks(valores_k)
plt.xlabel("Quantidade de clusters (K)")
plt.ylabel("Inércia (WCSS)")
plt.title("Método do Cotovelo - K-Means")
plt.grid(True)
plt.show()

# Gráfico de ARI e Silhouette
plt.figure(figsize=(8, 5))
#plt.plot(valores_k, ari_scores, marker='o', label="ARI")
plt.plot(valores_k, silhouette_scores, marker='s', label="Silhouette")
plt.xticks(valores_k)
plt.xlabel("Quantidade de clusters (K)")
plt.ylabel("Pontuação")
plt.title("Silhouette em função de K")
plt.legend()
plt.grid(True)
plt.show()
