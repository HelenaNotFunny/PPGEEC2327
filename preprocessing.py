import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

# ==================================================
# 1. Carregar dados
# ==================================================

df = pd.read_csv("15_9-23.csv")


# ==================================================
# 2. Selecionar colunas
# ==================================================

features = ["GR", "RHOB", "NPHI", "RDEP"]

target = "FORCE_2020_LITHOFACIES_LITHOLOGY"

# ==================================================
# 3. Tratar valores inválidos
# ==================================================

df[features] = df[features].replace(
    [-999.25, -9999, -999],
    np.nan
)

# Remover linhas incompletas nas features
df = df.dropna(subset=features)

# Remover resistividade inválida
df = df[df["RDEP"] > 0]

# ==================================================
# 4. Ordenar por profundidade
# ==================================================

df = df.sort_values("DEPTH_MD").reset_index(drop=True)

# ==================================================
# 5. Transformação logarítmica da resistividade
# ==================================================

df["RDEP"] = np.log10(df["RDEP"])

# ==================================================
# 6. Normalização
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df[features])

# ==================================================
# 7. Converter para tensor
# ==================================================

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
)

# ==================================================
# 8. Separar labels e profundidade
# ==================================================

y_lithology = df[target].to_numpy()

depth = df["DEPTH_MD"].to_numpy()

diferencas = np.diff(depth)

#print("Diferença mínima:", diferencas.min())
#print("Diferença máxima:", diferencas.max())
#print("Diferenças mais frequentes:",
      #pd.Series(diferencas).value_counts().head(10))

# ==================================================
# 9. Verificar resultado
# ==================================================

#print("Poço: 15_9-23")
#print("Número de amostras:", len(df))
#print("Formato de X:", X_tensor.shape)
#print("Valores NaN:", torch.isnan(X_tensor).sum())
#print("Valores Inf:", torch.isinf(X_tensor).sum())

#print("\nMédia das features normalizadas:")
#print(X_tensor.mean(dim=0))

#print("\nDesvio padrão:")
#print(X_tensor.std(dim=0))

# ==================================================
# 10. Visualizando os perfis
# ==================================================

#fig, axes = plt.subplots(1, 4, figsize=(14, 10))

#for i, feature in enumerate(features):
    #axes[i].plot(df[feature], df["DEPTH_MD"])
    #axes[i].set_xlabel(feature)
    #axes[i].invert_yaxis()
    #axes[i].grid()

#axes[0].set_ylabel("Depth (m)")

#plt.tight_layout()
#plt.show()

# ==================================================
# 11. Verificando distribuição das litologias
# ==================================================
#print()
#print(df[target].value_counts().sort_index())