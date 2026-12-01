import pandas as pd
import ast
import preprocessing as prep
import numpy as np

df = pd.read_csv("Resultados/kmeans.csv")

print(np.asarray(prep.depth).size)

df["tamanho_labels"] = df["labels"].apply(len)

print(df[["labels", "tamanho_labels"]])

df["labels"] = df["labels"].apply(ast.literal_eval)

df["tamanho_labels"] = df["labels"].apply(len)

# Tamanho médio dos arrays
print(df["labels"].apply(len).mean())

# Maior array
print(df["labels"].apply(len).max())

# Menor array
print(df["labels"].apply(len).min())

# Quantidade de arrays de cada tamanho
print(df["labels"].apply(len).value_counts().sort_index())

print(df["labels"].apply(len).unique())