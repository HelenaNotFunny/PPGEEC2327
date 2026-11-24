# K-Means
## Parâmetros de entrada
| Parâmetro	| Significado |
| --------- | ----------- |
| K	| Número de clusters |
| random_state	| Semente para inicialização aleatória |
| n_init  | Número de repetições do treinamento |
| tol | Tolerância para declarar convergência |

# Fuzzy-Cluster
## Parâmetros de entrada
| Parâmetro	| Significado |
| --------- | ----------- |
| X	| Dados normalizados de entrada |
| K	| Número de clusters |
| m	| Expoente de fuzzificação |
| maxiter | Máximo de iterações |
| error	| Critério de convergência |
| n_init  | Número de repetições do treinamento |
| seed	| Semente para inicialização aleatória |

## Parâmetros de saída
| Parâmetro	| Significado |
| --------- | ----------- |
| centers	| Centros calculados |
| membership	| Grau de pertencimento de cada amostra a cada cluster |
| clusters	| Cluster atribuído a cada amostra (argmax)|
| iterations | Número de iterações realizadas |
| fpc	| Grau de definição da partição fuzzy |
| objective	| Valores da função objetivo ao longo das iterações. |

# Mapas auto-organizáveis (SOM)
## Parâmetros de entrada
| Parâmetro	| Significado |
| --------- | ----------- |
| X	| Dados normalizados de entrada |
| K	| Número de clusters |
| grid_x	| A |
| grid_y	| A |
| iterations | Máximo de iterações |
| sigma | A |
| learning rate | A |
| n_init  | Número de repetições do treinamento |
| seed	| Semente para inicialização aleatória |

## Parâmetros de saída
| Parâmetro	| Significado |
| --------- | ----------- |
| som	| A |
| weights	| A |
| neurons_clusters	| A |
| bmus	| A |
| clusters | A |
| iterations | A |
| objective	| A |
| topographic_error	| A |
| seed | Semente para inicialização aleatória |