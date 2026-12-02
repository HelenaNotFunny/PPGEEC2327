# K-Means
## Parâmetros de entrada
| Parâmetro	| Significado |
| --------- | ----------- |
| K	| Número de clusters |
| random_state	| Semente para inicialização aleatória |
| n_init  | Número de repetições do treinamento |
| tol | Tolerância para declarar convergência |

## Parâmetros de saída
| Parâmetro	| Significado |
| --------- | ----------- |
| clusters | Cluster atribuído a cada amostra |
| centers	| Coordenadas dos centroides calculados. |
| inertia | Soma das distâncias quadráticas das amostras aos centroides dos respectivos clusters |
| iterations | Número de iterações realizadas até a convergência |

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
| grid_x	| Quantidade de neurônios na dimensão horizontal do mapa |
| grid_y	| Quantidade de neurônios na dimensão vertical do mapa |
| iterations | Máximo de iterações |
| sigma | Raio de influência da vizinhança do neurônio vencedor durante o treinamento |
| learning rate | Taxa de aprendizado, que controla a intensidade da atualização dos pesos dos neurônios |
| n_init  | Número de repetições do treinamento |
| seed	| Semente para inicialização aleatória |

## Parâmetros de saída
| Parâmetro	| Significado |
| --------- | ----------- |
| som	| Objeto do mapa auto-organizável treinado, contendo a estrutura e os parâmetros do modelo |
| weights	| Matriz de pesos aprendidos pelos neurônios do mapa |
| neurons_clusters	| Cluster atribuído a cada neurônio, obtido pela aplicação do K-Means sobre os pesos dos neurônios |
| bmus	| Best Matching Units: coordenadas dos neurônios vencedores associados a cada amostra |
| clusters | Cluster final atribuído a cada amostra, determinado a partir do cluster de seu neurônio vencedor |
| iterations | Número de iterações utilizadas no treinamento |
| objective	| Erro de quantização (Quantization Error), que representa a distância média entre as amostras e seus respectivos neurônios vencedores |
| topographic_error	| Erro topográfico, que avalia a preservação da vizinhança dos dados no mapa. |
| seed | Semente para inicialização aleatória |