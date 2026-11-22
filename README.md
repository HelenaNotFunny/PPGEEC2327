# Robustez de algoritmos de clustering na identificação de eletrofácies sob ruído em perfis geofísicos de poço

**Objetivo geral:** Avaliar a robustez de algoritmos de clustering não supervisionado na identificação de eletrofácies a partir de perfis geofísicos de poço, submetendo os dados a níveis progressivos de ruído Gaussiano sintético.

**Objetivos específicos:**
- Aplicar K-Means, Fuzzy C-Means e Self-Organizing Maps (SOM) a um conjunto de perfis geofísicos de um poço.
- Implementar a geração controlada de ruído utilizando tensores em PyTorch.
- Avaliar a estabilidade das classificações, a continuidade vertical e a coerência petrofísica das eletrofácies sob diferentes intensidades de ruído.
- Comparar o comportamento dos algoritmos e identificar possíveis diferenças de robustez entre seus paradigmas.

**Metodologia resumida:** Será selecionado um conjunto de perfis geofísicos de um único poço, utilizando quatro variáveis petrofísicas como entrada. Após limpeza e normalização, os algoritmos serão aplicados aos dados de referência e a versões perturbadas por ruído Gaussiano de intensidade progressiva. Os resultados serão avaliados por meio de métricas de estabilidade entre partições (ARI), continuidade vertical e separação petrofísica (Silhouette Score), além de visualizações das eletrofácies em função da profundidade.

**Escopo experimental:** Três algoritmos, seis níveis de ruído, cinco repetições por nível e um único poço.
