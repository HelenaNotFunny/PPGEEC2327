# Análise de Robustez de Algoritmos de Clustering para Identificação de Eletrofácies

## 1. Sobre o projeto

Este projeto investiga a robustez de algoritmos de *clustering* não supervisionado aplicados à identificação de eletrofácies a partir de perfis geofísicos de poços.

O objetivo é avaliar como diferentes níveis de ruído nos atributos geofísicos afetam a qualidade dos agrupamentos, sua estabilidade e sua continuidade vertical ao longo da profundidade.

São avaliados três algoritmos:

- **K-Means:** agrupamento baseado na distância dos pontos aos centroides.
- **Fuzzy C-Means (FCM):** agrupamento baseado em graus de pertinência, permitindo que uma amostra pertença parcialmente a diferentes clusters.
- **Self-Organizing Maps (SOM):** rede neural não supervisionada que organiza os dados em um mapa topológico.

Os experimentos utilizam dados do conjunto FORCE-2020, considerando o poço `15_9-23`.

## 2. Objetivos

Os principais objetivos são:

- Aplicar diferentes algoritmos de clustering aos perfis geofísicos.
- Comparar a qualidade dos agrupamentos obtidos.
- Investigar a sensibilidade dos algoritmos à adição de ruído gaussiano.
- Avaliar a estabilidade das classificações em relação ao resultado obtido com os dados originais.
- Analisar a continuidade vertical dos agrupamentos ao longo da profundidade.

## 3. Estrutura do repositório

```text
.
├── 15_9-23.csv
├── Apresentação/
│   ├── beamerthememidcenturymodern.sty
│   ├── demo.bib
│   ├── demo.tex
│   ├── img/
│   └── logos/
├── Execução/
│   ├── cfuzzy_baseline.py
│   ├── __init__.py
│   ├── kmeans_baseline.py
│   ├── kmeans_cotovelo.py
│   ├── main.py
│   └── som_baseline.py
├── Funções/
│   ├── fuzzyc.py
│   ├── __init__.py
│   ├── kmeans.py
│   ├── metricas.py
│   ├── ruido.py
│   └── som.py
├── preprocessing.py
├── requirements.txt
└── Resultados/
    ├── degradacao.csv
    ├── degradacao.py
    ├── fuzzy_cmeans.csv
    ├── graficos.py
    ├── graficos2.py
    ├── kmeans.csv
    ├── metricas.py
    └── som.csv
```

### Descrição dos diretórios e arquivos

| Diretório/arquivo | Descrição |
|---|---|
| `15_9-23.csv` | Dados dos perfis geofísicos do poço utilizado nos experimentos. |
| `Apresentação/` | Arquivos-fonte, imagens, logos e referências da apresentação em LaTeX Beamer. |
| `Execução/` | Scripts de execução dos algoritmos e experimentos de baseline. |
| `Funções/` | Implementações dos algoritmos de clustering, métricas e geração de ruído. |
| `Resultados/` | Resultados experimentais em CSV e scripts de análise e visualização. |
| `preprocessing.py` | Rotinas de pré-processamento dos dados. |
| `requirements.txt` | Dependências Python necessárias para o projeto. |

## 4. Dados utilizados

O projeto utiliza dados do conjunto **FORCE-2020**, considerando o poço `15_9-23`.

São utilizados quatro atributos geofísicos como entrada dos algoritmos:

| Atributo | Descrição |
|---|---|
| `GR` | Raios gama (*Gamma Ray*). |
| `RHOB` | Densidade volumétrica (*Bulk Density*). |
| `NPHI` | Porosidade neutrônica (*Neutron Porosity*). |
| `RDEP` | Resistividade profunda (*Deep Resistivity*). |

Os atributos são padronizados utilizando `StandardScaler`, de modo que possuam média aproximadamente zero e desvio-padrão unitário.

A coluna `FORCE_2020_LITHOFACIES_LITHOLOGY` é utilizada como referência para avaliação externa dos agrupamentos, não sendo fornecida aos algoritmos durante o treinamento.

A profundidade (`DEPTH_MD`) é utilizada para analisar a distribuição vertical das classificações.

## 5. Metodologia experimental

### 5.1. Baseline

Inicialmente, cada algoritmo é executado com os dados originais, sem adição de ruído.

Essa classificação estabelece o *baseline*, utilizado como referência para avaliar a estabilidade dos agrupamentos nas execuções posteriores.

A quantidade de clusters é mantida fixa em:

\[
K = 6
\]

### 5.2. Adição de ruído

Para avaliar a robustez dos algoritmos, são adicionadas perturbações gaussianas aos atributos padronizados:

\[
X_{\alpha} = X + \alpha E
\]

Em que:

- \(X\) representa os dados originais padronizados;
- \(E\) representa uma matriz de ruído gaussiano;
- \(\alpha\) controla a amplitude da perturbação.

A intensidade do ruído é controlada por diferentes valores de relação sinal-ruído (*Signal-to-Noise Ratio* — SNR):

| SNR (dB) | Alpha |
|---:|---:|
| 20 | 0,1000 |
| 15 | 0,1778 |
| 10 | 0,3162 |
| 5 | 0,5623 |
| 2,5 | 0,7499 |

Quanto menor o SNR, maior a intensidade da perturbação.

### 5.3. Repetições e controle experimental

Para reduzir a influência da aleatoriedade:

- São utilizadas cinco sementes de ruído: `42`, `123`, `456`, `789` e `1010`.
- A mesma matriz de ruído é utilizada pelos três algoritmos para cada combinação de semente e intensidade.
- Cada execução possui dez inicializações internas.
- A melhor solução é selecionada de acordo com o objetivo de cada algoritmo.

A avaliação considera os resultados de diferentes níveis de ruído e sementes.

## 6. Métricas de avaliação

São utilizadas métricas internas e externas para avaliar a qualidade e a robustez dos agrupamentos.

| Métrica | Descrição |
|---|---|
| Silhouette Score | Avalia a coesão dos agrupamentos e a separação entre clusters. Valores maiores indicam melhor separação. |
| Adjusted Rand Index (ARI) — Litologia | Compara os agrupamentos obtidos com a litologia de referência. |
| ARI — Baseline | Compara a classificação obtida com ruído com a classificação de referência sem ruído. |
| Taxa de transição | Mede a frequência de mudanças de cluster entre amostras consecutivas ao longo da profundidade. |

Também são consideradas métricas específicas dos algoritmos:

- **K-Means:** inércia (*inertia*).
- **Fuzzy C-Means:** coeficiente de partição fuzzy (FPC) e função objetivo.
- **SOM:** erro de quantização (*Quantization Error*) e erro topográfico (*Topographic Error*).

## 7. Execução

### 7.1. Requisitos

- Python 3.12 (versão utilizada no ambiente de desenvolvimento).
- Bibliotecas listadas em `requirements.txt`.

### 7.2. Configuração do ambiente

Crie um ambiente virtual:

```bash
python -m venv venv
```

Ative o ambiente.

**Linux:**

```bash
source venv/bin/activate
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

### 7.3. Execução dos algoritmos

Os scripts de baseline estão organizados no diretório `Execução/`:

```bash
python Execução/kmeans_baseline.py
python Execução/cfuzzy_baseline.py
python Execução/som_baseline.py
```

O script `kmeans_cotovelo.py` pode ser utilizado para a análise exploratória do número de clusters.

O arquivo `main.py` concentra a execução do projeto.

### 7.4. Análise dos resultados

Os resultados experimentais são armazenados no diretório `Resultados/`, em arquivos CSV separados por algoritmo:

- `kmeans.csv`
- `fuzzy_cmeans.csv`
- `som.csv`

Os scripts `graficos.py`, `graficos2.py` e `metricas.py` são utilizados para análise, comparação e visualização dos resultados.

> **Observação:** a execução dos scripts depende da estrutura de diretórios e dos caminhos de importação utilizados no projeto.

## 8. Resultados

Os resultados permitem investigar como a degradação dos atributos geofísicos influencia:

1. A separação dos agrupamentos.
2. A correspondência entre clusters e litologia de referência.
3. A estabilidade das classificações em relação ao baseline.
4. A continuidade vertical das eletrofácies.

A comparação entre K-Means, Fuzzy C-Means e SOM permite identificar diferentes comportamentos diante do aumento da intensidade do ruído, considerando tanto a qualidade dos agrupamentos quanto sua robustez.

Os resultados detalhados estão disponíveis nos arquivos CSV do diretório `Resultados/`.

## 9. Apresentação

A apresentação do projeto está disponível no diretório `Apresentação/`.

O arquivo principal é `demo.tex`, desenvolvido utilizando LaTeX Beamer e o tema `beamerthememidcenturymodern`.

Para compilar a apresentação, é necessário possuir uma distribuição LaTeX com suporte a LuaLaTeX e o tema correspondente instalado.

## 10. Referências

- FORCE-2020: conjunto de dados utilizado nos experimentos.
- Documentação do [scikit-learn](https://scikit-learn.org/stable/).
- Documentação do [NumPy](https://numpy.org/doc/).
- Documentação do [Pandas](https://pandas.pydata.org/docs/).
- Documentação do [Seaborn](https://seaborn.pydata.org/).
- Documentação do [Matplotlib](https://matplotlib.org/stable/).
