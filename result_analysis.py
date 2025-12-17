# Databricks notebook source
!pip install openpyxl
%restart_python

# COMMAND ----------

import pandas as pd
import numpy as np
from scipy.stats import ttest_rel
from scipy import stats
import matplotlib.pyplot as plt

# COMMAND ----------

depara_arquitetura = {
    '1 LSTM': 'Hospitalization',
    '2 LSTMs': 'Hospitalization + Clinical search',
    '5 LSTMs': 'Hospitalization + Climate',
    '6 LSTMs': 'Hospitalization + Clinical search + Climate',
    'SARIMA_UNIVARIADO': 'Sarimax - Hospitalization'
}

# COMMAND ----------

# MAGIC %md
# MAGIC ### Replicata - previsão 8 semanas - estacao precipitacao original gap30

# COMMAND ----------

## Avaliando o R2

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata - previsão 8 semanas - estação precipitação original gap30'

df = pd.read_excel(f"{caminho}/metricas_comparacao_seed4801_2025_10_19.xlsx")
df[df['R2'] > 0][['microrregiao']].value_counts()

# COMMAND ----------

df = pd.read_excel(f"{caminho}/metricas_comparacao_seed440_2025_10_19.xlsx")
df[df['R2']>0][['microrregiao']].value_counts()

# COMMAND ----------

## TRIPLICATA - Janela de previsão 8 semanas

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata - previsão 8 semanas - estação precipitação original gap30'

def carregar_pivot(caminho, seed, estacoes_validas):
    global pivotado
    """
    Lê a planilha de métricas para uma seed específica, seleciona o melhor modelo por microrregião
    e retorna a tabela pivotada filtrada.
    """
    df = pd.read_excel(f"{caminho}/metricas_comparacao_seed{seed}_2025_10_19.xlsx")

    if seed == '4801':
        df['arquitetura_rede'].replace('1 LSTMs', '1 LSTM', inplace=True)
    else:
        pass

    df['arquitetura_rede'] = df['arquitetura_rede'].map(depara_arquitetura)

    # Removendo Caratinga
    df = df[df['microrregiao'] != 'Caratinga']

    melhores = df.loc[
        df.groupby(['microrregiao', 'arquitetura_rede'])['RMSE'].idxmin()
    ]

    estacoes_validas = df['microrregiao'].unique()

    pivotado = (
        melhores.pivot(index="microrregiao", columns="arquitetura_rede", values="RMSE")
        .loc[estacoes_validas]
    )

    ordem_colunas = ['Hospitalization', 'Hospitalization + Clinical search', 'Hospitalization + Climate', 'Hospitalization + Clinical search + Climate']
    pivotado = pivotado[ordem_colunas]
    
    return pivotado

# Lista de seeds que você quer analisar
seeds = ['440', '4774', '4801']

# Carrega e empilha todas as tabelas
pivotados = [carregar_pivot(caminho, seed, estacoes_validas) for seed in seeds]

# Junta em um array 3D: (experimentos x linhas x colunas)
stacked = np.stack([p.values for p in pivotados])

# COMMAND ----------

# Calcula média e desvio padrão ao longo do "eixo dos experimentos"
media = stacked.mean(axis=0)
desvio = stacked.std(axis=0, ddof=1)  # ddof=1 para desvio amostral

# Cria DataFrames de média e desvio
df_media = pd.DataFrame(media, index=pivotado.index, columns=pivotado.columns)
df_desvio = pd.DataFrame(desvio, index=pivotado.index, columns=pivotado.columns)

# Junta média e desvio em um único DataFrame
df_resultado = df_media.round(3).astype(str) + " ± " + df_desvio.round(3).astype(str)

# COMMAND ----------

resultados = []
colunas = pivotados[0].columns

# Loop sobre cada linha
for i, linha in enumerate(pivotados[0].index):
    col_A = stacked[:, i, 0]  # coluna intenação
    
    # Comparar A vs cada uma das outras colunas
    for j in range(1, len(colunas)):  # começa do índice 1 (outras colunas)
        col_j = stacked[:, i, j]

        # Shapiro-Wilk
        stat, p = stats.shapiro(col_A - col_j)
        if p > 0.05:
            shapiro = 'Sim'
            t_stat, p_value = stats.ttest_rel(col_A, col_j) # Teste paired t-test
        else:
            shapiro = 'Não'
            stat, p_value = stats.wilcoxon(col_A, col_j) # Teste Wilcoxon signed-rank
        
        
        resultados.append({
            "Immediate Geographic Region": linha,
            "Comparison between models": f"{colunas[0]} vs {colunas[j]}",
            "normalidade_shapiro_wilk": shapiro,
            "t-statistic": t_stat,
            "p-value": p_value,
            "posicao_1": 0,
            "posicao_2": j
        })

# DataFrame com resultados
f_testT = pd.DataFrame(resultados)

df_testT_significativo = f_testT[f_testT['p-value'] < 0.05].sort_values('Comparison between models').round(3)

df_testT_significativo['asteriscos'] = df_testT_significativo['p-value'].apply(lambda x: '***' if x <= 0.001 else '**' if x <= 0.01 else '*' if x < 0.05 else '')

comparacoes_significativas = (
    df_testT_significativo.sort_values('posicao_2').groupby('Immediate Geographic Region')
      .apply(lambda x: [(int(a), int(b), s) for a, b, s in zip(x['posicao_1'], x['posicao_2'], x['asteriscos'])])
      .to_dict()
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Replicata - previsão 8 semanas - estacao precipitacao original gap30 - Delay

# COMMAND ----------

# Avaliação do R2

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata - previsão 8 semanas - estação precipitação original gap30 - Delay'

df = pd.read_excel(f"{caminho}/metricas_comparacao_delay_seed5310_2025_10_19.xlsx")
df[df['R2'] > 0][['microrregiao']].value_counts()

# COMMAND ----------

## TRIPLICATA - Janela de previsão 8 semanas

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata - previsão 8 semanas - estação precipitação original gap30 - Delay'

def carregar_pivot(caminho, seed, estacoes_validas):
    global pivotado
    """
    Lê a planilha de métricas para uma seed específica, seleciona o melhor modelo por microrregião
    e retorna a tabela pivotada filtrada.
    """
    df = pd.read_excel(f"{caminho}/metricas_comparacao_delay_seed{seed}_2025_10_19.xlsx")

    df['arquitetura_rede'] = df['arquitetura_rede'].map(depara_arquitetura)

    # Removendo Caratinga
    df = df[df['microrregiao'] != 'Caratinga']

    melhores = df.loc[
        df.groupby(['microrregiao', 'arquitetura_rede'])['RMSE'].idxmin()
    ]

    estacoes_validas = df['microrregiao'].unique()

    pivotado = (
        melhores.pivot(index="microrregiao", columns="arquitetura_rede", values="RMSE")
        .loc[estacoes_validas]
    )

    ordem_colunas = ['Hospitalization', 'Hospitalization + Clinical search', 'Hospitalization + Climate', 'Hospitalization + Clinical search + Climate']
    pivotado = pivotado[ordem_colunas]
    
    return pivotado

# Lista de seeds que você quer analisar
seeds = ['5310', '5712', '8313']

# Carrega e empilha todas as tabelas
pivotados = [carregar_pivot(caminho, seed, estacoes_validas) for seed in seeds]

# Junta em um array 3D: (experimentos x linhas x colunas)
stacked = np.stack([p.values for p in pivotados])
print(stacked.shape)

# COMMAND ----------

# Calcula média e desvio padrão ao longo do "eixo dos experimentos"
media = stacked.mean(axis=0)
desvio = stacked.std(axis=0, ddof=1)  # ddof=1 para desvio amostral

# Cria DataFrames de média e desvio
df_media = pd.DataFrame(media, index=pivotado.index, columns=pivotado.columns)
df_desvio = pd.DataFrame(desvio, index=pivotado.index, columns=pivotado.columns)

# Junta média e desvio em um único DataFrame
df_resultado = df_media.round(3).astype(str) + " ± " + df_desvio.round(3).astype(str)

# COMMAND ----------

resultados = []
colunas = pivotados[0].columns

# Loop sobre cada linha
for i, linha in enumerate(pivotados[0].index):
    col_A = stacked[:, i, 0]  # coluna intenação
    
    # Comparar A vs cada uma das outras colunas
    for j in range(1, len(colunas)):  # começa do índice 1 (outras colunas)
        col_j = stacked[:, i, j]

        # Shapiro-Wilk
        stat, p = stats.shapiro(col_A - col_j)
        if p > 0.05:
            shapiro = 'Sim'
            t_stat, p_value = stats.ttest_rel(col_A, col_j) # Teste paired t-test
        else:
            shapiro = 'Não'
            stat, p_value = stats.wilcoxon(col_A, col_j) # Teste Wilcoxon signed-rank
        
        
        resultados.append({
            "Immediate Geographic Region": linha,
            "Comparison between models": f"{colunas[0]} vs {colunas[j]}",
            "normalidade_shapiro_wilk": shapiro,
            "t-statistic": t_stat,
            "p-value": p_value,
            "posicao_1": 0,
            "posicao_2": j
        })

# DataFrame com resultados
f_testT = pd.DataFrame(resultados)

df_testT_significativo = f_testT[f_testT['p-value'] < 0.05].sort_values('Comparison between models').round(3)

df_testT_significativo['asteriscos'] = df_testT_significativo['p-value'].apply(lambda x: '***' if x <= 0.001 else '**' if x <= 0.01 else '*' if x < 0.05 else '')

comparacoes_significativas = (
    df_testT_significativo.sort_values('posicao_2').groupby('Immediate Geographic Region')
      .apply(lambda x: [(int(a), int(b), s) for a, b, s in zip(x['posicao_1'], x['posicao_2'], x['asteriscos'])])
      .to_dict()
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Sarimax - Replicata - previsão 8 semanas - estacao precipitacao original gap30

# COMMAND ----------

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata Sarimax - estação precipitação original gap30'

def carregar_pivot(caminho, seed, estacoes_validas):
    global pivotado
    """
    Lê a planilha de métricas para uma seed específica, seleciona o melhor modelo por microrregião
    e retorna a tabela pivotada filtrada.
    """
    df = pd.read_excel(f"{caminho}/metricas_comparacao_sarimax{seed}_2025_11_06.xlsx")

    # Removendo Caratinga
    df = df[df['microrregiao'] != 'Caratinga']

    # Depara arquitetura_rede
    df['modelo'] = df['modelo'].map(depara_arquitetura)

    melhores = df.loc[
        df.groupby(['microrregiao', 'modelo'])['RMSE'].idxmin()
    ]

    estacoes_validas = df['microrregiao'].unique()

    pivotado = (
        melhores.pivot(index="microrregiao", columns="modelo", values="RMSE")
    )
    
    return pivotado

# Lista de seeds que você quer analisar
seeds = ['', '_3567', '_8152']

# Carrega e empilha todas as tabelas
pivotados = [carregar_pivot(caminho, seed, estacoes_validas) for seed in seeds]

# Junta em um array 3D: (experimentos x linhas x colunas)
stacked = np.stack([p.values for p in pivotados])
print(stacked.shape)

# COMMAND ----------

# Calcula média e desvio padrão ao longo do "eixo dos experimentos"
media = stacked.mean(axis=0)
desvio = stacked.std(axis=0, ddof=1)  # ddof=1 para desvio amostral

# Cria DataFrames de média e desvio
df_media = pd.DataFrame(media, index=pivotado.index, columns=pivotado.columns)
df_desvio = pd.DataFrame(desvio, index=pivotado.index, columns=pivotado.columns)

# Junta média e desvio em um único DataFrame
df_resultado = df_media.round(3).astype(str) + " ± " + df_desvio.round(3).astype(str)

# COMMAND ----------

caminho = './Modelo Séries Temporais Clima e Saúde WB/Resultados - Seleção de variáveis/Triplicata Sarimax - estação precipitação original gap30 - Delay'

def carregar_pivot(caminho, seed, estacoes_validas):
    global pivotado
    """
    Lê a planilha de métricas para uma seed específica, seleciona o melhor modelo por microrregião
    e retorna a tabela pivotada filtrada.
    """
    df = pd.read_excel(f"{caminho}/metricas_comparacao_sarimax_com_delay_{seed}_2025_11_28.xlsx")

    # Removendo Caratinga
    df = df[df['microrregiao'] != 'Caratinga']

    # Depara arquitetura_rede
    df['modelo'] = df['modelo'].map(depara_arquitetura)

    melhores = df.loc[
        df.groupby(['microrregiao', 'modelo'])['RMSE'].idxmin()
    ]

    estacoes_validas = df['microrregiao'].unique()

    pivotado = (
        melhores.pivot(index="microrregiao", columns="modelo", values="RMSE")
    )
    
    return pivotado

# Lista de seeds que você quer analisar
seeds = ['323', '5886', '7909']

# Carrega e empilha todas as tabelas
pivotados = [carregar_pivot(caminho, seed, estacoes_validas) for seed in seeds]

# Junta em um array 3D: (experimentos x linhas x colunas)
stacked = np.stack([p.values for p in pivotados])

# COMMAND ----------

# Calcula média e desvio padrão ao longo do "eixo dos experimentos"
media = stacked.mean(axis=0)
desvio = stacked.std(axis=0, ddof=1)  # ddof=1 para desvio amostral

# Cria DataFrames de média e desvio
df_media = pd.DataFrame(media, index=pivotado.index, columns=pivotado.columns)
df_desvio = pd.DataFrame(desvio, index=pivotado.index, columns=pivotado.columns)

# Junta média e desvio em um único DataFrame
df_resultado = df_media.round(3).astype(str) + " ± " + df_desvio.round(3).astype(str)