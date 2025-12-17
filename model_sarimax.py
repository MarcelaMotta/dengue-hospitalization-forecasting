# Databricks notebook source
# MAGIC %pip install openpyxl

# COMMAND ----------

import pandas as pd
import numpy as np
import itertools
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import random

warnings.filterwarnings('ignore')

# COMMAND ----------

# MAGIC %md
# MAGIC ### Seleção de variáveis

# COMMAND ----------

internacao_clima = pd.read_excel('./Modelo Séries Temporais Clima e Saúde WB/Modelo Séries Temporais Clima e Dengue - Resultados_v6/metricas_comparacao_2025_10_17.xlsx')

internacao_clima['variavel_analise'] = (
    internacao_clima['variaveis']
    .str.replace(r"'|NUMERO_INTERNACAO|[,\]\[]|\s", "", regex=True)
)

mapa = {
'CATEGORIA_TEMPERATURA_QUANTIL_01': 'TEMPERATURA',
'CATEGORIA_TEMPERATURA_QUANTIL_02': 'TEMPERATURA',
'CATEGORIA_TEMPERATURA_QUANTIL_03': 'TEMPERATURA',
'CATEGORIA_TEMPERATURA_QUANTIL_04': 'TEMPERATURA',
'CLIMA_EXTREMO_PRECIPITACAO': 'PRECIPITACAO',
'CLIMA_EXTREMO_TEMPERATURA': 'TEMPERATURA',
'CLIMA_EXTREMO_UMIDADE': 'UMIDADE',
'DIAS_CHUVA': 'PRECIPITACAO',
'ESTACAO_INVERNO': 'ESTACAO',
'ESTACAO_OUTONO': 'ESTACAO',
'ESTACAO_PRIMAVERA': 'ESTACAO',
'ESTACAO_VERAO': 'ESTACAO',
'LAG_1_PRECIPITACAO': 'PRECIPITACAO',
'LAG_1_TEMPERATURA_MEDIA': 'TEMPERATURA',
'LAG_1_UMIDADE': 'UMIDADE',
'LAG_2_PRECIPITACAO': 'PRECIPITACAO',
'LAG_2_TEMPERATURA_MEDIA': 'TEMPERATURA',
'LAG_2_UMIDADE': 'UMIDADE',
'LAG_3_PRECIPITACAO': 'PRECIPITACAO',
'LAG_3_TEMPERATURA_MEDIA': 'TEMPERATURA',
'LAG_3_UMIDADE': 'UMIDADE',
'LAG_4_PRECIPITACAO': 'PRECIPITACAO',
'LAG_4_TEMPERATURA_MEDIA': 'TEMPERATURA',
'LAG_4_UMIDADE': 'UMIDADE',
'MUDANCA_PRECIPITACAO': 'PRECIPITACAO',
'MUDANCA_PRECIPITACAO_MAIOR75': 'PRECIPITACAO',
'MUDANCA_TEMPERATURA': 'TEMPERATURA',
'MUDANCA_TEMPERATURA_MAIOR75': 'TEMPERATURA',
'MUDANCA_UMIDADE': 'UMIDADE',
'MUDANCA_UMIDADE_MAIOR75': 'UMIDADE',
'NUMERO_ACESSO': 'ACESSO',
'OCORRENCIA_PRECIPITACAO': 'PRECIPITACAO',
'PERCENTIL_LAG_PRECIPITACAO_SOMA_SEMANAL': 'PRECIPITACAO',
'PERCENTIL_LAG_TEMPERATURA_MEDIA_MEDIA_SEMANAL': 'TEMPERATURA',
'PERCENTIL_LAG_UMIDADE_MEDIA_SEMANAL': 'UMIDADE',
'PERCENTIL_PRECIPITACAO_SOMA_SEMANAL': 'PRECIPITACAO',
'PERCENTIL_TEMPERATURA_MEDIA_MEDIA_SEMANAL': 'TEMPERATURA',
'PERCENTIL_UMIDADE_MEDIA_SEMANAL': 'UMIDADE',
'PRECIPITACAO_SOMA_SEMANAL': 'PRECIPITACAO',
'TEMPERATURA_MAX_MEDIA_SEMANAL': 'TEMPERATURA',
'TEMPERATURA_MEDIA_MEDIA_SEMANAL': 'TEMPERATURA',
'TEMPERATURA_MINIMA_MEDIA_SEMANAL': 'TEMPERATURA',
'UMIDADE_MEDIA_SEMANAL': 'UMIDADE'
}

def categorizar(texto):
    for chave, valor in mapa.items():
        if chave.lower() in texto.lower():
            return valor
    return None

# Criando coluna categoria
internacao_clima['categoria'] = internacao_clima['variaveis'].apply(categorizar)

# Excluindo INTERACAO
internacao_clima = internacao_clima[~internacao_clima['categoria'].isin(['ACESSO', 'INTERACAO'])]

melhores_cada_tipo = internacao_clima.loc[
    internacao_clima.groupby(['microrregiao', 'categoria'])['RMSE'].idxmin()
]

# Agrupando por 'microrregiao' e colocando os valores da coluna 'variavel_analise' em listas
variaveis_clima = (
    melhores_cada_tipo
    .groupby('microrregiao')['variavel_analise']
    .agg(list)
    .apply(lambda x: x[::-1])
    .reset_index()
)

# COMMAND ----------

# Guardando as microrregiões selecionadas na seleção de variáveis para filtrar na tabela merge
microrregiao_selecionadas = variaveis_clima['microrregiao'].unique()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Importacao dos dados

# COMMAND ----------

# Dados acesso WB

acessos_wb = pd.read_csv('./Modelo Séries Temporais Clima e Saúde WB/Pré processamento dos dados/Acessos_WB/Resultados/acessos_wb_microrregiao_semanal_2025_10_16.csv', sep=';')

acessos_wb.rename(columns={'access_date_week': 'DATA_SEMANA'}, inplace=True)

acessos_wb.columns = acessos_wb.columns.str.upper()

# COMMAND ----------

# Dados internação SIH - Datasus

internacao_sih = pd.read_csv('./Modelo Séries Temporais Clima e Saúde WB/Pré processamento dos dados/Internacoes_Datasus/Resultados/internacao_sih_microrregiao_semanal.csv', sep=';')

internacao_sih.rename(columns={'DT_INTER_week': 'DATA_SEMANA'}, inplace=True)
internacao_sih.columns = internacao_sih.columns.str.upper()
internacao_sih = internacao_sih[~internacao_sih['DATA_SEMANA'].astype(str).str.contains('2020', regex=True)]
internacao_sih['NOME_MICRORREGIAO'] = internacao_sih['NOME_MICRORREGIAO'].replace({'Brasília': 'Distrito Federal'})

# COMMAND ----------

# Dados do Clima

clima = spark.table('data_research_dev.raw_inmet.estacoes_microregiao_features')
clima = clima.toPandas()

colunas_excluir_clima = [
    'Estacao',
    'Codigo_Estacao',
    'Latitude',
    'Longitude',
    'Data_Inicial',
    'Data_Final',
    'CD_RGI',
    'CD_RGINT',
    'NM_RGINT',
    'CD_UF',
    'NM_UF',
    'SIGLA_UF',
    'CD_REGIA',
    'NM_REGIA',
    'SIGLA_RG',
    'AREA_KM2',
    'chuva_sequencial',
    'index_right',
]

clima.drop(columns=colunas_excluir_clima, inplace=True)
clima.rename(columns={'Data_Medicao': 'DATA_SEMANA', 'NM_RGI': 'NOME_MICRORREGIAO'}, inplace=True)
clima.columns = clima.columns.str.upper()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Merge

# COMMAND ----------

data = acessos_wb.merge(internacao_sih, how='inner', left_on=['DATA_SEMANA', 'NOME_MICRORREGIAO'], right_on=['DATA_SEMANA', 'NOME_MICRORREGIAO'])

data = data.merge(clima, how='inner', left_on=['DATA_SEMANA', 'NOME_MICRORREGIAO'], right_on=['DATA_SEMANA', 'NOME_MICRORREGIAO'])

data.dropna(inplace=True)

data = data[data['NOME_MICRORREGIAO'].isin(microrregiao_selecionadas)]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Sarimax

# COMMAND ----------

# Definir a semente
numero_seed = random.randint(0, 10000)
np.random.seed(numero_seed)

col_target = ['NUMERO_INTERNACAO']
metricas_comparacao = []

# Ajustando modelo SARIMA
for micro in data['NOME_MICRORREGIAO'].unique():
    print(f"\n▶️ INICIANDO: {micro}")

    try:
        df_micro = data[data['NOME_MICRORREGIAO'] == micro].copy()
        df_micro = df_micro.sort_values('DATA_SEMANA')

        df_micro['DATA_SEMANA'] = pd.to_datetime(df_micro['DATA_SEMANA'] + '-1', format='%Y-%W-%w')
        df_micro.set_index('DATA_SEMANA', inplace=True)

        y = df_micro[col_target].astype(float).round(1)

        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y.values.reshape(-1, 1))
        y_scaled = pd.Series(y_scaled.flatten(), index=y.index)

        split = int(len(y_scaled) * 0.8)
        y_train, y_test = y_scaled.iloc[:split-8], y_scaled.iloc[split:]

        variantes = [
            {'nome_modelo': 'SARIMA_UNIVARIADO', 'col_exog': None},}
        ]

        for variante in variantes:
            nome_modelo = variante['nome_modelo']
            col_exog = variante['col_exog']

            try:
                print(f"   → Ajustando {nome_modelo}")

                X_train = df_micro[col_exog].iloc[:split] if col_exog else None
                X_test = df_micro[col_exog].iloc[split:] if col_exog else None

                # Definição dos intervalos dos hiperparâmetros
                p = q = [0, 1]   # AR e MA: 0 ou 1
                d = [1]          # I: normalmente 1 para séries não estacionárias
                P = Q = [0, 1]   # Sazonal AR e MA: 0 ou 1
                D = [1]          # Sazonal I: geralmente 1
                s = [52]         # Sazonalidade semanal

                # Cria todas as combinações possíveis
                param_combinations = list(itertools.product(p, d, q, P, D, Q, s))

                for comb in param_combinations:
                    order = (comb[0], comb[1], comb[2])
                    seasonal_order = (comb[3], comb[4], comb[5], comb[6])
                
                    modelo = SARIMAX(y_train, exog=X_train, order=(1,1,1), seasonal_order=(0,1,1,52))
                    ajustado = modelo.fit(disp=False)
                    pred = ajustado.predict(start=split, end=len(df_micro)-1, exog=X_test)

                    resid = y_test - pred
                    mse = mean_squared_error(y_test, pred)
                    rmse = np.sqrt(mean_squared_error(y_test, pred))
                    mae = mean_absolute_error(y_test, pred)
                    r2 = r2_score(y_test, pred)
                    naive_pred = y_train.shift(1).bfill()
                    mae_naive = mean_absolute_error(y_train[1:], naive_pred[1:])
                    mase = mae / mae_naive if mae_naive != 0 else np.nan

                    metricas_comparacao.append({
                        'microrregiao': micro,
                        'modelo': nome_modelo,
                        'variaveis_exogenas': col_exog if col_exog else [],
                        'RMSE': rmse,
                        'MAE': mae,
                        'R2': r2,
                        'MSE': mse,
                        'y_train': y_train,
                        'y_test': y_test,
                        'pred': pred,
                        'parametros' : f'p={p}, d={d}, q={q}, P={P}, D={D}, Q={Q}, s={s}'
                    })

            except Exception as e:
                print(f"   ❌ ERRO em ajuste {nome_modelo} | {micro} | {str(e)}")


    except Exception as e:
        print(f"❌ ERRO GERAL | {micro} | {str(e)}")

    micro = item["microrregiao"]
    rmse = item["RMSE"]
    
    # Se ainda não tem ou se o RMSE atual é menor que o já salvo
    if micro not in melhores_por_micro or rmse < melhores_por_micro[micro]["RMSE"]:
        melhores_por_micro[micro] = item
    micro = comparacao_i['microrregiao']
    y_train = comparacao_i['y_train']
    y_test = comparacao_i['y_test']
    pred = comparacao_i['pred']

    try:
        plt.figure(figsize=(12, 5))

        plt.plot(range(len(y_train)), y_train, label='Treino - Real', color='blue')

        test_start = len(y_train)
        plt.plot(range(test_start, test_start + len(y_test)), y_test, label='Teste - Real', color='green')
        plt.plot(range(test_start, test_start + len(pred)), pred, label='Teste - Previsto', linestyle='--', color='lightgreen')

        plt.axvline(test_start, color='gray', linestyle=':', label='Divisão treino/teste')
        plt.title(f'Previsão de Internações com Sarimax - {micro}')
        plt.xlabel('Semanas')
        plt.ylabel('Internações')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"   ❌ ERRO em gráfico {nome_modelo} | {micro} | {str(e)}")

# COMMAND ----------

# Salvando resultados
try:
    df_metricas_final = pd.DataFrame(metricas_comparacao)

    df_metricas_final.sort_values(by='microrregiao', axis=0, inplace=True)

    pasta_resultado = "./Modelo Séries Temporais Clima e Saúde WB/Seleção de variáveis - Resultados"
    os.makedirs(pasta_resultado, exist_ok=True)

    caminho_final = os.path.join(pasta_resultado, f"metricas_comparacao_sarimax_com_delay_{numero_seed}.xlsx")
    df_metricas_final.to_excel(caminho_final, index=False)

    print(f"✔️ Métricas salvas com sucesso em: {caminho_final}")
    print(f"🔢 Total de modelos salvos: {df_metricas_final.shape[0]}")

except Exception as e:
    print(e)
    print("❌ Erro ao salvar métricas finais.")