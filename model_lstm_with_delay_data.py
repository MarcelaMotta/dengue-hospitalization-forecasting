# Databricks notebook source
# MAGIC %pip install openpyxl

# COMMAND ----------

import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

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

clima = spark.table('estacoes_microregiao_features')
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
# MAGIC ### LSTM

# COMMAND ----------

# ==== Parâmetros ====
SEQ_LEN = 24
RANGE_SEQ_LEN = [24]

RANGE_HIDDEN_SIZE = [20, 40]

RANGE_NUM_LAYERS = [1, 2, 3, 4]

RANGE_OUTPUT_SIZE = [8]

DELAY_SIZE = 8

EPOCHS = 300
LR = 0.01

# COMMAND ----------

# Fixar seed para reprodutibilidade. Escolher seed aleatória
numero_seed = random.randint(0, 10000)

nome_modelo = 'LSTM'
metricas_comparacao = []

# COMMAND ----------

# Somente dados de internação. Referência.

for HIDDEN_SIZE in RANGE_HIDDEN_SIZE:
    for SEQ_LEN in RANGE_SEQ_LEN:
        for NUM_LAYERS in RANGE_NUM_LAYERS:
            for micro_i in data['NOME_MICRORREGIAO'].unique():

                torch.manual_seed(numero_seed)
                np.random.seed(numero_seed)

                loss_list = []
                test_loss_list = []

                mse_list = []
                rmse_list = []  
                r2_list = []
                mae_list = []

                data_micro = data[data['NOME_MICRORREGIAO'] == micro_i]

                var_algo = ['NUMERO_INTERNACAO']
                var_total = var_algo

                # ==== Dados ====
                x1_seq = data_micro['NUMERO_INTERNACAO'].values.astype(np.float32)

                scaler_x1 = MinMaxScaler()
                x1_scaled = scaler_x1.fit_transform(x1_seq.reshape(-1, 1))
                x1_scaled = x1_scaled.ravel() # Voltar para o shape original
                
                # ==== Função para criar janelas com delay na internação ====
                def create_sequences(var1, target, seq_len, output_size, delay):
                    x1s, ys = [], []
                    for i in range(len(target) - seq_len - output_size + 1):
                        # --- Internações com delay ---
                        past_intern = var1[i:i + seq_len - delay]  # até t-delay
                        intern_padded = np.pad(past_intern, (delay, 0), constant_values=0)

                        # --- Target continua normal ---
                        y = target[i + seq_len:i + seq_len + output_size]

                        # --- Armazena ---
                        x1s.append(intern_padded)
                        ys.append(y)

                    return (
                        torch.tensor(x1s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(ys).float()                  # [N, OUTPUT_SIZE]
                    )

                # ==== Separação treino/teste ====
                train_size = int(len(data_micro) * 0.8)

                x1_train, y_train = create_sequences(
                    x1_scaled[:train_size],
                    x1_scaled[:train_size],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                x1_test, y_test = create_sequences(
                    x1_scaled[train_size - SEQ_LEN:],
                    x1_scaled[train_size - SEQ_LEN:],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                # ==== Modelo ====
                class LSTMModel(nn.Module):
                    def __init__(self, input_size, hidden_size, num_layers, output_size):
                        super(LSTMModel, self).__init__()
                        self.lstm = nn.LSTM(input_size, hidden_size, num_layers)
                        self.fc = nn.Linear(hidden_size, output_size)

                    def forward(self, x):
                        out, _ = self.lstm(x)
                        out = self.fc(out[-1])
                        return out

                model = LSTMModel(input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=LR)

                # ==== Treinamento ====
                for epoch in range(EPOCHS):
                    model.train()
                    optimizer.zero_grad()
                    
                    inp1 = x1_train.permute(1, 0, 2)
                    output = model(inp1)
                    loss = criterion(output, y_train)
                    
                    loss.backward()
                    optimizer.step()


                    # ==== Avaliação ====
                    model.eval()
                    with torch.no_grad():
                        pred_train = model(x1_train.permute(1, 0, 2)).squeeze().numpy()
                        pred_test = model(x1_test.permute(1, 0, 2)).squeeze().numpy()
                        true_train = y_train.squeeze().numpy()
                        true_test = y_test.squeeze().numpy()

                    # ==== Cálculo do erro de teste ====
                    final_loss = criterion(torch.tensor(pred_test), torch.tensor(true_test)).item()
                    test_loss_list.append(final_loss)
                    rmse = np.sqrt(final_loss)
                    rmse_list.append(rmse)
                    r2 = r2_score(true_test, pred_test)
                    r2_list.append(r2)
                    mae = mean_absolute_error(true_test, pred_test)
                    mae_list.append(mae)

                min_rmse = min(rmse_list)
                min_rmse_epoch = rmse_list.index(min_rmse)
                min_mse = test_loss_list[min_rmse_epoch]
                min_r2 = r2_list[min_rmse_epoch]
                min_mae = mae_list[min_rmse_epoch]

                metricas_comparacao.append({
                    'microrregiao': micro_i,
                    'modelo': nome_modelo,
                    'arquitetura_rede': '1 LSTM',
                    'variaveis': var_algo,
                    'RMSE': f"{min_rmse:.4f}",
                    'MSE': f"{min_mse:.4f}",
                    'R2': f"{min_r2:.4f}",
                    'MAE': f"{min_mae:.4f}",
                    'epoch': min_rmse_epoch,
                    'n_layers': NUM_LAYERS,
                    'hidden_size': HIDDEN_SIZE,
                    'seq_len': SEQ_LEN
                })


                print(f"\nMétricas: {metricas_comparacao}")

# COMMAND ----------

# Variáveis de clima por microrregiao

for HIDDEN_SIZE in RANGE_HIDDEN_SIZE:
    for SEQ_LEN in RANGE_SEQ_LEN:
        for NUM_LAYERS in RANGE_NUM_LAYERS:
            for micro_i in data['NOME_MICRORREGIAO'].unique():

                torch.manual_seed(numero_seed)
                np.random.seed(numero_seed)

                loss_list = []
                test_loss_list = []

                mse_list = []
                rmse_list = []  
                r2_list = []
                mae_list = []

                data_micro = data[data['NOME_MICRORREGIAO'] == micro_i]
                variaveis_clima_micro = variaveis_clima.loc[variaveis_clima['microrregiao'] == micro_i, 'variavel_analise'].iloc[0]
                
                var_exogenicas = variaveis_clima_micro
                var_algo = ['NUMERO_INTERNACAO']
                var_total = var_algo + var_exogenicas

                # ==== Dados ====
                x1_seq = data_micro['NUMERO_INTERNACAO'].values.astype(np.float32)
                x2_seq = data_micro[var_exogenicas[0]].values.astype(np.float32)
                x3_seq = data_micro[var_exogenicas[1]].values.astype(np.float32)
                x4_seq = data_micro[var_exogenicas[2]].values.astype(np.float32)
                x5_seq = data_micro[var_exogenicas[3]].values.astype(np.float32)

                scaler_x1 = MinMaxScaler()
                scaler_x2 = MinMaxScaler()
                scaler_x3 = MinMaxScaler()
                scaler_x4 = MinMaxScaler()
                scaler_x5 = MinMaxScaler()
                x1_scaled = scaler_x1.fit_transform(x1_seq.reshape(-1, 1))
                x1_scaled = x1_scaled.ravel() # Voltar para o shape original
                x2_scaled = scaler_x2.fit_transform(x2_seq.reshape(-1, 1))
                x2_scaled = x2_scaled.ravel()
                x3_scaled = scaler_x3.fit_transform(x3_seq.reshape(-1, 1))
                x3_scaled = x3_scaled.ravel()
                x4_scaled = scaler_x4.fit_transform(x4_seq.reshape(-1, 1))
                x4_scaled = x4_scaled.ravel()
                x5_scaled = scaler_x5.fit_transform(x5_seq.reshape(-1, 1))
                x5_scaled = x5_scaled.ravel()

                # ==== Função para criar janelas com delay na internação ====
                def create_sequences_duplas(var1, var2, var3, var4, var5, target, seq_len, output_size, delay):
                    x1s, x2s, x3s, x4s, x5s, ys = [], [], [], [], [], []
                    for i in range(len(target) - seq_len - output_size + 1):
                        # --- Internações com delay ---
                        past_intern = var1[i:i + seq_len - delay]  # até t-delay
                        intern_padded = np.pad(past_intern, (delay, 0), constant_values=0)  # completa últimos 10 com 0

                        # --- Exógenas sem delay ---
                        x2 = var2[i:i + seq_len]
                        x3 = var3[i:i + seq_len]
                        x4 = var4[i:i + seq_len]
                        x5 = var5[i:i + seq_len]

                        # --- Target continua normal ---
                        y = target[i + seq_len:i + seq_len + output_size]

                        # --- Armazena ---
                        x1s.append(intern_padded)
                        x2s.append(x2)
                        x3s.append(x3)
                        x4s.append(x4)
                        x5s.append(x5)
                        ys.append(y)

                    return (
                        torch.tensor(x1s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x2s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x3s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x4s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x5s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(ys).float()                  # [N, OUTPUT_SIZE]
                    )


                # ==== Separação treino/teste ====
                train_size = int(len(data_micro) * 0.8)

                x1_train, x2_train, x3_train, x4_train, x5_train, y_train = create_sequences_duplas(
                    x1_scaled[:train_size],
                    x2_scaled[:train_size],
                    x3_scaled[:train_size],
                    x4_scaled[:train_size],
                    x5_scaled[:train_size],
                    x1_scaled[:train_size],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                x1_test, x2_test, x3_test, x4_test, x5_test, y_test = create_sequences_duplas(
                    x1_scaled[train_size - SEQ_LEN:],
                    x2_scaled[train_size - SEQ_LEN:],
                    x3_scaled[train_size - SEQ_LEN:],
                    x4_scaled[train_size - SEQ_LEN:],
                    x5_scaled[train_size - SEQ_LEN:],
                    x1_scaled[train_size - SEQ_LEN:],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                # ==== Modelo com duas LSTMs ====
                class MultLSTM(nn.Module):
                    def __init__(self, input_size, hidden_size, num_layers, output_size):
                        super(MultLSTM, self).__init__()
                        self.lstm1 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm2 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm3 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm4 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm5 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.fc = nn.Linear(hidden_size * 5, output_size)  # concatenar as duas saídas

                    def forward(self, x1, x2, x3, x4, x5):
                        out1, _ = self.lstm1(x1)  # shape: (seq_len, batch, hidden)
                        out2, _ = self.lstm2(x2)
                        out3, _ = self.lstm3(x3)
                        out4, _ = self.lstm4(x4)
                        out5, _ = self.lstm5(x5)
                        last_out1 = out1[-1]  # shape: (batch, hidden)
                        last_out2 = out2[-1]
                        last_out3 = out3[-1]
                        last_out4 = out4[-1]
                        last_out5 = out5[-1]
                        combined = torch.cat((last_out1, last_out2, last_out3, last_out4, last_out5), dim=1)
                        output = self.fc(combined)
                        return output

                model = MultLSTM(input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=LR)

                # ==== Treinamento ====
                for epoch in range(EPOCHS):
                    model.train()
                    optimizer.zero_grad()

                    inp1 = x1_train.permute(1, 0, 2)  # [seq_len, batch, 1]
                    inp2 = x2_train.permute(1, 0, 2)
                    inp3 = x3_train.permute(1, 0, 2)
                    inp4 = x4_train.permute(1, 0, 2)
                    inp5 = x5_train.permute(1, 0, 2)
                    output = model(inp1, inp2, inp3, inp4, inp5)
                    loss = criterion(output, y_train)

                    loss.backward()
                    optimizer.step()

                    # ==== Avaliação ====
                    model.eval()
                    with torch.no_grad():
                        pred_train = model(x1_train.permute(1, 0, 2), x2_train.permute(1, 0, 2), x3_train.permute(1, 0, 2), x4_train.permute(1, 0, 2), x5_train.permute(1, 0, 2)).squeeze().numpy()
                        pred_test = model(x1_test.permute(1, 0, 2), x2_test.permute(1, 0, 2), x3_test.permute(1, 0, 2), x4_test.permute(1, 0, 2), x5_test.permute(1, 0, 2)).squeeze().numpy()
                        true_train = y_train.squeeze().numpy()
                        true_test = y_test.squeeze().numpy()

                    # ==== Cálculo do erro de teste ====
                    final_loss = criterion(torch.tensor(pred_test), torch.tensor(true_test)).item()
                    test_loss_list.append(final_loss)
                    rmse = np.sqrt(final_loss)
                    rmse_list.append(rmse)
                    r2 = r2_score(true_test, pred_test)
                    r2_list.append(r2)
                    mae = mean_absolute_error(true_test, pred_test)
                    mae_list.append(mae)

                min_rmse = min(rmse_list)
                min_rmse_epoch = rmse_list.index(min_rmse)
                min_mse = test_loss_list[min_rmse_epoch]
                min_r2 = r2_list[min_rmse_epoch]
                min_mae = mae_list[min_rmse_epoch]

                metricas_comparacao.append({
                    'microrregiao': micro_i,
                    'modelo': nome_modelo,
                    'arquitetura_rede': '5 LSTMs',
                    'variaveis': var_total,
                    'RMSE': f"{min_rmse:.4f}",
                    'MSE': f"{min_mse:.4f}",
                    'R2': f"{min_r2:.4f}",
                    'MAE': f"{min_mae:.4f}",
                    'epoch': min_rmse_epoch,
                    'n_layers': NUM_LAYERS,
                    'hidden_size': HIDDEN_SIZE,
                    'seq_len': SEQ_LEN
                })
                print(f"\nMétricas: {metricas_comparacao}")

# COMMAND ----------

# Variáveis de clima por microrregiao e acesso WB

for HIDDEN_SIZE in RANGE_HIDDEN_SIZE:
    for SEQ_LEN in RANGE_SEQ_LEN:
        for NUM_LAYERS in RANGE_NUM_LAYERS:
            for micro_i in data['NOME_MICRORREGIAO'].unique():

                torch.manual_seed(numero_seed)
                np.random.seed(numero_seed) 

                loss_list = []
                test_loss_list = []

                mse_list = []
                rmse_list = []  
                r2_list = []
                mae_list = []

                data_micro = data[data['NOME_MICRORREGIAO'] == micro_i]
                variaveis_clima_micro = variaveis_clima.loc[variaveis_clima['microrregiao'] == micro_i, 'variavel_analise'].iloc[0]
                
                var_exogenicas = ['NUMERO_ACESSO'] + variaveis_clima_micro
                var_algo = ['NUMERO_INTERNACAO']
                var_total = var_algo + var_exogenicas

                # ==== Dados ====
                x1_seq = data_micro['NUMERO_INTERNACAO'].values.astype(np.float32)
                x2_seq = data_micro[var_exogenicas[0]].values.astype(np.float32)
                x3_seq = data_micro[var_exogenicas[1]].values.astype(np.float32)
                x4_seq = data_micro[var_exogenicas[2]].values.astype(np.float32)
                x5_seq = data_micro[var_exogenicas[3]].values.astype(np.float32)
                x6_seq = data_micro[var_exogenicas[4]].values.astype(np.float32)

                scaler_x1 = MinMaxScaler()
                scaler_x2 = MinMaxScaler()
                scaler_x3 = MinMaxScaler()
                scaler_x4 = MinMaxScaler()
                scaler_x5 = MinMaxScaler()
                scaler_x6 = MinMaxScaler()
                x1_scaled = scaler_x1.fit_transform(x1_seq.reshape(-1, 1))
                x1_scaled = x1_scaled.ravel() # Voltar para o shape original
                x2_scaled = scaler_x2.fit_transform(x2_seq.reshape(-1, 1))
                x2_scaled = x2_scaled.ravel()
                x3_scaled = scaler_x3.fit_transform(x3_seq.reshape(-1, 1))
                x3_scaled = x3_scaled.ravel()
                x4_scaled = scaler_x4.fit_transform(x4_seq.reshape(-1, 1))
                x4_scaled = x4_scaled.ravel()
                x5_scaled = scaler_x5.fit_transform(x5_seq.reshape(-1, 1))
                x5_scaled = x5_scaled.ravel()
                x6_scaled = scaler_x6.fit_transform(x6_seq.reshape(-1, 1))
                x6_scaled = x6_scaled.ravel()

                # ==== Função para criar janelas com delay na internação ====
                def create_sequences_duplas(var1, var2, var3, var4, var5, var6, target, seq_len, output_size, delay):
                    x1s, x2s, x3s, x4s, x5s, x6s, ys = [], [], [], [], [], [], []
                    for i in range(len(target) - seq_len - output_size + 1):
                        # --- Internações com delay ---
                        past_intern = var1[i:i + seq_len - delay]  # até t-delay
                        intern_padded = np.pad(past_intern, (delay, 0), constant_values=0)  # completa últimos 10 com 0

                        # --- Exógenas sem delay ---
                        x2 = var2[i:i + seq_len]
                        x3 = var3[i:i + seq_len]
                        x4 = var4[i:i + seq_len]
                        x5 = var5[i:i + seq_len]
                        x6 = var6[i:i+seq_len]

                        # --- Target continua normal ---
                        y = target[i + seq_len:i + seq_len + output_size]

                        # --- Armazena ---
                        x1s.append(intern_padded)
                        x2s.append(x2)
                        x3s.append(x3)
                        x4s.append(x4)
                        x5s.append(x5)
                        x6s.append(x6)
                        ys.append(y)

                    return (
                        torch.tensor(x1s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x2s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x3s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x4s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x5s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x6s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(ys).float()                  # [N, OUTPUT_SIZE]
                    )

                # ==== Separação treino/teste ====
                train_size = int(len(data_micro) * 0.8)

                x1_train, x2_train, x3_train, x4_train, x5_train, x6_train, y_train = create_sequences_duplas(
                    x1_scaled[:train_size],
                    x2_scaled[:train_size],
                    x3_scaled[:train_size],
                    x4_scaled[:train_size],
                    x5_scaled[:train_size],
                    x6_scaled[:train_size],
                    x1_scaled[:train_size],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                x1_test, x2_test, x3_test, x4_test, x5_test, x6_test, y_test = create_sequences_duplas(
                    x1_scaled[train_size - SEQ_LEN:],
                    x2_scaled[train_size - SEQ_LEN:],
                    x3_scaled[train_size - SEQ_LEN:],
                    x4_scaled[train_size - SEQ_LEN:],
                    x5_scaled[train_size - SEQ_LEN:],
                    x6_scaled[train_size - SEQ_LEN:],
                    x1_scaled[train_size - SEQ_LEN:],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                # ==== Modelo com duas LSTMs ====
                class MultLSTM(nn.Module):
                    def __init__(self, input_size, hidden_size, num_layers, output_size):
                        super(MultLSTM, self).__init__()
                        self.lstm1 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm2 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm3 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm4 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm5 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm6 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.fc = nn.Linear(hidden_size * 6, output_size)  # concatenar as duas saídas

                    def forward(self, x1, x2, x3, x4, x5, x6):
                        out1, _ = self.lstm1(x1)  # shape: (seq_len, batch, hidden)
                        out2, _ = self.lstm2(x2)
                        out3, _ = self.lstm3(x3)
                        out4, _ = self.lstm4(x4)
                        out5, _ = self.lstm5(x5)
                        out6, _ = self.lstm6(x6)
                        last_out1 = out1[-1]  # shape: (batch, hidden)
                        last_out2 = out2[-1]
                        last_out3 = out3[-1]
                        last_out4 = out4[-1]
                        last_out5 = out5[-1]
                        last_out6 = out6[-1]
                        combined = torch.cat((last_out1, last_out2, last_out3, last_out4, last_out5, last_out6), dim=1)
                        output = self.fc(combined)
                        return output

                model = MultLSTM(input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=LR)

                # ==== Treinamento ====
                for epoch in range(EPOCHS):
                    model.train()
                    optimizer.zero_grad()

                    inp1 = x1_train.permute(1, 0, 2)  # [seq_len, batch, 1]
                    inp2 = x2_train.permute(1, 0, 2)
                    inp3 = x3_train.permute(1, 0, 2)
                    inp4 = x4_train.permute(1, 0, 2)
                    inp5 = x5_train.permute(1, 0, 2)
                    inp6 = x6_train.permute(1, 0, 2)
                    output = model(inp1, inp2, inp3, inp4, inp5, inp6)
                    loss = criterion(output, y_train)

                    loss.backward()
                    optimizer.step()

                    # ==== Avaliação ====
                    model.eval()
                    with torch.no_grad():
                        pred_train = model(x1_train.permute(1, 0, 2), x2_train.permute(1, 0, 2), x3_train.permute(1, 0, 2), x4_train.permute(1, 0, 2), x5_train.permute(1, 0, 2), x6_train.permute(1, 0, 2)).squeeze().numpy()
                        pred_test = model(x1_test.permute(1, 0, 2), x2_test.permute(1, 0, 2), x3_test.permute(1, 0, 2), x4_test.permute(1, 0, 2), x5_test.permute(1, 0, 2), x6_test.permute(1, 0, 2)).squeeze().numpy()
                        true_train = y_train.squeeze().numpy()
                        true_test = y_test.squeeze().numpy()

                    # ==== Cálculo do erro de teste ====
                    final_loss = criterion(torch.tensor(pred_test), torch.tensor(true_test)).item()
                    test_loss_list.append(final_loss)
                    rmse = np.sqrt(final_loss)
                    rmse_list.append(rmse)
                    r2 = r2_score(true_test, pred_test)
                    r2_list.append(r2)
                    mae = mean_absolute_error(true_test, pred_test)
                    mae_list.append(mae)

                min_rmse = min(rmse_list)
                min_rmse_epoch = rmse_list.index(min_rmse)
                min_mse = test_loss_list[min_rmse_epoch]
                min_r2 = r2_list[min_rmse_epoch]
                min_mae = mae_list[min_rmse_epoch]

                metricas_comparacao.append({
                    'microrregiao': micro_i,
                    'modelo': nome_modelo,
                    'arquitetura_rede': '6 LSTMs',
                    'variaveis': var_total,
                    'RMSE': f"{min_rmse:.4f}",
                    'MSE': f"{min_mse:.4f}",
                    'R2': f"{min_r2:.4f}",
                    'MAE': f"{min_mae:.4f}",
                    'epoch': min_rmse_epoch,
                    'n_layers': NUM_LAYERS,
                    'hidden_size': HIDDEN_SIZE,
                    'seq_len': SEQ_LEN
                })
                print(f"\nMétricas: {metricas_comparacao}")

# COMMAND ----------

# Variáveis de acesso WB

for HIDDEN_SIZE in RANGE_HIDDEN_SIZE:
    for SEQ_LEN in RANGE_SEQ_LEN:
        for NUM_LAYERS in RANGE_NUM_LAYERS:
            for micro_i in data['NOME_MICRORREGIAO'].unique():

                torch.manual_seed(numero_seed)
                np.random.seed(numero_seed) 

                loss_list = []
                test_loss_list = []

                mse_list = []
                rmse_list = []  
                r2_list = []
                mae_list = [] 

                data_micro = data[data['NOME_MICRORREGIAO'] == micro_i]
                
                var_exogenicas = ['NUMERO_ACESSO']
                var_algo = ['NUMERO_INTERNACAO']
                var_total = var_algo + var_exogenicas

                # ==== Dados ====
                x1_seq = data_micro['NUMERO_INTERNACAO'].values.astype(np.float32)
                x2_seq = data_micro[var_exogenicas[0]].values.astype(np.float32)

                scaler_x1 = MinMaxScaler()
                scaler_x2 = MinMaxScaler()
                x1_scaled = scaler_x1.fit_transform(x1_seq.reshape(-1, 1))
                x1_scaled = x1_scaled.ravel() # Voltar para o shape original
                x2_scaled = scaler_x2.fit_transform(x2_seq.reshape(-1, 1))
                x2_scaled = x2_scaled.ravel()

                # ==== Função para criar janelas com delay na internação ====
                def create_sequences_duplas(var1, var2, target, seq_len, output_size, delay):
                    x1s, x2s, ys = [], [], []
                    for i in range(len(target) - seq_len - output_size + 1):
                        # --- Internações com delay ---
                        past_intern = var1[i:i + seq_len - delay]  # até t-delay
                        intern_padded = np.pad(past_intern, (delay, 0), constant_values=0)

                        # --- Exógenas sem delay ---
                        x2 = var2[i:i + seq_len]

                        # --- Target continua normal ---
                        y = target[i + seq_len:i + seq_len + output_size]

                        # --- Armazena ---
                        x1s.append(intern_padded)
                        x2s.append(x2)
                        ys.append(y)

                    return (
                        torch.tensor(x1s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(x2s).unsqueeze(-1).float(),  # [N, SEQ_LEN, 1]
                        torch.tensor(ys).float()                  # [N, OUTPUT_SIZE]
                    )


                # ==== Separação treino/teste ====
                train_size = int(len(data_micro) * 0.8)

                x1_train, x2_train, y_train = create_sequences_duplas(
                    x1_scaled[:train_size],
                    x2_scaled[:train_size],
                    x1_scaled[:train_size],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                x1_test, x2_test, y_test = create_sequences_duplas(
                    x1_scaled[train_size - SEQ_LEN:],
                    x2_scaled[train_size - SEQ_LEN:],
                    x1_scaled[train_size - SEQ_LEN:],
                    SEQ_LEN,
                    output_size=OUTPUT_SIZE,
                    delay=DELAY_SIZE
                )

                # ==== Modelo com duas LSTMs ====
                class MultLSTM(nn.Module):
                    def __init__(self, input_size, hidden_size, num_layers, output_size):
                        super(MultLSTM, self).__init__()
                        self.lstm1 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.lstm2 = nn.LSTM(input_size, hidden_size, num_layers)
                        self.fc = nn.Linear(hidden_size * 2, output_size)  # concatenar as duas saídas

                    def forward(self, x1, x2):
                        out1, _ = self.lstm1(x1)  # shape: (seq_len, batch, hidden)
                        out2, _ = self.lstm2(x2)
                        last_out1 = out1[-1]  # shape: (batch, hidden)
                        last_out2 = out2[-1]
                        combined = torch.cat((last_out1, last_out2), dim=1)
                        output = self.fc(combined)
                        return output

                model = MultLSTM(input_size=1, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=LR)

                # ==== Treinamento ====
                for epoch in range(EPOCHS):
                    model.train()
                    optimizer.zero_grad()

                    inp1 = x1_train.permute(1, 0, 2)  # [seq_len, batch, 1]
                    inp2 = x2_train.permute(1, 0, 2)
                    output = model(inp1, inp2)
                    loss = criterion(output, y_train)

                    loss.backward()
                    optimizer.step()

                    # ==== Avaliação ====
                    model.eval()
                    with torch.no_grad():
                        pred_train = model(x1_train.permute(1, 0, 2), x2_train.permute(1, 0, 2)).squeeze().numpy()
                        pred_test = model(x1_test.permute(1, 0, 2), x2_test.permute(1, 0, 2)).squeeze().numpy()
                        true_train = y_train.squeeze().numpy()
                        true_test = y_test.squeeze().numpy()

                    # ==== Cálculo do erro de teste ====
                    final_loss = criterion(torch.tensor(pred_test), torch.tensor(true_test)).item()
                    test_loss_list.append(final_loss)
                    rmse = np.sqrt(final_loss)
                    rmse_list.append(rmse)
                    r2 = r2_score(true_test, pred_test)
                    r2_list.append(r2)
                    mae = mean_absolute_error(true_test, pred_test)
                    mae_list.append(mae)

                min_rmse = min(rmse_list)
                min_rmse_epoch = rmse_list.index(min_rmse)
                min_mse = test_loss_list[min_rmse_epoch]
                min_r2 = r2_list[min_rmse_epoch]
                min_mae = mae_list[min_rmse_epoch]

                metricas_comparacao.append({
                    'microrregiao': micro_i,
                    'modelo': nome_modelo,
                    'arquitetura_rede': '2 LSTMs',
                    'variaveis': var_total,
                    'RMSE': f"{min_rmse:.4f}",
                    'MSE': f"{min_mse:.4f}",
                    'R2': f"{min_r2:.4f}",
                    'MAE': f"{min_mae:.4f}",
                    'epoch': min_rmse_epoch,
                    'n_layers': NUM_LAYERS,
                    'hidden_size': HIDDEN_SIZE,
                    'seq_len': SEQ_LEN
                })
                print(f"\nMétricas: {metricas_comparacao}")

# COMMAND ----------

# Salvando resultados
try:
    df_metricas_final = pd.DataFrame(metricas_comparacao)

    df_metricas_final.sort_values(by='microrregiao', axis=0, inplace=True)

    pasta_resultado_v7 = "./Modelo Séries Temporais Clima e Saúde WB/Seleção de variáveis - Resultados"
    os.makedirs(pasta_resultado_v7, exist_ok=True)

    caminho_final = os.path.join(pasta_resultado_v7, f"metricas_comparacao_delay_seed{numero_seed}.xlsx")
    df_metricas_final.to_excel(caminho_final, index=False)

    print(f"✔️ Métricas salvas com sucesso em: {caminho_final}")
    print(f"🔢 Total de modelos salvos: {df_metricas_final.shape[0]}")

except Exception as e:
    print(e)
    print("❌ Erro ao salvar métricas finais.")

# COMMAND ----------

display(df_metricas_final[['microrregiao', 'arquitetura_rede', 'RMSE']].groupby(['microrregiao', 'arquitetura_rede']).min().reset_index())

# COMMAND ----------

df_metricas_final[['microrregiao', 'arquitetura_rede', 'RMSE']].groupby(['microrregiao', 'arquitetura_rede']).min()

# COMMAND ----------

df_metricas_final['RMSE'] = df_metricas_final['RMSE'].astype(float)
melhores_cada_tipo = df_metricas_final.loc[
    df_metricas_final.groupby(['microrregiao', 'arquitetura_rede'])['RMSE'].idxmin()
]
display(melhores_cada_tipo[['microrregiao', 'arquitetura_rede', 'variaveis', 'RMSE', 'epoch', 'n_layers', 'hidden_size', 'seq_len']])
