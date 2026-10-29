import os
import re
import unicodedata
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Criar pasta para salvar saídas do Overleaf
PASTA_OUTPUT = "D:/Users/Renan/Documents/Codigos/Img"
os.makedirs(PASTA_OUTPUT, exist_ok=True)

# Configuração estética para artigos científicos
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['figure.dpi'] = 300


# FUNÇÃO DE NORMALIZAÇÃO DE NOMES DE MUNICÍPIOS
def normalizar_nome(texto):
    """Remove acentos, pontuação, sufixos estaduais e padroniza grafias."""
    if not isinstance(texto, str):
        return ""
    texto = unicodedata.normalize('NFKD', texto).encode('ASCII', 'ignore').decode('ASCII')
    texto = texto.upper().strip()

    # Remover sufixos de estado como "- SP", "/SP", " - SP", " SP"
    texto = re.sub(r'[\s\-/]+SP$', '', texto).strip()

    # Remover pontuação e excesso de espaços
    texto = texto.replace("'", " ").replace("-", " ").replace(".", "")
    texto = " ".join(texto.split())

    substituicoes = {
        'SANTA BARBARA DO OESTE': 'SANTA BARBARA D OESTE',
        'SAO LUIS DO PARAITINGA': 'SAO LUIZ DO PARAITINGA',
        'BIRITIBA MIRIM': 'BIRITIBA MIRIM',
        'EMBU': 'EMBU DAS ARTES',
        'MOJI MIRIM': 'MOGI MIRIM',
        'MOJI GUACU': 'MOGI GUACU',
        'FLORINIA': 'FLORINEA',
        'SAQ PAULO': 'SAO PAULO',
        'APARECIDA DO OESTE': 'APARECIDA D OESTE',
        'BOM SUCESSO DO ITARARE': 'BOM SUCESSO DE ITARARE',
        'GUARANI DO OESTE': 'GUARANI D OESTE',
        'LUISIANIA': 'LUIZIANIA',
        'SANTO ANTONIO ARACANGUA': 'SANTO ANTONIO DO ARACANGUA'
    }
    return substituicoes.get(texto, texto)


# LEITURA E PRÉ-PROCESSAMENTO DA BASE DO DETRAN-SP
print("1/5 - Processando microdados do DETRAN-SP...")

caminho_base = "D:/Users/Renan/Documents/Codigos/Trabalho Final - Regressao/Dados"
df_1 = pd.read_parquet(f"{caminho_base}/multas_pagas.parquet")
df_2 = pd.read_parquet(f"{caminho_base}/multas_pagas(1).parquet")
df_3 = pd.read_parquet(f"{caminho_base}/multas_pagas(2).parquet")
df_4 = pd.read_parquet(f"{caminho_base}/multas_pagas(3).parquet")
df_5 = pd.read_parquet(f"{caminho_base}/multas_pagas(4).parquet")

df_detran = pd.concat([df_1, df_2, df_3, df_4, df_5], ignore_index=True)

# Padronizar nomes dos municípios
df_detran['MUNICIPIO_CLEAN'] = df_detran['MUNICIPIO'].apply(normalizar_nome)

# Limpeza de espaços em branco na coluna TIPO_VEICULO
df_detran['TIPO_VEICULO'] = df_detran['TIPO_VEICULO'].astype(str).str.strip().str.upper()

# Definição dos grupos conforme as categorias oficiais presentes na sua base
TIPOS_MOTO = [
    'MOTOCICLO', 
    'MOTONETA', 
    'CICLOMOTO', 
    'TRICICLO', 
    'SIDE CAR'
]

TIPOS_UTILITARIO_PESADO = [
    'UTILITARIO', 
    'CAMINHONET', 
    'CAMIONETA', 
    'CAMINHAO', 
    'C. TRATOR', 
    'ONIBUS', 
    'MICROONIB', 
    'TR. RODAS', 
    'REBOQUE', 
    'S. REBOQUE'
]

# Criação de flags binárias no nível individual
df_detran['FL_OUTRA_UF'] = (df_detran['UF_PLACA_VEICULO'].astype(str).str.strip().str.upper() != 'SP').astype(int)
df_detran['FL_MOTO']     = df_detran['TIPO_VEICULO'].isin(TIPOS_MOTO).astype(int)
df_detran['FL_UTILITARIO_PESADO'] = df_detran['TIPO_VEICULO'].isin(TIPOS_UTILITARIO_PESADO).astype(int)

# Validação no terminal para conferência
print("\n--- Validação das Categorias Encontradas ---")
print(f"Total de registros analisados: {len(df_detran):,}")
print(f"Multas em Motos/Ciclomotores (FL_MOTO = 1): {df_detran['FL_MOTO'].sum():,} ({df_detran['FL_MOTO'].mean()*100:.2f}%)")
print(f"Multas em Utilitários/Pesados (FL_UTILITARIO_PESADO = 1): {df_detran['FL_UTILITARIO_PESADO'].sum():,} ({df_detran['FL_UTILITARIO_PESADO'].mean()*100:.2f}%)")
print(f"Multas com placas de outra UF: {df_detran['FL_OUTRA_UF'].sum():,} ({df_detran['FL_OUTRA_UF'].mean()*100:.2f}%)\n")

# Agregação por Município x Mês x Ano (Unidade Amostral do GLM)
df_agregado = df_detran.groupby(['MUNICIPIO_CLEAN', 'ANO', 'MES']).agg(
    TOTAL_MULTAS=('CODIGO_INFRACAO', 'count'),          # Y (Variável Dependente)
    PROP_OUTRA_UF=('FL_OUTRA_UF', 'mean'),             # Covariável X1
    PROP_MOTOS=('FL_MOTO', 'mean'),                    # Covariável X2
    PROP_UTILITARIOS=('FL_UTILITARIO_PESADO', 'mean')  # Covariável X3
).reset_index()

print(f"   -> Registros agregados (município/período): {len(df_agregado)}")


# INTEGRAÇÃO COM A API DO IBGE (POPULAÇÃO CENSO 2022 + MESORREGIÕES)
print("2/5 - Baixando dados populacionais e territoriais da API do IBGE...")

# A) Consulta da População (Censo 2022)
url_pop = "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93?localidades=N6[N3[35]]"
res_pop = requests.get(url_pop).json()

dados_pop = []
for item in res_pop[0]['resultados'][0]['series']:
    nome_bruto = item['localidade']['nome']
    pop = list(item['serie'].values())[0]
    dados_pop.append({
        'MUNICIPIO_CLEAN': normalizar_nome(nome_bruto),
        'POPULACAO': int(pop) if pop is not None else np.nan
    })
df_pop = pd.DataFrame(dados_pop)

# B) Consulta das Mesorregiões de SP
url_reg = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/35/municipios"
res_reg = requests.get(url_reg).json()

dados_reg = []
for item in res_reg:
    dados_reg.append({
        'MUNICIPIO_CLEAN': normalizar_nome(item['nome']),
        'MESORREGIAO': normalizar_nome(item['microrregiao']['mesorregiao']['nome'])
    })
df_reg = pd.DataFrame(dados_reg)

# Unificar dados do IBGE
df_ibge = pd.merge(df_pop, df_reg, on='MUNICIPIO_CLEAN', how='left').drop_duplicates(subset=['MUNICIPIO_CLEAN'])


# MERGE FINAL E CRIAÇÃO DAS VARIÁVEIS ESTRUTURAIS
print("3/5 - Realizando o cruzamento final (DETRAN + IBGE)...")
df_final = pd.merge(df_agregado, df_ibge, on='MUNICIPIO_CLEAN', how='inner')

# Cálculo do Offset e da Taxa Padronizada
df_final['LOG_POP'] = np.log(df_final['POPULACAO'])
df_final['TAXA_MULTAS_10K'] = (df_final['TOTAL_MULTAS'] / df_final['POPULACAO']) * 10000

# Tipagem adequada
df_final['MES'] = df_final['MES'].astype(str)
df_final['ANO'] = df_final['ANO'].astype(str)
df_final['MESORREGIAO'] = df_final['MESORREGIAO'].fillna('OUTROS').astype(str)

print(f"   -> Base final 'df_final' consolidada com {len(df_final)} observações e {df_final['MUNICIPIO_CLEAN'].nunique()} municípios.")

# Exportar DataFrames para CSV
df_detran.to_parquet(f"{caminho_base}/df_detran.parquet", index=False, compression="zstd")
df_final.to_parquet(f"{caminho_base}/df_final.parquet", index=False, compression="zstd")
print("Processamento concluído com sucesso!")