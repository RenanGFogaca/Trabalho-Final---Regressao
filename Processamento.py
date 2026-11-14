import os
import re
import glob
import unicodedata
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Caminhos relativos à pasta do script (funciona em qualquer máquina que clonar o repositório)
PASTA_BASE = os.path.dirname(os.path.abspath(__file__))

# Criar pasta para salvar saídas do Overleaf
PASTA_OUTPUT = os.path.join(PASTA_BASE, "Imagens")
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


caminho_base = os.path.join(PASTA_BASE, "Dados")

# LEITURA E PRÉ-PROCESSAMENTO DA BASE DO DETRAN-SP
arquivos_parquet = sorted(glob.glob(os.path.join(caminho_base, "multas_lavradas*.parquet")))
if not arquivos_parquet:
    raise FileNotFoundError(
        f"Nenhum arquivo multas_lavradas*.parquet encontrado em {caminho_base}. "
        "Rode Conversao_CSV.py para gerá-los a partir dos CSVs do DETRAN-SP."
    )

# Cada linha é uma combinação município x infração x UF da placa x veículo x mês, e a coluna QTDE traz o número de multas daquela combinação.
df_detran = pd.concat([pd.read_parquet(a) for a in arquivos_parquet], ignore_index=True)
df_detran = df_detran.rename(columns={'NOME_MUNICIPIO': 'MUNICIPIO'})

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

# Validação no terminal para conferência (contagens ponderadas por QTDE)
total_multas = df_detran['QTDE'].sum()

def n_multas(flag):
    return (df_detran[flag] * df_detran['QTDE']).sum()

print("\n--- Validação das Categorias Encontradas ---")
print(f"Linhas lidas: {len(df_detran):,} | Total de multas (soma de QTDE): {total_multas:,}")
print(f"Multas em Motos/Ciclomotores (FL_MOTO = 1): {n_multas('FL_MOTO'):,} ({n_multas('FL_MOTO')/total_multas*100:.2f}%)")
print(f"Multas em Utilitários/Pesados (FL_UTILITARIO_PESADO = 1): {n_multas('FL_UTILITARIO_PESADO'):,} ({n_multas('FL_UTILITARIO_PESADO')/total_multas*100:.2f}%)")
print(f"Multas com placas de outra UF: {n_multas('FL_OUTRA_UF'):,} ({n_multas('FL_OUTRA_UF')/total_multas*100:.2f}%)\n")

# Agregação por Município x Mês x Ano (Unidade Amostral do GLM)
df_ponderado = df_detran.assign(
    Q_OUTRA_UF=df_detran['FL_OUTRA_UF'] * df_detran['QTDE'],
    Q_MOTOS=df_detran['FL_MOTO'] * df_detran['QTDE'],
    Q_UTILITARIOS=df_detran['FL_UTILITARIO_PESADO'] * df_detran['QTDE'],
)
df_agregado = df_ponderado.groupby(['MUNICIPIO_CLEAN', 'ANO', 'MES']).agg(
    TOTAL_MULTAS=('QTDE', 'sum'),               # Y (Variável Dependente)
    Q_OUTRA_UF=('Q_OUTRA_UF', 'sum'),
    Q_MOTOS=('Q_MOTOS', 'sum'),
    Q_UTILITARIOS=('Q_UTILITARIOS', 'sum'),
).reset_index()

df_agregado['PROP_OUTRA_UF'] = df_agregado['Q_OUTRA_UF'] / df_agregado['TOTAL_MULTAS']          # Covariável X1
df_agregado['PROP_MOTOS'] = df_agregado['Q_MOTOS'] / df_agregado['TOTAL_MULTAS']                # Covariável X2
df_agregado['PROP_UTILITARIOS'] = df_agregado['Q_UTILITARIOS'] / df_agregado['TOTAL_MULTAS']    # Covariável X3
df_agregado = df_agregado.drop(columns=['Q_OUTRA_UF', 'Q_MOTOS', 'Q_UTILITARIOS'])

print(f"   -> Registros agregados (município/período): {len(df_agregado)}")


# INTEGRAÇÃO COM A API DO IBGE (POPULAÇÃO CENSO 2022 + MESORREGIÕES)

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