"""
Renan Gabriel Fogaça 21/11/2026

Conversão dos CSVs de multas lavradas (DETRAN-SP) para parquet.

Os CSVs originais não são versionados no GitHub (ver .gitignore); apenas os
parquets gerados aqui são. Rode este script somente quando baixar novos CSVs
do portal do DETRAN-SP e salvá-los em Dados/ como multas_lavradas*.csv.

Para reproduzir a análise a partir do repositório, basta rodar
Processamento.py, que lê os parquets já versionados.
"""
import os
import glob
import pandas as pd

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS = os.path.join(PASTA_BASE, "Dados")

# Tipos fixos para que todos os parquets tenham o mesmo schema
TIPOS_COLUNAS = {
    'ID_MUNICIPIO': 'int64',
    'QTDE': 'int64',
    'MES': 'int64',
    'ANO': 'int64',
    'CODIGO_INFRACAO': 'string',
}


arquivos_csv = sorted(glob.glob(os.path.join(PASTA_DADOS, "multas_lavradas*.csv")))
if not arquivos_csv:
    raise FileNotFoundError(f"Nenhum arquivo multas_lavradas*.csv encontrado em {PASTA_DADOS}")

for arq_csv in arquivos_csv:
    arq_parquet = os.path.splitext(arq_csv)[0] + ".parquet"
    pd.read_csv(arq_csv, dtype=TIPOS_COLUNAS).to_parquet(arq_parquet, index=False, compression="zstd")
    print(f"   {os.path.basename(arq_csv)} -> {os.path.basename(arq_parquet)}")

print(f"   -> {len(arquivos_csv)} arquivos convertidos")
