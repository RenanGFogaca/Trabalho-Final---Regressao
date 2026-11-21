"""
Renan Gabriel Fogaça 21/11/2026

Processamento da base de infrações lavradas do DETRAN-SP.

Agrega as multas por município x mês, calcula as covariáveis (proporções de multas em placas de outra UF,
utilitários/pesados e motocicletas) e integra a população do Censo 2022, a mesorregião e a microrregião (APIs do
IBGE).

Saídas:
    Dados/df_detran.parquet           base bruta padronizada (uma linha por combinação município x infração x ...)
    Dados/df_final.parquet            município-meses com ao menos uma multa (base dos modelos, Y >= 1)
    Dados/df_painel_completo.parquet  grade completa municípios x 12 meses; Y = 0 e proporções NaN nas células
                                      sem registro
    Dados/ibge_municipios.parquet     cache da consulta ao IBGE (reutilizado nas execuções seguintes)
    Tabelas/celulas_ausentes.csv      município-meses sem nenhuma multa registrada
    Tabelas/resumo_dados.txt          resumo das células ausentes

Uso: python Processamento.py [--atualizar-ibge]
"""
import os
import glob
import argparse
import requests
import numpy as np
import pandas as pd

from comum import PASTA_DADOS, PASTA_TABELAS, normalizar_nome, registrar_notas


parser = argparse.ArgumentParser(description="Processa a base do DETRAN-SP e integra os dados do IBGE.")
parser.add_argument('--atualizar-ibge', action='store_true',
                    help="consulta as APIs do IBGE mesmo que o cache Dados/ibge_municipios.parquet exista")
args = parser.parse_args()

N_MUNICIPIOS_SP = 645


# 1. LEITURA E PADRONIZAÇÃO DA BASE DO DETRAN-SP

arquivos_parquet = sorted(glob.glob(os.path.join(PASTA_DADOS, "multas_lavradas*.parquet")))
if not arquivos_parquet:
    raise FileNotFoundError(
        f"Nenhum arquivo multas_lavradas*.parquet encontrado em {PASTA_DADOS}. "
        "Rode Conversao_CSV.py para gerá-los a partir dos CSVs do DETRAN-SP."
    )

# Cada linha é uma combinação município x infração x UF da placa x veículo x mês; QTDE traz o número de multas
df_detran = pd.concat([pd.read_parquet(a) for a in arquivos_parquet], ignore_index=True)
df_detran = df_detran.rename(columns={'NOME_MUNICIPIO': 'MUNICIPIO'})
df_detran['MUNICIPIO_CLEAN'] = df_detran['MUNICIPIO'].apply(normalizar_nome)
df_detran['TIPO_VEICULO'] = df_detran['TIPO_VEICULO'].astype(str).str.strip().str.upper()

# Grupos de veículos conforme as categorias presentes na base
TIPOS_MOTO = ['MOTOCICLO', 'MOTONETA', 'CICLOMOTO', 'TRICICLO', 'SIDE CAR']
TIPOS_UTILITARIO_PESADO = [
    'UTILITARIO', 'CAMINHONET', 'CAMIONETA', 'CAMINHAO', 'C. TRATOR',
    'ONIBUS', 'MICROONIB', 'TR. RODAS', 'REBOQUE', 'S. REBOQUE',
]

# Indicadoras no nível de cada linha da base bruta
df_detran['FL_OUTRA_UF'] = (df_detran['UF_PLACA_VEICULO'].astype(str).str.strip().str.upper() != 'SP').astype(int)
df_detran['FL_MOTO'] = df_detran['TIPO_VEICULO'].isin(TIPOS_MOTO).astype(int)
df_detran['FL_UTILITARIO_PESADO'] = df_detran['TIPO_VEICULO'].isin(TIPOS_UTILITARIO_PESADO).astype(int)

# Conferência no terminal (contagens ponderadas por QTDE)
total_multas = df_detran['QTDE'].sum()


def n_multas(flag):
    return (df_detran[flag] * df_detran['QTDE']).sum()


print("\n--- Validação das categorias encontradas ---")
print(f"Linhas lidas: {len(df_detran):,} | Total de multas (soma de QTDE): {total_multas:,}")
print(f"Multas em motos/ciclomotores: {n_multas('FL_MOTO'):,} ({n_multas('FL_MOTO') / total_multas * 100:.2f}%)")
print(f"Multas em utilitários/pesados: {n_multas('FL_UTILITARIO_PESADO'):,} "
      f"({n_multas('FL_UTILITARIO_PESADO') / total_multas * 100:.2f}%)")
print(f"Multas em placas de outra UF: {n_multas('FL_OUTRA_UF'):,} ({n_multas('FL_OUTRA_UF') / total_multas * 100:.2f}%)\n")


# 2. AGREGAÇÃO POR MUNICÍPIO x MÊS (UNIDADE AMOSTRAL DO MLG)

df_ponderado = df_detran.assign(
    Q_OUTRA_UF=df_detran['FL_OUTRA_UF'] * df_detran['QTDE'],
    Q_MOTOS=df_detran['FL_MOTO'] * df_detran['QTDE'],
    Q_UTILITARIOS=df_detran['FL_UTILITARIO_PESADO'] * df_detran['QTDE'],
)
df_agregado = df_ponderado.groupby(['MUNICIPIO_CLEAN', 'ANO', 'MES']).agg(
    TOTAL_MULTAS=('QTDE', 'sum'),               # Y (variável resposta)
    Q_OUTRA_UF=('Q_OUTRA_UF', 'sum'),
    Q_MOTOS=('Q_MOTOS', 'sum'),
    Q_UTILITARIOS=('Q_UTILITARIOS', 'sum'),
).reset_index()

# Proporções das multas do município-mês (definidas apenas quando há ao menos uma multa)
df_agregado['PROP_OUTRA_UF'] = df_agregado['Q_OUTRA_UF'] / df_agregado['TOTAL_MULTAS']
df_agregado['PROP_MOTOS'] = df_agregado['Q_MOTOS'] / df_agregado['TOTAL_MULTAS']
df_agregado['PROP_UTILITARIOS'] = df_agregado['Q_UTILITARIOS'] / df_agregado['TOTAL_MULTAS']
df_agregado = df_agregado.drop(columns=['Q_OUTRA_UF', 'Q_MOTOS', 'Q_UTILITARIOS'])

print(f"   -> Registros agregados (município/período): {len(df_agregado)}")


# 3. POPULAÇÃO (CENSO 2022) E MESORREGIÕES (IBGE), COM CACHE LOCAL

URL_POPULACAO = "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93?localidades=N6[N3[35]]"
URL_MUNICIPIOS = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/35/municipios"
CAMINHO_IBGE = os.path.join(PASTA_DADOS, "ibge_municipios.parquet")


def consultar_ibge():
    """População do Censo 2022 e mesorregião de cada município de SP, pelas APIs do IBGE."""
    resposta_pop = requests.get(URL_POPULACAO, timeout=120)
    resposta_pop.raise_for_status()
    df_pop = pd.DataFrame([
        {
            'MUNICIPIO_CLEAN': normalizar_nome(item['localidade']['nome']),
            'NOME_IBGE': item['localidade']['nome'],
            'POPULACAO': int(pop) if (pop := list(item['serie'].values())[0]) is not None else np.nan,
        }
        for item in resposta_pop.json()[0]['resultados'][0]['series']
    ])

    resposta_reg = requests.get(URL_MUNICIPIOS, timeout=120)
    resposta_reg.raise_for_status()
    df_reg = pd.DataFrame([
        {
            'MUNICIPIO_CLEAN': normalizar_nome(item['nome']),
            'MESORREGIAO': normalizar_nome(item['microrregiao']['mesorregiao']['nome']),
            'MICRORREGIAO': normalizar_nome(item['microrregiao']['nome']),
        }
        for item in resposta_reg.json()
    ])
    return pd.merge(df_pop, df_reg, on='MUNICIPIO_CLEAN', how='left').drop_duplicates(subset=['MUNICIPIO_CLEAN'])


COLUNAS_IBGE = ['MUNICIPIO_CLEAN', 'POPULACAO', 'MESORREGIAO', 'MICRORREGIAO']

# O cache é refeito se faltar alguma coluna (versões antigas não guardavam a microrregião)
cache_valido = os.path.exists(CAMINHO_IBGE) and set(COLUNAS_IBGE) <= set(pd.read_parquet(CAMINHO_IBGE).columns)
if args.atualizar_ibge or not cache_valido:
    print("   -> Consultando as APIs do IBGE...")
    df_ibge = consultar_ibge()
    df_ibge.to_parquet(CAMINHO_IBGE, index=False, compression="zstd")
    print(f"   -> Cache salvo em {CAMINHO_IBGE}")
else:
    df_ibge = pd.read_parquet(CAMINHO_IBGE)
    print(f"   -> Dados do IBGE lidos do cache {CAMINHO_IBGE} (use --atualizar-ibge para consultar de novo)")


# 4. MERGE FINAL E VARIÁVEIS ESTRUTURAIS

nomes_detran = set(df_agregado['MUNICIPIO_CLEAN'])
nomes_ibge = set(df_ibge['MUNICIPIO_CLEAN'])
sem_ibge = sorted(nomes_detran - nomes_ibge)
sem_detran = sorted(nomes_ibge - nomes_detran)
if sem_ibge:
    print(f"   -> Nomes do DETRAN sem correspondência no IBGE (descartados): {sem_ibge}")
if sem_detran:
    print(f"   -> Municípios do IBGE sem nenhum registro no DETRAN: {sem_detran}")

df_final = pd.merge(df_agregado, df_ibge[COLUNAS_IBGE], on='MUNICIPIO_CLEAN', how='inner')

# Offset e taxa padronizada
df_final['LOG_POP'] = np.log(df_final['POPULACAO'])
df_final['TAXA_MULTAS_10K'] = (df_final['TOTAL_MULTAS'] / df_final['POPULACAO']) * 10000

# Tipagem
df_final['MES'] = df_final['MES'].astype(str)
df_final['ANO'] = df_final['ANO'].astype(str)
df_final['MESORREGIAO'] = df_final['MESORREGIAO'].fillna('OUTROS').astype(str)
df_final['MICRORREGIAO'] = df_final['MICRORREGIAO'].fillna('OUTROS').astype(str)

n_municipios = df_final['MUNICIPIO_CLEAN'].nunique()
assert n_municipios == N_MUNICIPIOS_SP, f"Esperados {N_MUNICIPIOS_SP} municípios após o merge, obtidos {n_municipios}."
print(f"   -> Base final 'df_final' com {len(df_final)} observações e {n_municipios} municípios.")


# 5. PAINEL COMPLETO: MUNICÍPIOS DO IBGE x 12 PERÍODOS
# Os município-meses ausentes na base do DETRAN são meses sem nenhuma multa registrada (Y = 0). Neles as
# proporções seriam 0/0 e ficam NaN. O modelo principal continua condicional a Y >= 1 (df_final).

periodos = df_final[['ANO', 'MES']].drop_duplicates()
grade = df_ibge[COLUNAS_IBGE].merge(periodos, how='cross')
colunas_resposta = ['MUNICIPIO_CLEAN', 'ANO', 'MES', 'TOTAL_MULTAS', 'PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS']
painel = grade.merge(df_final[colunas_resposta], on=['MUNICIPIO_CLEAN', 'ANO', 'MES'], how='left')
painel['AUSENTE'] = painel['TOTAL_MULTAS'].isna()
painel['TOTAL_MULTAS'] = painel['TOTAL_MULTAS'].fillna(0).astype('int64')
painel['LOG_POP'] = np.log(painel['POPULACAO'])
painel['TAXA_MULTAS_10K'] = painel['TOTAL_MULTAS'] / painel['POPULACAO'] * 10000
painel['MESORREGIAO'] = painel['MESORREGIAO'].fillna('OUTROS').astype(str)
painel['MICRORREGIAO'] = painel['MICRORREGIAO'].fillna('OUTROS').astype(str)
painel['PERIODO'] = painel['ANO'] + "-" + painel['MES'].str.zfill(2)
painel = painel.sort_values(['MUNICIPIO_CLEAN', 'PERIODO']).reset_index(drop=True)

assert painel['MUNICIPIO_CLEAN'].nunique() == N_MUNICIPIOS_SP
assert (~painel['AUSENTE']).sum() == len(df_final), "Toda observação de df_final deve estar no painel completo."

ausentes = painel[painel['AUSENTE']]
n_celulas = len(painel)
print(f"   -> Painel completo: {n_celulas} células ({painel['MUNICIPIO_CLEAN'].nunique()} municípios x "
      f"{len(periodos)} meses), {len(ausentes)} sem registro")


# 6. EXPORTAÇÃO

df_detran.to_parquet(os.path.join(PASTA_DADOS, "df_detran.parquet"), index=False, compression="zstd")
df_final.to_parquet(os.path.join(PASTA_DADOS, "df_final.parquet"), index=False, compression="zstd")
painel.to_parquet(os.path.join(PASTA_DADOS, "df_painel_completo.parquet"), index=False, compression="zstd")

ausentes[['MUNICIPIO_CLEAN', 'MESORREGIAO', 'PERIODO', 'POPULACAO']].to_csv(
    os.path.join(PASTA_TABELAS, "celulas_ausentes.csv"), index=False
)

pop_municipio = painel.drop_duplicates('MUNICIPIO_CLEAN').set_index('MUNICIPIO_CLEAN')['POPULACAO']
afetados = ausentes['MUNICIPIO_CLEAN'].unique()
meses_ausentes = ausentes.groupby('MUNICIPIO_CLEAN').size()
with open(os.path.join(PASTA_TABELAS, "resumo_dados.txt"), "w", encoding="utf-8") as f:
    f.write("CÉLULAS AUSENTES (município-meses sem nenhuma multa registrada no DETRAN-SP)\n\n")
    f.write(f"Grade completa: {N_MUNICIPIOS_SP} municípios x {len(periodos)} meses = {n_celulas} células\n")
    f.write(f"Células com registro (df_final, Y >= 1): {len(df_final)}\n")
    f.write(f"Células ausentes (Y = 0): {len(ausentes)} ({len(ausentes) / n_celulas:.2%})\n")
    f.write(f"Municípios com ao menos um mês ausente: {len(afetados)}\n\n")
    f.write("Meses ausentes por município afetado:\n")
    f.write(meses_ausentes.value_counts().sort_index().rename_axis('meses ausentes').rename('municípios').to_string())
    f.write("\n\nCélulas ausentes por período:\n")
    f.write(ausentes.groupby('PERIODO').size().rename('células').to_string())
    f.write("\n\nPopulação (Censo 2022) dos municípios afetados x todos os municípios:\n")
    f.write(pd.DataFrame({
        'afetados': pop_municipio[afetados].describe(),
        'todos': pop_municipio.describe(),
    }).round(0).to_string())
    f.write("\n\nO modelo principal é condicional a Y >= 1 (df_final). O painel completo, com Y = 0 nas células\n"
            "ausentes, está em Dados/df_painel_completo.parquet.\n")

registrar_notas("Processamento.py", f"""
Unidade amostral: município x mês (nov/2025 a out/2026), com Y = total de multas lavradas (soma de QTDE na base
de infrações lavradas do DETRAN-SP). As covariáveis são proporções das multas do próprio município-mês: placas de
outra UF, utilitários/pesados e motocicletas. Exposição: população residente do Censo 2022 (IBGE), fixa no tempo.
A base de modelagem contém apenas os {len(df_final)} município-meses com ao menos uma multa; os {len(ausentes)}
município-meses sem registro ({len(afetados)} municípios, quase todos pequenos) não têm as proporções definidas
(0/0), de modo que os modelos são condicionais a Y >= 1. O painel completo com Y = 0 nessas células está em
Dados/df_painel_completo.parquet e a sensibilidade ao truncamento em zero é avaliada em Modelagem.py.
""")

print("Processamento concluído com sucesso!")
