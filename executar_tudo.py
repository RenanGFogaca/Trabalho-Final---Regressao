"""

Renan Gabriel Fogaça 21/11/2026


Executa o pipeline completo na ordem correta e para no primeiro erro.

Uso:
    python executar_tudo.py                    Processamento -> EDA -> Graf_Tabela -> Modelagem -> Diagnostico -> avaliacao -> info_sessao
    python executar_tudo.py --converter        roda antes o Conversao_CSV.py (exige os CSVs do DETRAN-SP em Dados/)
    python executar_tudo.py --atualizar-ibge   repassa a opção ao Processamento.py (nova consulta às APIs do IBGE)
"""
import os
import sys
import time
import argparse
import subprocess

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
ETAPAS = ['Processamento.py', 'EDA.py', 'Graf_Tabela.py', 'Modelagem.py', 'Diagnostico.py', 'avaliacao.py',
          'info_sessao.py']   # o último grava Tabelas/sessao.txt (versões do Python e dos pacotes)

parser = argparse.ArgumentParser(description="Executa todos os scripts do trabalho na ordem correta.")
parser.add_argument('--converter', action='store_true', help="converte antes os CSVs do DETRAN-SP para parquet")
parser.add_argument('--atualizar-ibge', action='store_true', help="força nova consulta às APIs do IBGE")
args = parser.parse_args()

etapas = (['Conversao_CSV.py'] if args.converter else []) + ETAPAS
ambiente = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}   # acentos no terminal e em logs no Windows
sys.stdout.reconfigure(encoding='utf-8')

inicio_total = time.time()
for script in etapas:
    comando = [sys.executable, script]
    if script == 'Processamento.py' and args.atualizar_ibge:
        comando.append('--atualizar-ibge')
    print(f"\n{'=' * 70}\n>>> {script}\n{'=' * 70}", flush=True)
    inicio = time.time()
    resultado = subprocess.run(comando, cwd=PASTA_BASE, env=ambiente)
    if resultado.returncode != 0:
        print(f"\nErro em {script} (código {resultado.returncode}). Execução interrompida.")
        sys.exit(resultado.returncode)
    print(f"<<< {script} concluído em {time.time() - inicio:.0f} s", flush=True)

print(f"\nPipeline concluído em {(time.time() - inicio_total) / 60:.1f} min.")
