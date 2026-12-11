"""
Registro da sessão computacional (exigido na entrega final: versões do Python e dos pacotes).

Grava Tabelas/sessao.txt com a data da execução, o sistema operacional, a versão do Python e as versões dos pacotes
importados pelos scripts do trabalho. É chamado por executar_tudo.py ao final do pipeline, mas pode ser rodado
sozinho:  python info_sessao.py
"""
import os
import sys
import platform
import datetime
from importlib import metadata

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
PASTA_TABELAS = os.path.join(PASTA_BASE, "Tabelas")
os.makedirs(PASTA_TABELAS, exist_ok=True)

# Pacotes usados pelos scripts (import direto ou indireto)
PACOTES = ['numpy', 'pandas', 'scipy', 'statsmodels', 'patsy', 'matplotlib', 'seaborn', 'pyarrow', 'requests']


def versao(pacote):
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return "não instalado"


linhas = [
    "SESSÃO COMPUTACIONAL",
    f"Data da execução: {datetime.datetime.now():%Y-%m-%d %H:%M}",
    f"Sistema: {platform.system()} {platform.release()} ({platform.machine()})",
    f"Python: {sys.version.split()[0]} ({platform.python_implementation()})",
    "",
    "Pacotes:",
] + [f"  {p:<12} {versao(p)}" for p in PACOTES]

texto = "\n".join(linhas) + "\n"
with open(os.path.join(PASTA_TABELAS, "sessao.txt"), "w", encoding="utf-8") as f:
    f.write(texto)
print(texto)
