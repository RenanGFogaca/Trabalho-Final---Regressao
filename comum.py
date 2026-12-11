"""
Renan Gabriel Fogaça 21/11/2026


Configurações e funções compartilhadas pelos scripts do trabalho.

Reúne os caminhos do projeto, o estilo e a paleta dos gráficos, os rótulos das variáveis e a exportação
das tabelas LaTeX no padrão do texto em português (vírgula decimal, ponto de milhar).
"""
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# CAMINHOS (relativos à pasta do projeto: funcionam em qualquer máquina que clonar o repositório)

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS = os.path.join(PASTA_BASE, "Dados")
PASTA_IMAGENS = os.path.join(PASTA_BASE, "Imagens")
PASTA_TABELAS = os.path.join(PASTA_BASE, "Tabelas")
os.makedirs(PASTA_IMAGENS, exist_ok=True)
os.makedirs(PASTA_TABELAS, exist_ok=True)

SEMENTE = 2026


# GRÁFICOS

def configurar_graficos():
    """Estilo comum a todas as figuras (artigo científico, impressão em 300 dpi)."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
        'figure.titlesize': 13, 'figure.dpi': 300,
    })


def salvar_figura(fig, nome):
    fig.savefig(os.path.join(PASTA_IMAGENS, nome), dpi=300)
    plt.close(fig)


# Paleta: uma cor fixa por modelo, a mesma em todas as figuras
COR_POISSON = '#2a78d6'      # Poisson
COR_QUASE = '#eb6834'        # quase-Poisson
COR_SEM = '#1baf7a'          # BN (NB2) com ligação log, sem termos de mês (modelo principal: splines + I(zero))
COR_CANONICA = '#eda100'     # BN com ligação canônica
COR_HARM = '#6250d6'         # NB2 + harmônicos
COR_MES = '#c2185b'          # NB2 + efeitos fixos de mês
COR_NB1 = '#008300'          # BN com variância linear (NB1)
COR_LINEAR = '#e34948'       # NB2 com as proporções lineares (versão anterior do modelo principal)# Gráficos descritivos: série principal e série de contraste
COR_PRINCIPAL = '#2a78d6'
COR_CONTRASTE = '#eb6834'
# Tinta e elementos de apoio
TINTA = '#0b0b0b'
TINTA_SECUNDARIA = '#52514e'
COR_FAIXA = '#e1e0d9'


# NOMES DE MUNICÍPIOS

def normalizar_nome(texto):
    """Remove acentos, pontuação e sufixos estaduais e padroniza grafias que diferem entre DETRAN e IBGE."""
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


CAPITAL = 'SAO PAULO'


# MESES E PERÍODOS

NOMES_MES = ['jan', 'fev', 'mar', 'abr', 'mai', 'jun', 'jul', 'ago', 'set', 'out', 'nov', 'dez']


def rotulo_periodo(periodo, curto=False):
    """'2025-11' -> 'nov/2025' (ou 'nov/25' com curto=True)."""
    ano, mes = str(periodo).split('-')
    return f"{NOMES_MES[int(mes) - 1]}/{ano[-2:] if curto else ano}"


def nome_mes(m):
    """Nome do mês mais próximo de m (1 a 12, contínuo)."""
    return NOMES_MES[(int(round(m)) - 1) % 12]


# RÓTULOS DAS VARIÁVEIS E DOS TERMOS DOS MODELOS

ROTULOS = {
    'Intercept': 'Intercepto ($\\beta_0$)',
    'PROP_OUTRA_UF': 'Prop. placas de outra UF: termo linear',
    'PROP_UTILITARIOS': 'Prop. utilitários/pesados: termo linear',
    'PROP_MOTOS': 'Prop. motocicletas: termo linear',
    'SEN_MES': '$\\sin(2\\pi m/12)$ ($d_1$)',
    'COS_MES': '$\\cos(2\\pi m/12)$ ($d_2$)',
    'LOG_POP': '$\\log(N_i)$',
    'ETA2': '$\\hat\\eta_i^2$',
    'C(MESORREGIAO)': 'Mesorregião (bloco)',
}
ROTULOS_CURTOS = {
    'PROP_OUTRA_UF': 'Prop. placas de outra UF',
    'PROP_UTILITARIOS': 'Prop. utilitários/pesados',
    'PROP_MOTOS': 'Prop. motocicletas',
    'TOTAL_MULTAS': 'Total de multas ($Y$)',
    'POPULACAO': 'População residente ($N$)',
    'TAXA_MULTAS_10K': 'Taxa por 10 mil hab.',
    'LOG_POP': '$\\log(N)$',
}
COVARIAVEIS = ['PROP_OUTRA_UF', 'PROP_UTILITARIOS', 'PROP_MOTOS']


def rotulo(termo):
    """Rótulo legível de um termo de fórmula do statsmodels/patsy."""
    if termo in ROTULOS:
        return ROTULOS[termo]
    # Termos derivados das proporções: <PROP>[_ANT][_ZERO | _NL1 | _NL2] (ver Modelagem.adiciona_termos_proporcoes)
    m = re.match(r"^(PROP_[A-Z_]+?)(_ANT)?(_ZERO|_NL(\d))?$", termo)
    if m and m.group(1) in ROTULOS_CURTOS:
        nome = ROTULOS_CURTOS[m.group(1)] + (" (mês anterior)" if m.group(2) else "")
        if m.group(3) == '_ZERO':
            return f"I({nome} = 0)"
        if m.group(4):
            return f"{nome}: termo não linear {m.group(4)}"
        return nome
    m = re.match(r"C\(MESORREGIAO\)\[T\.(.+)\]", termo)
    if m:
        return f"Meso.: {m.group(1)}"
    m = re.match(r"C\(MES_NUM.*\)\[T\.(\d+)\]", termo)
    if m:
        return f"Mês: {NOMES_MES[int(m.group(1)) - 1]}"
    return termo


# RESÍDUOS AGRUPADOS

def medias_por_bin(x, r, n_bins=20):
    """Média de r em bins de quantis de x, com IC 95% da média (empates em x podem fundir bins)."""
    bins = pd.qcut(x, n_bins, duplicates='drop')
    g = pd.DataFrame({'x': x, 'r': r}).groupby(bins, observed=True)
    out = g.agg(x=('x', 'mean'), media=('r', 'mean'), dp=('r', 'std'), n=('r', 'size'))
    out['ic'] = 1.96 * out['dp'] / np.sqrt(out['n'])
    return out


# FORMATAÇÃO DE NÚMEROS (padrão do texto em português)

def num(v, casas=2, milhar=True, matematico=False):
    """Vírgula decimal e ponto de milhar: 12345.678 -> '12.345,68'.

    Negativos recebem '$-$' (sinal de menos tipográfico). Com matematico=True, para uso dentro de $...$,
    a vírgula vira '{,}' (sem espaço extra no modo matemático) e o sinal é '-'.
    """
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return '--'
    v = float(v)
    texto = f"{abs(v):,.{casas}f}" if milhar else f"{abs(v):.{casas}f}"
    texto = texto.replace(',', 'X').replace('.', ',').replace('X', '.')
    if matematico:
        texto = texto.replace(',', '{,}')
    if v < 0 and round(abs(v), casas) != 0:
        texto = ('-' if matematico else '$-$') + texto
    return texto


def pct(v, casas=1):
    """Proporção como porcentagem: 0.953 -> '95,3\\%'."""
    return '--' if v is None or not np.isfinite(v) else f"{num(100 * v, casas)}\\%"


def formatar_p(p):
    if p is None or not np.isfinite(p):
        return '--'
    return "$<$0,001" if p < 0.001 else num(p, 3)


def media_dp(media, dp, casas=2, escala=1.0, sufixo=""):
    """'média (DP)' formatado."""
    if media is None or not np.isfinite(media):
        return '--'
    return f"{num(media * escala, casas)}{sufixo} ({num(dp * escala, casas)}{sufixo})"


def est_ep(estimativa, ep, casas=4):
    """'estimativa (EP)' formatado."""
    if estimativa is None or not np.isfinite(estimativa):
        return '--'
    return f"{num(estimativa, casas)} ({num(ep, casas)})"


# EXPORTAÇÃO DE TABELAS LATEX

# Largura útil do texto em caracteres de \small. Hipótese: \textwidth de cerca de 16 cm (A4 com margens de 3 cm e 2 cm, como no padrão ABNT). Ajuste aqui se o documento usar outra largura.
LARGURA_TEXTO_CARACTERES = 85   # calibrado para não estourar a margem com \small (16 cm de \textwidth)


def escapar_texto(texto):
    """Escapa _, % e & fora do modo matemático (o que está entre $...$ fica intacto)."""
    if not isinstance(texto, str):
        return texto
    # Argumentos de \ref, \label, \eqref e \cite são rótulos, não texto: escapar o _ neles quebra a compilação
    # ("Missing \endcsname"). Eles são protegidos antes do escape e devolvidos intactos depois.
    rotulos = []

    def proteger(m):
        rotulos.append(m.group(0))
        return f"\x00{len(rotulos) - 1}\x00"

    texto = re.sub(r'\\(?:ref|label|eqref|autoref|cite[pt]?)\{[^}]*\}', proteger, texto)
    partes = re.split(r'(?<!\\)\$', texto)
    for i in range(0, len(partes), 2):   # partes pares estão fora do modo matemático
        partes[i] = re.sub(r'(?<!\\)([_%&#])', r'\\\1', partes[i])
    texto = '$'.join(partes)
    return re.sub(r'\x00(\d+)\x00', lambda m: rotulos[int(m.group(1))], texto)


def largura_visivel(texto):
    """Número aproximado de caracteres impressos (comandos LaTeX contam como um caractere)."""
    texto = re.sub(r'\\(hat|bar|tilde|mathrm|text)\s*', '', str(texto))
    texto = re.sub(r'\\[a-zA-Z]+', 'x', texto)
    return len(re.sub(r'[\\${}^_]', '', texto))


def ajustar_largura(latex):
    """Redimensiona a tabela para a largura do texto (requer \\usepackage{graphicx})."""
    return (latex.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
                 .replace("\\end{tabular}", "\\end{tabular}%\n}"))


def _numerica(valor):
    return isinstance(valor, str) and bool(re.match(r'^(\$-\$|-|\$<\$|\[)?[\d.,]+|^--$|^$', valor))


def _celula(v):
    if isinstance(v, str):
        return escapar_texto(v)
    if isinstance(v, (int, np.integer)):
        return num(v, 0)
    return num(v)


def salvar_latex(tabela, nome, caption, label, index=False, tamanho='auto'):
    """Exporta a tabela para Tabelas/<nome> no formato padrão do trabalho.

    - ambiente table com [htbp] e \\centering;
    - _, % e & escapados fora do modo matemático (células, cabeçalhos e legenda);
    - colunas de texto alinhadas à esquerda e numéricas à direita;
    - \\small quando a tabela cabe na largura do texto e \\resizebox só quando não cabe
      (tamanho='auto'; 'small' ou 'resize' forçam uma das opções).
    As células devem chegar já formatadas como texto (ver num, pct, formatar_p, est_ep).
    """
    t = tabela.copy()
    t = t.apply(lambda col: col.map(_celula))
    if isinstance(t.columns, pd.MultiIndex):
        t.columns = pd.MultiIndex.from_tuples([tuple(escapar_texto(str(n)) for n in c) for c in t.columns])
    else:
        t.columns = [escapar_texto(str(c)) for c in t.columns]
    if index:
        t.index = [escapar_texto(str(i)) for i in t.index]

    alinhamento = ''.join('r' if all(_numerica(v) for v in t[c]) else 'l' for c in t.columns)
    if index:
        alinhamento = 'l' + alinhamento

    latex = t.to_latex(index=index, escape=False, caption=escapar_texto(caption), label=label,
                       position='htbp', multicolumn_format='c', column_format=alinhamento)
    latex = latex.replace("\\begin{table}[htbp]\n", "\\begin{table}[htbp]\n\\centering\n", 1)

    if tamanho == 'auto':
        cabecalhos = [c[-1] if isinstance(c, tuple) else c for c in t.columns]
        larguras = [max([largura_visivel(h)] + [largura_visivel(v) for v in t[c]])
                    for h, c in zip(cabecalhos, t.columns)]
        if index:
            larguras.append(max(largura_visivel(i) for i in t.index))
        largura_total = sum(larguras) + 2.5 * len(larguras)   # \tabcolsep dos dois lados de cada coluna
        tamanho = 'small' if largura_total <= LARGURA_TEXTO_CARACTERES else 'resize'
    if tamanho == 'small':
        latex = latex.replace("\\begin{tabular}", "\\small\n\\begin{tabular}", 1)
    else:
        latex = ajustar_largura(latex)

    with open(os.path.join(PASTA_TABELAS, nome), "w", encoding="utf-8") as f:
        f.write(latex)


# NOTAS DE MÉTODOS (texto metodológico que não cabe nas legendas das tabelas)

ARQUIVO_NOTAS = os.path.join(PASTA_TABELAS, "notas_metodos.txt")


def registrar_notas(origem, texto):
    """Grava (ou substitui) o bloco de notas de um script em Tabelas/notas_metodos.txt.

    Cada script mantém seu próprio bloco, marcado por '### <origem>', então a ordem de execução não importa.
    """
    blocos = {}
    if os.path.exists(ARQUIVO_NOTAS):
        with open(ARQUIVO_NOTAS, encoding="utf-8") as f:
            atual = None
            for linha in f:
                if linha.startswith('### '):
                    atual = linha[4:].strip()
                    blocos[atual] = []
                elif atual is not None:
                    blocos[atual].append(linha)
        blocos = {k: ''.join(v).strip() for k, v in blocos.items()}
    blocos[origem] = texto.strip()

    ordem = ['Processamento.py', 'EDA.py', 'Graf_Tabela.py', 'Modelagem.py', 'Modelagem.py (extensões)',
             'Diagnostico.py', 'avaliacao.py']
    chaves = sorted(blocos, key=lambda k: ordem.index(k) if k in ordem else len(ordem))
    with open(ARQUIVO_NOTAS, "w", encoding="utf-8") as f:
        f.write("NOTAS DE MÉTODOS (texto para a seção de Métodos do relatório; gerado pelos scripts)\n\n")
        for k in chaves:
            f.write(f"### {k}\n{blocos[k]}\n\n")
