"""
Renan Gabriel Fogaça 21/11/2026

Tabelas descritivas e figuras da análise exploratória (figuras 1 a 5).

Saídas:
    Tabelas/tabela_descritiva.tex      estatísticas descritivas (município-meses com Y >= 1)
    Tabelas/tabela_superdispersao.tex  dispersão condicional por mesorregião (Poisson preliminar no treino)
    Tabelas/tabela_totais_mensais.tex  totais mensais do estado, da capital e do restante (apêndice)
    Imagens/fig1_distribuicao_resposta.png ... Imagens/fig5_matriz_correlacao.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

import Modelagem as mod
from comum import (PASTA_DADOS, CAPITAL, COVARIAVEIS, ROTULOS_CURTOS, COR_PRINCIPAL, COR_CONTRASTE, TINTA,
                   TINTA_SECUNDARIA, configurar_graficos, salvar_figura, salvar_latex, registrar_notas,
                   rotulo_periodo, num, pct)


configurar_graficos()

df_final = pd.read_parquet(os.path.join(PASTA_DADOS, "df_final.parquet"))
df_final['PERIODO'] = df_final['ANO'].astype(str) + "-" + df_final['MES'].astype(str).str.zfill(2)
df_treino = mod.carregar_treino()   # com os termos derivados das proporções
painel = pd.read_parquet(os.path.join(PASTA_DADOS, "df_painel_completo.parquet"))
periodos = sorted(df_final['PERIODO'].unique())


# TABELA 1: ESTATÍSTICAS DESCRITIVAS

colunas = ['TOTAL_MULTAS', 'POPULACAO', 'TAXA_MULTAS_10K', 'PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS']
casas = {'TOTAL_MULTAS': 1, 'POPULACAO': 0, 'TAXA_MULTAS_10K': 2,
         'PROP_OUTRA_UF': 3, 'PROP_MOTOS': 3, 'PROP_UTILITARIOS': 3}
casas_extremos = {**casas, 'TOTAL_MULTAS': 0}   # mínimo, mediana e máximo de uma contagem são inteiros
descritiva = df_final[colunas].describe().T
descritiva['skew'] = df_final[colunas].skew()
descritiva['kurt'] = df_final[colunas].kurtosis()

tab_desc = pd.DataFrame({
    'Variável': [ROTULOS_CURTOS[c] for c in colunas],
    'Média': [num(descritiva.loc[c, 'mean'], casas[c]) for c in colunas],
    'Desv. padrão': [num(descritiva.loc[c, 'std'], casas[c]) for c in colunas],
    'Mínimo': [num(descritiva.loc[c, 'min'], casas_extremos[c]) for c in colunas],
    'Mediana': [num(descritiva.loc[c, '50%'], casas_extremos[c]) for c in colunas],
    'Máximo': [num(descritiva.loc[c, 'max'], casas_extremos[c]) for c in colunas],
    'Assimetria': [num(descritiva.loc[c, 'skew'], 2) for c in colunas],
    'Curtose': [num(descritiva.loc[c, 'kurt'], 2) for c in colunas],
})
salvar_latex(
    tab_desc, "tabela_descritiva.tex",
    caption=(f"Estatísticas descritivas dos {num(len(df_final), 0)} município-meses com ao menos uma multa "
             "($Y \\geq 1$), nov/2025 a out/2026. Curtose em excesso."),
    label="tab:descritiva",
)


# TABELA 2: DISPERSÃO CONDICIONAL POR MESORREGIÃO (POISSON PRELIMINAR NO TREINO)
# A razão marginal s^2/ybar das contagens brutas é dominada pelo tamanho dos municípios; a média dos resíduos
# de Pearson ao quadrado do Poisson com o preditor principal (inclusive log(N)) mede a dispersão já descontada a
# exposição e as covariáveis.

poisson_preliminar = mod.glm_poisson(mod.FORMULA, df_treino)
dispersao = pd.DataFrame({
    'MESORREGIAO': df_treino['MESORREGIAO'].to_numpy(),
    'Y': df_treino['TOTAL_MULTAS'].to_numpy(),
    'PEARSON2': np.asarray(poisson_preliminar.resid_pearson) ** 2,
}).groupby('MESORREGIAO').agg(n=('Y', 'size'), media=('Y', 'mean'), dispersao=('PEARSON2', 'mean'))
dispersao = dispersao.sort_values('dispersao', ascending=False)

salvar_latex(
    pd.DataFrame({
        'Mesorregião': dispersao.index,
        '$n$': [num(v, 0) for v in dispersao['n']],
        'Média de $Y$': [num(v, 1) for v in dispersao['media']],
        '$\\sum r_P^2 / n_k$': [num(v, 1) for v in dispersao['dispersao']],
    }),
    "tabela_superdispersao.tex",
    caption=("Dispersão condicional por mesorregião no treino: média dos resíduos de Pearson ao quadrado do Poisson "
             f"preliminar com o preditor do modelo principal ({mod.DESCRICAO_EXPOSICAO[mod.EXPOSICAO]}). Sob o "
             "Poisson, o valor esperado é próximo de 1."),
    label="tab:superdispersao",
)


# TABELA 3: TOTAIS MENSAIS (APÊNDICE)

capital = df_final['MUNICIPIO_CLEAN'] == CAPITAL
totais = pd.DataFrame({
    'total': df_final.groupby('PERIODO')['TOTAL_MULTAS'].sum(),
    'capital': df_final[capital].groupby('PERIODO')['TOTAL_MULTAS'].sum(),
    'municipios': df_final.groupby('PERIODO')['MUNICIPIO_CLEAN'].nunique(),
}).reindex(periodos).fillna(0)
totais['resto'] = totais['total'] - totais['capital']

salvar_latex(
    pd.DataFrame({
        'Mês': [rotulo_periodo(p) for p in totais.index],
        'Total de multas': [num(v, 0) for v in totais['total']],
        'Capital': [num(v, 0) for v in totais['capital']],
        'Sem a capital': [num(v, 0) for v in totais['resto']],
        '\\% da capital': [pct(v) for v in totais['capital'] / totais['total']],
        'Municípios com registro': [num(v, 0) for v in totais['municipios']],
    }),
    "tabela_totais_mensais.tex",
    caption=("Multas lavradas por mês no estado, na capital e nos demais municípios, e número de municípios com ao "
             "menos uma multa registrada no mês."),
    label="tab:totais_mensais",
)


# FIGURA 1: DISTRIBUIÇÃO DA RESPOSTA

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
sns.histplot(np.log(df_final['TOTAL_MULTAS'] + 1), kde=True, color=COR_PRINCIPAL, bins=25, ax=axes[0])
axes[0].set_title("(a) Contagem em escala logarítmica, $\\log(Y + 1)$")
axes[0].set_xlabel("$\\log(Y + 1)$")
axes[0].set_ylabel("Frequência")

sns.histplot(df_final['TAXA_MULTAS_10K'], kde=True, color=COR_PRINCIPAL, bins=25, ax=axes[1])
axes[1].set_title("(b) Taxa por 10 mil habitantes")
axes[1].set_xlabel("Multas por 10 mil habitantes")
axes[1].set_ylabel("Frequência")
fig.tight_layout()
salvar_figura(fig, "fig1_distribuicao_resposta.png")


# FIGURA 2: JUSTIFICATIVA DO OFFSET E SUPERDISPERSÃO ENTRE MUNICÍPIOS

log_n = df_final['LOG_POP'].to_numpy()
log_y = np.log(df_final['TOTAL_MULTAS'].to_numpy())
mqo = sm.OLS(log_y, sm.add_constant(log_n)).fit()
inclinacao, ep_inclinacao = mqo.params[1], mqo.bse[1]

# Funil: taxa média de cada município nos 12 meses (meses sem registro contam como Y = 0) x população
por_municipio = painel.groupby('MUNICIPIO_CLEAN').agg(Y=('TOTAL_MULTAS', 'sum'), N=('POPULACAO', 'first'),
                                                      meses=('PERIODO', 'nunique'))
por_municipio['exposicao'] = por_municipio['N'] * por_municipio['meses']   # pessoas-mês
por_municipio['taxa'] = por_municipio['Y'] / por_municipio['exposicao'] * 1e4
taxa_estadual = por_municipio['Y'].sum() / por_municipio['exposicao'].sum()
n_meses = int(por_municipio['meses'].max())
grade_n = np.logspace(np.log10(por_municipio['N'].min() * 0.8), np.log10(por_municipio['N'].max() * 1.2), 300)
esperado = taxa_estadual * grade_n * n_meses
limite_inf = stats.poisson.ppf(0.025, esperado) / (grade_n * n_meses) * 1e4
limite_sup = stats.poisson.ppf(0.975, esperado) / (grade_n * n_meses) * 1e4
fora_funil = ((por_municipio['taxa'] < np.interp(por_municipio['N'], grade_n, limite_inf)) |
              (por_municipio['taxa'] > np.interp(por_municipio['N'], grade_n, limite_sup))).mean()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.scatter(log_n, log_y, s=5, alpha=0.25, color=COR_PRINCIPAL, linewidths=0, rasterized=True)
x_linha = np.array([log_n.min(), log_n.max()])
ax.plot(x_linha, log_y.mean() + (x_linha - log_n.mean()), color=TINTA, linewidth=1.8,
        label="Inclinação 1 (pressuposto do offset)")
ax.plot(x_linha, mqo.params[0] + mqo.params[1] * x_linha, color=COR_CONTRASTE, linewidth=1.8,
        label=f"MQO: inclinação = {num(inclinacao, 3)} (EP {num(ep_inclinacao, 3)})")
ax.set_xlabel("$\\log(N)$, população residente")
ax.set_ylabel("$\\log(Y)$, multas no mês")
ax.set_title("(a) Contagem mensal x população")
ax.legend(loc='upper left', frameon=True, fontsize=9)

ax = axes[1]
ax.fill_between(grade_n, limite_inf, limite_sup, color=TINTA_SECUNDARIA, alpha=0.15, linewidth=0,
                label="Limites de 95% sob Poisson")
ax.axhline(taxa_estadual * 1e4, color=TINTA, linewidth=1.2, label=f"Taxa estadual ({num(taxa_estadual * 1e4, 1)})")
ax.scatter(por_municipio['N'], por_municipio['taxa'], s=12, alpha=0.6, color=COR_PRINCIPAL, linewidths=0,
           label="Municípios", zorder=3)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(bottom=0.2)   # espaço livre embaixo para a legenda
ax.set_xlabel("População residente (escala log)")
ax.set_ylabel("Multas por 10 mil hab. por mês (escala log)")
ax.set_title(f"(b) Funil: {num(100 * fora_funil, 0)}% dos municípios fora dos limites")
ax.legend(loc='lower right', frameon=True, fontsize=9)
fig.tight_layout()
salvar_figura(fig, "fig2_offset_justificativa.png")


# FIGURA 3: TAXA AGREGADA POR DECIL DE CADA PROPORÇÃO (SEM A CAPITAL)
# Taxa do bin = soma de Y / soma de N; IC 95% pela variância linearizada do estimador de razão,
# que não supõe distribuição de Poisson.

sem_capital = df_final[df_final['MUNICIPIO_CLEAN'] != CAPITAL]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
extremos_ic = []
for ax, (letra, cov) in zip(axes, zip('abc', COVARIAVEIS)):
    bins = pd.qcut(sem_capital[cov], 10, duplicates='drop')
    linhas = []
    for _, g in sem_capital.groupby(bins, observed=True):
        y_b, n_b = g['TOTAL_MULTAS'].to_numpy(float), g['POPULACAO'].to_numpy(float)
        razao = y_b.sum() / n_b.sum()
        ep = np.sqrt(np.sum((y_b - razao * n_b) ** 2)) / n_b.sum()
        linhas.append({'x': g[cov].mean(), 'taxa': razao * 1e4, 'ep': ep * 1e4, 'n': len(g)})
    b = pd.DataFrame(linhas)
    ax.errorbar(b['x'], b['taxa'], yerr=1.96 * b['ep'], fmt='none', ecolor=COR_PRINCIPAL, elinewidth=1.2,
                capsize=2, zorder=2)
    ax.plot(b['x'], b['taxa'], color=COR_PRINCIPAL, linewidth=1, alpha=0.6, zorder=2)
    ax.scatter(b['x'], b['taxa'], s=b['n'] / b['n'].max() * 160 + 15, color=COR_PRINCIPAL,
               edgecolors='white', linewidths=1, zorder=3)
    extremos_ic += [(b['taxa'] - 1.96 * b['ep']).min(), (b['taxa'] + 1.96 * b['ep']).max()]
    ax.set_yscale('log')
    ax.set_xlabel(f"{ROTULOS_CURTOS[cov]} (média do decil)")
    ax.set_title(f"({letra}) {ROTULOS_CURTOS[cov]}")
# Eixo log restrito à faixa dos dados, com marcas legíveis em vez de potências de 10
axes[0].set_ylim(min(extremos_ic) * 0.85, max(extremos_ic) * 1.15)
marcas = [m for m in (5, 10, 15, 20, 25, 30, 40, 50, 60) if min(extremos_ic) * 0.85 <= m <= max(extremos_ic) * 1.15]
axes[0].set_yticks(marcas, [num(m, 0) for m in marcas])
axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
axes[0].set_ylabel("$\\sum Y / \\sum N$ (por 10 mil hab., escala log)")
fig.suptitle("Taxa agregada por decil das proporções, sem a capital (IC 95%; área do ponto proporcional a $n$)")
fig.tight_layout()
salvar_figura(fig, "fig3_relacoes_bivariadas.png")


# FIGURA 4: HETEROGENEIDADE ESPACIAL E TEMPORAL

fig = plt.figure(figsize=(13, 11))
grade = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
ax_meso, ax_mes, ax_estado = fig.add_subplot(grade[0, :]), fig.add_subplot(grade[1, 0]), fig.add_subplot(grade[1, 1])

ordem_regiao = df_final.groupby('MESORREGIAO')['TAXA_MULTAS_10K'].median().sort_values(ascending=False).index
sns.boxplot(data=df_final, y='MESORREGIAO', x='TAXA_MULTAS_10K', order=ordem_regiao, color='#9dc3e6',
            fliersize=2, ax=ax_meso)
ax_meso.set_xscale('log')
ax_meso.set_title("(a) Taxa de multas por mesorregião (ordenada pela mediana)")
ax_meso.set_xlabel("Multas por 10 mil hab. (escala log)")
ax_meso.set_ylabel("")

sns.boxplot(data=df_final, x='PERIODO', y='TAXA_MULTAS_10K', order=periodos, color='#9dc3e6', fliersize=2,
            ax=ax_mes)
ax_mes.set_yscale('log')
ax_mes.set_xticks(range(len(periodos)), [rotulo_periodo(p, curto=True) for p in periodos], rotation=45, ha='right')
ax_mes.set_title("(b) Taxa por município-mês")
ax_mes.set_xlabel("")
ax_mes.set_ylabel("Multas por 10 mil hab. (escala log)")

# Taxa estadual agregada (soma de Y / soma de N), com Y = 0 nos municípios sem registro no mês
painel_capital = painel['MUNICIPIO_CLEAN'] == CAPITAL
taxa_mes = pd.DataFrame({
    'Estado': painel.groupby('PERIODO').apply(lambda g: g['TOTAL_MULTAS'].sum() / g['POPULACAO'].sum(),
                                              include_groups=False),
    'Sem a capital': painel[~painel_capital].groupby('PERIODO').apply(
        lambda g: g['TOTAL_MULTAS'].sum() / g['POPULACAO'].sum(), include_groups=False),
}).reindex(periodos) * 1e4
for serie, cor in [('Estado', TINTA), ('Sem a capital', COR_CONTRASTE)]:
    ax_estado.plot(range(len(periodos)), taxa_mes[serie], 'o-', color=cor, linewidth=2, markersize=6,
                   markeredgecolor='white', label=serie)
ax_estado.set_xticks(range(len(periodos)), [rotulo_periodo(p, curto=True) for p in periodos], rotation=45, ha='right')
ax_estado.set_ylim(bottom=0)
ax_estado.set_title("(c) Taxa estadual agregada, $\\sum Y / \\sum N$")
ax_estado.set_ylabel("Multas por 10 mil hab.")
ax_estado.legend(loc='lower left', frameon=True, fontsize=9)
fig.tight_layout()
salvar_figura(fig, "fig4_espaco_tempo.png")


# FIGURA 5: MATRIZ DE CORRELAÇÃO DE SPEARMAN (INCLUI A RESPOSTA)

colunas_corr = ['TAXA_MULTAS_10K', 'PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS', 'LOG_POP']
rotulos_corr = ['Taxa 10 mil', 'Prop. outra UF', 'Prop. motos', 'Prop. pesados', 'log(Pop)']
corr = df_final[colunas_corr].corr(method='spearman')
corr.index = corr.columns = rotulos_corr

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, linewidths=0.8,
            cbar_kws={'label': 'Correlação de Spearman'}, ax=ax)
ax.set_title("Matriz de correlação (Spearman)")
fig.tight_layout()
salvar_figura(fig, "fig5_matriz_correlacao.png")


registrar_notas("Graf_Tabela.py", f"""
Figura 2(b) (funil): taxa média de cada município nos {n_meses} meses do painel completo (meses sem registro com
Y = 0) contra a população; limites de 95% de uma Poisson com a taxa estadual agregada
({num(taxa_estadual * 1e4, 2)} multas por 10 mil hab. por mês). {num(100 * fora_funil, 0)}% dos municípios ficam fora dos
limites, o que indica superdispersão entre municípios. Figura 2(a): a inclinação de MQO de log(Y) em log(N) é
{num(inclinacao, 3)} (EP {num(ep_inclinacao, 3)}), contra o valor 1 implícito no offset (descritiva, sem
covariáveis; a elasticidade do modelo está em Modelagem.py).
Figura 3: taxa agregada (soma de Y / soma de N) por decil de cada proporção, sem a capital; o IC de 95% usa a
variância linearizada do estimador de razão, sum((y - r n)^2) / (sum n)^2, sem supor Poisson.
Tabela de superdispersão: média de r_P^2 por mesorregião do Poisson preliminar com o preditor e a exposição do
modelo principal ({mod.NOMES_EXPOSICAO[mod.EXPOSICAO]}), ajustado no treino.
""")

print("\n" + "=" * 65)
print("Tabelas: tabela_descritiva.tex, tabela_superdispersao.tex, tabela_totais_mensais.tex")
print("Imagens: fig1_distribuicao_resposta.png ... fig5_matriz_correlacao.png")
print("=" * 65)
