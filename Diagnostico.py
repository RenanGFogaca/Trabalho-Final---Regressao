"""
Renan Gabriel Fogaça 21/11/2026


Diagnóstico dos modelos ajustados no treino: resíduos, envelope simulado, alavancagem e influência.

Modelos: NB2 principal (sem sazonalidade), NB2 com harmônicos e Poisson (contraste), todos como MLG com ligação
log e a exposição do modelo principal (log(N) como covariável; Modelagem.EXPOSICAO); na BN, alpha fica fixado na
estimativa de máxima verossimilhança, como em Modelagem.py.

Resíduos:
    r_D    componente do desvio
    r_D*   desvio padronizado, r_D / sqrt(1 - h_ii)  (dispersão 1 na BN com alpha fixo e na Poisson)
    r_Q    resíduo quantílico aleatorizado (Dunn e Smyth, 1996): u ~ U(F(y - 1), F(y)), r_Q = Phi^{-1}(u),
           com F a acumulada da NB2 (ou da Poisson) com média mu_hat; sob o modelo correto, r_Q ~ N(0, 1)

Envelope (Atkinson, 1985; Paula, 2004): 100 amostras Y* simuladas do modelo ajustado, reajuste com a mesma
matriz de planejamento (e offset, se houver) e quantis 2,5%, 50% e 97,5% de |r_D*| ordenado. Os pontos fora da faixa são separados em
abaixo/acima e por região (5% maiores |r_D*|), porque com n grande a faixa é muito estreita no centro.

Dependência entre os meses de um município: correlação intraclasse (CCI) de r_Q por município e autocorrelação
de r_Q entre meses consecutivos, com IC de 95% por bootstrap de municípios.

Influência: distância de Cook do bloco de cada proporção por município (reajuste exato sem cada município, alpha
fixo) e
reajuste da NB2 (alpha reestimado) sem as observações e os municípios mais influentes (Paula, 2004).

Saídas:
    Imagens/fig14_diagnostico_residuos.png, fig15_envelope_meio_normal.png, fig16_influencia.png,
            fig19_influencia_municipios.png
    Tabelas/tabela_influentes.tex, tabela_diagnostico_resumo.tex, tabela_envelope.tex,
            tabela_dependencia_residuos.tex, tabela_influencia_reajuste.tex
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

import Modelagem as mod
from comum import (SEMENTE, CAPITAL, COVARIAVEIS, ROTULOS_CURTOS, COR_SEM, COR_POISSON, COR_PRINCIPAL,
                   COR_CONTRASTE, TINTA, TINTA_SECUNDARIA, configurar_graficos, salvar_figura, salvar_latex,
                   registrar_notas, rotulo_periodo, num, pct, formatar_p, medias_por_bin)


N_SIMULACOES = 100
N_ROTULOS = 8
N_BOOTSTRAP_DEPENDENCIA = 500
N_INFLUENTES = 10
configurar_graficos()

df = mod.carregar_treino().reset_index(drop=True)
m = mod.ajustar_modelos_treino(df)
alpha_harm = m.ajuste_nb2_harm.params['alpha']

NB2, HARM, POISSON = 'NB2 principal', 'NB2 + harmônicos', 'Poisson'
MODELOS = {
    NB2: {'ajuste': m.modelo_nb, 'alpha': m.alpha_hat},
    HARM: {'ajuste': mod.glm_nb(mod.FORMULA_HARMONICOS, df, alpha_harm), 'alpha': alpha_harm},
    POISSON: {'ajuste': m.modelo_poi, 'alpha': None},
}
y = df['TOTAL_MULTAS'].to_numpy(dtype=float)
n = len(y)


def familia(alpha):
    if alpha is None:
        return sm.families.Poisson()
    return sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha)


def residuos(ajuste, alpha, rng):
    """Resíduos, alavancagem e distância de Cook de um MLG ajustado."""
    mu = np.asarray(ajuste.fittedvalues)
    influencia = ajuste.get_influence()
    h = np.asarray(influencia.hat_matrix_diag)
    r_d = np.asarray(ajuste.resid_deviance)
    r_q = mod.residuo_quantilico(y, mu, alpha, rng)
    return pd.DataFrame({
        'mu': mu, 'eta': ajuste.model.exog @ ajuste.params.to_numpy(),   # preditor linear (sem offset, se houver)
        'h': h, 'r_d': r_d, 'r_d_pad': r_d / np.sqrt(1 - h), 'r_q': r_q,
        'cook': np.asarray(influencia.cooks_distance[0]),
    })


def envelope(ajuste, alpha, rng):
    """|r_D*| ordenado em N_SIMULACOES amostras simuladas do modelo ajustado (mesma matriz X e offset)."""
    mu = np.asarray(ajuste.fittedvalues)
    exog, offset = ajuste.model.exog, ajuste.model.offset
    simulados = np.empty((N_SIMULACOES, n))
    for s in range(N_SIMULACOES):
        y_sim = rng.poisson(mu) if alpha is None else rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
        ajuste_sim = sm.GLM(y_sim, exog, family=familia(alpha), offset=offset).fit()
        h = ajuste_sim.get_influence().hat_matrix_diag
        simulados[s] = np.sort(np.abs(ajuste_sim.resid_deviance / np.sqrt(1 - h)))
    return np.percentile(simulados, [2.5, 50, 97.5], axis=0)


print(f"Diagnóstico: {n} observações de treino; envelope com {N_SIMULACOES} simulações por modelo")
res, env, fora = {}, {}, {}
for i, (nome, info) in enumerate(MODELOS.items()):
    res[nome] = residuos(info['ajuste'], info['alpha'], np.random.default_rng([SEMENTE, i]))
    env[nome] = envelope(info['ajuste'], info['alpha'], np.random.default_rng([SEMENTE, 100 + i]))
    observado = np.sort(np.abs(res[nome]['r_d_pad'].to_numpy()))
    fora[nome] = np.mean((observado < env[nome][0]) | (observado > env[nome][2]))
    print(f"   -> {nome}: {pct(fora[nome])} fora do envelope".replace('\\', ''))

k_nb2 = len(m.modelo_nb.params)
corte_h, corte_cook = 2 * k_nb2 / n, 4 / n
d = res[NB2].assign(MUNICIPIO=df['MUNICIPIO_CLEAN'].to_numpy(), PERIODO=df['PERIODO'].to_numpy(), Y=y)
d['rotulo'] = [f"{mu_} ({rotulo_periodo(p, curto=True)})" for mu_, p in zip(d['MUNICIPIO'], d['PERIODO'])]


# TABELAS

influentes = d.nlargest(10, 'cook')
salvar_latex(
    pd.DataFrame({
        'Município': influentes['MUNICIPIO'],
        'Período': [rotulo_periodo(p) for p in influentes['PERIODO']],
        '$Y$': [num(v, 0) for v in influentes['Y']],
        '$\\hat\\mu$': [num(v, 1) for v in influentes['mu']],
        '$h_{ii}$': [num(v, 4) for v in influentes['h']],
        'Cook': [num(v, 4) for v in influentes['cook']],
        '$r_D^*$': [num(v, 2) for v in influentes['r_d_pad']],
    }),
    "tabela_influentes.tex",
    caption=(f"As 10 observações de treino com maior distância de Cook na NB2 principal (corte usual $4/n = "
             f"{num(corte_cook, 5, matematico=True)}$; alavancagem média $p/n = {num(k_nb2 / n, 4, matematico=True)}$)."),
    label="tab:influentes",
)

linhas = []
for nome in MODELOS:
    r = res[nome]
    linhas.append([nome, num(r['r_q'].mean(), 3), num(r['r_q'].std(), 3), num(stats.skew(r['r_q']), 2),
                   num(stats.kurtosis(r['r_q']), 2), pct((r['r_d_pad'].abs() > 2).mean()), pct(fora[nome]),
                   num((r['cook'] > corte_cook).sum(), 0), num(r['cook'].max(), 3)])
salvar_latex(
    pd.DataFrame(linhas, columns=['Modelo', 'Média $r_Q$', 'DP $r_Q$', 'Assimetria', 'Curtose',
                                  '$|r_D^*| > 2$', 'Fora do envelope', 'Cook $> 4/n$', 'Máx. Cook']),
    "tabela_diagnostico_resumo.tex",
    caption=("Resumo do diagnóstico no treino. Sob o modelo correto, $r_Q \\sim N(0, 1)$ (média 0, DP 1, assimetria "
             f"e curtose em excesso 0). Envelope com {N_SIMULACOES} simulações (quantis 2,5\\% e 97,5\\%)."),
    label="tab:diagnostico_resumo",
)


# ENVELOPE POR REGIÃO: onde estão os pontos fora da faixa?

def resumo_envelope(observado, faixa):
    """Pontos fora da faixa por lado e por região, largura da faixa e desvio em relação à mediana simulada.

    Centro: posições entre 5% e 95% de |r_D*| ordenado; cauda: os 5% maiores. Os 5% menores ficam de fora das
    medidas relativas porque a mediana simulada é próxima de 0 ali.
    """
    lo, med, hi = faixa
    posicao = np.arange(n) / n
    centro, cauda = (posicao >= 0.05) & (posicao < 0.95), posicao >= 0.95
    fora = (observado < lo) | (observado > hi)
    desvio = observado / med - 1
    return {
        'fora': fora.mean(), 'abaixo': (observado < lo).mean(), 'acima': (observado > hi).mean(),
        'fora_cauda': fora[cauda].mean(),
        'meia_largura_centro': np.median(((hi - lo) / 2 / med)[centro]),
        'desvio_centro': np.median(desvio[centro]),
        'desvio_cauda': desvio[cauda].max(),
    }


envelope_regioes = {nome: resumo_envelope(np.sort(np.abs(res[nome]['r_d_pad'].to_numpy())), env[nome])
                    for nome in MODELOS}
salvar_latex(
    pd.DataFrame([[nome, pct(e['fora']), pct(e['abaixo']), pct(e['acima']), pct(e['fora_cauda']),
                   pct(e['meia_largura_centro']), pct(e['desvio_centro']), pct(e['desvio_cauda'])]
                  for nome, e in envelope_regioes.items()],
                 columns=['Modelo', 'Fora da faixa', 'Abaixo', 'Acima', 'Fora, 5\\% maiores',
                          'Meia largura da faixa, centro', 'Desvio mediano, centro', 'Maior desvio, 5\\% maiores']),
    "tabela_envelope.tex",
    caption=(f"Envelope meio-normal ({N_SIMULACOES} simulações, treino) por região. Centro: posições de 5\\% a 95\\% "
             "de $|r_D^*|$ ordenado; 5\\% maiores: a cauda superior. Meia largura e desvios relativos à mediana "
             "simulada. Com $n$ grande, a faixa é estreita no centro, e desvios pequenos já ficam fora dela."),
    label="tab:envelope",
)


# DEPENDÊNCIA ENTRE OS MESES DE UM MUNICÍPIO

periodo_num = pd.PeriodIndex(df['PERIODO'], freq='M').asi8
municipios = df['MUNICIPIO_CLEAN'].to_numpy()
codigo_mun, lista_municipios = pd.factorize(municipios)
k_municipios = len(lista_municipios)


def estatisticas_por_municipio(r_q):
    """Somas por município usadas na CCI e na autocorrelação de defasagem 1 (permitem bootstrap vetorizado)."""
    d = pd.DataFrame({'g': codigo_mun, 't': periodo_num, 'r': r_q})
    por_g = d.groupby('g')['r'].agg(n='size', s='sum', s2=lambda v: np.sum(v ** 2)).reindex(range(k_municipios))
    pares = d.merge(d.assign(t=d['t'] - 1), on=['g', 't'], suffixes=('', '_seg'))   # meses consecutivos
    pares = pares.assign(x2=pares['r'] ** 2, y2=pares['r_seg'] ** 2, xy=pares['r'] * pares['r_seg'])
    por_par = pares.groupby('g').agg(m=('r', 'size'), sx=('r', 'sum'), sy=('r_seg', 'sum'), sxx=('x2', 'sum'),
                                     syy=('y2', 'sum'), sxy=('xy', 'sum')).reindex(range(k_municipios)).fillna(0)
    return np.column_stack([por_g.to_numpy(), por_par.to_numpy()])   # n, s, s2, m, sx, sy, sxx, syy, sxy


def cci_e_autocorrelacao(S, pesos):
    """CCI (ANOVA de um fator, grupos desbalanceados) e correlação de pares consecutivos.

    pesos: matriz (B x municípios) de quantas vezes cada município entra em cada réplica (1 = amostra original).
    """
    n_i, s_i, s2_i = S[:, 0], S[:, 1], S[:, 2]
    N = pesos @ n_i
    k = pesos.sum(axis=1)
    entre = pesos @ (s_i ** 2 / n_i) - (pesos @ s_i) ** 2 / N
    dentro = pesos @ s2_i - pesos @ (s_i ** 2 / n_i)
    qm_entre, qm_dentro = entre / (k - 1), dentro / (N - k)
    n0 = (N - (pesos @ n_i ** 2) / N) / (k - 1)
    cci = (qm_entre - qm_dentro) / (qm_entre + (n0 - 1) * qm_dentro)

    m, sx, sy, sxx, syy, sxy = (pesos @ S[:, j] for j in range(3, 9))
    cov = sxy / m - (sx / m) * (sy / m)
    rho1 = cov / np.sqrt((sxx / m - (sx / m) ** 2) * (syy / m - (sy / m) ** 2))
    return cci, rho1, m


rng_dep = np.random.default_rng([SEMENTE, 300])
pesos_boot = rng_dep.multinomial(k_municipios, np.full(k_municipios, 1 / k_municipios), size=N_BOOTSTRAP_DEPENDENCIA)
capital = municipios == CAPITAL
dependencia = {}
for nome in MODELOS:
    S = estatisticas_por_municipio(res[nome]['r_q'].to_numpy())
    cci, rho1, pares = cci_e_autocorrelacao(S, np.ones((1, k_municipios)))
    cci_b, rho1_b, _ = cci_e_autocorrelacao(S, pesos_boot)
    dependencia[nome] = {
        'cci': cci[0], 'ic_cci': np.percentile(cci_b, [2.5, 97.5]),
        'rho1': rho1[0], 'ic_rho1': np.percentile(rho1_b, [2.5, 97.5]), 'pares': int(pares[0]),
        'rq_capital': res[nome]['r_q'][capital].mean(),
        'rd_capital': (res[nome]['r_d_pad'][capital].min(), res[nome]['r_d_pad'][capital].max()),
    }
    print(f"   -> {nome}: CCI de r_Q = {cci[0]:.3f} | autocorrelação lag 1 = {rho1[0]:.3f}")

salvar_latex(
    pd.DataFrame([[nome, f"{num(d['cci'], 3)} [{num(d['ic_cci'][0], 3)}; {num(d['ic_cci'][1], 3)}]",
                   f"{num(d['rho1'], 3)} [{num(d['ic_rho1'][0], 3)}; {num(d['ic_rho1'][1], 3)}]", num(d['pares'], 0),
                   num(d['rq_capital'], 2), f"{num(d['rd_capital'][0], 2)} a {num(d['rd_capital'][1], 2)}"]
                  for nome, d in dependencia.items()],
                 columns=['Modelo', 'CCI de $r_Q$ (município)', 'Autocorrelação de $r_Q$, meses consecutivos',
                          'Pares', '$r_Q$ médio da capital', '$r_D^*$ da capital']),
    "tabela_dependencia_residuos.tex",
    caption=(f"Dependência dos resíduos entre os meses de um município (treino; {k_municipios} municípios). CCI: "
             "correlação intraclasse pela ANOVA de um fator; IC de 95\\% por bootstrap de municípios "
             f"({N_BOOTSTRAP_DEPENDENCIA} réplicas). Sob independência, os dois valores seriam próximos de 0."),
    label="tab:dependencia_residuos",
)


# INFLUÊNCIA POR MUNICÍPIO E REAJUSTE SEM AS OBSERVAÇÕES INFLUENTES
print("Influência por município (reajuste sem cada município)...")

# Cada proporção ocupa um bloco de parâmetros (spline + indicadora de zero), então a influência de um município é
# medida no bloco inteiro: D_g = d' V^{-1} d / k, com d a variação do bloco sem o município, V a covariância
# agrupada do bloco e k o número de parâmetros (distância de Cook generalizada; Cook e Weisberg, 1982).
ajuste_nb = MODELOS[NB2]['ajuste']
X_nb, offset_nb = ajuste_nb.model.exog, ajuste_nb.model.offset
beta_nb = ajuste_nb.params.to_numpy()
posicao_bloco = {c: [ajuste_nb.params.index.get_loc(t) for t in mod.termos_proporcao(c)] for c in COVARIAVEIS}
cov_agrup = m.modelo_nb_agrup.cov_params().to_numpy()
inversa_bloco = {c: np.linalg.inv(cov_agrup[np.ix_(p, p)]) for c, p in posicao_bloco.items()}
cook_bloco = np.empty((k_municipios, len(COVARIAVEIS)))
for g in range(k_municipios):
    fica = codigo_mun != g
    sem_g = sm.GLM(y[fica], X_nb[fica], family=familia(m.alpha_hat), offset=offset_nb[fica]).fit(start_params=beta_nb)
    for j, c in enumerate(COVARIAVEIS):
        delta = (beta_nb - sem_g.params)[posicao_bloco[c]]
        cook_bloco[g, j] = delta @ inversa_bloco[c] @ delta / len(delta)
cook_bloco = pd.DataFrame(cook_bloco, index=lista_municipios, columns=COVARIAVEIS)
populacao_mun = df.groupby('MUNICIPIO_CLEAN')['POPULACAO'].first().reindex(lista_municipios)
corte_bloco = 4 / k_municipios

top_cook = d.nlargest(N_INFLUENTES, 'cook')
municipios_top_cook = sorted(top_cook['MUNICIPIO'].unique())
municipios_top_bloco = list(cook_bloco.max(axis=1).nlargest(N_INFLUENTES).index)
cenarios_influencia = {
    'Completo': np.ones(n, dtype=bool),
    f'Sem as {N_INFLUENTES} obs. de maior Cook': ~df.index.isin(top_cook.index),
    f'Sem os {len(municipios_top_cook)} municípios dessas obs.': ~np.isin(municipios, municipios_top_cook),
    f'Sem os {N_INFLUENTES} municípios mais influentes nas proporções': ~np.isin(municipios, municipios_top_bloco),
    'Sem as obs. com Cook $>$ 4/n': (d['cook'] <= corte_cook).to_numpy(),
}
reajustes = {}
for nome, fica in cenarios_influencia.items():
    if nome == 'Completo':
        reajustes[nome] = {'agrup': m.modelo_nb_agrup, 'alpha': m.alpha_hat, 'n': n}
        continue
    df_sub = df[fica].reset_index(drop=True)
    ajuste = mod.ajusta_nb2(mod.FORMULA, df_sub, start_params=m.ajuste_nb2.params)
    reajustes[nome] = {'agrup': mod.glm_nb(mod.FORMULA, df_sub, ajuste.params['alpha'], mod.grupos_municipio(df_sub)),
                       'alpha': ajuste.params['alpha'], 'n': len(df_sub)}

linhas = []
for nome, r in reajustes.items():
    linha = [nome, num(r['n'], 0)]
    for c in COVARIAVEIS:
        zero = f"{c}_ZERO"
        _, _, p_bloco = mod.wald_agrupado(r['agrup'], mod.termos_proporcao(c))
        irr, lo, hi = mod.irr_com_ic(r['agrup'].params[zero], r['agrup'].bse[zero])
        linha += [formatar_p(p_bloco), f"{num(irr, 3)} [{num(lo, 3)}; {num(hi, 3)}]"]
    linha.append(num(r['alpha'], 4))
    linhas.append(linha)
colunas = [('', 'Cenário'), ('', '$n$')]
for c in COVARIAVEIS:
    colunas += [(ROTULOS_CURTOS[c], 'Valor-$p$ do bloco'), (ROTULOS_CURTOS[c], 'IRR de I(zero)')]
colunas.append(('', '$\\hat\\alpha$'))
salvar_latex(
    pd.DataFrame(linhas, columns=pd.MultiIndex.from_tuples(colunas)),
    "tabela_influencia_reajuste.tex",
    caption=(f"NB2 reajustada ($\\alpha$ reestimado) sem as observações e os municípios mais influentes (treino). "
             "Valor-$p$ do Wald agrupado do bloco de cada proporção (spline + indicadora de zero) e IRR da indicadora "
             f"de proporção nula com IC 95\\% agrupado. Municípios das {N_INFLUENTES} obs. de maior Cook: "
             f"{', '.join(municipios_top_cook)}. Mais influentes nas proporções (maior distância de Cook do bloco): "
             f"{', '.join(municipios_top_bloco)}."),
    label="tab:influencia_reajuste",
)


# FIGURA 14: RESÍDUOS DA NB2 PRINCIPAL

r = res[NB2]
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

ax = axes[0, 0]
ax.scatter(r['eta'], r['r_q'], s=4, alpha=0.2, color=COR_SEM, linewidths=0, rasterized=True)
b = medias_por_bin(r['eta'].to_numpy(), r['r_q'].to_numpy())
ax.errorbar(b['x'], b['media'], yerr=b['ic'], fmt='o-', color=TINTA, markersize=4, linewidth=1.2, capsize=2,
            label='Média por bin (IC 95%)', zorder=3)
ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1)
ax.set_xlabel("$\\hat\\eta_i$ (preditor linear" + (", sem o offset)" if mod.EXPOSICAO == 'offset' else
                                                    ", com $\\hat\\beta_{\\log N} \\log N_i$)"))
ax.set_ylabel("$r_Q$")
ax.set_title("(a) Resíduo quantílico x preditor linear")
ax.legend(loc='lower left', frameon=True, fontsize=9)

ax = axes[0, 1]
teoricos = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
ax.scatter(teoricos, np.sort(r['r_q']), s=4, color=COR_SEM, linewidths=0, rasterized=True)
limite = max(abs(teoricos).max(), abs(r['r_q']).max())
ax.plot([-limite, limite], [-limite, limite], color=TINTA, linewidth=1.2)
ax.set_xlabel("Quantis teóricos da N(0, 1)")
ax.set_ylabel("Quantis amostrais de $r_Q$")
ax.set_title("(b) Gráfico quantil-quantil normal de $r_Q$")

ax = axes[1, 0]
ax.scatter(r['mu'], r['r_d_pad'], s=4, alpha=0.25, color=COR_SEM, linewidths=0, rasterized=True)
for nivel in (-2, 2):
    ax.axhline(nivel, color=TINTA_SECUNDARIA, linewidth=1)
ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=0.8)
ax.set_xscale('log')
ax.set_xlabel("$\\hat\\mu_i$ (escala log)")
ax.set_ylabel("$r_D^*$")
ax.set_title(f"(c) Desvio padronizado x média ajustada ({pct((r['r_d_pad'].abs() > 2).mean())} fora de $\\pm 2$)"
             .replace('\\%', '%'))

ax = axes[1, 1]
for cov, cor in zip(COVARIAVEIS, [COR_PRINCIPAL, COR_CONTRASTE, TINTA_SECUNDARIA]):
    posto = df[cov].rank(pct=True).to_numpy()
    b = medias_por_bin(posto, r['r_q'].to_numpy(), n_bins=10)
    ax.errorbar(b['x'], b['media'], yerr=b['ic'], fmt='o-', color=cor, markersize=5, linewidth=1.5, capsize=2,
                label=ROTULOS_CURTOS[cov])
ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1)
ax.set_xlabel("Posto percentual médio da covariável no decil")
ax.set_ylabel("$r_Q$ médio (IC 95%)")
ax.set_title("(d) Resíduo quantílico por decil das covariáveis")
ax.set_ylim(bottom=min(ax.get_ylim()[0], -1.3))   # espaço livre embaixo para a legenda
ax.legend(loc='lower right', frameon=True, fontsize=9)
fig.suptitle("Diagnóstico de resíduos da NB2 principal (treino)")
fig.tight_layout()
salvar_figura(fig, "fig14_diagnostico_residuos.png")


# FIGURA 15: GRÁFICO MEIO-NORMAL COM ENVELOPE SIMULADO

quantis_meio_normal = stats.norm.ppf((np.arange(1, n + 1) + n - 1 / 8) / (2 * n + 1 / 2))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (nome, cor), letra in zip(axes, [(NB2, COR_SEM), (POISSON, COR_POISSON)], 'ab'):
    observado = np.sort(np.abs(res[nome]['r_d_pad'].to_numpy()))
    lo, med, hi = env[nome]
    ax.fill_between(quantis_meio_normal, lo, hi, color=TINTA_SECUNDARIA, alpha=0.25, linewidth=0,
                    label='Envelope simulado (2,5% a 97,5%)')
    ax.plot(quantis_meio_normal, med, color=TINTA, linewidth=1, label='Mediana simulada')
    ax.scatter(quantis_meio_normal, observado, s=4, color=cor, linewidths=0, rasterized=True, label='Observado',
               zorder=3)
    ax.set_xlabel("Quantis teóricos da meio-normal")
    e = envelope_regioes[nome]
    ax.set_title(f"({letra}) {nome}: {num(100 * e['fora'], 1)}% fora do envelope\n"
                 f"({num(100 * e['abaixo'], 1)}% abaixo, {num(100 * e['acima'], 1)}% acima; "
                 f"{num(100 * e['fora_cauda'], 0)}% dos 5% maiores)")
    ax.legend(loc='upper left', frameon=True, fontsize=9)
axes[0].set_ylabel("$|r_D^*|$ ordenado")
axes[1].set_yscale('log')
axes[1].set_ylabel("$|r_D^*|$ ordenado (escala log)")
fig.suptitle(f"Gráfico meio-normal com envelope simulado ({N_SIMULACOES} simulações, treino)")
fig.tight_layout()
salvar_figura(fig, "fig15_envelope_meio_normal.png")


# FIGURA 16: ALAVANCAGEM E INFLUÊNCIA DA NB2 PRINCIPAL

def rotular_em_coluna(ax, xs, ys, textos, x_texto=0.97):
    """Rótulos empilhados numa coluna livre do gráfico, ligados aos pontos por linhas finas.

    Usado quando os pontos extremos estão próximos entre si (rótulos diretos se sobreporiam); a ordem vertical
    dos rótulos acompanha a dos pontos, o que evita cruzamento das linhas.
    """
    ordem = np.argsort(-np.asarray(ys))
    posicoes = np.linspace(0.95, 0.95 - 0.06 * (len(ordem) - 1), len(ordem))
    for pos, i in zip(posicoes, ordem):
        ax.annotate(textos[i], xy=(xs[i], ys[i]), xycoords='data', xytext=(x_texto, pos),
                    textcoords='axes fraction', ha='right', va='center', fontsize=8, color=TINTA,
                    arrowprops={'arrowstyle': '-', 'color': TINTA_SECUNDARIA, 'linewidth': 0.6})


def rotular_direto(ax, xs, ys, textos):
    """Rótulo à esquerda de cada ponto, para pontos bem separados."""
    for x, y_, texto in zip(xs, ys, textos):
        ax.annotate(texto, xy=(x, y_), xytext=(-6, 0), textcoords='offset points', ha='right', va='center',
                    fontsize=8, color=TINTA)


fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
ax.scatter(d['mu'], d['h'], s=5, alpha=0.3, color=COR_SEM, linewidths=0, rasterized=True)
ax.axhline(corte_h, color=TINTA_SECUNDARIA, linewidth=1)
ax.set_xscale('log')
top = d.nlargest(N_ROTULOS, 'h')
rotular_em_coluna(ax, top['mu'].to_numpy(), top['h'].to_numpy(), top['rotulo'].to_list())
ax.set_xlabel("$\\hat\\mu_i$ (escala log)")
ax.set_ylabel("$h_{ii}$")
ax.set_title(f"(a) Alavancagem: {num((d['h'] > corte_h).sum(), 0)} obs. acima de $2p/n$ = {num(corte_h, 4)}")

ax = axes[1]
ax.scatter(np.arange(n), d['cook'], s=5, alpha=0.4, color=COR_SEM, linewidths=0, rasterized=True)
ax.axhline(corte_cook, color=TINTA_SECUNDARIA, linewidth=1)
top = d.nlargest(N_ROTULOS, 'cook')
rotular_direto(ax, top.index.to_numpy(), top['cook'].to_numpy(), top['rotulo'].to_list())
ax.set_xlabel("Índice da observação")
ax.set_ylabel("Distância de Cook")
ax.set_title(f"(b) Influência: {num((d['cook'] > corte_cook).sum(), 0)} obs. acima de $4/n$ = {num(corte_cook, 5)}")
fig.suptitle("Alavancagem e influência na NB2 principal (treino)")
fig.tight_layout()
salvar_figura(fig, "fig16_influencia.png")


# FIGURA 19: INFLUÊNCIA DE CADA MUNICÍPIO NO BLOCO DE CADA PROPORÇÃO

def rotular_sem_sobrepor(ax, xs, ys, textos, espaco=0.065):
    """Rótulo ao lado de cada ponto, deslocado para baixo só o necessário para manter `espaco` (fração dos eixos)
    entre rótulos; uma linha fina liga o rótulo ao ponto quando ele sai da altura do ponto. Chamar depois de
    definir as escalas dos eixos."""
    pontos = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([xs, ys])))
    altura_livre = np.inf
    for i in np.argsort(-pontos[:, 1]):
        x_rot, y_rot = pontos[i, 0], min(pontos[i, 1], altura_livre - espaco)
        altura_livre = y_rot
        a_direita = x_rot < 0.7
        ax.annotate(textos[i], xy=(xs[i], ys[i]), xycoords='data',
                    xytext=(x_rot + (0.02 if a_direita else -0.02), y_rot), textcoords='axes fraction',
                    ha='left' if a_direita else 'right', va='center', fontsize=8, color=TINTA,
                    arrowprops={'arrowstyle': '-', 'color': TINTA_SECUNDARIA, 'linewidth': 0.6,
                                'shrinkA': 1, 'shrinkB': 2})


def nome_legivel(nome):
    """'BARAO DE ANTONINA' -> 'Barao de Antonina' (preposições em minúsculas)."""
    minusculas = {'DE', 'DA', 'DO', 'DAS', 'DOS', 'E', 'D'}
    return ' '.join(p.lower() if p in minusculas and i > 0 else p.capitalize() for i, p in enumerate(nome.split()))


fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
for ax, letra, c in zip(axes, 'abc', COVARIAVEIS):
    valores = cook_bloco[c]
    ax.scatter(populacao_mun, valores, s=10, alpha=0.5, color=COR_SEM, linewidths=0, zorder=3)
    ax.axhline(corte_bloco, color=TINTA_SECUNDARIA, linewidth=1, linestyle='--', zorder=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(populacao_mun.min() * 0.6, populacao_mun.max() * 1.8)
    ax.set_ylim(cook_bloco.to_numpy().min() * 0.5, cook_bloco.to_numpy().max() * 3)   # eixo y compartilhado
    top = valores.nlargest(4).index
    rotular_sem_sobrepor(ax, populacao_mun[top].to_numpy(), valores[top].to_numpy(),
                         [nome_legivel(nome_mun) for nome_mun in top])
    ax.set_xlabel("População residente (escala log)")
    ax.set_title(f"({letra}) {ROTULOS_CURTOS[c]}: {num((valores > corte_bloco).sum(), 0)} acima de 4/G")
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel("Distância de Cook do bloco (escala log)")
fig.suptitle(f"Influência de cada município no bloco de cada proporção (NB2 reajustada sem o município; linha: "
             f"4/G, G = {k_municipios})")
fig.tight_layout()
salvar_figura(fig, "fig19_influencia_municipios.png")


e_nb2 = envelope_regioes[NB2]
d_nb2 = dependencia[NB2]
r_top = reajustes[f'Sem os {N_INFLUENTES} municípios mais influentes nas proporções']
registrar_notas("Diagnostico.py", f"""
Diagnóstico no treino para a NB2 principal, a NB2 com harmônicos e o Poisson, como MLG com alpha fixado em alpha_hat.
Resíduos: componente do desvio r_D, desvio padronizado r_D* = r_D / sqrt(1 - h_ii), com h_ii da matriz chapéu do
MLG ponderado, e resíduo quantílico aleatorizado de Dunn e Smyth (1996), r_Q = Phi^(-1)(u), u ~ U(F(y - 1), F(y)),
com semente fixa. Envelope meio-normal (Atkinson, 1985; Paula, 2004): {N_SIMULACOES} amostras Y* do modelo ajustado,
reajuste com a mesma matriz de planejamento e exposição ({mod.NOMES_EXPOSICAO[mod.EXPOSICAO]}), quantis 2,5%, 50% e
97,5% de |r_D*| ordenado; posições
teóricas Phi^(-1)((i + n - 1/8) / (2n + 1/2)). Pontos fora do envelope: NB2 {num(100 * fora[NB2], 1)}%, NB2 +
harmônicos {num(100 * fora[HARM], 1)}%, Poisson {num(100 * fora[POISSON], 1)}%. Na NB2, {num(100 * e_nb2['abaixo'], 1)}%
estão abaixo da faixa e {num(100 * e_nb2['acima'], 1)}% acima; no centro (posições de 5% a 95%) a meia largura da faixa
é de {num(100 * e_nb2['meia_largura_centro'], 1)}% da mediana simulada e o desvio mediano é de
{num(100 * e_nb2['desvio_centro'], 1)}%, enquanto nos 5% maiores o desvio chega a {num(100 * e_nb2['desvio_cauda'], 0)}%.
O percentual fora da faixa reflete sobretudo a faixa estreita com n = {n}; o desvio relevante está na cauda superior.
Influência: alavancagem com corte 2p/n = {num(corte_h, 4)} e distância de Cook com corte 4/n = {num(corte_cook, 5)}.
As simulações tratam as observações como independentes e geram zeros, embora a base só contenha Y >= 1.
Dependência: CCI de r_Q por município (ANOVA de um fator) = {num(d_nb2['cci'], 3)} e autocorrelação de r_Q entre
meses consecutivos = {num(d_nb2['rho1'], 3)} na NB2, com IC de 95% por bootstrap de municípios
({N_BOOTSTRAP_DEPENDENCIA} réplicas); r_Q médio da capital = {num(d_nb2['rq_capital'], 2)}.
Influência por município: como cada proporção ocupa um bloco de parâmetros (spline + indicadora de zero), a
influência é a distância de Cook generalizada do bloco, D_g = d' V^(-1) d / k, com d a variação do bloco ao reajustar
o MLG (alpha fixo) sem o município g, V a covariância agrupada do bloco e k o número de parâmetros, para cada um dos
{k_municipios} municípios; corte de referência 4/G = {num(corte_bloco, 4)}. Reajustes da NB2 (alpha reestimado) sem as
{N_INFLUENTES} obs. de maior Cook, sem os municípios dessas obs., sem os {N_INFLUENTES} municípios de maior distância
de Cook do bloco e sem as obs. com Cook > 4/n, com o Wald agrupado de cada bloco e o IRR da indicadora de zero. Sem
os {N_INFLUENTES} municípios mais influentes: {', '.join(
    f"{c} p {formatar_p(mod.wald_agrupado(r_top['agrup'], mod.termos_proporcao(c))[2])}" for c in COVARIAVEIS)}.
""")

print(f"   -> Observações com maior Cook: {', '.join(influentes['rotulo'].head(5))}")
for nome, r in reajustes.items():
    print(f"   -> {nome}: " + ", ".join(
        f"{c}: bloco p = {mod.wald_agrupado(r['agrup'], mod.termos_proporcao(c))[2]:.3g}, "
        f"IRR zero = {np.exp(r['agrup'].params[c + '_ZERO']):.3f}" for c in COVARIAVEIS))
print("Tabelas: tabela_influentes.tex, tabela_diagnostico_resumo.tex, tabela_envelope.tex, "
      "tabela_dependencia_residuos.tex, tabela_influencia_reajuste.tex")
print("Imagens: fig14_diagnostico_residuos.png, fig15_envelope_meio_normal.png, fig16_influencia.png, "
      "fig19_influencia_municipios.png")
