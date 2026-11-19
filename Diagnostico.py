"""
Diagnóstico dos modelos ajustados no treino: resíduos, envelope simulado, alavancagem e influência.

Modelos: NB2 principal (sem sazonalidade), NB2 com harmônicos e Poisson (contraste), todos como MLG com ligação
log e offset log(N); na BN, alpha fica fixado na estimativa de máxima verossimilhança, como em Modelagem.py.

Resíduos:
    r_D    componente do desvio
    r_D*   desvio padronizado, r_D / sqrt(1 - h_ii)  (dispersão 1 na BN com alpha fixo e na Poisson)
    r_Q    resíduo quantílico aleatorizado (Dunn e Smyth, 1996): u ~ U(F(y - 1), F(y)), r_Q = Phi^{-1}(u),
           com F a acumulada da NB2 (ou da Poisson) com média mu_hat; sob o modelo correto, r_Q ~ N(0, 1)

Envelope (Atkinson, 1985; Paula, 2004): 100 amostras Y* simuladas do modelo ajustado, reajuste com a mesma
fórmula e offset e quantis 2,5%, 50% e 97,5% de |r_D*| ordenado.

Saídas:
    Imagens/fig14_diagnostico_residuos.png, fig15_envelope_meio_normal.png, fig16_influencia.png
    Tabelas/tabela_influentes.tex, tabela_diagnostico_resumo.tex
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

import Modelagem as mod
from comum import (SEMENTE, COVARIAVEIS, ROTULOS_CURTOS, COR_SEM, COR_POISSON, COR_PRINCIPAL, COR_CONTRASTE,
                   TINTA, TINTA_SECUNDARIA, configurar_graficos, salvar_figura, salvar_latex, registrar_notas,
                   rotulo_periodo, num, pct)


N_SIMULACOES = 100
N_ROTULOS = 8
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


def distribuicao(mu, alpha):
    """Distribuição de Y dada a média: Poisson (alpha = None) ou NB2 com Var = mu + alpha * mu^2."""
    if alpha is None:
        return stats.poisson(mu)
    return stats.nbinom(1 / alpha, 1 / (1 + alpha * mu))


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
    dist = distribuicao(mu, alpha)
    u = rng.uniform(dist.cdf(y - 1), dist.cdf(y))
    r_q = stats.norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))   # evita +-inf quando F(y) arredonda para 0 ou 1
    return pd.DataFrame({
        'mu': mu, 'eta': ajuste.model.exog @ ajuste.params.to_numpy(),   # preditor linear sem o offset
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


# FIGURA 14: RESÍDUOS DA NB2 PRINCIPAL

def medias_por_bin(x, r, n_bins=20):
    """Média de r em bins de quantis de x, com IC 95% da média."""
    bins = pd.qcut(x, n_bins, duplicates='drop')
    g = pd.DataFrame({'x': x, 'r': r}).groupby(bins, observed=True)
    out = g.agg(x=('x', 'mean'), media=('r', 'mean'), dp=('r', 'std'), n=('r', 'size'))
    out['ic'] = 1.96 * out['dp'] / np.sqrt(out['n'])
    return out


r = res[NB2]
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

ax = axes[0, 0]
ax.scatter(r['eta'], r['r_q'], s=4, alpha=0.2, color=COR_SEM, linewidths=0, rasterized=True)
b = medias_por_bin(r['eta'].to_numpy(), r['r_q'].to_numpy())
ax.errorbar(b['x'], b['media'], yerr=b['ic'], fmt='o-', color=TINTA, markersize=4, linewidth=1.2, capsize=2,
            label='Média por bin (IC 95%)', zorder=3)
ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1)
ax.set_xlabel("$\\hat\\eta_i$ (preditor linear, sem o offset)")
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
    ax.set_title(f"({letra}) {nome}: {num(100 * fora[nome], 1)}% dos pontos fora do envelope")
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


registrar_notas("Diagnostico.py", f"""
Diagnóstico no treino para a NB2 principal, a NB2 com harmônicos e o Poisson, como MLG com alpha fixado em alpha_hat.
Resíduos: componente do desvio r_D, desvio padronizado r_D* = r_D / sqrt(1 - h_ii), com h_ii da matriz chapéu do
MLG ponderado, e resíduo quantílico aleatorizado de Dunn e Smyth (1996), r_Q = Phi^(-1)(u), u ~ U(F(y - 1), F(y)),
com semente fixa. Envelope meio-normal (Atkinson, 1985; Paula, 2004): {N_SIMULACOES} amostras Y* do modelo ajustado,
reajuste com a mesma matriz de planejamento e offset, quantis 2,5%, 50% e 97,5% de |r_D*| ordenado; posições
teóricas Phi^(-1)((i + n - 1/8) / (2n + 1/2)). Pontos fora do envelope: NB2 {num(100 * fora[NB2], 1)}%, NB2 +
harmônicos {num(100 * fora[HARM], 1)}%, Poisson {num(100 * fora[POISSON], 1)}%. Influência: alavancagem com corte
2p/n = {num(corte_h, 4)} e distância de Cook com corte 4/n = {num(corte_cook, 5)}. As simulações tratam as
observações como independentes e geram zeros, embora a base só contenha Y >= 1.
""")

print(f"   -> Observações com maior Cook: {', '.join(influentes['rotulo'].head(5))}")
print("Tabelas: tabela_influentes.tex, tabela_diagnostico_resumo.tex")
print("Imagens: fig14_diagnostico_residuos.png, fig15_envelope_meio_normal.png, fig16_influencia.png")
