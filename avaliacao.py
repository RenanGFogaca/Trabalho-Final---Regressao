"""
Avaliação do desempenho preditivo dos modelos de Modelagem.py, em duas comparações:
    Famílias (mesmo preditor, sem termos de mês): Poisson, quase-Poisson, BN (NB2) e BN com ligação canônica
    Sazonalidade (BN NB2, ligação log, offset): sem termos de mês, harmônicos sen/cos e efeitos fixos de mês

1. Base de teste (últimos meses): parâmetros estimados em todo o treino, métricas no teste. A versão com
   efeitos fixos de mês fica de fora, pois os meses de teste não aparecem no treino.
2. Validação cruzada 10-fold repetida 5 vezes no treino, com as mesmas partições (por município,
   estratificadas por mesorregião) para todos os modelos; todos os parâmetros são reestimados em cada fold.
3. Curva de complexidade (ordem K dos harmônicos) e decomposição viés-variância por bootstrap paramétrico.

Fora da amostra, a comparação usa o log-score -2 log L preditivo (e a diferença para o melhor modelo), que já
penaliza o sobreajuste; AIC e BIC ficam restritos ao ajuste no treino (Modelagem.py). As demais métricas são o
RMSE e o MAE da taxa por 10 mil habitantes e a cobertura do intervalo de predição de 95%.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from patsy import dmatrices, build_design_matrices
from scipy import stats

import Modelagem as mod
from comum import (PASTA_TABELAS, SEMENTE, COR_POISSON, COR_QUASE, COR_SEM, COR_CANONICA, COR_HARM, COR_MES,
                   TINTA, TINTA_SECUNDARIA, COR_FAIXA, configurar_graficos, salvar_figura, salvar_latex,
                   registrar_notas, rotulo_periodo, num, pct, media_dp)


K_FOLDS = 10
N_REPETICOES = 5
N_BOOTSTRAP = 200

POISSON = 'Poisson'
QUASE = 'Quase-Poisson'
NB_LOG = 'BN (NB2), ligação log'          # sem termos de mês: modelo comum às duas comparações
NB_CAN = 'BN, ligação canônica'
NB_HARM = 'BN (NB2) + harmônicos'
NB_MES = 'BN (NB2) + efeitos de mês'

FAMILIAS = [POISSON, QUASE, NB_LOG, NB_CAN]
FAMILIAS_VEROSSIMILHANCA = [POISSON, NB_LOG, NB_CAN]
SAZONALIDADE = [NB_LOG, NB_HARM, NB_MES]
MODELOS = FAMILIAS + [NB_HARM, NB_MES]
MODELOS_TESTE = [m for m in MODELOS if m != NB_MES]

NOMES_TABELA = {
    POISSON: 'Poisson', QUASE: 'Quase-Poisson',
    NB_LOG: 'Binomial Negativa (NB2), ligação log', NB_CAN: 'Binomial Negativa, ligação canônica',
}
NOMES_SAZONALIDADE = {NB_LOG: 'Sem sazonalidade', NB_HARM: 'Harmônicos (sen/cos)', NB_MES: 'Efeitos fixos de mês'}
CATEGORIAS = ['MESORREGIAO', 'MES_NUM']   # todos os níveis precisam estar no ajuste para haver previsão

df_treino = mod.carregar_treino()
m = mod.ajustar_modelos_treino(df_treino)
FORMULAS_NB2 = {NB_LOG: mod.FORMULA, NB_HARM: mod.FORMULA_HARMONICOS, NB_MES: m.formula_mes}
AJUSTES_TREINO_NB2 = {NB_LOG: m.ajuste_nb2, NB_HARM: m.ajuste_nb2_harm, NB_MES: m.ajuste_nb2_mes}


# FUNÇÕES DE AJUSTE, PREVISÃO E AVALIAÇÃO

def ajustar_modelos(df):
    """Ajusta todos os modelos em df com as mesmas especificações de Modelagem.py."""
    # O ponto de partida (estimativas de todo o treino) só acelera a otimização; o máximo não muda
    ajustes = {modelo: mod.ajusta_nb2(formula, df, start_params=AJUSTES_TREINO_NB2[modelo].params)
               for modelo, formula in FORMULAS_NB2.items()}

    # Poisson e quase-Poisson têm as mesmas estimativas de beta, logo a mesma média prevista
    poi = mod.glm_poisson(mod.FORMULA, df)
    if not poi.converged:
        raise RuntimeError("O ajuste do MLG Poisson não convergiu.")
    ajustes[POISSON] = poi

    y_df, X_df = dmatrices(mod.FORMULA_CANONICA, df, return_type='dataframe')
    alpha_can, beta_can, _ = mod.ajusta_canonica(y_df.iloc[:, 0].to_numpy(dtype=float), X_df.to_numpy(dtype=float))
    ajustes[NB_CAN] = {'desenho': X_df.design_info, 'alpha': alpha_can, 'beta': beta_can}
    return ajustes


def media_prevista(ajustes, modelo, df):
    """Média prevista; na ligação canônica, NaN onde a média não é definida (eta >= 0)."""
    if modelo == NB_CAN:
        can = ajustes[NB_CAN]
        X = np.asarray(build_design_matrices([can['desenho']], df)[0], dtype=float)
        eta = X @ can['beta']
        definida = eta < 0
        mu = np.full(len(df), np.nan)
        mu[definida] = mod.media_canonica(eta[definida], can['alpha'])
        return mu
    # Ligação log: mesma codificação do ajuste (níveis e categorias de referência) via fórmula
    ajuste = ajustes[POISSON if modelo == QUASE else modelo]
    return np.asarray(ajuste.predict(df, offset=df['LOG_POP']))


def distribuicao_preditiva(modelo, mu, ajustes):
    """Distribuição de Y dada a média prevista (None para o quase-Poisson, que não tem verossimilhança)."""
    if modelo == POISSON:
        return stats.poisson(mu)
    if modelo == QUASE:
        return None
    alpha = ajustes[NB_CAN]['alpha'] if modelo == NB_CAN else ajustes[modelo].params['alpha']
    return stats.nbinom(1 / alpha, 1 / (1 + alpha * mu))   # NB2: Var(Y) = mu + alpha * mu^2


def n_parametros(ajustes, modelo):
    if modelo == POISSON:
        return len(ajustes[POISSON].params)
    if modelo == QUASE:
        return len(ajustes[POISSON].params) + 1   # + phi
    if modelo == NB_CAN:
        return len(ajustes[NB_CAN]['beta']) + 1   # + alpha
    return len(ajustes[modelo].params)            # NB2: inclui alpha


def avaliar(ajustes, df, modelos):
    """Métricas fora da amostra de cada modelo, calculadas nas mesmas observações para todos."""
    mus = {modelo: media_prevista(ajustes, modelo, df) for modelo in modelos}
    comuns = np.all([np.isfinite(mu) for mu in mus.values()], axis=0)
    y = df['TOTAL_MULTAS'].to_numpy(dtype=float)[comuns]
    pop = df['POPULACAO'].to_numpy(dtype=float)[comuns]
    n = len(y)

    linhas = []
    for modelo in modelos:
        mu = mus[modelo][comuns]
        erro_taxa = (y - mu) / pop * 1e4   # erro na taxa de multas por 10 mil habitantes
        linha = {'modelo': modelo, 'k': n_parametros(ajustes, modelo), 'n': n, 'n_excluidas': int((~comuns).sum()),
                 'llf': np.nan, 'menos2ll': np.nan,
                 'RMSE': np.sqrt(np.mean(erro_taxa ** 2)), 'MAE': np.mean(np.abs(erro_taxa)), 'cobertura': np.nan}
        dist = distribuicao_preditiva(modelo, mu, ajustes)
        if dist is not None:
            llf = dist.logpmf(y).sum()
            linha.update(llf=llf, menos2ll=-2 * llf,
                         cobertura=np.mean((y >= dist.ppf(0.025)) & (y <= dist.ppf(0.975))))
        linhas.append(linha)
    return pd.DataFrame(linhas), mus


def com_deltas(resultados, modelos, chaves=()):
    """Linhas dos modelos dados, com Delta(-2 log L) em relação ao melhor entre eles (no mesmo fold)."""
    r = resultados[resultados['modelo'].isin(modelos)].copy()
    minimo = r.groupby(list(chaves))['menos2ll'].transform('min') if chaves else r['menos2ll'].min()
    r['d_menos2ll'] = r['menos2ll'] - minimo
    return r


METRICAS = ['llf', 'menos2ll', 'd_menos2ll', 'RMSE', 'MAE', 'cobertura']


def resumir_cv(modelos):
    """Média e DP das métricas nos folds (Delta pareado dentro da comparação) e nº de folds com menor -2 log L."""
    r = com_deltas(resultados_cv, modelos, chaves=('repeticao', 'fold'))
    resumo = r.groupby('modelo', sort=False)[METRICAS].agg(['mean', 'std']).loc[modelos]
    melhor = (r['d_menos2ll'] == 0).groupby(r['modelo'], sort=False).sum().loc[modelos]
    return resumo, melhor


def md(resumo, modelo, metrica, **kwargs):
    return media_dp(resumo.loc[modelo, (metrica, 'mean')], resumo.loc[modelo, (metrica, 'std')], **kwargs)


def sortear_particoes(df, k, n_repeticoes, semente):
    """Fold de cada observação em cada repetição (matriz n_repeticoes x n_obs).

    Os municípios são embaralhados e distribuídos em rodízio dentro de cada mesorregião: cada fold recebe a
    mesma fração dos municípios de cada mesorregião e todos os meses de um município ficam no mesmo fold.
    """
    rng = np.random.default_rng(semente)
    municipios = df[['MUNICIPIO_CLEAN', 'MESORREGIAO']].drop_duplicates()
    particoes = np.empty((n_repeticoes, len(df)), dtype=int)
    for r in range(n_repeticoes):
        embaralhados = municipios.iloc[rng.permutation(len(municipios))]
        embaralhados = embaralhados.sort_values('MESORREGIAO', kind='stable')
        fold = pd.Series(np.arange(len(embaralhados)) % k, index=embaralhados['MUNICIPIO_CLEAN'])
        particoes[r] = df['MUNICIPIO_CLEAN'].map(fold).to_numpy()
    return particoes


# 1. DESEMPENHO NA BASE DE TESTE (parâmetros de todo o treino)

caminho_teste = os.path.join(mod.PASTA_DADOS, "df_teste.parquet")
if not os.path.exists(caminho_teste):
    raise FileNotFoundError(f"Base de teste não encontrada em {caminho_teste}. Rode EDA.py para gerá-la.")

df_teste = mod.adiciona_termos_sazonais(pd.read_parquet(caminho_teste))
meso_novas = set(df_teste['MESORREGIAO']) - set(df_treino['MESORREGIAO'])
if meso_novas:
    raise ValueError(f"Mesorregiões ausentes no treino não podem ser previstas: {sorted(meso_novas)}")

ajustes_treino = {
    **AJUSTES_TREINO_NB2,
    POISSON: m.modelo_poi,
    NB_CAN: {'desenho': m.X_df.design_info, 'alpha': m.alpha_can, 'beta': m.beta_can},
}
avaliacao_teste, _ = avaliar(ajustes_treino, df_teste, MODELOS_TESTE)
n_teste = len(df_teste)
meses_teste = [rotulo_periodo(p) for p in sorted(df_teste['PERIODO'].unique())]
if avaliacao_teste['n_excluidas'].iloc[0]:
    raise RuntimeError(f"Ligação canônica: {avaliacao_teste['n_excluidas'].iloc[0]} observações de teste com "
                       "eta >= 0 (média indefinida).")

teste_familias = com_deltas(avaliacao_teste, FAMILIAS).set_index('modelo')
teste_sazonalidade = com_deltas(avaliacao_teste, [NB_LOG, NB_HARM]).set_index('modelo')

print(f"\nBase de teste: {n_teste} observações | meses: {meses_teste}")
for _, linha in avaliacao_teste.iterrows():
    print(f"   -> {linha['modelo']}: -2 log L = {linha['menos2ll']:.2f} | RMSE = {linha['RMSE']:.2f} | "
          f"MAE = {linha['MAE']:.2f} | cobertura IP 95% = {linha['cobertura']:.3f}")
print(f"   -> {NB_MES}: sem previsão (meses de teste ausentes do treino)")


# 2. VALIDAÇÃO CRUZADA 10-FOLD REPETIDA 5 VEZES (MESMAS PARTIÇÕES PARA TODOS OS MODELOS)

particoes = sortear_particoes(df_treino, K_FOLDS, N_REPETICOES, SEMENTE)
print(f"\nValidação cruzada: {K_FOLDS} folds x {N_REPETICOES} repetições (semente {SEMENTE}), "
      "folds por município estratificados por mesorregião")

resultados_cv = []
municipios_sem_previsao = set()
mu_fora_fold = {modelo: np.full((N_REPETICOES, len(df_treino)), np.nan) for modelo in MODELOS}
for r in range(N_REPETICOES):
    for f in range(K_FOLDS):
        validacao = particoes[r] == f
        df_ajuste, df_validacao = df_treino[~validacao], df_treino[validacao]
        for coluna in CATEGORIAS:
            if df_ajuste[coluna].nunique() < df_treino[coluna].nunique():
                raise ValueError(f"Repetição {r + 1}, fold {f + 1}: nível de {coluna} ausente do ajuste.")

        ajustes = ajustar_modelos(df_ajuste)
        res, mus = avaliar(ajustes, df_validacao, MODELOS)
        res.insert(0, 'repeticao', r + 1)
        res.insert(1, 'fold', f + 1)
        resultados_cv.append(res)
        for modelo in MODELOS:
            mu_fora_fold[modelo][r, validacao] = mus[modelo]
        municipios_sem_previsao |= set(df_validacao.loc[np.isnan(mus[NB_CAN]), 'MUNICIPIO_CLEAN'])
    print(f"   -> Repetição {r + 1}/{N_REPETICOES} concluída")

resultados_cv = pd.concat(resultados_cv, ignore_index=True)
resultados_cv.to_csv(os.path.join(PASTA_TABELAS, "cv_resultados_folds.csv"), index=False)

n_folds_total = K_FOLDS * N_REPETICOES
por_fold = resultados_cv[resultados_cv['modelo'] == POISSON]
n_excluidas_total = int(por_fold['n_excluidas'].sum())
n_folds_com_exclusao = int((por_fold['n_excluidas'] > 0).sum())
k_por_modelo = resultados_cv.groupby('modelo')['k'].first()

resumo_familias, melhor_familias = resumir_cv(FAMILIAS)
resumo_sazonalidade, melhor_sazonalidade = resumir_cv(SAZONALIDADE)
for titulo, resumo, melhor in [('Famílias', resumo_familias, melhor_familias),
                               ('Sazonalidade', resumo_sazonalidade, melhor_sazonalidade)]:
    print(f"   {titulo}:")
    for modelo in resumo.index:
        s = resumo.loc[modelo]
        print(f"   -> {modelo}: -2 log L = {s[('menos2ll', 'mean')]:.2f} | Delta = {s[('d_menos2ll', 'mean')]:.2f} | "
              f"RMSE = {s[('RMSE', 'mean')]:.2f} | MAE = {s[('MAE', 'mean')]:.2f} | "
              f"cobertura = {s[('cobertura', 'mean')]:.3f} | melhor em {melhor[modelo]}/{n_folds_total} folds")
if n_excluidas_total:
    print(f"   -> Ligação canônica sem média definida em {n_excluidas_total} observações de validação "
          f"({n_folds_com_exclusao} folds; municípios: {sorted(municipios_sem_previsao)})")


# 3. CURVA DE COMPLEXIDADE: ORDEM DOS HARMÔNICOS SAZONAIS (DADOS REAIS)
# Complexidade = número K de pares sen/cos de frequência k/12 no preditor da NB2. Com 10 meses distintos no
# treino, só são identificáveis K <= 4 (intercepto + 2K <= 10). Erro no treino (dentro da amostra), na validação
# cruzada (municípios novos, mesmos meses; mesmas partições) e no teste (meses novos).
print("\nCurva de complexidade (ordem dos harmônicos)...")

n_meses_treino = df_treino['MES_NUM'].nunique()
ORDENS = list(range((n_meses_treino - 1) // 2 + 1))


def formula_harmonicos(K):
    return mod.FORMULA + ''.join(
        f" + np.sin(2 * np.pi * {k} * MES_NUM / 12) + np.cos(2 * np.pi * {k} * MES_NUM / 12)"
        for k in range(1, K + 1)
    )


FORMULAS_K = {K: formula_harmonicos(K) for K in ORDENS}


def erro_nb2(ajuste, df):
    """-log-verossimilhança média por observação e RMSE da taxa por 10 mil hab."""
    mu = np.asarray(ajuste.predict(df, offset=df['LOG_POP']))
    y = df['TOTAL_MULTAS'].to_numpy(dtype=float)
    alpha = ajuste.params['alpha']
    nll = -stats.nbinom(1 / alpha, 1 / (1 + alpha * mu)).logpmf(y).mean()
    rmse = np.sqrt(np.mean(((y - mu) / df['POPULACAO'].to_numpy(dtype=float) * 1e4) ** 2))
    return nll, rmse


TREINO, VALIDACAO, TESTE_FORA = 'Treino', 'Validação cruzada', 'Teste'
ajustes_K = {K: mod.ajusta_nb2(FORMULAS_K[K], df_treino) for K in ORDENS}
linhas_curva = []
for K in ORDENS:
    for conjunto, df in [(TREINO, df_treino), (TESTE_FORA, df_teste)]:
        nll, rmse = erro_nb2(ajustes_K[K], df)
        linhas_curva.append({'K': K, 'conjunto': conjunto, 'nll': nll, 'rmse': rmse})
for r in range(N_REPETICOES):
    for f in range(K_FOLDS):
        validacao = particoes[r] == f
        for K in ORDENS:
            ajuste = mod.ajusta_nb2(FORMULAS_K[K], df_treino[~validacao], start_params=ajustes_K[K].params)
            nll, rmse = erro_nb2(ajuste, df_treino[validacao])
            linhas_curva.append({'K': K, 'conjunto': VALIDACAO, 'nll': nll, 'rmse': rmse})

curva = (pd.DataFrame(linhas_curva).groupby(['conjunto', 'K'])[['nll', 'rmse']].agg(['mean', 'std']).sort_index())
for conjunto in (TREINO, VALIDACAO, TESTE_FORA):
    nll = curva.loc[conjunto, ('nll', 'mean')]
    print(f"   -> {conjunto}: -LL média por K = {np.round(nll.to_numpy(), 4)} | menor em K = {nll.idxmin()}")


# 4. DECOMPOSIÇÃO VIÉS-VARIÂNCIA POR BOOTSTRAP PARAMÉTRICO
# Processo gerador fixado: NB2 com efeitos fixos dos 12 meses, ajustada em treino + teste. Em cada réplica, novas
# contagens dos meses de treino são simuladas, os modelos de ordem K são reajustados e preveem a taxa nos meses
# de treino (interpolação) e de teste (extrapolação). Erro quadrático esperado = ruído + viés^2 + variância.
print(f"Decomposição viés-variância ({N_BOOTSTRAP} réplicas de bootstrap paramétrico)...")

df_completo = pd.concat([df_treino, df_teste], ignore_index=True)
verdade = mod.ajusta_nb2(mod.FORMULA + " + C(MES_NUM)", df_completo)
alpha_verdade = verdade.params['alpha']

MESES_TREINO, MESES_TESTE = 'Meses de treino (interpolação)', 'Meses de teste (extrapolação)'
pontos = {MESES_TREINO: df_treino, MESES_TESTE: df_teste}
populacao_pontos = {c: d['POPULACAO'].to_numpy(dtype=float) for c, d in pontos.items()}
mu_verdade = {c: np.asarray(verdade.predict(d, offset=d['LOG_POP'])) for c, d in pontos.items()}
taxa_verdade = {c: mu_verdade[c] / populacao_pontos[c] * 1e4 for c in pontos}
ruido = {c: np.mean((mu_verdade[c] + alpha_verdade * mu_verdade[c] ** 2) / populacao_pontos[c] ** 2 * 1e8)
         for c in pontos}

rng_boot = np.random.default_rng(SEMENTE)
previsoes = {c: {K: np.full((N_BOOTSTRAP, len(d)), np.nan) for K in ORDENS} for c, d in pontos.items()}
falhas = 0
df_simulado = df_treino.copy()
mu_simulacao = mu_verdade[MESES_TREINO]
for b in range(N_BOOTSTRAP):
    df_simulado['TOTAL_MULTAS'] = rng_boot.negative_binomial(1 / alpha_verdade, 1 / (1 + alpha_verdade * mu_simulacao))
    for K in ORDENS:
        try:
            ajuste = mod.ajusta_nb2(FORMULAS_K[K], df_simulado, start_params=ajustes_K[K].params)
        except RuntimeError:
            falhas += 1
            continue
        for c, d in pontos.items():
            previsoes[c][K][b] = np.asarray(ajuste.predict(d, offset=d['LOG_POP'])) / populacao_pontos[c] * 1e4
    if (b + 1) % 50 == 0:
        print(f"   -> {b + 1}/{N_BOOTSTRAP} réplicas")

linhas_decomp = []
for c in pontos:
    for K in ORDENS:
        f_boot = previsoes[c][K]
        vies2 = np.mean((np.nanmean(f_boot, axis=0) - taxa_verdade[c]) ** 2)
        variancia = np.mean(np.nanvar(f_boot, axis=0))
        total = vies2 + variancia + ruido[c]
        linhas_decomp.append({'conjunto': c, 'K': K, 'vies2': vies2, 'variancia': variancia, 'ruido': ruido[c],
                              'redutivel': vies2 + variancia, 'total': total,
                              'fracao_redutivel': (vies2 + variancia) / total})
decomposicao = pd.DataFrame(linhas_decomp).set_index(['conjunto', 'K'])
for c in pontos:
    dc = decomposicao.loc[c]
    print(f"   -> {c}: viés² = {np.round(dc['vies2'].to_numpy(), 2)} | variância = "
          f"{np.round(dc['variancia'].to_numpy(), 2)} | menor viés² + variância em K = {dc['redutivel'].idxmin()}")
if falhas:
    print(f"   -> {falhas} ajustes sem convergência descartados")


# 5. TABELAS
print("\nExportando tabelas...")

nota_exclusao = (f" A ligação canônica não define a média para {n_excluidas_total} observações de validação, retiradas "
                 "de todos os modelos nesses folds." if n_excluidas_total else "")

# Famílias, base de teste
teste_vero = teste_familias.loc[FAMILIAS_VEROSSIMILHANCA]
salvar_latex(
    pd.DataFrame({
        'Modelo': [NOMES_TABELA[x] for x in FAMILIAS_VEROSSIMILHANCA],
        'Parâmetros': [num(v, 0) for v in teste_vero['k']],
        'Log-verossimilhança': [num(v, 2) for v in teste_vero['llf']],
        '$-2\\log L$': [num(v, 2) for v in teste_vero['menos2ll']],
        '$\\Delta(-2\\log L)$': [num(v, 2) for v in teste_vero['d_menos2ll']],
    }),
    "tabela_comparacao_teste.tex",
    caption=(f"Log-score na base de teste ($n = {num(n_teste, 0, matematico=True)}$; {' e '.join(meses_teste)}), com "
             "parâmetros do treino. $\\Delta$: diferença para o menor valor. O quase-Poisson não tem verossimilhança."),
    label="tab:comparacao_teste",
)

# Famílias, validação cruzada: log-score
salvar_latex(
    pd.DataFrame({
        'Modelo': [NOMES_TABELA[x] for x in FAMILIAS_VEROSSIMILHANCA],
        '$-2\\log L$': [md(resumo_familias, x, 'menos2ll') for x in FAMILIAS_VEROSSIMILHANCA],
        '$\\Delta(-2\\log L)$': [md(resumo_familias, x, 'd_menos2ll') for x in FAMILIAS_VEROSSIMILHANCA],
        'Menor $-2\\log L$ (folds)': [f"{melhor_familias[x]}/{n_folds_total}" for x in FAMILIAS_VEROSSIMILHANCA],
    }),
    "tabela_cv_verossimilhanca.tex",
    caption=(f"Log-score na validação cruzada {K_FOLDS}-fold $\\times$ {N_REPETICOES}: média (DP) nos {n_folds_total} "
             "folds; $\\Delta$ pareado em relação ao melhor modelo do fold." + nota_exclusao),
    label="tab:cv_verossimilhanca",
)

# Famílias, validação cruzada: erro da média e cobertura
salvar_latex(
    pd.DataFrame({
        'Modelo': [NOMES_TABELA[x] for x in FAMILIAS],
        'RMSE': [md(resumo_familias, x, 'RMSE') for x in FAMILIAS],
        'MAE': [md(resumo_familias, x, 'MAE') for x in FAMILIAS],
        'Cobertura IP 95\\%': [md(resumo_familias, x, 'cobertura', casas=1, escala=100, sufixo="\\%") for x in FAMILIAS],
    }),
    "tabela_cv_previsao.tex",
    caption=(f"Erro de previsão da taxa por 10 mil hab. (RMSE, MAE) e cobertura do intervalo de predição de 95\\% na "
             f"validação cruzada: média (DP) nos {n_folds_total} folds. O quase-Poisson não tem intervalo de predição."),
    label="tab:cv_previsao",
)

# Sazonalidade, base de teste
linhas = []
for x in SAZONALIDADE:
    if x in teste_sazonalidade.index:
        t = teste_sazonalidade.loc[x]
        linhas.append([NOMES_SAZONALIDADE[x], num(k_por_modelo[x], 0), num(t['menos2ll'], 2), num(t['d_menos2ll'], 2),
                       num(t['RMSE'], 2), num(t['MAE'], 2), pct(t['cobertura'])])
    else:
        linhas.append([NOMES_SAZONALIDADE[x], num(k_por_modelo[x], 0)] + ['--'] * 5)
salvar_latex(
    pd.DataFrame(linhas, columns=['Versão', 'Parâmetros', '$-2\\log L$', '$\\Delta(-2\\log L)$', 'RMSE', 'MAE',
                                  'Cobertura IP 95\\%']),
    "tabela_sazonalidade_teste.tex",
    caption=(f"NB2 com e sem termos de mês na base de teste ({' e '.join(meses_teste)}), com parâmetros do treino. Os "
             "efeitos fixos de mês não preveem meses ausentes do treino."),
    label="tab:sazonalidade_teste",
)

# Sazonalidade, validação cruzada
salvar_latex(
    pd.DataFrame({
        'Versão': [NOMES_SAZONALIDADE[x] for x in SAZONALIDADE],
        '$-2\\log L$': [md(resumo_sazonalidade, x, 'menos2ll') for x in SAZONALIDADE],
        '$\\Delta(-2\\log L)$': [md(resumo_sazonalidade, x, 'd_menos2ll') for x in SAZONALIDADE],
        'Menor $-2\\log L$': [f"{melhor_sazonalidade[x]}/{n_folds_total}" for x in SAZONALIDADE],
        'RMSE': [md(resumo_sazonalidade, x, 'RMSE') for x in SAZONALIDADE],
        'Cobertura IP 95\\%': [md(resumo_sazonalidade, x, 'cobertura', casas=1, escala=100, sufixo="\\%")
                               for x in SAZONALIDADE],
    }),
    "tabela_sazonalidade_cv.tex",
    caption=(f"NB2 com e sem termos de mês na validação cruzada: média (DP) nos {n_folds_total} folds; $\\Delta$ "
             "pareado em relação à melhor versão do fold."),
    label="tab:sazonalidade_cv",
)

# Curva de complexidade
n_param_sazonais = {K: 2 * K for K in ORDENS}
tab_curva = pd.DataFrame(
    [[num(K, 0), num(n_param_sazonais[K], 0),
      num(curva.loc[(TREINO, K), ('nll', 'mean')], 4),
      media_dp(curva.loc[(VALIDACAO, K), ('nll', 'mean')], curva.loc[(VALIDACAO, K), ('nll', 'std')], casas=4),
      num(curva.loc[(TESTE_FORA, K), ('nll', 'mean')], 4),
      num(curva.loc[(TREINO, K), ('rmse', 'mean')], 2),
      media_dp(curva.loc[(VALIDACAO, K), ('rmse', 'mean')], curva.loc[(VALIDACAO, K), ('rmse', 'std')]),
      num(curva.loc[(TESTE_FORA, K), ('rmse', 'mean')], 2)]
     for K in ORDENS],
    columns=pd.MultiIndex.from_tuples([
        ('', '$K$'), ('', 'Parâm. sazonais'),
        ('$-$Log-veross. média', TREINO), ('$-$Log-veross. média', VALIDACAO), ('$-$Log-veross. média', TESTE_FORA),
        ('RMSE da taxa', TREINO), ('RMSE da taxa', VALIDACAO), ('RMSE da taxa', TESTE_FORA),
    ]),
)
salvar_latex(
    tab_curva, "tabela_curva_complexidade.tex",
    caption=(f"Curva de complexidade da NB2 segundo a ordem $K$ dos harmônicos ($K \\leq {max(ORDENS)}$ com "
             f"{n_meses_treino} meses de treino): erro no treino, na validação cruzada (média, DP) e no teste."),
    label="tab:curva_complexidade",
)

# Decomposição viés-variância (formato longo: conjunto e K nas linhas)
linhas = []
for c in pontos:
    for i, K in enumerate(ORDENS):
        dk = decomposicao.loc[(c, K)]
        linhas.append([c if i == 0 else '', num(K, 0), num(dk['vies2'], 2), num(dk['variancia'], 2),
                       num(dk['redutivel'], 2), num(dk['ruido'], 1), pct(dk['fracao_redutivel'], 2)])
salvar_latex(
    pd.DataFrame(linhas, columns=['Conjunto de pontos', '$K$', 'Viés$^2$', 'Variância', 'Viés$^2$ + var.', 'Ruído',
                                  'Fração redutível']),
    "tabela_vies_variancia.tex",
    caption=(f"Decomposição do erro quadrático esperado da taxa prevista por bootstrap paramétrico ({N_BOOTSTRAP} "
             "réplicas). Fração redutível: (viés$^2$ + variância) / erro total."),
    label="tab:vies_variancia",
)

# Resumo completo para consulta
with open(os.path.join(PASTA_TABELAS, "resumo_avaliacao.txt"), "w", encoding="utf-8") as f:
    f.write(f"DESEMPENHO NA BASE DE TESTE (n = {n_teste}, {', '.join(meses_teste)}; parametros do treino)\n")
    f.write("Log-score: -2 log L preditivo (menor e melhor); d_menos2ll = diferenca para o melhor da comparacao\n")
    f.write(f"{NB_MES}: sem previsao (meses de teste ausentes do treino)\n\n")
    f.write("Familias:\n")
    f.write(teste_familias.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write("\n\nSazonalidade:\n")
    f.write(teste_sazonalidade.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\n\nVALIDACAO CRUZADA {K_FOLDS}-FOLD REPETIDA {N_REPETICOES} VEZES (semente {SEMENTE})\n")
    f.write("Folds por municipio, estratificados por mesorregiao; mesmas particoes para todos os modelos.\n")
    f.write("RMSE e MAE na taxa por 10 mil habitantes; cobertura do intervalo de predicao de 95%.\n")
    for titulo, resumo, melhor in [('FAMILIAS', resumo_familias, melhor_familias),
                                   ('SAZONALIDADE (NB2)', resumo_sazonalidade, melhor_sazonalidade)]:
        f.write(f"\n{titulo} (Delta pareado em relacao ao melhor da comparacao em cada fold)\n\n")
        f.write(resumo.to_string(float_format=lambda v: f"{v:.4f}"))
        f.write("\n\nFolds com o menor -2 log L:\n")
        f.write(melhor.to_string())
        f.write("\n")
    f.write(f"\nObservacoes de validacao sem media definida na ligacao canonica (eta >= 0): {n_excluidas_total} "
            f"em {n_folds_com_exclusao} folds (retiradas da avaliacao de todos os modelos nesses folds)\n")
    if municipios_sem_previsao:
        f.write(f"Municipios afetados: {', '.join(sorted(municipios_sem_previsao))}\n")
    f.write("\nResultados por fold: cv_resultados_folds.csv\n")
    f.write("\nCURVA DE COMPLEXIDADE (NB2 com harmonicos de ordem K; dados reais)\n\n")
    f.write(curva.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\n\nDECOMPOSICAO VIES-VARIANCIA (bootstrap parametrico, {N_BOOTSTRAP} replicas; "
            f"verdade: NB2 com efeitos fixos dos 12 meses, alpha = {alpha_verdade:.6f})\n")
    f.write("Erro quadratico da taxa por 10 mil hab.; total = vies2 + variancia + ruido\n\n")
    f.write(decomposicao.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\nAjustes sem convergencia descartados: {falhas}\n")
    f.write("\nFigura 11: a versao com efeitos fixos de mes foi omitida porque, no treino, a media dos seus residuos\n"
            "em cada mes e aproximadamente zero por construcao.\n")

registrar_notas("avaliacao.py", f"""
Base de teste: {n_teste} observações de {' e '.join(meses_teste)}, previstas com os parâmetros estimados em todo o
treino. A versão com efeitos fixos de mês não prevê meses ausentes do treino e fica de fora do teste.
Validação cruzada: {K_FOLDS}-fold repetida {N_REPETICOES} vezes (semente {SEMENTE}) no treino. Cada fold reúne
municípios inteiros (todos os seus meses), estratificados por mesorregião, e as partições são as mesmas para todos
os modelos, de modo que as comparações são pareadas por fold; todos os parâmetros, inclusive alpha, são
reestimados nos 9 folds de ajuste. Média de {num(por_fold['n'].mean(), 0)} observações por fold de validação.
Log-score: -2 log L preditivo, com a log-verossimilhança da distribuição ajustada avaliada nas observações fora do
ajuste; Delta é a diferença para o melhor modelo da comparação no mesmo fold (ou no teste). Por ser fora da
amostra, o log-score já penaliza o sobreajuste, e AIC/BIC ficam restritos ao ajuste no treino.
RMSE e MAE: erro de previsão da taxa por 10 mil habitantes, (y_i - mu_i_hat) / N_i * 10^4. Cobertura: proporção das
observações dentro do intervalo de predição de 95% (quantis 2,5% e 97,5% da distribuição preditiva); o
quase-Poisson não especifica distribuição e não tem log-score nem intervalo. Poisson e quase-Poisson têm a mesma
média prevista.
Ligação canônica: só define a média quando eta < 0. Nos folds em que a validação contém municípios grandes, isso
falha para {n_excluidas_total} observações ({n_folds_com_exclusao} folds; {', '.join(sorted(municipios_sem_previsao))}),
retiradas da avaliação de todos os modelos nesses folds para manter a comparação.
Curva de complexidade: NB2 com K pares de harmônicos sen/cos de frequência k/12 (k = 1..K), K = 0..{max(ORDENS)};
erro medido pela -log-verossimilhança média por observação e pelo RMSE da taxa.
Viés-variância: bootstrap paramétrico com {N_BOOTSTRAP} réplicas. Processo gerador: NB2 com efeitos fixos dos 12
meses ajustada em treino e teste (alpha = {num(alpha_verdade, 4)}). Em cada réplica as contagens dos meses de treino
são simuladas e os modelos reajustados; viés^2 e variância das previsões da taxa são medidos em relação à taxa
verdadeira, nos meses de treino (interpolação) e de teste (extrapolação), e o ruído é Var(Y_i)/N_i^2. A simulação
não reproduz a correlação entre os meses de um mesmo município.
""")


# 6. GRÁFICOS
print("Gerando gráficos...")
configurar_graficos()

CORES = {POISSON: COR_POISSON, QUASE: COR_QUASE, NB_LOG: COR_SEM, NB_CAN: COR_CANONICA, NB_MES: COR_MES,
         NB_HARM: COR_HARM}
ROTULOS_CURTOS = {POISSON: 'Poisson', QUASE: 'Quase-\nPoisson', NB_LOG: 'BN\nligação log',
                  NB_CAN: 'BN\nligação canônica', NB_HARM: 'BN +\nharmônicos', NB_MES: 'BN +\nefeitos de mês'}
SEM_VEROSSIMILHANCA = 'sem\nverossimilhança'


def painel_folds(ax, modelos, valores, notas, titulo, rotulo_y, rotulos=ROTULOS_CURTOS):
    """Boxplot dos valores por fold de cada modelo, com os folds sobrepostos como pontos."""
    rng = np.random.default_rng(0)   # apenas para espalhar os pontos na horizontal
    for i, modelo in enumerate(modelos):
        if modelo in notas:
            ax.text(i, 0.5, notas[modelo], transform=ax.get_xaxis_transform(),
                    ha='center', va='center', fontsize=9, color=TINTA_SECUNDARIA)
            continue
        v = valores[modelo].dropna().to_numpy()
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={'facecolor': CORES[modelo], 'alpha': 0.25, 'edgecolor': CORES[modelo]},
                   whiskerprops={'color': CORES[modelo]}, capprops={'color': CORES[modelo]},
                   medianprops={'color': TINTA, 'linewidth': 1.5})
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=12, color=CORES[modelo], alpha=0.8, linewidths=0,
                   zorder=3)
    ax.set_xticks(range(len(modelos)), [rotulos[x] for x in modelos])
    ax.set_xlim(-0.6, len(modelos) - 0.4)
    ax.grid(axis='x', visible=False)
    ax.set_title(titulo)
    ax.set_ylabel(rotulo_y)


por_modelo = {x: resultados_cv.loc[resultados_cv['modelo'] == x].set_index(['repeticao', 'fold']) for x in MODELOS}


def diferenca_pareada(metrica, referencia):
    """Diferença da métrica em relação ao modelo de referência, fold a fold."""
    return {x: por_modelo[x][metrica] - por_modelo[referencia][metrica] for x in MODELOS}


# Figura 7: famílias, distribuição das métricas nos folds de validação
dif_logscore = diferenca_pareada('menos2ll', NB_LOG)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
painel_folds(axes[0, 0], FAMILIAS, dif_logscore, {QUASE: SEM_VEROSSIMILHANCA, NB_LOG: 'referência\n($\\Delta$ = 0)'},
             "(a) $-2\\log L$ preditivo em relação à BN (NB2) com ligação log", "$\\Delta(-2\\log L)$ no fold (escala log)")
positivos = all((dif_logscore[x] > 0).all() for x in (POISSON, NB_CAN))
axes[0, 0].set_yscale('log' if positivos else 'symlog')
painel_folds(axes[0, 1], FAMILIAS, {x: por_modelo[x]['RMSE'] for x in FAMILIAS}, {},
             "(b) RMSE da taxa prevista", "Multas por 10 mil hab.")
painel_folds(axes[1, 0], FAMILIAS, {x: por_modelo[x]['MAE'] for x in FAMILIAS}, {},
             "(c) MAE da taxa prevista", "Multas por 10 mil hab.")
painel_folds(axes[1, 1], FAMILIAS, {x: por_modelo[x]['cobertura'] for x in FAMILIAS}, {QUASE: SEM_VEROSSIMILHANCA},
             "(d) Cobertura do intervalo de predição de 95%", "Proporção das observações")
axes[1, 1].axhline(0.95, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
axes[1, 1].text(-0.5, 0.955, 'nível nominal (95%)', ha='left', va='bottom', fontsize=9, color=TINTA_SECUNDARIA)
axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1.0))
fig.suptitle(f"Validação cruzada {K_FOLDS}-fold repetida {N_REPETICOES} vezes: métricas nos {n_folds_total} folds")
fig.tight_layout()
salvar_figura(fig, "fig7_cv_metricas.png")

# Figura 8: famílias, taxa observada x taxa prevista fora do fold (média das repetições)
populacao = df_treino['POPULACAO'].to_numpy(dtype=float)
taxa_obs = df_treino['TOTAL_MULTAS'].to_numpy(dtype=float) / populacao * 1e4
paineis = [(POISSON, '(a) Poisson e quase-Poisson'), (NB_LOG, '(b) BN (NB2), ligação log'),
           (NB_CAN, '(c) BN, ligação canônica')]
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
for ax, (modelo, titulo) in zip(axes, paineis):
    mu_medio = pd.DataFrame(mu_fora_fold[modelo]).mean(axis=0).to_numpy()   # ignora repetições sem previsão
    taxa_prev = mu_medio / populacao * 1e4
    ok = np.isfinite(taxa_prev)
    ax.scatter(taxa_prev[ok], taxa_obs[ok], s=5, alpha=0.25, color=CORES[modelo], linewidths=0, rasterized=True)
    decis = pd.DataFrame({'prev': taxa_prev[ok], 'obs': taxa_obs[ok]})
    medias = decis.groupby(pd.qcut(decis['prev'], 10), observed=True).mean()
    ax.plot(medias['prev'], medias['obs'], 'o-', color=TINTA, markersize=5, linewidth=1.2, markeredgecolor='white',
            label='Média por decil da taxa prevista', zorder=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(titulo)
    ax.set_xlabel("Taxa prevista fora do fold (por 10 mil hab.)")
limites = [min(ax.get_xlim()[0] for ax in axes), max(ax.get_xlim()[1] for ax in axes)]
for ax in axes:
    ax.plot(limites, limites, color=TINTA_SECUNDARIA, linewidth=1, label='Identidade', zorder=2)
axes[0].set_ylabel("Taxa observada (por 10 mil hab.)")
axes[0].legend(loc='upper left', frameon=True, fontsize=9)
fig.suptitle("Taxa observada x taxa prevista na validação cruzada (média das repetições)")
fig.tight_layout()
salvar_figura(fig, "fig8_cv_observado_previsto.png")

# Figura 9: sazonalidade, ganho de cada versão em relação à NB2 sem termos de mês, fold a fold
rotulos_saz = {**ROTULOS_CURTOS, NB_LOG: 'BN sem\nsazonalidade'}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, metrica, titulo, rotulo_y in [
    (axes[0], 'menos2ll', '(a) $-2\\log L$ em relação à versão sem sazonalidade', '$\\Delta(-2\\log L)$ no fold'),
    (axes[1], 'RMSE', '(b) RMSE da taxa em relação à versão sem sazonalidade', '$\\Delta$RMSE no fold (por 10 mil hab.)'),
]:
    ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
    painel_folds(ax, SAZONALIDADE, diferenca_pareada(metrica, NB_LOG), {NB_LOG: 'referência\n($\\Delta$ = 0)'},
                 titulo, rotulo_y, rotulos=rotulos_saz)
    ax.text(0, 0.04, 'abaixo de 0:\nmelhor que a versão\nsem sazonalidade', transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', fontsize=9, color=TINTA_SECUNDARIA)
fig.suptitle(f"Sazonalidade na validação cruzada: diferenças pareadas nos {n_folds_total} folds")
fig.tight_layout()
salvar_figura(fig, "fig9_cv_sazonalidade.png")

# Figura 11: resíduo de Pearson médio por mês (treino: dentro da amostra; teste: fora da amostra). A versão com
# efeitos fixos de mês fica de fora: no treino, a média dos seus resíduos em cada mês é ~0 por construção.
VERSOES_RESIDUO = [NB_LOG, NB_HARM]
residuos = []
for base, df in [('treino', df_treino), ('teste', df_teste)]:
    for modelo in VERSOES_RESIDUO:
        mu = media_prevista(ajustes_treino, modelo, df)
        alpha = ajustes_treino[modelo].params['alpha']
        y = df['TOTAL_MULTAS'].to_numpy(dtype=float)
        residuos.append(pd.DataFrame({'modelo': modelo, 'PERIODO': df['PERIODO'].to_numpy(),
                                      'residuo': (y - mu) / np.sqrt(mu * (1 + alpha * mu))}))
residuos = pd.concat(residuos, ignore_index=True)
resumo_residuos = residuos.groupby(['modelo', 'PERIODO'])['residuo'].agg(['mean', 'std', 'count'])
resumo_residuos['ic'] = stats.norm.ppf(0.975) * resumo_residuos['std'] / np.sqrt(resumo_residuos['count'])

periodos = sorted(residuos['PERIODO'].unique())
posicao = {p: i for i, p in enumerate(periodos)}
n_periodos_treino = df_treino['PERIODO'].nunique()
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.axvspan(n_periodos_treino - 0.5, len(periodos) - 0.5, color=COR_FAIXA, alpha=0.5, linewidth=0, zorder=0)
ax.text(n_periodos_treino - 0.4, 0.98, 'base de teste\n(fora da amostra)', transform=ax.get_xaxis_transform(),
        ha='left', va='top', fontsize=9, color=TINTA_SECUNDARIA)
ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
for j, modelo in enumerate(VERSOES_RESIDUO):
    rr = resumo_residuos.loc[modelo]
    x = np.array([posicao[p] for p in rr.index]) + (j - 0.5) * 0.18
    ax.errorbar(x, rr['mean'], yerr=rr['ic'], fmt='o-', color=CORES[modelo], markersize=6, markeredgecolor='white',
                linewidth=1, elinewidth=1.3, capsize=2, zorder=3, label=NOMES_SAZONALIDADE[modelo])
ax.set_xticks(range(len(periodos)), [rotulo_periodo(p) for p in periodos], rotation=45, ha='right')
ax.set_xlim(-0.5, len(periodos) - 0.5)
ax.grid(axis='x', visible=False)
ax.set_ylabel("Resíduo de Pearson médio (IC 95%)")
ax.set_title("Resíduos por mês com e sem termos de mês (BN NB2, ligação log)")
ax.legend(loc='upper center', ncol=2, frameon=True, fontsize=9)
fig.tight_layout()
salvar_figura(fig, "fig11_residuos_mes.png")

# Figura 12: curva de complexidade
CORES_CONJUNTO = {TREINO: TINTA_SECUNDARIA, VALIDACAO: COR_POISSON, TESTE_FORA: COR_QUASE}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, metrica, titulo, rotulo_y in [
    (axes[0], 'nll', "(a) $-$Log-verossimilhança média", "$-$Log-verossimilhança por observação"),
    (axes[1], 'rmse', "(b) RMSE da taxa prevista", "Multas por 10 mil hab."),
]:
    for conjunto in (TREINO, VALIDACAO, TESTE_FORA):
        valores = curva.loc[conjunto, (metrica, 'mean')]
        ax.plot(valores.index, valores.to_numpy(), 'o-', color=CORES_CONJUNTO[conjunto], linewidth=2, markersize=7,
                markeredgecolor='white', label=conjunto, zorder=3)
        if conjunto != TREINO:
            k_min = valores.idxmin()
            ax.plot(k_min, valores[k_min], 'o', markersize=14, markerfacecolor='none',
                    markeredgecolor=CORES_CONJUNTO[conjunto], markeredgewidth=1.5, zorder=4)
    ax.set_xticks(ORDENS, [f"{K}\n(+{n_param_sazonais[K]})" for K in ORDENS])
    ax.set_xlabel("Ordem dos harmônicos $K$ (parâmetros sazonais)")
    ax.set_ylabel(rotulo_y)
    ax.set_title(titulo)
    ax.grid(axis='x', visible=False)
axes[0].legend(loc='upper left', frameon=True, fontsize=9, title='Erro em', title_fontsize=9)
axes[1].text(0.02, 0.97, 'círculo aberto: menor erro', transform=axes[1].transAxes, ha='left', va='top', fontsize=9,
             color=TINTA_SECUNDARIA)
fig.suptitle("Curva de complexidade: termos sazonais na BN (NB2, ligação log)")
fig.tight_layout()
salvar_figura(fig, "fig12_curva_complexidade.png")

# Figura 13: decomposição viés-variância (o ruído, constante em K, é informado no painel)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (c, titulo, x_nota) in zip(axes, [(MESES_TREINO, f"(a) {MESES_TREINO}", 0.98),
                                          (MESES_TESTE, f"(b) {MESES_TESTE}", 0.02)]):
    dc = decomposicao.loc[c]
    ax.plot(ORDENS, dc['vies2'], 'o-', color=COR_POISSON, linewidth=2, markersize=7, markeredgecolor='white',
            label='Viés$^2$', zorder=3)
    ax.plot(ORDENS, dc['variancia'], 'o-', color=COR_QUASE, linewidth=2, markersize=7, markeredgecolor='white',
            label='Variância', zorder=3)
    ax.plot(ORDENS, dc['redutivel'], 'o-', color=TINTA, linewidth=2, markersize=7, markeredgecolor='white',
            label='Viés$^2$ + variância', zorder=3)
    k_min = dc['redutivel'].idxmin()
    ax.plot(k_min, dc['redutivel'][k_min], 'o', markersize=14, markerfacecolor='none', markeredgecolor=TINTA,
            markeredgewidth=1.5, zorder=4)
    ax.text(x_nota, 0.97, f"ruído irredutível = {num(ruido[c], 0)}\n(igual para todo $K$)", transform=ax.transAxes,
            ha='right' if x_nota > 0.5 else 'left', va='top', fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_xticks(ORDENS, [f"{K}\n(+{n_param_sazonais[K]})" for K in ORDENS])
    ax.set_xlabel("Ordem dos harmônicos $K$ (parâmetros sazonais)")
    ax.set_ylabel("Erro quadrático (taxa por 10 mil hab.)$^2$")
    ax.set_title(titulo)
    ax.set_ylim(bottom=0)
    ax.grid(axis='x', visible=False)
axes[0].legend(loc='center right', frameon=True, fontsize=9)
fig.suptitle(f"Decomposição viés-variância por bootstrap paramétrico ({N_BOOTSTRAP} réplicas)")
fig.tight_layout()
salvar_figura(fig, "fig13_vies_variancia.png")

print("\n" + "=" * 65)
print(f"Tabelas geradas em '{PASTA_TABELAS}':")
for nome in ["tabela_comparacao_teste.tex", "tabela_cv_verossimilhanca.tex", "tabela_cv_previsao.tex",
             "tabela_sazonalidade_teste.tex", "tabela_sazonalidade_cv.tex", "tabela_curva_complexidade.tex",
             "tabela_vies_variancia.tex", "cv_resultados_folds.csv", "resumo_avaliacao.txt"]:
    print(f"  - {nome}")
print("Imagens: fig7_cv_metricas.png, fig8_cv_observado_previsto.png, fig9_cv_sazonalidade.png, "
      "fig11_residuos_mes.png, fig12_curva_complexidade.png, fig13_vies_variancia.png")
print("=" * 65)
