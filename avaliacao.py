"""
Renan Gabriel Fogaça 21/11/2026

Avaliação do desempenho preditivo dos modelos de Modelagem.py, em quatro comparações:
    Famílias (mesmo preditor, sem termos de mês): Poisson, quase-Poisson, BN (NB1), BN (NB2) e BN com ligação
        canônica
    Sazonalidade (BN NB2, ligação log): sem termos de mês, harmônicos sen/cos e efeitos fixos de mês
    Covariáveis (BN NB2): só mesorregião, proporções lineares, + indicadoras de zero, splines + indicadoras
    Exposição (BN NB2): log(N) como covariável livre (principal; Modelagem.EXPOSICAO) e offset log(N)

Todos os modelos usam a exposição do modelo principal (a fórmula define se log(N) é covariável ou offset),
exceto a alternativa da comparação de exposição e o efeito fixo de município, em que log(N), constante dentro de
cada município, é absorvido pelo efeito e entra como offset.

1. Base de teste (últimos meses): parâmetros estimados em todo o treino, métricas no teste. A versão com
   efeitos fixos de mês fica de fora, pois os meses de teste não aparecem no treino.
2. Validação cruzada 10-fold repetida 5 vezes no treino, com as mesmas partições (por município,
   estratificadas por mesorregião e microrregião) para todos os modelos; todos os parâmetros são reestimados em
   cada fold.
3. Curvas de complexidade e decomposição viés-variância por bootstrap paramétrico em dois eixos: ordem K dos
   harmônicos sazonais e granularidade do efeito espacial (nenhum, mesorregião, microrregião, município).

Fora da amostra, a comparação usa o log-score -2 log L preditivo (e a diferença para o melhor modelo), que já
penaliza o sobreajuste; AIC e BIC ficam restritos ao ajuste no treino (Modelagem.py). As demais métricas são o
RMSE e o MAE da taxa por 10 mil habitantes e a cobertura do intervalo de predição de 95%.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import statsmodels.api as sm
from patsy import dmatrices, build_design_matrices
from scipy import stats

import Modelagem as mod
from comum import (PASTA_TABELAS, SEMENTE, COR_POISSON, COR_QUASE, COR_SEM, COR_CANONICA, COR_HARM, COR_MES,
                   COR_NB1, TINTA, TINTA_SECUNDARIA, COR_FAIXA, configurar_graficos, salvar_figura, salvar_latex,
                   registrar_notas, rotulo_periodo, num, pct, media_dp)


K_FOLDS = 10
N_REPETICOES = 5
N_BOOTSTRAP = 200

POISSON = 'Poisson'
QUASE = 'Quase-Poisson'
NB1 = 'BN (NB1)'
NB_LOG = 'BN (NB2), ligação log'          # modelo principal (splines + I(zero), sem termos de mês)
NB_CAN = 'BN, ligação canônica'
NB_HARM = 'BN (NB2) + harmônicos'
NB_MES = 'BN (NB2) + efeitos de mês'
NB_MESO = 'BN (NB2), só mesorregião'
NB_LIN = 'BN (NB2), proporções lineares'
NB_ZERO = 'BN (NB2), proporções + I(zero)'
NB_EXP = f'BN (NB2), {mod.NOMES_EXPOSICAO[mod.OUTRA_EXPOSICAO]}'   # modelo principal com a outra exposição

FAMILIAS = [POISSON, QUASE, NB1, NB_LOG, NB_CAN]
FAMILIAS_VEROSSIMILHANCA = [POISSON, NB1, NB_LOG, NB_CAN]
SAZONALIDADE = [NB_LOG, NB_HARM, NB_MES]
COVARIAVEIS_CMP = [NB_MESO, NB_LIN, NB_ZERO, NB_LOG]
EXPOSICAO = [NB_LOG, NB_EXP]
MODELOS = FAMILIAS + [NB_HARM, NB_MES, NB_MESO, NB_LIN, NB_ZERO, NB_EXP]
MODELOS_TESTE = [m for m in MODELOS if m != NB_MES]

NOMES_TABELA = {
    POISSON: 'Poisson', QUASE: 'Quase-Poisson', NB1: 'Binomial Negativa (NB1), ligação log',
    NB_LOG: 'Binomial Negativa (NB2), ligação log', NB_CAN: 'Binomial Negativa, ligação canônica',
}
NOMES_SAZONALIDADE = {NB_LOG: 'Sem sazonalidade', NB_HARM: 'Harmônicos (sen/cos)', NB_MES: 'Efeitos fixos de mês'}
NOMES_COVARIAVEIS = {NB_MESO: 'Só mesorregião (sem proporções)', NB_LIN: 'Proporções lineares (versão anterior)',
                     NB_ZERO: 'Proporções lineares + I(zero)', NB_LOG: 'Splines + I(zero) (principal)'}
NOMES_EXPOSICAO = {NB_LOG: f'{mod.DESCRICAO_EXPOSICAO[mod.EXPOSICAO]} (principal)',
                   NB_EXP: mod.DESCRICAO_EXPOSICAO[mod.OUTRA_EXPOSICAO]}
CATEGORIAS = ['MESORREGIAO', 'MICRORREGIAO', 'MES_NUM']   # todos os níveis precisam estar no ajuste para haver previsão

df_treino = mod.carregar_treino()
m = mod.ajustar_modelos_treino(df_treino)
FORMULAS_NB2 = {
    NB_LOG: mod.FORMULA, NB_HARM: mod.FORMULA_HARMONICOS, NB_MES: m.formula_mes,
    NB_MESO: mod.formula_forma(covariaveis=[]),
    NB_LIN: mod.FORMULA_LINEAR,
    NB_ZERO: mod.formula_forma(zero=True),
    NB_EXP: mod.FORMULA_OUTRA_EXPOSICAO,
}
AJUSTES_TREINO_NB2 = {NB_LOG: m.ajuste_nb2, NB_HARM: m.ajuste_nb2_harm, NB_MES: m.ajuste_nb2_mes}
for modelo in (NB_MESO, NB_LIN, NB_ZERO):
    AJUSTES_TREINO_NB2[modelo] = mod.ajusta_nb2(FORMULAS_NB2[modelo], df_treino, start_params=m.ajuste_nb2.params)
AJUSTES_TREINO_NB2[NB_EXP] = mod.ajusta_nb2(
    FORMULAS_NB2[NB_EXP], df_treino,
    start_params=mod.converter_inicio(m.ajuste_nb2.params, df_treino, mod.OUTRA_EXPOSICAO))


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
    ajustes[NB1] = mod.ajusta_nb1(mod.FORMULA, df)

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
    return np.asarray(ajuste.predict(df, offset=mod.offset_previsao(ajuste, df)))


def distribuicao_preditiva(modelo, mu, ajustes):
    """Distribuição de Y dada a média prevista (None para o quase-Poisson, que não tem verossimilhança)."""
    if modelo == POISSON:
        return stats.poisson(mu)
    if modelo == QUASE:
        return None
    if modelo == NB1:
        return mod.distribuicao_nb(mu, ajustes[NB1].params['alpha'], p=1)   # Var(Y) = (1 + alpha) * mu
    alpha = ajustes[NB_CAN]['alpha'] if modelo == NB_CAN else ajustes[modelo].params['alpha']
    return mod.distribuicao_nb(mu, alpha, p=2)                               # Var(Y) = mu + alpha * mu^2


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

    Os municípios são embaralhados e distribuídos em rodízio dentro de cada microrregião (aninhada na
    mesorregião): cada fold recebe a mesma fração dos municípios de cada região e todos os meses de um município
    ficam no mesmo fold. Como toda microrregião tem ao menos 3 municípios, os seus municípios caem em folds
    diferentes e a microrregião sempre aparece no ajuste.
    """
    rng = np.random.default_rng(semente)
    municipios = df[['MUNICIPIO_CLEAN', 'MESORREGIAO', 'MICRORREGIAO']].drop_duplicates()
    particoes = np.empty((n_repeticoes, len(df)), dtype=int)
    for r in range(n_repeticoes):
        embaralhados = municipios.iloc[rng.permutation(len(municipios))]
        embaralhados = embaralhados.sort_values(['MESORREGIAO', 'MICRORREGIAO'], kind='stable')
        fold = pd.Series(np.arange(len(embaralhados)) % k, index=embaralhados['MUNICIPIO_CLEAN'])
        particoes[r] = df['MUNICIPIO_CLEAN'].map(fold).to_numpy()
    return particoes


# 1. DESEMPENHO NA BASE DE TESTE (parâmetros de todo o treino)

caminho_teste = os.path.join(mod.PASTA_DADOS, "df_teste.parquet")

df_teste = mod.adiciona_termos_derivados(pd.read_parquet(caminho_teste))
for coluna in ['MESORREGIAO', 'MICRORREGIAO', 'MUNICIPIO_CLEAN']:
    niveis_novos = set(df_teste[coluna]) - set(df_treino[coluna])
    if niveis_novos:
        raise ValueError(f"Níveis de {coluna} ausentes no treino não podem ser previstos: {sorted(niveis_novos)}")

ajustes_treino = {
    **AJUSTES_TREINO_NB2,
    POISSON: m.modelo_poi,
    NB1: mod.ajusta_nb1(mod.FORMULA, df_treino),
    NB_CAN: {'desenho': m.X_df.design_info, 'alpha': m.alpha_can, 'beta': m.beta_can},
}
avaliacao_teste, mus_teste = avaliar(ajustes_treino, df_teste, MODELOS_TESTE)
meses_teste = [rotulo_periodo(p) for p in sorted(df_teste['PERIODO'].unique())]

# Observações em que a ligação canônica não define a média (eta >= 0) saem da avaliação de todos os modelos,como na validação cruzada, para que as métricas sejam calculadas nas mesmas observações

n_excluidas_teste = int(avaliacao_teste['n_excluidas'].iloc[0])
municipios_excluidos_teste = sorted(df_teste.loc[np.isnan(mus_teste[NB_CAN]), 'MUNICIPIO_CLEAN'].unique())
n_teste = len(df_teste) - n_excluidas_teste
obs_texto = "1 observação de teste" if n_excluidas_teste == 1 else f"{n_excluidas_teste} observações de teste"
retirada_texto = "retirada" if n_excluidas_teste == 1 else "retiradas"
nota_exclusao_teste = (f" A ligação canônica não define a média para {obs_texto} "
                       f"({', '.join(municipios_excluidos_teste)}), {retirada_texto} de todos os modelos."
                       if n_excluidas_teste else "")
if n_excluidas_teste:
    print(f"   -> Ligação canônica sem média definida em {obs_texto} ({', '.join(municipios_excluidos_teste)}); "
          f"{retirada_texto} de todos os modelos")

teste_familias = com_deltas(avaliacao_teste, FAMILIAS).set_index('modelo')
teste_sazonalidade = com_deltas(avaliacao_teste, [NB_LOG, NB_HARM]).set_index('modelo')
teste_covariaveis = com_deltas(avaliacao_teste, COVARIAVEIS_CMP).set_index('modelo')
teste_exposicao = com_deltas(avaliacao_teste, EXPOSICAO).set_index('modelo')

print(f"\nBase de teste: {n_teste} observações | meses: {meses_teste}")
for _, linha in avaliacao_teste.iterrows():
    print(f"   -> {linha['modelo']}: -2 log L = {linha['menos2ll']:.2f} | RMSE = {linha['RMSE']:.2f} | "
          f"MAE = {linha['MAE']:.2f} | cobertura IP 95% = {linha['cobertura']:.3f}")
print(f"   -> {NB_MES}: sem previsão (meses de teste ausentes do treino)")


# 2. VALIDAÇÃO CRUZADA 10-FOLD REPETIDA 5 VEZES (MESMAS PARTIÇÕES PARA TODOS OS MODELOS)

particoes = sortear_particoes(df_treino, K_FOLDS, N_REPETICOES, SEMENTE)
print(f"\nValidação cruzada: {K_FOLDS} folds x {N_REPETICOES} repetições (semente {SEMENTE}), "
      "folds por município estratificados por microrregião (aninhada na mesorregião)")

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
resumo_covariaveis, melhor_covariaveis = resumir_cv(COVARIAVEIS_CMP)
resumo_exposicao, melhor_exposicao = resumir_cv(EXPOSICAO)
for titulo, resumo, melhor in [('Famílias', resumo_familias, melhor_familias),
                               ('Sazonalidade', resumo_sazonalidade, melhor_sazonalidade),
                               ('Covariáveis', resumo_covariaveis, melhor_covariaveis),
                               ('Exposição', resumo_exposicao, melhor_exposicao)]:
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
# Complexidade = número K de pares sen/cos de frequência k/12 no preditor da NB2. Com 10 meses distintos no treino, só são identificáveis K <= 4 (intercepto + 2K <= 10). Erro no treino (dentro da amostra), na validação cruzada (municípios novos, mesmos meses; mesmas partições) e no teste (meses novos).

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
    mu = np.asarray(ajuste.predict(df, offset=mod.offset_previsao(ajuste, df)))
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
# Processo gerador fixado: NB2 com efeitos fixos dos 12 meses, ajustada em treino + teste. Em cada réplica, novas contagens dos meses de treino são simuladas, os modelos de ordem K são reajustados e preveem a taxa nos meses de treino (interpolação) e de teste (extrapolação). Erro quadrático esperado = ruído + viés^2 + variância.
print(f"Decomposição viés-variância ({N_BOOTSTRAP} réplicas de bootstrap paramétrico)...")

df_completo = pd.concat([df_treino, df_teste], ignore_index=True)
verdade = mod.ajusta_nb2(mod.FORMULA + " + C(MES_NUM)", df_completo)
alpha_verdade = verdade.params['alpha']

MESES_TREINO, MESES_TESTE = 'Meses de treino (interpolação)', 'Meses de teste (extrapolação)'
pontos = {MESES_TREINO: df_treino, MESES_TESTE: df_teste}
populacao_pontos = {c: d['POPULACAO'].to_numpy(dtype=float) for c, d in pontos.items()}
mu_verdade = {c: np.asarray(verdade.predict(d, offset=mod.offset_previsao(verdade, d))) for c, d in pontos.items()}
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
            previsoes[c][K][b] = (np.asarray(ajuste.predict(d, offset=mod.offset_previsao(ajuste, d)))
                                  / populacao_pontos[c] * 1e4)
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


# 5. GRANULARIDADE DO EFEITO ESPACIAL: CURVA DE COMPLEXIDADE E VIÉS-VARIÂNCIA
# Complexidade = número de parâmetros do efeito regional na NB2 (mesmo preditor das proporções e exposição): nenhum, mesorregião, microrregião e município (efeito fixo). A NB2 é estimada pela verossimilhança perfilada em alpha (Modelagem.ajusta_nb2_perfil), viável com 644 indicadoras de município. Na validação cruzada os municípios de validação ficam fora do ajuste, então o efeito de município não prevê; ele é avaliado no treino e no teste.
# A população é constante dentro de cada município, então, com o efeito de município, log(N) não é identificável como covariável: o efeito o absorve, e esse nível usa o offset (as médias ajustadas são as mesmas).
print("\nGranularidade do efeito espacial...")

NIVEIS = {
    'Nenhum': mod.formula_forma(**mod.OPCOES_PRINCIPAL, regiao=None),
    'Mesorregião': mod.FORMULA,
    'Microrregião': mod.formula_forma(**mod.OPCOES_PRINCIPAL, regiao='C(MICRORREGIAO)'),
    'Município': mod.formula_forma(**mod.OPCOES_PRINCIPAL, regiao='C(MUNICIPIO_CLEAN)', exposicao='offset'),
}
COLUNA_NIVEL = {'Mesorregião': 'MESORREGIAO', 'Microrregião': 'MICRORREGIAO', 'Município': 'MUNICIPIO_CLEAN'}
NIVEIS_CV = ['Nenhum', 'Mesorregião', 'Microrregião']
n_param_espaciais = {nivel: df_treino[COLUNA_NIVEL[nivel]].nunique() - 1 if nivel in COLUNA_NIVEL else 0
                     for nivel in NIVEIS}


def erro_perfil(ajuste, alpha, df):
    """-log-verossimilhança média por observação e RMSE da taxa por 10 mil hab. de uma NB2 (MLG com alpha fixo)."""
    mu = np.asarray(ajuste.predict(df, offset=mod.offset_previsao(ajuste, df)))
    y = df['TOTAL_MULTAS'].to_numpy(dtype=float)
    nll = -mod.distribuicao_nb(mu, alpha).logpmf(y).mean()
    rmse = np.sqrt(np.mean(((y - mu) / df['POPULACAO'].to_numpy(dtype=float) * 1e4) ** 2))
    return nll, rmse


ajustes_nivel = {nivel: mod.ajusta_nb2_perfil(formula, df_treino) for nivel, formula in NIVEIS.items()}
linhas_espaco = []
for nivel, (ajuste, alpha) in ajustes_nivel.items():
    for conjunto, df in [(TREINO, df_treino), (TESTE_FORA, df_teste)]:
        nll, rmse = erro_perfil(ajuste, alpha, df)
        linhas_espaco.append({'nivel': nivel, 'conjunto': conjunto, 'nll': nll, 'rmse': rmse})
for r in range(N_REPETICOES):
    for f in range(K_FOLDS):
        validacao = particoes[r] == f
        for nivel in NIVEIS_CV:
            ajuste, alpha = mod.ajusta_nb2_perfil(NIVEIS[nivel], df_treino[~validacao])
            nll, rmse = erro_perfil(ajuste, alpha, df_treino[validacao])
            linhas_espaco.append({'nivel': nivel, 'conjunto': VALIDACAO, 'nll': nll, 'rmse': rmse})
curva_espaco = (pd.DataFrame(linhas_espaco).groupby(['conjunto', 'nivel'], sort=False)[['nll', 'rmse']]
                .agg(['mean', 'std']))
alpha_nivel = {nivel: a for nivel, (_, a) in ajustes_nivel.items()}
for conjunto in (TREINO, VALIDACAO, TESTE_FORA):
    nll = curva_espaco.loc[conjunto, ('nll', 'mean')]
    print(f"   -> {conjunto}: -LL média = {dict(np.round(nll, 4))} | menor em {nll.idxmin()}")

# Bootstrap paramétrico: processo gerador = NB2 com efeito fixo de município ajustada em treino + teste. Em cada
# réplica, as contagens dos meses de treino são simuladas e cada nível é reajustado como MLG com alpha fixado no
# valor verdadeiro (só a média muda entre os níveis); as previsões da taxa nos pontos de treino (mesmos
# municípios e meses) e de teste (meses novos) dão viés^2 e variância.
print(f"   Viés-variância espacial ({N_BOOTSTRAP} réplicas)...")
verdade_espaco, alpha_verdade_espaco = mod.ajusta_nb2_perfil(NIVEIS['Município'], df_completo)
mu_verdade_espaco = {c: np.asarray(verdade_espaco.predict(d, offset=mod.offset_previsao(verdade_espaco, d)))
                     for c, d in pontos.items()}
taxa_verdade_espaco = {c: mu_verdade_espaco[c] / populacao_pontos[c] * 1e4 for c in pontos}
ruido_espaco = {c: np.mean((mu_verdade_espaco[c] + alpha_verdade_espaco * mu_verdade_espaco[c] ** 2)
                           / populacao_pontos[c] ** 2 * 1e8) for c in pontos}

familia_verdade = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha_verdade_espaco)
desenhos = {}
for nivel, formula in NIVEIS.items():
    _, X_tr = dmatrices(formula, df_treino, return_type='dataframe')
    desenhos[nivel] = {
        'treino': X_tr.to_numpy(),
        'pontos': {c: np.asarray(build_design_matrices([X_tr.design_info], d)[0]) for c, d in pontos.items()},
        'inicio': ajustes_nivel[nivel][0].params.to_numpy(),
        'offset': {c: mod.offset_formula(formula, d) for c, d in pontos.items()},   # 0 com log(N) livre
    }

rng_espaco = np.random.default_rng([SEMENTE, 200])
previsoes_espaco = {c: {nivel: np.full((N_BOOTSTRAP, len(d)), np.nan) for nivel in NIVEIS} for c, d in pontos.items()}
falhas_espaco = 0
mu_sim = mu_verdade_espaco[MESES_TREINO]
for b in range(N_BOOTSTRAP):
    y_sim = rng_espaco.negative_binomial(1 / alpha_verdade_espaco, 1 / (1 + alpha_verdade_espaco * mu_sim))
    for nivel, desenho in desenhos.items():
        ajuste = sm.GLM(y_sim, desenho['treino'], family=familia_verdade,
                        offset=desenho['offset'][MESES_TREINO]).fit(start_params=desenho['inicio'])
        if not ajuste.converged or not np.all(np.isfinite(ajuste.params)):
            falhas_espaco += 1
            continue
        for c in pontos:
            previsoes_espaco[c][nivel][b] = np.exp(desenho['pontos'][c] @ ajuste.params + desenho['offset'][c]) \
                                            / populacao_pontos[c] * 1e4
    if (b + 1) % 50 == 0:
        print(f"   -> {b + 1}/{N_BOOTSTRAP} réplicas")

linhas_decomp = []
for c in pontos:
    for nivel in NIVEIS:
        f_boot = previsoes_espaco[c][nivel]
        vies2 = np.mean((np.nanmean(f_boot, axis=0) - taxa_verdade_espaco[c]) ** 2)
        variancia = np.mean(np.nanvar(f_boot, axis=0))
        total = vies2 + variancia + ruido_espaco[c]
        linhas_decomp.append({'conjunto': c, 'nivel': nivel, 'vies2': vies2, 'variancia': variancia,
                              'ruido': ruido_espaco[c], 'redutivel': vies2 + variancia, 'total': total,
                              'fracao_redutivel': (vies2 + variancia) / total})
decomposicao_espaco = pd.DataFrame(linhas_decomp).set_index(['conjunto', 'nivel'])
for c in pontos:
    dc = decomposicao_espaco.loc[c]
    print(f"   -> {c}: viés² = {dict(np.round(dc['vies2'], 2))} | variância = {dict(np.round(dc['variancia'], 2))}")
if falhas_espaco:
    print(f"   -> {falhas_espaco} ajustes sem convergência descartados")


# 6. TABELAS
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
             "parâmetros do treino. $\\Delta$: diferença para o menor valor. O quase-Poisson não tem verossimilhança."
             + nota_exclusao_teste),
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
             "efeitos fixos de mês não preveem meses ausentes do treino." + nota_exclusao_teste),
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

# Covariáveis: as proporções melhoram a previsão? (validação cruzada e teste)
linhas = []
for x in COVARIAVEIS_CMP:
    t = teste_covariaveis.loc[x]
    linhas.append([NOMES_COVARIAVEIS[x], num(k_por_modelo[x], 0), md(resumo_covariaveis, x, 'menos2ll'),
                   md(resumo_covariaveis, x, 'd_menos2ll'), f"{melhor_covariaveis[x]}/{n_folds_total}",
                   md(resumo_covariaveis, x, 'RMSE'), num(t['menos2ll'], 2), num(t['d_menos2ll'], 2), num(t['RMSE'], 2)])
salvar_latex(
    pd.DataFrame(linhas, columns=pd.MultiIndex.from_tuples([
        ('', 'Proporções no preditor'), ('', 'Parâm.'),
        ('Validação cruzada', '$-2\\log L$'), ('Validação cruzada', '$\\Delta(-2\\log L)$'),
        ('Validação cruzada', 'Menor $-2\\log L$'), ('Validação cruzada', 'RMSE'),
        ('Teste', '$-2\\log L$'), ('Teste', '$\\Delta(-2\\log L)$'), ('Teste', 'RMSE')])),
    "tabela_covariaveis_avaliacao.tex",
    caption=(f"NB2 (ligação log, {mod.DESCRICAO_EXPOSICAO[mod.EXPOSICAO]}, mesorregião) com diferentes formas das "
             f"proporções: validação cruzada "
             f"{K_FOLDS}-fold $\\times$ {N_REPETICOES} (média (DP) nos {n_folds_total} folds; $\\Delta$ pareado em relação "
             f"à melhor versão do fold) e base de teste ({' e '.join(meses_teste)}). RMSE da taxa por 10 mil hab."
             + nota_exclusao + nota_exclusao_teste),
    label="tab:covariaveis_avaliacao",
)

# Exposição: offset log(N) x log(N) livre (validação cruzada e teste)
linhas = []
for x in EXPOSICAO:
    t = teste_exposicao.loc[x]
    linhas.append([NOMES_EXPOSICAO[x], num(k_por_modelo[x], 0), md(resumo_exposicao, x, 'menos2ll'),
                   md(resumo_exposicao, x, 'd_menos2ll'), f"{melhor_exposicao[x]}/{n_folds_total}",
                   md(resumo_exposicao, x, 'RMSE'), md(resumo_exposicao, x, 'cobertura', casas=1, escala=100, sufixo="\\%"),
                   num(t['menos2ll'], 2), num(t['d_menos2ll'], 2), num(t['RMSE'], 2)])
salvar_latex(
    pd.DataFrame(linhas, columns=pd.MultiIndex.from_tuples([
        ('', 'Exposição'), ('', 'Parâm.'),
        ('Validação cruzada', '$-2\\log L$'), ('Validação cruzada', '$\\Delta(-2\\log L)$'),
        ('Validação cruzada', 'Menor $-2\\log L$'), ('Validação cruzada', 'RMSE'),
        ('Validação cruzada', 'Cobertura IP 95\\%'),
        ('Teste', '$-2\\log L$'), ('Teste', '$\\Delta(-2\\log L)$'), ('Teste', 'RMSE')])),
    "tabela_exposicao_avaliacao.tex",
    caption=(f"Forma principal das proporções com $\\log N_i$ como covariável livre e com offset $\\log N_i$ "
             f"(coeficiente fixo em 1): validação cruzada "
             f"{K_FOLDS}-fold $\\times$ {N_REPETICOES} (média (DP) nos {n_folds_total} folds; $\\Delta$ pareado) e base de "
             f"teste ({' e '.join(meses_teste)}). RMSE da taxa por 10 mil hab." + nota_exclusao + nota_exclusao_teste),
    label="tab:exposicao_avaliacao",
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

# Granularidade espacial: curva de complexidade
def celula_curva(conjunto, nivel, metrica, casas):
    if (conjunto, nivel) not in curva_espaco.index:
        return '--'
    media = curva_espaco.loc[(conjunto, nivel), (metrica, 'mean')]
    if conjunto == VALIDACAO:
        return media_dp(media, curva_espaco.loc[(conjunto, nivel), (metrica, 'std')], casas=casas)
    return num(media, casas)


salvar_latex(
    pd.DataFrame(
        [[nivel, num(n_param_espaciais[nivel], 0), num(alpha_nivel[nivel], 4)] +
         [celula_curva(c, nivel, 'nll', 4) for c in (TREINO, VALIDACAO, TESTE_FORA)] +
         [celula_curva(c, nivel, 'rmse', 2) for c in (TREINO, VALIDACAO, TESTE_FORA)]
         for nivel in NIVEIS],
        columns=pd.MultiIndex.from_tuples([
            ('', 'Efeito regional'), ('', 'Parâm. regionais'), ('', '$\\hat\\alpha$'),
            ('$-$Log-veross. média', TREINO), ('$-$Log-veross. média', VALIDACAO), ('$-$Log-veross. média', TESTE_FORA),
            ('RMSE da taxa', TREINO), ('RMSE da taxa', VALIDACAO), ('RMSE da taxa', TESTE_FORA)])),
    "tabela_granularidade.tex",
    caption=("Curva de complexidade da NB2 segundo a granularidade do efeito regional (proporções e exposição do "
             "modelo principal em todos os níveis; com efeito de município, $\\log N_i$ é constante dentro do "
             "município e é absorvido pelo efeito, que usa o offset). Na validação cruzada os municípios de "
             "validação ficam fora do ajuste, então o "
             "efeito de município só é avaliado no treino e no teste (meses novos dos mesmos municípios)."),
    label="tab:granularidade",
)

linhas = []
for c in pontos:
    for i, nivel in enumerate(NIVEIS):
        dk = decomposicao_espaco.loc[(c, nivel)]
        linhas.append([c if i == 0 else '', nivel, num(dk['vies2'], 2), num(dk['variancia'], 2),
                       num(dk['redutivel'], 2), num(dk['ruido'], 1), pct(dk['fracao_redutivel'], 2)])
salvar_latex(
    pd.DataFrame(linhas, columns=['Conjunto de pontos', 'Efeito regional', 'Viés$^2$', 'Variância', 'Viés$^2$ + var.',
                                  'Ruído', 'Fração redutível']),
    "tabela_granularidade_vies_variancia.tex",
    caption=(f"Decomposição viés-variância da taxa prevista segundo a granularidade do efeito regional, por bootstrap "
             f"paramétrico ({N_BOOTSTRAP} réplicas; processo gerador: NB2 com efeito fixo de município, "
             f"$\\alpha = {num(alpha_verdade_espaco, 4, matematico=True)}$)."),
    label="tab:granularidade_vies_variancia",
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
    f.write("\n\nCovariaveis:\n")
    f.write(teste_covariaveis.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write("\n\nExposicao (log(N) livre x offset):\n")
    f.write(teste_exposicao.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\n\nVALIDACAO CRUZADA {K_FOLDS}-FOLD REPETIDA {N_REPETICOES} VEZES (semente {SEMENTE})\n")
    f.write("Folds por municipio, estratificados por mesorregiao e microrregiao; mesmas particoes para todos os "
            "modelos.\n")
    f.write("RMSE e MAE na taxa por 10 mil habitantes; cobertura do intervalo de predicao de 95%.\n")
    for titulo, resumo, melhor in [('FAMILIAS', resumo_familias, melhor_familias),
                                   ('SAZONALIDADE (NB2)', resumo_sazonalidade, melhor_sazonalidade),
                                   ('COVARIAVEIS (NB2)', resumo_covariaveis, melhor_covariaveis),
                                   ('EXPOSICAO (NB2)', resumo_exposicao, melhor_exposicao)]:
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
    f.write("\nGRANULARIDADE DO EFEITO ESPACIAL (NB2 por verossimilhanca perfilada)\n")
    f.write("alpha por nivel: " + ", ".join(f"{k} = {v:.6f}" for k, v in alpha_nivel.items()) + "\n\n")
    f.write(curva_espaco.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\n\nDECOMPOSICAO VIES-VARIANCIA ESPACIAL (verdade: NB2 com efeito fixo de municipio, "
            f"alpha = {alpha_verdade_espaco:.6f}; reajustes com alpha fixo)\n\n")
    f.write(decomposicao_espaco.to_string(float_format=lambda v: f"{v:.4f}"))
    f.write(f"\nAjustes sem convergencia descartados: {falhas_espaco}\n")
    f.write("\nFigura 11: a versao com efeitos fixos de mes foi omitida porque, no treino, a media dos seus residuos\n"
            "em cada mes e aproximadamente zero por construcao.\n")

registrar_notas("avaliacao.py", f"""
Base de teste: {n_teste} observações de {' e '.join(meses_teste)}, previstas com os parâmetros estimados em todo o
treino. A versão com efeitos fixos de mês não prevê meses ausentes do treino e fica de fora do teste.{nota_exclusao_teste}
Validação cruzada: {K_FOLDS}-fold repetida {N_REPETICOES} vezes (semente {SEMENTE}) no treino. Cada fold reúne
municípios inteiros (todos os seus meses), estratificados por microrregião (aninhada na mesorregião), e as partições
são as mesmas para todos os modelos, de modo que as comparações são pareadas por fold; todos os parâmetros, inclusive
alpha, são reestimados nos 9 folds de ajuste. Média de {num(por_fold['n'].mean(), 0)} observações por fold de
validação. A NB1 (Var = mu + alpha mu) entra na comparação de famílias.
Covariáveis: NB2 só com mesorregião, com as proporções lineares (versão anterior), com indicadoras de proporção
nula e com splines + indicadoras (modelo principal; Modelagem.py), nas mesmas partições; mostra se as proporções
melhoram a previsão para municípios fora do ajuste e para meses novos.
Exposição: a forma principal das proporções com log(N) como covariável livre (sem offset) e com offset log(N)
(coeficiente fixo em 1), nas mesmas partições; os parâmetros, inclusive o coeficiente de log(N), são reestimados
em cada fold. Modelo principal: {mod.NOMES_EXPOSICAO[mod.EXPOSICAO]}; todos os demais modelos usam a mesma exposição.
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
Granularidade espacial: NB2 com as proporções do modelo principal e efeito regional por nenhum, mesorregião
({n_param_espaciais['Mesorregião']} parâmetros), microrregião ({n_param_espaciais['Microrregião']}) ou município
({n_param_espaciais['Município']}; com o efeito de município, log(N) é constante dentro do município e entra como
offset, pois o efeito o absorve), estimada pela verossimilhança perfilada em alpha. Curva: erro no treino, na
validação cruzada (sem o efeito de município, que não prevê municípios fora do ajuste) e no teste. Viés-variância:
bootstrap paramétrico com {N_BOOTSTRAP} réplicas; processo gerador: NB2 com efeito fixo de município ajustada em
treino e teste (alpha = {num(alpha_verdade_espaco, 4)}); nas réplicas, cada nível é reajustado como MLG com alpha
fixado no valor verdadeiro, de modo que só a estrutura da média varia entre os níveis.
""")


# 6. GRÁFICOS
print("Gerando gráficos...")
configurar_graficos()

CORES = {POISSON: COR_POISSON, QUASE: COR_QUASE, NB1: COR_NB1, NB_LOG: COR_SEM, NB_CAN: COR_CANONICA,
         NB_MES: COR_MES, NB_HARM: COR_HARM}
ROTULOS_CURTOS = {POISSON: 'Poisson', QUASE: 'Quase-\nPoisson', NB1: 'BN (NB1)\nligação log',
                  NB_LOG: 'BN (NB2)\nligação log', NB_CAN: 'BN\nligação canônica', NB_HARM: 'BN +\nharmônicos',
                  NB_MES: 'BN +\nefeitos de mês'}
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
positivos = all((dif_logscore[x] > 0).all() for x in (POISSON, NB1, NB_CAN))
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

# Figura 20: granularidade do efeito espacial (curva de complexidade e viés-variância)
niveis = list(NIVEIS)
x_niveis = np.arange(len(niveis))
rotulos_niveis = [f"{nivel}\n(+{n_param_espaciais[nivel]})" for nivel in niveis]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
ax = axes[0]
for conjunto in (TREINO, VALIDACAO, TESTE_FORA):
    valores = curva_espaco.loc[conjunto, ('nll', 'mean')].reindex(niveis)
    rotulo_conjunto = 'Validação cruzada\n(sem município: fora do ajuste)' if conjunto == VALIDACAO else conjunto
    ax.plot(x_niveis, valores.to_numpy(), 'o-', color=CORES_CONJUNTO[conjunto], linewidth=2, markersize=7,
            markeredgecolor='white', label=rotulo_conjunto, zorder=3)
    if conjunto != TREINO:
        melhor = valores.idxmin()
        ax.plot(niveis.index(melhor), valores[melhor], 'o', markersize=14, markerfacecolor='none',
                markeredgecolor=CORES_CONJUNTO[conjunto], markeredgewidth=1.5, zorder=4)
ax.set_xticks(x_niveis, rotulos_niveis)
ax.set_xlim(-0.4, len(niveis) - 0.6)
ax.set_xlabel("Efeito regional (parâmetros)")
ax.set_ylabel("$-$Log-verossimilhança por observação")
ax.set_title("(a) Curva de complexidade (dados reais)")
ax.legend(loc='lower left', frameon=True, fontsize=9, title='Erro em (círculo: menor)', title_fontsize=9)
ax.grid(axis='x', visible=False)
for ax, c, letra in zip(axes[1:], pontos, 'bc'):
    dc = decomposicao_espaco.loc[c].reindex(niveis)
    for serie, cor, nome in [('vies2', COR_POISSON, 'Viés$^2$'), ('variancia', COR_QUASE, 'Variância'),
                             ('redutivel', TINTA, 'Viés$^2$ + variância')]:
        ax.plot(x_niveis, dc[serie], 'o-', color=cor, linewidth=2, markersize=7, markeredgecolor='white', label=nome,
                zorder=3)
    melhor = int(np.argmin(dc['redutivel'].to_numpy()))
    ax.plot(melhor, dc['redutivel'].iloc[melhor], 'o', markersize=14, markerfacecolor='none', markeredgecolor=TINTA,
            markeredgewidth=1.5, zorder=4)
    ax.text(0.98, 0.97, f"ruído irredutível = {num(ruido_espaco[c], 0)}\n(igual em todos os níveis)",
            transform=ax.transAxes, ha='right', va='top', fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_xticks(x_niveis, rotulos_niveis)
    ax.set_xlim(-0.4, len(niveis) - 0.6)
    ax.set_xlabel("Efeito regional (parâmetros)")
    ax.set_ylabel("Erro quadrático (taxa por 10 mil hab.)$^2$")
    ax.set_title(f"({letra}) {c}")
    ax.set_ylim(bottom=0)
    ax.grid(axis='x', visible=False)
axes[1].legend(loc='center left', frameon=True, fontsize=9)
fig.suptitle(f"Granularidade do efeito espacial na BN (NB2): complexidade e viés-variância ({N_BOOTSTRAP} réplicas)")
fig.tight_layout()
salvar_figura(fig, "fig20_granularidade.png")

print("\n" + "=" * 65)
print(f"Tabelas geradas em '{PASTA_TABELAS}':")
for nome in ["tabela_comparacao_teste.tex", "tabela_cv_verossimilhanca.tex", "tabela_cv_previsao.tex",
             "tabela_sazonalidade_teste.tex", "tabela_sazonalidade_cv.tex", "tabela_covariaveis_avaliacao.tex",
             "tabela_exposicao_avaliacao.tex",
             "tabela_curva_complexidade.tex", "tabela_vies_variancia.tex", "tabela_granularidade.tex",
             "tabela_granularidade_vies_variancia.tex", "cv_resultados_folds.csv", "resumo_avaliacao.txt"]:
    print(f"  - {nome}")
print("Imagens: fig7_cv_metricas.png, fig8_cv_observado_previsto.png, fig9_cv_sazonalidade.png, "
      "fig11_residuos_mes.png, fig12_curva_complexidade.png, fig13_vies_variancia.png, fig20_granularidade.png")
print("=" * 65)
