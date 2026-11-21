"""
Renan Gabriel Fogaça 21/11/2026

Ajuste dos MLGs para o número mensal de multas por município, no conjunto de treino.

Modelo principal: Binomial Negativa NB2 com ligação log e log(N) como covariável (exposição livre)
    Y_i ~ BN(mu_i, alpha),   Var(Y_i) = mu_i + alpha * mu_i^2
    log(mu_i) = b_N * log(N_i) + eta_i,   isto é, mu_i = N_i^b_N * exp(eta_i)
    eta_i = b0 + sum_j [ f_j(x_ij) + g_j * I(x_ij = 0) ] + sum_{k=2}^{K} gamma_k * I(MESORREGIAO_i = k)
    com x_j = PROP_OUTRA_UF, PROP_UTILITARIOS, PROP_MOTOS e f_j uma spline cúbica restrita com 4 nós (termo
    linear + 2 termos não lineares; Harrell, 2015). Cada proporção ocupa um bloco de 4 parâmetros, e o efeito é
    reportado como razão de taxas (IRR) em pontos da distribuição da proporção em relação à mediana. b_N é a
    elasticidade da contagem em relação à população; b_N = 1 é o offset log(N), mantido como alternativa (a chave
    EXPOSICAO troca a exposição de todos os ajustes).

Comparativos:
    BN com ligação canônica:  log(alpha*mu_i / (1 + alpha*mu_i)) = eta_i + b*log(N_i)
    Poisson:                  Var(Y_i) = mu_i         (mesma ligação, exposição e preditor)
    Quase-Poisson:            Var(Y_i) = phi * mu_i
    Sazonalidade (NB2):       + d1*sen(2*pi*m_i/12) + d2*cos(2*pi*m_i/12)   ou   + efeito fixo de cada mês

Análises de sensibilidade e testes de especificação: modelos sem a capital, BN truncada em zero (a base só
contém Y >= 1), teste do offset (H0: coeficiente de log N = 1), teste da ligação (Pregibon) e seleção de
covariáveis por TRV e Wald (cada proporção como um bloco). A inferência usa erros padrão agrupados por município.

Extensões do diagnóstico:
    Forma funcional das proporções: a forma do modelo principal contra a linear (versão anterior), a linear com
        indicadora de zero e as splines sem indicadora, com verificação do mecanismo (municípios com ao menos 20
        mil hab. e proporções do mês anterior)
    Correlação entre os meses de um município: GEE (Liang e Zeger, 1986) com correlação de trabalho
        independente, permutável e AR(1), comparadas pelo QIC (Pan, 2001)
    Função de variância: NB1 (Var = mu + alpha*mu), NB2 e NB-P (Var = mu + alpha*mu^p, p pela verossimilhança
        perfilada) e gráfico média-variância (Ver Hoef e Boveng, 2007)
    Exposição: offset log(N) contra log(N) como covariável livre (elasticidade em relação à população), em cada
        forma das proporções e nos cenários do mecanismo

Uso:
    python Modelagem.py       ajusta os modelos e exporta tabelas, figuras 6, 10, 10b, 17, 18 e 21 e o resumo
    import Modelagem as mod   só define as funções; nada é ajustado nem gravado na importação.
                              m = mod.ajustar_modelos_treino(mod.carregar_treino()) devolve os ajustes.
"""
import os
import warnings
import functools
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import NegativeBinomialP
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP
from patsy import dmatrices, build_design_matrices
from scipy import optimize, stats

from comum import (PASTA_DADOS, PASTA_TABELAS, SEMENTE, CAPITAL, COVARIAVEIS, ROTULOS_CURTOS, COR_SEM, COR_HARM,
                   COR_MES, COR_POISSON, COR_QUASE, COR_NB1, COR_LINEAR, TINTA, TINTA_SECUNDARIA, COR_FAIXA,
                   configurar_graficos, salvar_figura, salvar_latex, registrar_notas, rotulo, rotulo_periodo,
                   nome_mes, num, pct, formatar_p, est_ep, medias_por_bin)


# ESPECIFICAÇÕES

LIMITES_LOG_ALPHA = (np.log(1e-3), np.log(50))
Z_975 = stats.norm.ppf(0.975)
CAMINHO_TREINO = os.path.join(PASTA_DADOS, "df_treino.parquet")


# Forma funcional das proporções: termo linear, indicadora de proporção nula (<c>_ZERO) e termos não lineares de
# uma spline cúbica restrita (<c>_NL1, <c>_NL2), com nós nos quantis abaixo dos valores positivos do treino
QUANTIS_NOS = (0.05, 0.35, 0.65, 0.95)
N_NAO_LINEARES = len(QUANTIS_NOS) - 2
FORMAS = {
    'Linear': {},
    'Linear + I(zero)': {'zero': True},
    'Splines': {'splines': True},
    'Splines + I(zero)': {'splines': True, 'zero': True},
}
LIMIAR_POPULACAO = 20_000

# Exposição: com 'livre', log(N) entra no preditor como covariável e a elasticidade b_N é estimada; com 'offset',
# log(N) entra com coeficiente fixo em 1 (taxa per capita que não depende do tamanho do município). O modelo
# principal usa log(N) livre, escolhido por AIC, BIC, validação cruzada e teste (tabela_exposicao e
# tabela_exposicao_avaliacao); o offset é a especificação alternativa. A exposição de cada ajuste é definida pela
# fórmula: com o termo LOG_POP, não há offset; sem ele, o offset é log(N).
EXPOSICAO = 'livre'
OUTRA_EXPOSICAO = {'livre': 'offset', 'offset': 'livre'}[EXPOSICAO]
NOMES_EXPOSICAO = {'livre': 'log(N) livre', 'offset': 'Offset log(N)'}             # figuras e resumos
DESCRICAO_EXPOSICAO = {'livre': '$\\log N_i$ como covariável', 'offset': 'offset $\\log N_i$'}   # legendas LaTeX
TERMOS_EXPOSICAO = {'offset': [], 'livre': ['LOG_POP']}


@functools.lru_cache(maxsize=None)
def nos_splines():
    """Nós de cada proporção: quantis dos valores positivos no treino, os mesmos em todos os ajustes e previsões.

    Os zeros ficam de fora porque concentram de 9% a 43% das observações e colapsariam os primeiros nós.
    """
    treino = pd.read_parquet(CAMINHO_TREINO, columns=COVARIAVEIS)
    return {c: tuple(np.quantile(treino.loc[treino[c] > 0, c], QUANTIS_NOS)) for c in COVARIAVEIS}


def base_rcs(x, nos):
    """Termos não lineares da spline cúbica restrita com k nós (k - 2 colunas; Harrell, 2015, seção 2.4.5).

    Junto com o termo linear x, a função é cúbica entre os nós e linear fora dos nós extremos. O efeito é linear
    se, e somente se, os coeficientes dos termos não lineares são todos 0, o que dá um teste direto de linearidade.
    """
    t = np.asarray(nos, dtype=float)
    cubo = lambda u: np.clip(u, 0, None) ** 3
    return np.column_stack([
        (cubo(x - t[j]) - cubo(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
         + cubo(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / (t[-1] - t[0]) ** 2
        for j in range(len(t) - 2)
    ])


def adiciona_termos_proporcoes(df, covariaveis=COVARIAVEIS):
    """Indicadora de proporção nula e termos não lineares da spline de cada proporção (nós de nos_splines)."""
    df = df.copy()
    nos = nos_splines()
    for c in covariaveis:
        x = df[c].to_numpy(dtype=float)
        df[f"{c}_ZERO"] = (x == 0).astype(float)
        nao_linear = base_rcs(x, nos[c.removesuffix('_ANT')])
        for j in range(N_NAO_LINEARES):
            df[f"{c}_NL{j + 1}"] = nao_linear[:, j]
    return df


def adiciona_termos_derivados(df):
    """Mês numérico, harmônicos do ciclo anual (período de 12 meses) e termos derivados das proporções."""
    df = df.copy()
    df['MES_NUM'] = df['MES'].astype(int)
    angulo = 2 * np.pi * df['MES_NUM'] / 12
    df['SEN_MES'] = np.sin(angulo)
    df['COS_MES'] = np.cos(angulo)
    return adiciona_termos_proporcoes(df)


def adiciona_defasagem(df):
    """Proporções do mesmo município no mês anterior (<c>_ANT); NaN quando o mês anterior não tem registro."""
    mes = pd.PeriodIndex(df['PERIODO'], freq='M').asi8   # meses desde jan/1970
    anterior = (df[['MUNICIPIO_CLEAN'] + COVARIAVEIS].assign(_MES=mes + 1)
                .rename(columns={c: f"{c}_ANT" for c in COVARIAVEIS}))
    return df.assign(_MES=mes).merge(anterior, on=['MUNICIPIO_CLEAN', '_MES'], how='left').drop(columns='_MES')


def formula_forma(splines=False, zero=False, covariaveis=COVARIAVEIS, regiao='C(MESORREGIAO)', exposicao=None):
    """Preditor com cada proporção na forma pedida (linear, + spline, + indicadora de zero), o termo regional e,
    com a exposição 'livre' (padrão: EXPOSICAO), log(N) como covariável."""
    termos = []
    for c in covariaveis:
        termos.append(c)
        if splines:
            termos += [f"{c}_NL{j + 1}" for j in range(N_NAO_LINEARES)]
        if zero:
            termos.append(f"{c}_ZERO")
    termos += [regiao] if regiao else []
    termos += TERMOS_EXPOSICAO[exposicao or EXPOSICAO]
    return "TOTAL_MULTAS ~ " + " + ".join(termos)


def exposicao_da_formula(formula):
    """'livre' se log(N) é um termo da fórmula; 'offset' caso contrário."""
    termos = [t.strip() for t in formula.split('~', 1)[1].split('+')]
    return 'livre' if 'LOG_POP' in termos else 'offset'


def offset_formula(formula, df):
    """Offset do ajuste: log(N) quando a fórmula não tem log(N) como covariável e 0 quando tem."""
    if exposicao_da_formula(formula) != 'offset':
        return np.zeros(len(df))
    return df['LOG_POP'].to_numpy(dtype=float)


def offset_previsao(ajuste, df):
    """Offset para prever em df com um ajuste já feito, com a mesma exposição do ajuste."""
    if 'LOG_POP' in ajuste.model.exog_names:
        return np.zeros(len(df))
    return df['LOG_POP'].to_numpy(dtype=float)


def converter_inicio(params, df, exposicao):
    """Estimativas de um ajuste como ponto de partida para a mesma forma com a exposição dada.

    Do offset para log(N) livre, o coeficiente de log(N) começa em 1 (o caso do offset); do livre para o offset,
    o intercepto absorve (b_N - 1) * média de log(N), para que a média prevista comece na mesma escala.
    """
    params = params.copy()
    if exposicao == 'livre' and 'LOG_POP' not in params.index:
        params['LOG_POP'] = 1.0
    elif exposicao == 'offset' and 'LOG_POP' in params.index:
        params['Intercept'] += (params['LOG_POP'] - 1) * df['LOG_POP'].mean()
        params = params.drop('LOG_POP')
    return params


# Componente sistemático do modelo principal: cada proporção com spline cúbica restrita e indicadora de zero,
# efeitos fixos de mesorregião (escolhido por AIC, BIC, validação cruzada e teste; ver tabela_forma_funcional) e
# log(N) com a exposição EXPOSICAO
OPCOES_PRINCIPAL = {'splines': True, 'zero': True}
FORMULA = formula_forma(**OPCOES_PRINCIPAL)
FORMULA_LINEAR = formula_forma()   # versão anterior, mantida como comparação
FORMULA_HARMONICOS = FORMULA + " + SEN_MES + COS_MES"
FORMULA_CANONICA = formula_forma(**OPCOES_PRINCIPAL, exposicao='livre')   # na canônica, log(N) é covariável
FORMULA_OUTRA_EXPOSICAO = formula_forma(**OPCOES_PRINCIPAL, exposicao=OUTRA_EXPOSICAO)


def termos_proporcao(c):
    """Parâmetros de uma proporção no modelo principal: termo linear, não lineares e indicadora de zero."""
    return ([c] + ([f"{c}_NL{j + 1}" for j in range(N_NAO_LINEARES)] if OPCOES_PRINCIPAL['splines'] else [])
            + ([f"{c}_ZERO"] if OPCOES_PRINCIPAL['zero'] else []))


TERMOS_PROPORCOES = [t for c in COVARIAVEIS for t in termos_proporcao(c)]
BLOCOS_PREDITOR = COVARIAVEIS + ['C(MESORREGIAO)']   # unidades da seleção de covariáveis


def carregar_treino():
    if not os.path.exists(CAMINHO_TREINO):
        raise FileNotFoundError(f"Base de treino não encontrada em {CAMINHO_TREINO}. Rode EDA.py para gerá-la.")
    return adiciona_termos_derivados(pd.read_parquet(CAMINHO_TREINO))


def formula_mes(mes_ref):
    """NB2 com um efeito fixo por mês (referência: mes_ref)."""
    return FORMULA + f" + C(MES_NUM, Treatment(reference={mes_ref}))"


def formula_sem(bloco):
    """Preditor principal sem um dos blocos (uma proporção inteira ou a mesorregião)."""
    if bloco == 'C(MESORREGIAO)':
        return formula_forma(**OPCOES_PRINCIPAL, regiao=None)
    return formula_forma(**OPCOES_PRINCIPAL, covariaveis=[c for c in COVARIAVEIS if c != bloco])


def termos_bloco(params, bloco):
    """Coeficientes de um bloco do preditor: os termos de uma proporção ou as indicadoras de mesorregião."""
    if bloco in COVARIAVEIS:
        return termos_proporcao(bloco)
    return [t for t in params.index if t.startswith(bloco + '[')]


def grupos_municipio(df):
    """Cada município aparece em vários meses: os EP agrupados tratam esses meses como correlacionados."""
    return pd.factorize(df['MUNICIPIO_CLEAN'])[0]


# FUNÇÕES DE AJUSTE

def ajusta_nb2(formula, df, start_params=None):
    """NB2 com ligação log, estimando beta e alpha conjuntamente por máxima verossimilhança.

    start_params pode ser uma Series com nomes (por exemplo, as estimativas de outro modelo): ela é alinhada às
    colunas deste modelo, e termos ausentes começam em 0 (log(N), em 1). Sem start_params, o ponto de partida é a
    estimativa pela verossimilhança perfilada (IRLS), porque o ponto inicial padrão do statsmodels faz o BFGS
    divergir (alpha -> inf) com os termos das splines. Se o BFGS não convergir, a otimização continua por Newton a
    partir de onde parou. A exposição (offset ou log(N) livre) vem da fórmula.
    """
    modelo = smf.negativebinomial(formula, data=df, offset=offset_formula(formula, df), loglike_method='nb2')
    if start_params is None:
        glm_perfil, alpha_perfil = ajusta_nb2_perfil(formula, df)
        start_params = np.r_[glm_perfil.params.to_numpy(), alpha_perfil]
    if isinstance(start_params, pd.Series):
        nomes = modelo.exog_names if 'alpha' in modelo.exog_names else modelo.exog_names + ['alpha']
        start_params = start_params.reindex(nomes).fillna({'LOG_POP': 1.0}).fillna(0).to_numpy()
    for metodo, maxiter in (('bfgs', 2000), ('newton', 300)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')   # avisos da tentativa que não converge
            ajuste = modelo.fit(start_params=start_params, method=metodo, maxiter=maxiter, disp=False)
        if ajuste.mle_retvals['converged'] and np.all(np.isfinite(ajuste.params)):
            return polir_newton(modelo, ajuste) if metodo == 'bfgs' else ajuste
        if np.all(np.isfinite(ajuste.params)):
            start_params = np.asarray(ajuste.params)
    raise RuntimeError("A estimação de máxima verossimilhança da NB2 não convergiu.")


def polir_newton(modelo, ajuste, **kwargs):
    """Newton a partir da solução do BFGS, que fica com a de maior verossimilhança.

    O BFGS para quando o gradiente médio por observação fica pequeno, e com um ponto de partida distante (por
    exemplo, as estimativas de outra exposição) isso acontece a algumas unidades de log-verossimilhança do máximo,
    na direção mal condicionada intercepto x log(N). Perto do máximo, o Newton (hessiana analítica) converge em
    poucas iterações.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            newton = modelo.fit(start_params=np.asarray(ajuste.params), method='newton', maxiter=100, disp=False,
                                **kwargs)
        except (np.linalg.LinAlgError, ValueError):
            return ajuste
    if newton.mle_retvals['converged'] and np.all(np.isfinite(newton.params)) and newton.llf >= ajuste.llf:
        return newton
    return ajuste


def glm_nb(formula, df, alpha, grupos=None):
    """MLG BN com alpha fixado (mesmas estimativas de beta da NB2); EP agrupados se grupos for dado."""
    familia = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha)
    modelo = smf.glm(formula, data=df, family=familia, offset=offset_formula(formula, df))
    if grupos is None:
        return modelo.fit()
    return modelo.fit(cov_type='cluster', cov_kwds={'groups': grupos})


def glm_poisson(formula, df, grupos=None, **kwargs):
    modelo = smf.glm(formula, data=df, family=sm.families.Poisson(), offset=offset_formula(formula, df))
    if grupos is None:
        return modelo.fit(**kwargs)
    return modelo.fit(cov_type='cluster', cov_kwds={'groups': grupos})


def ajusta_nb2_perfil(formula, df):
    """NB2 pela verossimilhança perfilada em alpha: beta por IRLS (MLG BN com alpha fixo) e alpha por busca
    unidimensional. Dá o mesmo máximo da estimação conjunta e é viável com centenas de parâmetros (efeito fixo
    de município). Devolve o MLG ajustado no alpha ótimo e o próprio alpha."""
    base = smf.glm(formula, data=df, family=sm.families.Poisson(), offset=offset_formula(formula, df))
    endog, exog, offset = base.endog, base.exog, base.offset
    inicio = {'beta': base.fit().params.to_numpy()}

    def menos_llf(log_alpha):
        familia = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=np.exp(log_alpha))
        ajuste = sm.GLM(endog, exog, family=familia, offset=offset).fit(start_params=inicio['beta'])
        inicio['beta'] = ajuste.params
        return -ajuste.llf

    perfil = optimize.minimize_scalar(menos_llf, bounds=LIMITES_LOG_ALPHA, method='bounded', options={'xatol': 1e-5})
    if not perfil.success or np.isclose(perfil.x, LIMITES_LOG_ALPHA).any():
        raise RuntimeError("A verossimilhança perfilada de alpha (NB2) não convergiu.")
    alpha = np.exp(perfil.x)
    return glm_nb(formula, df, alpha), alpha


def ajusta_nb1(formula, df, grupos=None):
    """BN com variância linear na média (NB1): Var(Y) = mu + alpha * mu = (1 + alpha) * mu."""
    modelo = smf.negativebinomial(formula, data=df, offset=offset_formula(formula, df), loglike_method='nb1')
    kwargs = {} if grupos is None else {'cov_type': 'cluster', 'cov_kwds': {'groups': grupos}}
    with warnings.catch_warnings():
        # Na busca em linha do BFGS, alguns alpha de teste levam prob a 0 e log(0) = -inf; o otimizador descarta
        # esses pontos. A convergência e a finitude dos parâmetros são verificadas logo abaixo.
        warnings.simplefilter('ignore', RuntimeWarning)
        ajuste = modelo.fit(method='bfgs', maxiter=5000, disp=False, **kwargs)
    if not ajuste.mle_retvals['converged'] or not np.all(np.isfinite(ajuste.params)):
        raise RuntimeError("A estimação de máxima verossimilhança da NB1 não convergiu.")
    return polir_newton(modelo, ajuste, **kwargs)


def ajusta_nbp(formula, df, p, ajuste_nb2, grupos=None):
    """BN com Var(Y) = mu + alpha * mu^p e p fixo (NB-P; Greene, 2008).

    Ponto de partida: estimativas da NB2 com alpha reescalado para dar a mesma variância na média mediana; sem
    isso, a otimização falha para p longe de 2. Tenta Newton e, se não convergir, BFGS.
    """
    mu_tipico = np.median(ajuste_nb2.predict(df, offset=offset_previsao(ajuste_nb2, df)))
    inicio = ajuste_nb2.params.copy()
    inicio['alpha'] = ajuste_nb2.params['alpha'] * mu_tipico ** (2 - p)
    modelo = NegativeBinomialP.from_formula(formula, data=df, offset=offset_formula(formula, df), p=p)
    kwargs = {} if grupos is None else {'cov_type': 'cluster', 'cov_kwds': {'groups': grupos}}
    for metodo, maxiter in (('newton', 300), ('bfgs', 5000)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')   # avisos das tentativas que não convergem
            ajuste = modelo.fit(start_params=inicio.to_numpy(), method=metodo, maxiter=maxiter, disp=False, **kwargs)
        if ajuste.mle_retvals['converged'] and np.isfinite(ajuste.llf) and ajuste.params['alpha'] > 0:
            return ajuste
    raise RuntimeError(f"A estimação de máxima verossimilhança da NB-P (p = {p:.3f}) não convergiu.")


def distribuicao_nb(mu, alpha, p=2.0):
    """Distribuição de Y dada a média: BN com Var(Y) = mu + alpha * mu^p (p = 2: NB2; p = 1: NB1).

    Com alpha = None, Poisson. Na parametrização do scipy, n = mu^(2 - p) / alpha e prob = n / (n + mu).
    """
    if alpha is None:
        return stats.poisson(mu)
    tamanho = np.asarray(mu, dtype=float) ** (2 - p) / alpha
    return stats.nbinom(tamanho, tamanho / (tamanho + mu))


def residuo_quantilico(y, mu, alpha, rng, p=2.0):
    """Resíduo quantílico aleatorizado (Dunn e Smyth, 1996): r_Q = Phi^(-1)(u), u ~ U(F(y - 1), F(y))."""
    dist = distribuicao_nb(mu, alpha, p)
    u = rng.uniform(dist.cdf(y - 1), dist.cdf(y))
    return stats.norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))   # evita +-inf quando F(y) arredonda para 0 ou 1


def padrao_residual(df, r_q, covariaveis=COVARIAVEIS, n_bins=10):
    """r_Q médio por decil (posto percentual) de cada proporção, indexado pelo nome sem o sufixo _ANT."""
    return {c.removesuffix('_ANT'): medias_por_bin(df[c].rank(pct=True).to_numpy(), r_q, n_bins)
            for c in covariaveis}


def maior_desvio(padrao):
    """Maior |r_Q médio| entre os decis de todas as proporções (0 sob o modelo correto, a menos de ruído)."""
    return max(float(b['media'].abs().max()) for b in padrao.values())


def media_canonica(eta, alpha):
    """Inversa da ligação canônica: mu = e^eta / (alpha * (1 - e^eta)), definida para eta < 0."""
    return np.exp(eta) / (alpha * -np.expm1(eta))


def ajusta_beta_canonica(y, X, alpha, maxiter=500, tol=1e-12):
    """Máxima verossimilhança de beta com alpha fixo (log-verossimilhança côncava em beta)."""
    familia_bn = sm.families.NegativeBinomial(alpha=alpha)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(alpha * y.mean() / (1 + alpha * y.mean()))   # ponto inicial viável (eta < 0)
    llf = familia_bn.loglike(y, media_canonica(X @ beta, alpha))

    for _ in range(maxiter):
        mu = media_canonica(X @ beta, alpha)
        escore = X.T @ (y - mu)                                      # U = X'(y - mu)
        informacao = X.T @ (X * (mu * (1 + alpha * mu))[:, None])    # I = X'WX, W = Var(Y)
        passo = np.linalg.solve(informacao, escore)

        # Passo amortecido: reduz pela metade até manter eta < 0 e não piorar a verossimilhança
        t = 1.0
        while t > 1e-12:
            beta_novo = beta + t * passo
            eta_novo = X @ beta_novo
            if np.all(eta_novo < 0):
                llf_novo = familia_bn.loglike(y, media_canonica(eta_novo, alpha))
                if llf_novo >= llf:
                    break
            t /= 2
        else:
            break   # nenhum passo melhora a verossimilhança: ótimo atingido

        ganho = llf_novo - llf
        beta, llf = beta_novo, llf_novo
        if ganho < tol * abs(llf):
            break

    return beta, llf


def ajusta_canonica(y, X):
    """alpha pela verossimilhança perfilada e beta por máxima verossimilhança dado alpha."""
    perfil = optimize.minimize_scalar(
        lambda log_a: -ajusta_beta_canonica(y, X, np.exp(log_a))[1],
        bounds=LIMITES_LOG_ALPHA, method='bounded', options={'xatol': 1e-8}
    )
    if not perfil.success or np.isclose(perfil.x, LIMITES_LOG_ALPHA).any():
        raise RuntimeError("A verossimilhança perfilada de alpha (ligação canônica) não convergiu.")

    alpha = np.exp(perfil.x)
    beta, llf = ajusta_beta_canonica(y, X, alpha)
    return alpha, beta, llf


# TESTES

def termos_sazonais(params):
    return [t for t in params.index if t in ('SEN_MES', 'COS_MES') or t.startswith('C(MES_NUM')]


def trv(restrito, completo):
    """Razão de verossimilhanças entre modelos aninhados: estatística, graus de liberdade e valor-p."""
    lr = 2 * (completo.llf - restrito.llf)
    gl = len(completo.params) - len(restrito.params)
    return lr, gl, stats.chi2.sf(lr, gl)


def wald_agrupado(modelo, termos):
    """Wald de H0: coeficientes dos termos = 0, com a covariância agrupada por município."""
    R = np.zeros((len(termos), len(modelo.params)))
    for i, termo in enumerate(termos):
        R[i, modelo.params.index.get_loc(termo)] = 1
    w = modelo.wald_test(R, use_f=False, scalar=True)
    return float(np.squeeze(w.statistic)), len(termos), float(w.pvalue)


def ciclo_harmonico(m_mes, d_sen, d_cos):
    """Efeito harmônico no preditor linear: d1*sen(2*pi*m/12) + d2*cos(2*pi*m/12)."""
    angulo = 2 * np.pi * np.asarray(m_mes, dtype=float) / 12
    return d_sen * np.sin(angulo) + d_cos * np.cos(angulo)


def irr_com_ic(beta, ep, escala=1.0):
    """IRR = exp(escala * beta) e IC 95%; escala = 0,1 dá o efeito de 10 pontos percentuais numa proporção."""
    return np.exp(escala * beta), np.exp(escala * (beta - Z_975 * ep)), np.exp(escala * (beta + Z_975 * ep))


# AJUSTE DOS MODELOS NO TREINO

def ajustar_modelos_treino(df_treino):
    """Ajusta todos os modelos usados nas tabelas, no diagnóstico e na avaliação preditiva."""
    m = SimpleNamespace(df=df_treino)
    m.grupos = grupos_municipio(df_treino)
    m.n_municipios = len(np.unique(m.grupos))
    m.n_obs = len(df_treino)
    m.categoria_ref = sorted(df_treino['MESORREGIAO'].unique())[0]
    m.mes_ref = int(df_treino.loc[df_treino['PERIODO'].idxmin(), 'MES_NUM'])   # 1º mês da série
    m.formula_mes = formula_mes(m.mes_ref)

    # NB2: alpha por máxima verossimilhança; MLG com alpha fixado em alpha_hat para EP e diagnóstico
    m.ajuste_nb2 = ajusta_nb2(FORMULA, df_treino)
    m.alpha_hat, m.alpha_ep = m.ajuste_nb2.params['alpha'], m.ajuste_nb2.bse['alpha']
    m.modelo_nb = glm_nb(FORMULA, df_treino, m.alpha_hat)
    m.modelo_nb_agrup = glm_nb(FORMULA, df_treino, m.alpha_hat, m.grupos)
    m.k_log = len(m.ajuste_nb2.params)   # betas + alpha

    # Ligação canônica da BN
    y_df, m.X_df = dmatrices(FORMULA_CANONICA, df_treino, return_type='dataframe')
    m.y_can = y_df.iloc[:, 0].to_numpy(dtype=float)
    m.X_can = m.X_df.to_numpy(dtype=float)
    m.alpha_can, m.beta_can, m.llf_can = ajusta_canonica(m.y_can, m.X_can)
    m.k_can = len(m.beta_can) + 1        # betas (inclui log(N)) + alpha
    m.aic_can = -2 * m.llf_can + 2 * m.k_can
    m.bic_can = -2 * m.llf_can + np.log(m.n_obs) * m.k_can

    # Poisson e quase-Poisson
    m.modelo_poi = glm_poisson(FORMULA, df_treino)
    m.modelo_qp = glm_poisson(FORMULA, df_treino, scale='X2')
    m.modelo_poi_agrup = glm_poisson(FORMULA, df_treino, grupos=m.grupos)
    if not (m.modelo_poi.converged and m.modelo_qp.converged):
        raise RuntimeError("O ajuste do MLG Poisson não convergiu.")
    m.phi_qp = m.modelo_qp.scale
    m.k_poi = len(m.modelo_poi.params)
    # AIC e BIC pela log-verossimilhança, como na NB2 (o .bic do GLM usa a deviance)
    m.aic_poi = -2 * m.modelo_poi.llf + 2 * m.k_poi
    m.bic_poi = -2 * m.modelo_poi.llf + np.log(m.n_obs) * m.k_poi
    m.lr_stat = 2 * (m.ajuste_nb2.llf - m.modelo_poi.llf)
    m.p_lr = 0.5 * stats.chi2.sf(m.lr_stat, df=1)   # H0: alpha = 0 está na fronteira

    # Sazonalidade: sem termos de mês  ⊂  harmônicos  ⊂  efeito fixo de cada mês. A exposição log(N) já ajusta o
    # tamanho de cada município, então os termos de mês descrevem a variação da taxa ao longo do ano.
    m.ajuste_nb2_harm = ajusta_nb2(FORMULA_HARMONICOS, df_treino)
    m.ajuste_nb2_mes = ajusta_nb2(m.formula_mes, df_treino)
    m.versoes_sazonalidade = {
        'Sem sazonalidade': m.ajuste_nb2,
        'Harmônicos': m.ajuste_nb2_harm,
        'Efeitos fixos de mês': m.ajuste_nb2_mes,
    }
    m.agrup_harm = glm_nb(FORMULA_HARMONICOS, df_treino, m.ajuste_nb2_harm.params['alpha'], m.grupos)
    m.agrup_mes = glm_nb(m.formula_mes, df_treino, m.ajuste_nb2_mes.params['alpha'], m.grupos)
    m.agrup_sazonalidade = {'Sem sazonalidade': m.modelo_nb_agrup, 'Harmônicos': m.agrup_harm,
                            'Efeitos fixos de mês': m.agrup_mes}
    m.testes_sazonalidade = {
        'Harmônicos': {'trv': trv(m.ajuste_nb2, m.ajuste_nb2_harm),
                       'wald': wald_agrupado(m.agrup_harm, termos_sazonais(m.agrup_harm.params))},
        'Efeitos fixos de mês': {'trv': trv(m.ajuste_nb2, m.ajuste_nb2_mes),
                                 'wald': wald_agrupado(m.agrup_mes, termos_sazonais(m.agrup_mes.params))},
    }
    m.trv_harm_mes = trv(m.ajuste_nb2_harm, m.ajuste_nb2_mes)   # os harmônicos bastam? (H0: forma senoidal)

    # Ciclo harmônico: d1*sen + d2*cos = A*cos(2*pi*(m - m_pico)/12)
    m.d_sen, m.d_cos = m.ajuste_nb2_harm.params['SEN_MES'], m.ajuste_nb2_harm.params['COS_MES']
    m.amplitude = np.hypot(m.d_sen, m.d_cos)
    m.mes_pico = (np.arctan2(m.d_sen, m.d_cos) * 12 / (2 * np.pi)) % 12
    m.razao_pico_vale = np.exp(2 * m.amplitude)
    return m


# ANÁLISES DE SENSIBILIDADE E TESTES DE ESPECIFICAÇÃO

def sensibilidade_capital(m):
    """Poisson e NB2 reajustados sem a capital, que concentra cerca de 2/3 das multas."""
    df_sem = m.df[m.df['MUNICIPIO_CLEAN'] != CAPITAL]
    grupos_sem = grupos_municipio(df_sem)
    nb2_sem = ajusta_nb2(FORMULA, df_sem, start_params=m.ajuste_nb2.params)
    return {
        'Poisson completo': {'modelo': m.modelo_poi_agrup, 'n': m.n_obs, 'alpha': None},
        'Poisson sem a capital': {'modelo': glm_poisson(FORMULA, df_sem, grupos=grupos_sem), 'n': len(df_sem),
                                  'alpha': None},
        'NB2 completo': {'modelo': m.modelo_nb_agrup, 'n': m.n_obs, 'alpha': (m.alpha_hat, m.alpha_ep)},
        'NB2 sem a capital': {'modelo': glm_nb(FORMULA, df_sem, nb2_sem.params['alpha'], grupos_sem),
                              'n': len(df_sem), 'alpha': (nb2_sem.params['alpha'], nb2_sem.bse['alpha'])},
    }


def ajustar_truncada(m):
    """BN (p = 2) truncada em zero: a base só contém município-meses com Y >= 1."""
    try:
        modelo = TruncatedLFNegativeBinomialP.from_formula(FORMULA, data=m.df, offset=offset_formula(FORMULA, m.df),
                                                           p=2, truncation=0)
        ajuste = modelo.fit(start_params=m.ajuste_nb2.params.to_numpy(), method='bfgs', maxiter=3000, disp=False,
                            cov_type='cluster', cov_kwds={'groups': m.grupos})
        convergiu = bool(ajuste.mle_retvals['converged']) and np.all(np.isfinite(ajuste.params))
        return {'ajuste': ajuste, 'convergiu': convergiu, 'erro': None}
    except Exception as erro:   # registrado no resumo; a análise principal segue sem a truncada
        return {'ajuste': None, 'convergiu': False, 'erro': f"{type(erro).__name__}: {erro}"}


def ajusta_exposicao(opcoes, df, grupos, exposicao, inicio, covariaveis=COVARIAVEIS):
    """NB2 (máxima verossimilhança e MLG com EP agrupados) com a forma das proporções em opcoes e a exposição
    dada, partindo das estimativas inicio (de qualquer uma das exposições; ver converter_inicio)."""
    formula = formula_forma(covariaveis=covariaveis, exposicao=exposicao, **opcoes)
    ajuste = ajusta_nb2(formula, df, start_params=converter_inicio(inicio, df, exposicao))
    return ajuste, glm_nb(formula, df, ajuste.params['alpha'], grupos)


def testes_especificacao(m):
    """Teste do offset (log N livre, H0: coeficiente = 1) e teste da ligação de Pregibon (eta^2)."""
    # O modelo principal e o mesmo preditor com a outra exposição: o offset é o caso restrito beta_logN = 1
    outra = ajusta_exposicao(OPCOES_PRINCIPAL, m.df, m.grupos, OUTRA_EXPOSICAO, m.ajuste_nb2.params)
    par = {EXPOSICAO: (m.ajuste_nb2, m.modelo_nb_agrup), OUTRA_EXPOSICAO: outra}
    (restrito, _), (livre, livre_agrup) = par['offset'], par['livre']
    b, ep = livre_agrup.params['LOG_POP'], livre_agrup.bse['LOG_POP']
    wald_offset = ((b - 1) / ep) ** 2
    lr_offset = 2 * (livre.llf - restrito.llf)

    return {
        'offset': {'alternativa': outra[0], 'beta': b, 'ep': ep, 'ic': (b - Z_975 * ep, b + Z_975 * ep),
                   'wald': wald_offset, 'p_wald': stats.chi2.sf(wald_offset, 1),
                   'lr': lr_offset, 'p_lr': stats.chi2.sf(lr_offset, 1)},
        'ligacao': teste_pregibon(m.ajuste_nb2, m.modelo_nb_agrup, m.df, m.grupos),
    }


def teste_pregibon(ajuste, agrup, df, grupos):
    """Teste da ligação de Pregibon: eta_hat^2 (preditor linear ajustado, sem o offset) como covariável adicional,
    com alpha reestimado e Wald agrupado. Com log(N) no preditor, eta_hat^2 também capta curvatura em log(N)."""
    eta = agrup.model.exog @ agrup.params.to_numpy()
    df_eta = df.assign(ETA2=eta ** 2)
    formula_eta = agrup.model.formula + " + ETA2"
    com_eta = ajusta_nb2(formula_eta, df_eta, start_params=ajuste.params)   # ETA2 começa em 0
    com_eta_agrup = glm_nb(formula_eta, df_eta, com_eta.params['alpha'], grupos)
    g, ep_g = com_eta_agrup.params['ETA2'], com_eta_agrup.bse['ETA2']
    wald = (g / ep_g) ** 2
    return {'ajuste': com_eta, 'gama': g, 'ep': ep_g, 'ic': (g - Z_975 * ep_g, g + Z_975 * ep_g), 'wald': wald,
            'p_wald': stats.chi2.sf(wald, 1), 'dAIC': ajuste.aic - com_eta.aic}


def selecao_covariaveis(m):
    """Retirada de cada bloco do preditor, com alpha reestimado: TRV, Wald agrupado, Delta AIC e Delta BIC."""
    linhas = []
    for bloco in BLOCOS_PREDITOR:
        reduzido = ajusta_nb2(formula_sem(bloco), m.df, start_params=m.ajuste_nb2.params)
        lr, gl, p = trv(reduzido, m.ajuste_nb2)
        w, _, p_w = wald_agrupado(m.modelo_nb_agrup, termos_bloco(m.modelo_nb_agrup.params, bloco))
        linhas.append({'termo': bloco, 'gl': gl, 'trv': lr, 'p_trv': p, 'wald': w, 'p_wald': p_w,
                       'dAIC': reduzido.aic - m.ajuste_nb2.aic, 'dBIC': reduzido.bic - m.ajuste_nb2.bic})
    return pd.DataFrame(linhas)


# FORMA FUNCIONAL DAS PROPORÇÕES

def testes_extras(restrito, completo, completo_agrup):
    """TRV e Wald agrupado dos termos do modelo completo ausentes do restrito, separados por tipo de termo."""
    extras = [t for t in completo_agrup.params.index if t not in restrito.params.index]
    if not extras:
        return None
    nao_lineares = [t for t in extras if '_NL' in t]
    zeros = [t for t in extras if t.endswith('_ZERO')]
    return {
        'gl': len(extras), 'trv': trv(restrito, completo), 'wald': wald_agrupado(completo_agrup, extras),
        'wald_nl': wald_agrupado(completo_agrup, nao_lineares) if nao_lineares else None,
        'wald_zero': wald_agrupado(completo_agrup, zeros) if zeros else None,
        'dAIC': restrito.aic - completo.aic, 'dBIC': restrito.bic - completo.bic,
    }


def forma_funcional(m):
    """NB2 com as quatro formas das proporções (FORMAS), testes contra a linear e r_Q médio por decil.

    A forma do modelo principal reaproveita os ajustes de m; as demais partem das estimativas dele.
    """
    rng = np.random.default_rng([SEMENTE, 10])
    y = m.df['TOTAL_MULTAS'].to_numpy(dtype=float)
    formas = {}
    for nome, opcoes in FORMAS.items():
        formula = formula_forma(**opcoes)
        if formula == FORMULA:
            ajuste, agrup = m.ajuste_nb2, m.modelo_nb_agrup
        else:
            ajuste = ajusta_nb2(formula, m.df, start_params=m.ajuste_nb2.params)
            agrup = glm_nb(formula, m.df, ajuste.params['alpha'], m.grupos)
        r_q = residuo_quantilico(y, np.asarray(agrup.fittedvalues), ajuste.params['alpha'], rng)
        formas[nome] = {'formula': formula, 'opcoes': opcoes, 'ajuste': ajuste, 'agrup': agrup,
                        'padrao': padrao_residual(m.df, r_q), 'principal': formula == FORMULA}
    linear = formas['Linear']['ajuste']
    for f in formas.values():
        f['testes'] = testes_extras(linear, f['ajuste'], f['agrup'])

    # Contribuição de cada proporção no modelo principal: termos não lineares (2 gl), indicadora de zero (1 gl) e
    # o bloco inteiro (4 gl)
    formas_por_covariavel = {
        c: {'nl': wald_agrupado(m.modelo_nb_agrup, [f"{c}_NL{j + 1}" for j in range(N_NAO_LINEARES)]),
            'zero': wald_agrupado(m.modelo_nb_agrup, [f"{c}_ZERO"]),
            'tudo': wald_agrupado(m.modelo_nb_agrup, termos_proporcao(c))}
        for c in COVARIAVEIS
    }
    return formas, formas_por_covariavel


def inicio_renomeado(params, covariaveis):
    """Estimativas do modelo principal como ponto de partida, com os nomes das proporções usadas no cenário
    (PROP_X, PROP_X_NL1, PROP_X_ZERO -> PROP_X_ANT, PROP_X_ANT_NL1, PROP_X_ANT_ZERO)."""
    renomear = {t: t.replace(c, novo, 1) for c, novo in zip(COVARIAVEIS, covariaveis)
                for t in params.index if t.startswith(c)}
    return params.rename(renomear)


def mecanismo_proporcoes(m):
    """O padrão dos resíduos vem de as proporções serem calculadas com as mesmas multas de Y?

    Num município-mês com poucas multas, a proporção sai 0 (ou extrema) com mais frequência só porque Y é pequeno.
    Dois cenários enfraquecem esse vínculo sem selecionar pela resposta: municípios com população de ao menos
    LIMIAR_POPULACAO (exposição exógena; muitas multas por mês) e proporções do mês anterior, que não usam as multas
    do próprio mês. Em cada cenário: NB2 linear x splines + I(zero), padrão residual e IRR das proporções.
    """
    rng = np.random.default_rng([SEMENTE, 11])
    defasadas = [f"{c}_ANT" for c in COVARIAVEIS]
    base_def = adiciona_defasagem(m.df).dropna(subset=defasadas).reset_index(drop=True)
    base_def = adiciona_termos_proporcoes(base_def, defasadas)
    cenarios = {
        'Todos os municípios': (m.df, COVARIAVEIS),
        f'População >= {LIMIAR_POPULACAO // 1000} mil hab.':
            (m.df[m.df['POPULACAO'] >= LIMIAR_POPULACAO].reset_index(drop=True), COVARIAVEIS),
        'Com mês anterior: proporções do mês': (base_def, COVARIAVEIS),
        'Com mês anterior: proporções do mês anterior': (base_def, defasadas),
    }

    resultados = {}
    for nome, (df, covariaveis) in cenarios.items():
        grupos = grupos_municipio(df)
        y = df['TOTAL_MULTAS'].to_numpy(dtype=float)
        r = {'n': len(df), 'n_municipios': len(np.unique(grupos)), 'covariaveis': covariaveis}
        inicio = inicio_renomeado(m.ajuste_nb2.params, covariaveis)
        for versao, opcoes in [('linear', {}), ('splines', {'splines': True, 'zero': True})]:
            formula = formula_forma(covariaveis=covariaveis, **opcoes)
            ajuste = ajusta_nb2(formula, df, start_params=inicio)
            agrup = glm_nb(formula, df, ajuste.params['alpha'], grupos)
            r_q = residuo_quantilico(y, np.asarray(agrup.fittedvalues), ajuste.params['alpha'], rng)
            r[versao] = {'ajuste': ajuste, 'agrup': agrup, 'padrao': padrao_residual(df, r_q, covariaveis)}
        r['testes'] = testes_extras(r['linear']['ajuste'], r['splines']['ajuste'], r['splines']['agrup'])
        resultados[nome] = r
    return resultados


# EXPOSIÇÃO: OFFSET log(N) x log(N) COMO COVARIÁVEL LIVRE

def exposicao_livre(m, formas):
    """A elasticidade em relação à população (coeficiente de log N) em cada forma das proporções e, na forma
    principal, a comparação offset x log(N) livre: resíduos por decil de população e efeitos das proporções.

    Com offset, a média é proporcional a N (taxa per capita que não depende do tamanho do município); com log(N)
    livre, mu = N^b * exp(eta), e a taxa varia com o tamanho como N^(b - 1). Cada ajuste com a exposição
    EXPOSICAO é reaproveitado (formas) ou feito primeiro, e a outra exposição parte das estimativas dele.
    """
    def par_exposicoes(opcoes, df, grupos, inicio, covariaveis=COVARIAVEIS, pronto=None):
        par = {EXPOSICAO: pronto or ajusta_exposicao(opcoes, df, grupos, EXPOSICAO, inicio, covariaveis)}
        par[OUTRA_EXPOSICAO] = ajusta_exposicao(opcoes, df, grupos, OUTRA_EXPOSICAO, par[EXPOSICAO][0].params,
                                                covariaveis)
        return par

    def resumo(par):
        (offset, _), (livre, agrup) = par['offset'], par['livre']
        b, ep = agrup.params['LOG_POP'], agrup.bse['LOG_POP']
        wald = ((b - 1) / ep) ** 2
        return {'beta': b, 'ep': ep, 'ic': (b - Z_975 * ep, b + Z_975 * ep), 'wald': wald,
                'p_wald': stats.chi2.sf(wald, 1), 'dAIC': offset.aic - livre.aic, 'dBIC': offset.bic - livre.bic,
                'par': par, 'n': len(agrup.fittedvalues)}

    elasticidades = {}
    for nome, f in formas.items():
        par = par_exposicoes(f['opcoes'], m.df, m.grupos, None, pronto=(f['ajuste'], f['agrup']))
        elasticidades[nome] = resumo(par)

    # O mesmo teste (forma do modelo principal) em cenários que enfraquecem o vínculo entre as proporções e as
    # multas do próprio mês: só os municípios maiores, onde as proporções nulas são raras, e as proporções do mês
    # anterior (na mesma base, para comparação, também as do próprio mês)
    defasadas = [f"{c}_ANT" for c in COVARIAVEIS]
    base_def = adiciona_defasagem(m.df).dropna(subset=defasadas).reset_index(drop=True)
    base_def = adiciona_termos_proporcoes(base_def, defasadas)
    cenarios = {
        f'população >= {LIMIAR_POPULACAO // 1000} mil hab.':
            (m.df[m.df['POPULACAO'] >= LIMIAR_POPULACAO].reset_index(drop=True), COVARIAVEIS),
        'com mês anterior: proporções do mês': (base_def, COVARIAVEIS),
        'com mês anterior: proporções do mês anterior': (base_def, defasadas),
    }
    for nome, (df, covariaveis) in cenarios.items():
        par = par_exposicoes(OPCOES_PRINCIPAL, df, grupos_municipio(df),
                             inicio_renomeado(m.ajuste_nb2.params, covariaveis), covariaveis)
        elasticidades[f'Splines + I(zero), {nome}'] = resumo(par)

    # Forma principal: resíduos por decil de população e efeitos das proporções, com offset e com log(N) livre
    principal = elasticidades[[nome for nome, f in formas.items() if f['principal']][0]]
    rng = np.random.default_rng([SEMENTE, 12])
    y = m.df['TOTAL_MULTAS'].to_numpy(dtype=float)
    posto_pop = m.df['LOG_POP'].rank(pct=True).to_numpy()
    padrao_pop, efeitos = {}, {}
    for exposicao in ('offset', 'livre'):
        ajuste, agrup = principal['par'][exposicao]
        r_q = residuo_quantilico(y, np.asarray(agrup.fittedvalues), ajuste.params['alpha'], rng)
        padrao_pop[NOMES_EXPOSICAO[exposicao]] = medias_por_bin(posto_pop, r_q, 10)
        efeitos[NOMES_EXPOSICAO[exposicao]] = efeitos_proporcoes(m, agrup)
    return {'elasticidades': elasticidades, 'principal': principal, 'padrao_pop': padrao_pop, 'efeitos': efeitos}


# CORRELAÇÃO ENTRE OS MESES DE UM MUNICÍPIO: GEE

def ajustar_gee(m):
    """NB2 por GEE com alpha fixado em alpha_hat e três estruturas de correlação de trabalho entre os meses.

    Com correlação independente, a GEE reproduz as estimativas do MLG com EP agrupados. A permutável supõe a mesma
    correlação entre quaisquer dois meses do município; a AR(1) faz a correlação decair com a distância em meses
    (as lacunas de meses sem registro entram pela distância real). O QIC (Pan, 2001) compara as estruturas.
    """
    df = m.df.reset_index(drop=True)
    mes = pd.PeriodIndex(df['PERIODO'], freq='M').asi8
    familia = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=m.alpha_hat)
    estruturas = {'Independente': sm.cov_struct.Independence(), 'Permutável': sm.cov_struct.Exchangeable(),
                  'AR(1)': sm.cov_struct.Autoregressive(grid=False)}
    resultados = {}
    for nome, estrutura in estruturas.items():
        ajuste = smf.gee(FORMULA, groups='MUNICIPIO_CLEAN', data=df, time=mes - mes.min(), family=familia,
                         cov_struct=estrutura, offset=offset_formula(FORMULA, df)).fit(maxiter=200)
        qic, qicu, penalidade = qic_pan(ajuste)
        rho = None if nome == 'Independente' else float(np.atleast_1d(estrutura.dep_params)[0])
        resultados[nome] = {'ajuste': ajuste, 'qic': qic, 'qicu': qicu, 'penalidade': penalidade, 'rho': rho}
    return resultados


def qic_pan(ajuste):
    """QIC e QICu de Pan (2001) com escala 1 (BN com alpha fixo): QIC = -2 Q + 2 tr(Omega_I V_R).

    Omega_I = X' diag(mu^2 / V(mu)) X é a informação sob independência (ligação log) e V_R, a covariância robusta.
    A quase-verossimilhança Q vem do statsmodels; a penalidade é calculada aqui porque o qic() do statsmodels 0.14
    monta Omega_I sem o peso 1/V(mu), o que a infla em ordens de grandeza quando mu é grande (capital).
    """
    modelo = ajuste.model
    quase_veross = modelo.qic(ajuste.params.to_numpy(), 1.0, ajuste.cov_params().to_numpy())[0]
    mu = np.asarray(ajuste.fittedvalues)
    X = modelo.exog
    omega = X.T @ (X * (mu ** 2 / modelo.family.variance(mu))[:, None])
    penalidade = float(np.trace(omega @ ajuste.cov_params().to_numpy()))
    return -2 * quase_veross + 2 * penalidade, -2 * quase_veross + 2 * len(ajuste.params), penalidade


# FUNÇÃO DE VARIÂNCIA: NB1, NB2 E NB-P

LIMITES_P = (1.5, 2.5)


def funcao_variancia(m):
    """NB1 e NB-P com o preditor principal; p da NB-P pela verossimilhança perfilada, com IC de 95% perfilado."""
    nb1 = ajusta_nb1(FORMULA, m.df, m.grupos)

    cache = {}

    def llf_p(p):
        """Log-verossimilhança perfilada em p; -inf onde a NB-P não converge (longe do máximo)."""
        if p not in cache:
            try:
                cache[p] = ajusta_nbp(FORMULA, m.df, p, m.ajuste_nb2).llf
            except RuntimeError:
                cache[p] = -np.inf
        return cache[p]

    perfil = optimize.minimize_scalar(lambda p: -llf_p(p), bounds=LIMITES_P, method='bounded',
                                      options={'xatol': 1e-4})
    p_hat = float(perfil.x)
    nbp = ajusta_nbp(FORMULA, m.df, p_hat, m.ajuste_nb2, grupos=m.grupos)

    # IC de 95% de p: {p : 2 (llf(p_hat) - llf(p)) <= qui-quadrado(1; 0,95)}. Cada limite é procurado a partir de
    # p_hat, em passos crescentes, até a verossimilhança cair o bastante; NaN se a busca sair de LIMITES_P.
    limite = stats.chi2.ppf(0.95, 1) / 2
    def desnivel(p):
        return nbp.llf - llf_p(p) - limite

    def limite_ic(direcao):
        anterior, passo = p_hat, 0.01
        while True:
            atual = anterior + direcao * passo
            if not LIMITES_P[0] <= atual <= LIMITES_P[1] or not np.isfinite(llf_p(atual)):
                return np.nan
            if desnivel(atual) > 0:
                return optimize.brentq(desnivel, min(anterior, atual), max(anterior, atual), xtol=1e-4)
            anterior, passo = atual, passo * 1.5

    ic = [limite_ic(-1), limite_ic(+1)]

    lr_nb2 = 2 * (nbp.llf - m.ajuste_nb2.llf)   # H0: p = 2
    lr_nb1 = 2 * (nbp.llf - nb1.llf)            # H0: p = 1
    return {
        'nb1': nb1, 'nbp': nbp, 'p': p_hat, 'ic_p': tuple(ic), 'perfil_no_limite': np.isclose(p_hat, LIMITES_P).any(),
        'k_nbp': len(nbp.params) + 1,            # betas + alpha + p
        'lr_nb2': lr_nb2, 'p_lr_nb2': stats.chi2.sf(lr_nb2, 1),
        'lr_nb1': lr_nb1, 'p_lr_nb1': stats.chi2.sf(lr_nb1, 1),
    }


def media_variancia(m, n_bins=25):
    """(y - mu_hat)^2 médio por faixa de mu_hat da NB2 (estimativa empírica da variância; capital à parte)."""
    mu = np.asarray(m.modelo_nb.fittedvalues)
    y = m.df['TOTAL_MULTAS'].to_numpy(dtype=float)
    capital = (m.df['MUNICIPIO_CLEAN'] == CAPITAL).to_numpy()
    d = pd.DataFrame({'mu': mu[~capital], 'q': (y[~capital] - mu[~capital]) ** 2})
    faixas = d.groupby(pd.qcut(np.log(d['mu']), n_bins), observed=True).agg(
        mu=('mu', 'mean'), var=('q', 'mean'), n=('q', 'size'))
    return faixas, (mu[capital].mean(), ((y[capital] - mu[capital]) ** 2).mean(), capital.sum())


PONTOS_EFEITO = {'Zero': None, 'P10': 0.10, 'P25': 0.25, 'P75': 0.75, 'P90': 0.90}


def linha_referencia(m):
    """Uma linha com as proporções na mediana do treino, a mesorregião de referência e o primeiro mês da série.

    Serve de referência para os efeitos parciais; o mês e a mesorregião se cancelam nos contrastes, mas precisam
    existir para montar a matriz de planejamento das versões com termos de mês.
    """
    ref = m.df[COVARIAVEIS].median().to_frame().T.assign(MESORREGIAO=m.categoria_ref, MES=str(m.mes_ref),
                                                          LOG_POP=m.df['LOG_POP'].median())
    return adiciona_termos_derivados(ref)


def efeitos_proporcoes(m, agrup):
    """IRR de cada proporção em pontos da distribuição (0 e percentis dos valores positivos) contra a mediana."""
    referencia = linha_referencia(m)
    linhas = []
    for c in COVARIAVEIS:
        positivos = m.df.loc[m.df[c] > 0, c]
        pontos = {nome: 0.0 if q is None else float(positivos.quantile(q)) for nome, q in PONTOS_EFEITO.items()}
        est, ep = efeito_parcial(agrup, referencia, c, np.array(list(pontos.values())))
        for (nome, x), e, s in zip(pontos.items(), est, ep):
            linhas.append({'covariavel': c, 'ponto': nome, 'x': x, 'irr': np.exp(e),
                           'inf': np.exp(e - Z_975 * s), 'sup': np.exp(e + Z_975 * s)})
    return pd.DataFrame(linhas)


def efeito_parcial(agrup, df_ref, covariavel, grade):
    """log da razão de taxas f(x) - f(x_ref) de uma proporção, demais termos fixos em df_ref; IC 95% agrupado.

    df_ref tem uma linha com as proporções na mediana do treino e a mesorregião de referência; x_ref é a mediana
    da própria proporção. Os termos derivados (indicadora de zero e spline) são recalculados para cada x.
    """
    desenho = agrup.model.data.design_info
    novos = df_ref.loc[df_ref.index.repeat(len(grade))].reset_index(drop=True).assign(**{covariavel: grade})
    X = np.asarray(build_design_matrices([desenho], adiciona_termos_proporcoes(novos))[0])
    X_ref = np.asarray(build_design_matrices([desenho], adiciona_termos_proporcoes(df_ref))[0])
    C = X - X_ref
    est = C @ agrup.params.to_numpy()
    ep = np.sqrt(np.einsum('ij,jk,ik->i', C, agrup.cov_params().to_numpy(), C))
    return est, ep


def efeitos_mes_centrados(m):
    """Efeito de cada mês de treino em relação à média dos meses (média geométrica das taxas), com IC agrupado.

    Contrastes delta_m - média(delta), com delta_ref = 0; centrar na média torna os efeitos fixos e o ciclo
    harmônico comparáveis e não depende da escolha do mês de referência.
    """
    periodo_por_mes = m.df.groupby('MES_NUM')['PERIODO'].first().sort_values()   # ordem cronológica
    meses = list(periodo_por_mes.index)
    termo = lambda mes: f"C(MES_NUM, Treatment(reference={m.mes_ref}))[T.{mes}]"
    posicao = {mes: m.agrup_mes.params.index.get_loc(termo(mes)) for mes in meses if mes != m.mes_ref}
    L = np.zeros((len(meses), len(m.agrup_mes.params)))
    for i, mes in enumerate(meses):
        if mes != m.mes_ref:
            L[i, posicao[mes]] += 1
        L[i, list(posicao.values())] -= 1 / len(meses)

    efeito = L @ m.agrup_mes.params.to_numpy()
    ep = np.sqrt(np.diag(L @ m.agrup_mes.cov_params().to_numpy() @ L.T))
    harmonico = ciclo_harmonico(meses, m.d_sen, m.d_cos)
    return pd.DataFrame({
        'periodo': periodo_por_mes.to_numpy(), 'mes': meses,
        'irr': np.exp(efeito), 'inf': np.exp(efeito - Z_975 * ep), 'sup': np.exp(efeito + Z_975 * ep),
        'p': 2 * stats.norm.sf(np.abs(efeito / ep)),
        'irr_harm': np.exp(harmonico - harmonico.mean()),
    }), harmonico.mean()


# TABELAS

def ordem_termos(params):
    """Intercepto, log(N), termos das proporções (bloco a bloco) e depois os demais termos, na ordem do preditor."""
    ordem = ['Intercept', 'LOG_POP'] + TERMOS_PROPORCOES
    return [t for t in ordem if t in params.index] + [t for t in params.index if t not in ordem and t != 'alpha']


def valor_p_termo(modelo, termo):
    """Valor-p de Wald do termo (H0: coeficiente = 0); para log(N), H0: coeficiente = 1 (o offset)."""
    if termo not in modelo.params.index:
        return np.nan
    if termo == 'LOG_POP':
        return 2 * stats.norm.sf(abs((modelo.params[termo] - 1) / modelo.bse[termo]))
    return modelo.pvalues[termo]


NOTA_VALOR_P_LOGN = ("Para $\\log N_i$, o valor-$p$ é de $H_0$: $\\beta_{\\log N} = 1$ (offset)."
                     if EXPOSICAO == 'livre' else "")


def taxa_referencia(m, ajuste):
    """Taxa prevista (multas por 10 mil hab. por mês) na linha de referência: proporções na mediana, mesorregião
    de referência e população mediana (com log(N) livre, a taxa depende do tamanho do município)."""
    referencia = linha_referencia(m)
    mu = float(np.asarray(ajuste.predict(referencia, offset=offset_previsao(ajuste, referencia)))[0])
    return mu / np.exp(referencia['LOG_POP'].iloc[0]) * 1e4, float(np.exp(referencia['LOG_POP'].iloc[0]))


def exportar_tabelas(m, sens, truncada, espec, selecao):
    termos = [t for t in ordem_termos(m.modelo_nb.params)]
    termos_meso = [t for t in termos if t.startswith('C(MESORREGIAO)')]

    # Coeficientes da NB2: inferência agrupada por município. O IRR só é reportado onde um coeficiente isolado tem
    # interpretação (indicadoras de zero e mesorregiões); os efeitos das proporções estão em tabela_efeitos_proporcoes
    linhas = []
    for t in termos:
        est, ep_ag = m.modelo_nb.params[t], m.modelo_nb_agrup.bse[t]
        if t.endswith('_ZERO') or t.startswith('C(MESORREGIAO)'):
            v, lo, hi = irr_com_ic(est, ep_ag)
            irr, ic = num(v, 3), f"[{num(lo, 3)}; {num(hi, 3)}]"
        else:
            irr = ic = '--'
        linhas.append([rotulo(t), num(est, 4), num(m.modelo_nb.bse[t], 4), num(ep_ag, 4),
                       formatar_p(valor_p_termo(m.modelo_nb_agrup, t)), irr, ic])
    taxa_ref, pop_ref = taxa_referencia(m, m.modelo_nb)
    texto_pop = (f", com a população mediana ({num(pop_ref, 0)} hab.)" if EXPOSICAO == 'livre' else "")
    texto_logn = (f" $\\hat\\beta_{{\\log N}}$ é a elasticidade da contagem em relação à população: a taxa per "
                  f"capita varia com o tamanho do município como $N_i^{{\\hat\\beta_{{\\log N}} - 1}}$. "
                  + NOTA_VALOR_P_LOGN if EXPOSICAO == 'livre' else "")
    salvar_latex(
        pd.DataFrame(linhas, columns=['Termo', 'Estimativa', 'EP (modelo)', 'EP agrup.', 'Valor-$p$ agrup.',
                                      'IRR', 'IC 95\\% agrup.']),
        "tabela_coeficientes_nb.tex",
        caption=(f"NB2 (ligação log, {DESCRICAO_EXPOSICAO[EXPOSICAO]}; splines cúbicas restritas e indicadoras de "
                 f"zero nas proporções), treino. EP, valor-$p$ e IC agrupados por município ({m.n_municipios})."
                 f"{texto_logn} IRR das "
                 f"indicadoras de proporção nula (em relação ao limite $x \\to 0^+$ da spline) e das mesorregiões "
                 f"(ref.: {m.categoria_ref}); os termos lineares e não lineares só têm interpretação em conjunto "
                 f"(Tabela~\\ref{{tab:efeitos_proporcoes}}). Taxa prevista com as proporções na mediana, na "
                 f"mesorregião de referência{texto_pop}: {num(taxa_ref, 1)} multas por 10 mil hab. por mês."),
        label="tab:coeficientes_nb",
    )

    # Efeitos das proporções: IRR em pontos da distribuição em relação à mediana, com IC agrupado
    efeitos = efeitos_proporcoes(m, m.modelo_nb_agrup)
    salvar_latex(
        pd.DataFrame({
            'Proporção': [ROTULOS_CURTOS[c] if i == 0 else '' for c, g in efeitos.groupby('covariavel', sort=False)
                          for i in range(len(g))],
            'Ponto': efeitos['ponto'],
            'Valor da proporção': [num(v, 3) for v in efeitos['x']],
            'IRR': [num(v, 3) for v in efeitos['irr']],
            'IC 95\\% agrup.': [f"[{num(a, 3)}; {num(b, 3)}]" for a, b in zip(efeitos['inf'], efeitos['sup'])],
        }),
        "tabela_efeitos_proporcoes.tex",
        caption=("Efeito de cada proporção na taxa de multas (NB2 principal, treino): razão de taxas (IRR) em pontos "
                 "da distribuição em relação à mediana da proporção, com as demais proporções na mediana. "
                 "Percentis calculados entre os valores positivos; o ponto 0 inclui a indicadora de proporção nula. "
                 "IC de 95\\% agrupado por município."),
        label="tab:efeitos_proporcoes",
    )

    # Qualidade do ajuste da NB2
    gl_resid = m.modelo_nb.df_resid
    salvar_latex(
        pd.DataFrame({
            'Estatística': ['Observações ($n$)', 'Parâmetros (incluindo $\\alpha$)', '$\\hat\\alpha$ (EP)',
                            'Log-verossimilhança', 'AIC', 'BIC', 'Deviance', 'Graus de liberdade residuais',
                            'Deviance / gl', 'Pearson $\\chi^2$ / gl'],
            'Valor': [num(m.n_obs, 0), num(m.k_log, 0), est_ep(m.alpha_hat, m.alpha_ep),
                      num(m.ajuste_nb2.llf, 2), num(m.ajuste_nb2.aic, 2), num(m.ajuste_nb2.bic, 2),
                      num(m.modelo_nb.deviance, 2), num(gl_resid, 0), num(m.modelo_nb.deviance / gl_resid, 4),
                      num(m.modelo_nb.pearson_chi2 / gl_resid, 4)],
        }),
        "tabela_ajuste_nb.tex",
        caption="Medidas de qualidade do ajuste da NB2 no conjunto de treino.",
        label="tab:ajuste_nb",
    )

    # Ligação log x ligação canônica
    salvar_latex(
        pd.DataFrame({
            'Ligação': ['$\\log(\\mu_i)$', '$\\log\\{\\alpha\\mu_i / (1 + \\alpha\\mu_i)\\}$ (canônica)'],
            'Exposição $N_i$': [{'livre': 'covariável $\\log(N_i)$', 'offset': 'offset $\\log(N_i)$'}[EXPOSICAO],
                                'covariável $\\log(N_i)$'],
            '$\\hat\\alpha$': [num(m.alpha_hat, 4), num(m.alpha_can, 4)],
            'Parâmetros': [num(m.k_log, 0), num(m.k_can, 0)],
            'Log-verossimilhança': [num(m.ajuste_nb2.llf, 2), num(m.llf_can, 2)],
            'AIC': [num(m.ajuste_nb2.aic, 2), num(m.aic_can, 2)],
            'BIC': [num(m.ajuste_nb2.bic, 2), num(m.bic_can, 2)],
        }),
        "tabela_comparacao_ligacao.tex",
        caption=("Ligação log (modelo principal) e ligação canônica da BN, com as mesmas covariáveis e efeitos de "
                 "mesorregião (treino)."),
        label="tab:comparacao_ligacao",
    )

    # Coeficientes Poisson x NB2 (EP agrupados; o quase-Poisson coincide com o Poisson nessa base)
    def bloco(modelo):
        return pd.DataFrame({
            'Estimativa (EP)': [est_ep(modelo.params[t], modelo.bse[t]) for t in termos],
            'Valor-$p$': [formatar_p(valor_p_termo(modelo, t)) for t in termos],
        }, index=[rotulo(t) for t in termos])

    salvar_latex(
        pd.concat({'Poisson': bloco(m.modelo_poi_agrup), 'Binomial Negativa (NB2)': bloco(m.modelo_nb_agrup)},
                  axis=1),
        "tabela_coeficientes_comparacao.tex", index=True,
        caption=(f"Estimativas do Poisson e da NB2 (ligação log, {DESCRICAO_EXPOSICAO[EXPOSICAO]}, treino), com EP e "
                 "valores-$p$ agrupados por município. O quase-Poisson tem as mesmas estimativas do Poisson e, com EP "
                 f"agrupados, os mesmos EP. {NOTA_VALOR_P_LOGN}").strip(),
        label="tab:coeficientes_comparacao",
    )

    # Qualidade do ajuste: Poisson, quase-Poisson e NB2 (deviance e Pearson divididos por phi no quase-Poisson)
    gl_poi = m.modelo_poi.df_resid
    salvar_latex(
        pd.DataFrame({
            'Modelo': ['Poisson', 'Quase-Poisson', 'Binomial Negativa (NB2)'],
            'Variância': ['$\\mu_i$', '$\\phi\\mu_i$', '$\\mu_i + \\alpha\\mu_i^2$'],
            'Dispersão': ['$\\phi = 1$', f"$\\hat\\phi = {num(m.phi_qp, 2, matematico=True)}$",
                          f"$\\hat\\alpha = {num(m.alpha_hat, 4, matematico=True)}$"],
            'Parâm.': [num(m.k_poi, 0), num(m.k_poi + 1, 0), num(m.k_log, 0)],
            'Log-veross.': [num(m.modelo_poi.llf, 2), '--', num(m.ajuste_nb2.llf, 2)],
            'AIC': [num(m.aic_poi, 2), '--', num(m.ajuste_nb2.aic, 2)],
            'BIC': [num(m.bic_poi, 2), '--', num(m.ajuste_nb2.bic, 2)],
            'Deviance / gl': [num(m.modelo_poi.deviance / gl_poi, 4),
                              num(m.modelo_qp.deviance / m.phi_qp / gl_poi, 4),
                              num(m.modelo_nb.deviance / gl_resid, 4)],
            'Pearson $\\chi^2$ / gl': [num(m.modelo_poi.pearson_chi2 / gl_poi, 4),
                                       num(m.modelo_qp.pearson_chi2 / m.phi_qp / gl_poi, 4),
                                       num(m.modelo_nb.pearson_chi2 / gl_resid, 4)],
        }),
        "tabela_comparacao_modelos.tex",
        caption=(f"Poisson, quase-Poisson e NB2 no treino; no quase-Poisson, deviance e Pearson divididos por "
                 f"$\\hat\\phi$. TRV Poisson $\\times$ NB2 ($H_0$: $\\alpha = 0$, na fronteira): "
                 f"$\\mathrm{{LR}} = {num(m.lr_stat, 2, matematico=True)}$, valor-$p$ {formatar_p(m.p_lr)}."),
        label="tab:comparacao_modelos",
    )

    # Sazonalidade: ajuste das três versões e testes dos termos de mês
    n_indicadoras = len(termos_sazonais(m.ajuste_nb2_mes.params))
    periodos_treino = sorted(m.df['PERIODO'].unique())
    salvar_latex(
        pd.DataFrame({
            'Versão': list(m.versoes_sazonalidade),
            'Termos de mês': ['--', '$\\sin$ e $\\cos$ de $2\\pi m/12$', f"{n_indicadoras} indicadoras"],
            'Parâmetros': [num(len(a.params), 0) for a in m.versoes_sazonalidade.values()],
            '$\\hat\\alpha$': [num(a.params['alpha'], 4) for a in m.versoes_sazonalidade.values()],
            'Log-verossimilhança': [num(a.llf, 2) for a in m.versoes_sazonalidade.values()],
            'AIC': [num(a.aic, 2) for a in m.versoes_sazonalidade.values()],
            'BIC': [num(a.bic, 2) for a in m.versoes_sazonalidade.values()],
        }),
        "tabela_sazonalidade_ajuste.tex",
        caption=(f"NB2 (ligação log, {DESCRICAO_EXPOSICAO[EXPOSICAO]}) com e sem termos de mês, no treino "
                 f"({len(periodos_treino)} meses, de "
                 f"{rotulo_periodo(periodos_treino[0])} a {rotulo_periodo(periodos_treino[-1])})."),
        label="tab:sazonalidade_ajuste",
    )
    linhas_testes = []
    for versao, testes in m.testes_sazonalidade.items():
        lr, gl, p = testes['trv']
        w, _, p_w = testes['wald']
        linhas_testes.append([f"{versao} $\\times$ sem sazonalidade", num(gl, 0), num(lr, 2), formatar_p(p),
                              num(w, 2), formatar_p(p_w)])
    lr, gl, p = m.trv_harm_mes
    linhas_testes.append(["Efeitos fixos de mês $\\times$ harmônicos", num(gl, 0), num(lr, 2), formatar_p(p),
                          '--', '--'])
    salvar_latex(
        pd.DataFrame(linhas_testes, columns=['Comparação', 'gl', 'TRV', 'Valor-$p$', 'Wald agrup.',
                                             'Valor-$p$ agrup.']),
        "tabela_sazonalidade_testes.tex",
        caption=("Testes dos termos de mês na NB2 (treino): TRV e Wald com EP agrupados por município. A série tem um "
                 "único ano, então os efeitos de mês não separam sazonalidade de choques do próprio mês."),
        label="tab:sazonalidade_testes",
    )

    efeitos, _ = efeitos_mes_centrados(m)
    salvar_latex(
        pd.DataFrame({
            'Mês': [rotulo_periodo(p) for p in efeitos['periodo']],
            'IRR': [num(v, 4) for v in efeitos['irr']],
            'IC 95\\% agrup.': [f"[{num(a, 4)}; {num(b, 4)}]" for a, b in zip(efeitos['inf'], efeitos['sup'])],
            'Valor-$p$ agrup.': [formatar_p(p) for p in efeitos['p']],
            'IRR harmônicos': [num(v, 4) for v in efeitos['irr_harm']],
        }),
        "tabela_efeitos_mes.tex",
        caption=(f"IRR de cada mês em relação à média dos meses de treino (efeitos fixos de mês e harmônicos), com IC "
                 f"agrupado. Ciclo harmônico: pico em {nome_mes(m.mes_pico)}, vale em {nome_mes(m.mes_pico + 6)}, "
                 f"razão pico/vale de {num(m.razao_pico_vale, 3)}."),
        label="tab:efeitos_mes",
    )

    # Coeficientes das três versões sazonais (as indicadoras de mês estão em tabela_efeitos_mes.tex)
    termos_saz = ([t for t in ['Intercept', 'LOG_POP'] if t in m.modelo_nb.params.index] + TERMOS_PROPORCOES
                  + ['SEN_MES', 'COS_MES'] + termos_meso)

    def bloco_saz(versao):
        modelo, ajuste = m.agrup_sazonalidade[versao], m.versoes_sazonalidade[versao]
        gl = modelo.df_resid
        corpo = [[est_ep(modelo.params.get(t, np.nan), modelo.bse.get(t, np.nan)),
                  formatar_p(valor_p_termo(modelo, t))] for t in termos_saz]
        resumo = [
            [f"sim ({n_indicadoras})" if versao == 'Efeitos fixos de mês' else 'não', ''],
            [est_ep(ajuste.params['alpha'], ajuste.bse['alpha']), ''],
            [num(ajuste.llf, 2), ''], [num(ajuste.aic, 2), ''], [num(ajuste.bic, 2), ''],
            [num(modelo.deviance / gl, 4), ''], [num(modelo.pearson_chi2 / gl, 4), ''],
        ]
        indice = [rotulo(t) for t in termos_saz] + ['Indicadoras de mês', '$\\hat\\alpha$ (EP)',
                                                    'Log-verossimilhança', 'AIC', 'BIC', 'Deviance / gl',
                                                    'Pearson $\\chi^2$ / gl']
        return pd.DataFrame(corpo + resumo, index=indice, columns=['Estimativa (EP)', 'Valor-$p$'])

    salvar_latex(
        pd.concat({v: bloco_saz(v) for v in m.agrup_sazonalidade}, axis=1),
        "tabela_coeficientes_sazonalidade.tex", index=True,
        caption=("NB2 sem termos de mês, com harmônicos e com efeitos fixos de mês (treino), com EP e valores-$p$ "
                 f"agrupados por município. Deviance e Pearson com $\\alpha$ fixado em $\\hat\\alpha$. "
                 f"{NOTA_VALOR_P_LOGN}").strip(),
        label="tab:coeficientes_sazonalidade",
    )

    # Sensibilidade 1: sem a capital
    corpo = {nome: [est_ep(s['modelo'].params[t], s['modelo'].bse[t]) for t in termos] +
             [num(s['n'], 0), est_ep(*s['alpha']) if s['alpha'] else '--'] for nome, s in sens.items()}
    salvar_latex(
        pd.DataFrame(corpo, index=[rotulo(t) for t in termos] + ['Observações ($n$)', '$\\hat\\alpha$ (EP)']),
        "tabela_sensibilidade_capital.tex", index=True,
        caption=("Estimativas (EP agrupado por município) do Poisson e da NB2 com e sem a capital, que concentra "
                 "cerca de 2/3 das multas (treino)."),
        label="tab:sensibilidade_capital",
    )

    # Sensibilidade 2: BN truncada em zero
    if truncada['convergiu']:
        aj = truncada['ajuste']
        nomes_trunc = list(m.ajuste_nb2.params.index)   # mesma ordem: betas e alpha
        params_trunc = pd.Series(np.asarray(aj.params), index=nomes_trunc)
        ep_trunc = pd.Series(np.asarray(aj.bse), index=nomes_trunc)
        salvar_latex(
            pd.DataFrame({
                'NB2': [est_ep(m.modelo_nb.params[t], m.modelo_nb_agrup.bse[t]) for t in termos] +
                       [est_ep(m.alpha_hat, m.alpha_ep), num(m.ajuste_nb2.llf, 2)],
                'BN truncada em zero': [est_ep(params_trunc[t], ep_trunc[t]) for t in termos] +
                                       [est_ep(params_trunc['alpha'], ep_trunc['alpha']), num(aj.llf, 2)],
            }, index=[rotulo(t) for t in termos] + ['$\\alpha$ (EP)', 'Log-verossimilhança']),
            "tabela_sensibilidade_truncada.tex", index=True,
            caption=("NB2 e BN (NB2) truncada em zero, com a mesma fórmula e exposição, no treino (a base só tem "
                     "$Y \\geq 1$). EP agrupados por município."),
            label="tab:sensibilidade_truncada",
        )

    # Testes de especificação: offset e ligação
    off, lig = espec['offset'], espec['ligacao']
    alt = off['alternativa']
    salvar_latex(
        pd.DataFrame([
            [f"Modelo principal ({DESCRICAO_EXPOSICAO[EXPOSICAO]})", '--', '--', '--', '--', '--', '--',
             num(m.ajuste_nb2.aic, 2), num(m.ajuste_nb2.bic, 2)],
            ['Offset, $H_0$: $\\beta_{\\log N} = 1$ (Wald agrup.)', num(off['beta'], 4), num(off['ep'], 4),
             f"[{num(off['ic'][0], 4)}; {num(off['ic'][1], 4)}]", num(off['wald'], 2), '1',
             formatar_p(off['p_wald']), num(alt.aic, 2), num(alt.bic, 2)],
            ['Offset, $H_0$: $\\beta_{\\log N} = 1$ (TRV)', '--', '--', '--', num(off['lr'], 2), '1',
             formatar_p(off['p_lr']), num(alt.aic, 2), num(alt.bic, 2)],
            ['Ligação (Pregibon), $H_0$: $\\gamma = 0$', num(lig['gama'], 4), num(lig['ep'], 4),
             f"[{num(lig['ic'][0], 4)}; {num(lig['ic'][1], 4)}]", num(lig['wald'], 2), '1',
             formatar_p(lig['p_wald']), num(lig['ajuste'].aic, 2), num(lig['ajuste'].bic, 2)],
        ], columns=['Teste', 'Estimativa', 'EP agrup.', 'IC 95\\%', 'Estatística', 'gl', 'Valor-$p$', 'AIC',
                    'BIC']),
        "tabela_testes_especificacao.tex",
        caption=(f"Testes de especificação da NB2 (treino). Offset: $\\log N_i$ como covariável livre contra o offset "
                 f"(coeficiente fixo em 1); o modelo alternativo é o de {DESCRICAO_EXPOSICAO[OUTRA_EXPOSICAO]}. "
                 "Pregibon: $\\hat\\eta_i^2$ (preditor linear ajustado) como covariável. AIC e BIC do modelo "
                 "alternativo."),
        label="tab:testes_especificacao",
    )

    # Seleção de covariáveis
    salvar_latex(
        pd.DataFrame({
            'Bloco retirado': [f"{ROTULOS_CURTOS[t]} (spline + I(zero))" if t in COVARIAVEIS else rotulo(t)
                               for t in selecao['termo']],
            'gl': [num(v, 0) for v in selecao['gl']],
            'TRV': [num(v, 2) for v in selecao['trv']],
            'Valor-$p$': [formatar_p(v) for v in selecao['p_trv']],
            'Wald agrup.': [num(v, 2) for v in selecao['wald']],
            'Valor-$p$ agrup.': [formatar_p(v) for v in selecao['p_wald']],
            '$\\Delta$AIC': [num(v, 2) for v in selecao['dAIC']],
            '$\\Delta$BIC': [num(v, 2) for v in selecao['dBIC']],
        }),
        "tabela_selecao_covariaveis.tex",
        caption=("Retirada de cada bloco da NB2 (todos os termos de uma proporção, ou as indicadoras de "
                 "mesorregião), com $\\alpha$ reestimado (treino). $\\Delta$: modelo sem o bloco menos o modelo "
                 "completo; valores positivos favorecem manter o bloco."),
        label="tab:selecao_covariaveis",
    )


def irr_texto(agrup, termo):
    """IRR por 10 p.p. e IC 95% agrupado, como texto."""
    v, lo, hi = irr_com_ic(agrup.params[termo], agrup.bse[termo], 0.1)
    return f"{num(v, 3)} [{num(lo, 3)}; {num(hi, 3)}]"


def teste_texto(teste):
    """'estatística (gl), valor-p' de uma tupla (estatística, gl, valor-p)."""
    if teste is None:
        return '--', '--'
    estatistica, gl, p = teste
    return f"{num(estatistica, 2)} ({gl})", formatar_p(p)


def exportar_tabelas_extensoes(m, formas, por_covariavel, mecanismo, gee, variancia, exposicao):
    # Forma funcional: as quatro formas no treino
    linhas = []
    for nome, f in formas.items():
        t = f['testes']
        trv_txt, p_trv = teste_texto(t['trv'] if t else None)
        wald_txt, p_wald = teste_texto(t['wald'] if t else None)
        nome_linha = nome + (' (principal)' if f['principal'] else ' (versão anterior)' if nome == 'Linear' else '')
        linhas.append([nome_linha, num(len(f['ajuste'].params), 0), num(f['ajuste'].aic, 2), num(f['ajuste'].bic, 2),
                       trv_txt, p_trv, wald_txt, p_wald, num(maior_desvio(f['padrao']), 2)])
    salvar_latex(
        pd.DataFrame(linhas, columns=['Forma das proporções', 'Parâm.', 'AIC', 'BIC', 'TRV (gl)', 'Valor-$p$',
                                      'Wald agrup. (gl)', 'Valor-$p$ agrup.', 'Maior $|\\bar r_Q|$ por decil']),
        "tabela_forma_funcional.tex",
        caption=("Forma funcional das proporções na NB2 (treino): indicadora de proporção nula e spline cúbica "
                 "restrita com 4 nós (2 termos não lineares por proporção). Testes contra a forma linear; última "
                 "coluna: maior média de $r_Q$ entre os decis das três proporções (próxima de 0 sob o modelo "
                 "correto)."),
        label="tab:forma_funcional",
    )

    linhas = []
    for c, t in por_covariavel.items():
        linhas.append([ROTULOS_CURTOS[c], *teste_texto(t['nl']), *teste_texto(t['zero']), *teste_texto(t['tudo'])])
    salvar_latex(
        pd.DataFrame(linhas, columns=pd.MultiIndex.from_tuples([
            ('', 'Proporção'), ('Não linearidade', 'Wald (gl)'), ('Não linearidade', 'Valor-$p$'),
            ('Indicadora de zero', 'Wald (gl)'), ('Indicadora de zero', 'Valor-$p$'),
            ('Efeito total', 'Wald (gl)'), ('Efeito total', 'Valor-$p$')])),
        "tabela_forma_funcional_termos.tex",
        caption=("Testes de Wald agrupados por município de cada proporção na NB2 com splines e indicadoras de zero "
                 "(treino). Efeito total: termo linear, termos não lineares e indicadora."),
        label="tab:forma_funcional_termos",
    )

    # Mecanismo: o padrão some quando a proporção não depende das multas do próprio mês?
    linhas, linhas_coef = [], []
    for nome, r in mecanismo.items():
        t = r['testes']
        rotulo_cenario = nome.replace('>=', '$\\geq$')
        linhas.append([rotulo_cenario, num(r['n'], 0), num(r['n_municipios'], 0), *teste_texto(t['trv']),
                       formatar_p(t['wald'][2]), num(t['dAIC'], 1), num(t['dBIC'], 1),
                       num(maior_desvio(r['linear']['padrao']), 2), num(maior_desvio(r['splines']['padrao']), 2)])
        linhas_coef.append([rotulo_cenario, num(r['n'], 0)] +
                           [irr_texto(r['linear']['agrup'], c) for c in r['covariaveis']] +
                           [est_ep(r['linear']['ajuste'].params['alpha'], r['linear']['ajuste'].bse['alpha'])])
    salvar_latex(
        pd.DataFrame(linhas, columns=['Cenário', '$n$', 'Municípios', 'TRV (gl)', 'Valor-$p$', 'Valor-$p$ Wald agrup.',
                                      '$\\Delta$AIC', '$\\Delta$BIC', 'Maior $|\\bar r_Q|$, linear',
                                      'Maior $|\\bar r_Q|$, splines + I(zero)']),
        "tabela_mecanismo_proporcoes.tex",
        caption=(f"NB2 linear $\\times$ splines + indicadoras de zero em cenários que enfraquecem o vínculo entre as "
                 f"proporções e as multas do próprio mês (treino). $\\Delta$: linear menos splines (positivo favorece "
                 f"as splines). A restrição é pela população, e não por $Y$, para não selecionar pela resposta."),
        label="tab:mecanismo_proporcoes",
    )
    salvar_latex(
        pd.DataFrame(linhas_coef, columns=['Cenário', '$n$'] + [ROTULOS_CURTOS[c] for c in COVARIAVEIS] +
                                          ['$\\hat\\alpha$ (EP)']),
        "tabela_mecanismo_coeficientes.tex",
        caption=("IRR por 10 p.p. (IC 95\\% agrupado por município) das proporções na NB2 linear em cada cenário "
                 "(treino). No último cenário, as proporções são as do mês anterior."),
        label="tab:mecanismo_coeficientes",
    )

    # GEE: estruturas de correlação de trabalho
    def bloco_gee(nome):
        r = gee[nome]
        aj = r['ajuste']
        corpo, indice = [], []
        for c in COVARIAVEIS:
            zero = f"{c}_ZERO"
            w, gl, p_w = wald_agrupado(aj, termos_proporcao(c))   # Wald com a covariância robusta da GEE
            corpo += [[est_ep(aj.params[zero], aj.bse[zero]), formatar_p(aj.pvalues[zero])],
                      [f"Wald = {num(w, 1)} ({gl} gl)", formatar_p(p_w)]]
            indice += [rotulo(zero), f"{ROTULOS_CURTOS[c]}: bloco inteiro"]
        corpo += [[num(r['rho'], 3) if r['rho'] is not None else '0 (fixa)', ''],
                  [num(r['qic'], 1), ''], [num(r['qicu'], 1), ''], [num(r['penalidade'], 1), '']]
        return pd.DataFrame(corpo, index=indice + ['Correlação de trabalho $\\hat\\rho$', 'QIC', 'QIC$_u$', 'CIC'],
                            columns=['Estimativa (EP robusto)', 'Valor-$p$'])
    salvar_latex(
        pd.concat({nome: bloco_gee(nome) for nome in gee}, axis=1),
        "tabela_gee.tex", index=True,
        caption=(f"NB2 por equações de estimação generalizadas (GEE) com $\\alpha$ fixado em "
                 f"$\\hat\\alpha = {num(m.alpha_hat, 4, matematico=True)}$, mesmo preditor e exposição (treino; "
                 f"{m.n_municipios} municípios). EP robustos (sanduíche com a informação esperada; o EP agrupado do "
                 "MLG nas demais tabelas usa a informação observada, mais conservadora aqui). QIC (Pan, 2001) e CIC "
                 "(Hin e Wang, 2009): menor valor indica a estrutura de correlação preferida."),
        label="tab:gee",
    )

    # Função de variância
    v = variancia
    nb1, nbp = v['nb1'], v['nbp']
    ic_p = '; '.join(num(x, 2) if np.isfinite(x) else 'limite' for x in v['ic_p'])
    linhas = [
        ['Poisson', '$\\mu$', '--', num(m.k_poi, 0), num(m.modelo_poi.llf, 2), num(m.aic_poi, 2), num(m.bic_poi, 2),
         m.modelo_poi_agrup],
        ['Quase-Poisson', '$\\phi\\mu$', f"$\\hat\\phi = {num(m.phi_qp, 1, matematico=True)}$", num(m.k_poi + 1, 0),
         '--', '--', '--', m.modelo_poi_agrup],
        ['NB1', '$\\mu + \\alpha\\mu$', f"$\\hat\\alpha = {num(nb1.params['alpha'], 2, matematico=True)}$",
         num(len(nb1.params), 0), num(nb1.llf, 2), num(nb1.aic, 2), num(nb1.bic, 2), nb1],
        ['NB2', '$\\mu + \\alpha\\mu^2$', f"$\\hat\\alpha = {num(m.alpha_hat, 4, matematico=True)}$",
         num(m.k_log, 0), num(m.ajuste_nb2.llf, 2), num(m.ajuste_nb2.aic, 2), num(m.ajuste_nb2.bic, 2),
         m.modelo_nb_agrup],
        ['NB-P', '$\\mu + \\alpha\\mu^p$',
         f"$\\hat\\alpha = {num(nbp.params['alpha'], 4, matematico=True)}$, "
         f"$\\hat p = {num(v['p'], 2, matematico=True)}$ [{ic_p}]",
         num(v['k_nbp'], 0), num(nbp.llf, 2), num(-2 * nbp.llf + 2 * v['k_nbp'], 2),
         num(-2 * nbp.llf + np.log(m.n_obs) * v['k_nbp'], 2), nbp],
    ]
    tabela = pd.DataFrame(
        [linha[:7] + [est_ep(linha[7].params[f"{c}_ZERO"], linha[7].bse[f"{c}_ZERO"]) for c in COVARIAVEIS]
         for linha in linhas],
        columns=['Modelo', 'Variância', 'Dispersão', 'Parâm.', 'Log-veross.', 'AIC', 'BIC'] +
                [rotulo(f"{c}_ZERO") for c in COVARIAVEIS],
    )
    salvar_latex(
        tabela, "tabela_funcao_variancia.tex",
        caption=(f"Função de variância (treino; ligação log, mesmo preditor e exposição). $p$ da NB-P pela "
                 f"verossimilhança perfilada, com IC de 95\\% perfilado. TRV NB-P $\\times$ NB2 ($H_0$: $p = 2$): "
                 f"{num(v['lr_nb2'], 2)}, valor-$p$ {formatar_p(v['p_lr_nb2'])}; NB-P $\\times$ NB1 ($H_0$: $p = 1$): "
                 f"{num(v['lr_nb1'], 2)}, valor-$p$ {formatar_p(v['p_lr_nb1'])}. Coeficientes das indicadoras de "
                 "proporção nula com EP agrupado por município; o quase-Poisson tem as estimativas do Poisson."),
        label="tab:funcao_variancia",
    )

    # Exposição: elasticidade em relação à população em cada forma e cenário
    linhas = []
    for nome, r in exposicao['elasticidades'].items():
        rotulo_linha = nome.replace('>=', '$\\geq$') + (' (principal)' if r is exposicao['principal'] else '')
        linhas.append([rotulo_linha, num(r['n'], 0), est_ep(r['beta'], r['ep'], 3),
                       f"[{num(r['ic'][0], 3)}; {num(r['ic'][1], 3)}]", formatar_p(r['p_wald']),
                       num(r['dAIC'], 1), num(r['dBIC'], 1)])
    salvar_latex(
        pd.DataFrame(linhas, columns=['Forma das proporções e base', '$n$', '$\\hat\\beta_{\\log N}$ (EP agrup.)',
                                      'IC 95\\%', 'Valor-$p$ ($H_0$: 1)', '$\\Delta$AIC', '$\\Delta$BIC']),
        "tabela_exposicao.tex",
        caption=("Elasticidade da contagem em relação à população: NB2 com $\\log N_i$ como covariável livre, sem "
                 "offset (treino). $\\hat\\beta_{\\log N} = 1$ equivale ao offset. $\\Delta$: modelo com offset menos "
                 "o modelo com $\\log N_i$ livre (positivo favorece a elasticidade livre). Wald com EP agrupado por "
                 f"município. (principal): forma das proporções do modelo principal, que usa "
                 f"{DESCRICAO_EXPOSICAO[EXPOSICAO]}."),
        label="tab:exposicao",
    )

    efeitos = exposicao['efeitos']
    nomes_versoes = list(efeitos)
    base = efeitos[nomes_versoes[0]]
    tabela = pd.DataFrame({
        'Proporção': [ROTULOS_CURTOS[c] if i == 0 else '' for c, g in base.groupby('covariavel', sort=False)
                      for i in range(len(g))],
        'Ponto': base['ponto'],
        'Valor': [num(v, 3) for v in base['x']],
        **{f"IRR, {versao}" + (' (principal)' if versao == NOMES_EXPOSICAO[EXPOSICAO] else ''):
           [f"{num(v, 3)} [{num(a, 3)}; {num(b, 3)}]"
            for v, a, b in zip(efeitos[versao]['irr'], efeitos[versao]['inf'], efeitos[versao]['sup'])]
           for versao in nomes_versoes},
    })
    salvar_latex(
        tabela, "tabela_exposicao_efeitos.tex",
        caption=("Efeitos das proporções (IRR em relação à mediana, IC 95\\% agrupado) na forma principal das "
                 "proporções, com offset $\\log N_i$ e com $\\log N_i$ como covariável livre (treino)."),
        label="tab:exposicao_efeitos",
    )


# FIGURAS

def grade_proporcao(m, c, n=200):
    """Valores positivos da proporção, do menor observado ao percentil 99 do treino (curvas de efeito)."""
    return np.linspace(m.df.loc[m.df[c] > 0, c].min(), m.df[c].quantile(0.99), n)


def desenhar_efeito(ax, agrup, referencia, c, grade, cor, nome, estilo='-', deslocamento=0.0, com_zero=True):
    """Curva do IRR da proporção c contra a mediana, com faixa de IC 95% agrupado e, se o modelo tem a indicadora
    de zero, o ponto x = 0 (quadrado, deslocado na horizontal para não sobrepor outros modelos)."""
    est, ep = efeito_parcial(agrup, referencia, c, grade)
    ax.plot(grade, np.exp(est), color=cor, linewidth=2, linestyle=estilo, label=nome, zorder=3)
    ax.fill_between(grade, np.exp(est - Z_975 * ep), np.exp(est + Z_975 * ep), color=cor, alpha=0.12, linewidth=0)
    if com_zero:
        e0, s0 = efeito_parcial(agrup, referencia, c, np.array([0.0]))
        ax.errorbar([deslocamento], np.exp(e0), yerr=[np.exp(e0) - np.exp(e0 - Z_975 * s0),
                                                      np.exp(e0 + Z_975 * s0) - np.exp(e0)],
                    fmt='s', color=cor, markersize=6, markeredgecolor='white', capsize=3, zorder=4)


def gerar_figuras(m):
    configurar_graficos()

    # Figura 6: efeito de cada mês e ciclo harmônico (estendido aos meses de teste)
    efeitos, media_harmonico = efeitos_mes_centrados(m)
    periodos_treino = list(efeitos['periodo'])
    n_meses_grafico = 12
    periodos_grafico = pd.period_range(periodos_treino[0], periods=n_meses_grafico, freq='M')
    posicao = {str(p): i for i, p in enumerate(periodos_grafico)}
    n_tr = len(periodos_treino)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(n_tr - 0.5, n_meses_grafico - 0.5, color=COR_FAIXA, alpha=0.5, linewidth=0, zorder=0)
    ax.text(n_tr - 0.4, 0.98, 'meses de teste\n(fora do ajuste)', transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=9, color=TINTA_SECUNDARIA)
    ax.axhline(1, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)

    # Ciclo harmônico contínuo no tempo; tracejado onde extrapola para os meses de teste
    t = np.linspace(0, n_meses_grafico - 1, 400)
    curva = np.exp(ciclo_harmonico(m.mes_ref + t, m.d_sen, m.d_cos) - media_harmonico)
    ajustado = t <= n_tr - 1
    ax.plot(t[ajustado], curva[ajustado], color=COR_HARM, linewidth=2, label='Harmônicos (sen/cos)', zorder=2)
    ax.plot(t[~ajustado], curva[~ajustado], color=COR_HARM, linewidth=2, linestyle='--',
            label='Harmônicos, extrapolação', zorder=2)
    x_mes = [posicao[p] for p in periodos_treino]
    ax.errorbar(x_mes, efeitos['irr'], yerr=[efeitos['irr'] - efeitos['inf'], efeitos['sup'] - efeitos['irr']],
                fmt='o', color=COR_MES, markersize=7, markeredgecolor='white', elinewidth=1.5, capsize=3,
                zorder=3, label='Efeito fixo do mês (IC 95% agrupado)')
    ax.set_xticks(range(n_meses_grafico), [rotulo_periodo(str(p)) for p in periodos_grafico], rotation=45,
                  ha='right')
    ax.set_xlim(-0.5, n_meses_grafico - 0.5)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel("IRR em relação à média dos meses")
    ax.set_title(f"Efeito do mês na taxa de multas (BN NB2, ligação log, {NOMES_EXPOSICAO[EXPOSICAO]})")
    ax.legend(loc='lower left', frameon=True, fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, "fig6_sazonalidade.png")

    # Figuras 10 e 10b: IRR nas três versões (a sazonalidade altera os demais efeitos?)
    cores = {'Sem sazonalidade': COR_SEM, 'Harmônicos': COR_HARM, 'Efeitos fixos de mês': COR_MES}
    termos_meso = [t for t in ordem_termos(m.modelo_nb.params) if t.startswith('C(MESORREGIAO)')]

    def painel_irr(ax, termos, escala):   # usado para as mesorregiões (figura 10b)
        y = np.arange(len(termos))[::-1]   # primeiro termo no topo
        for j, (versao, modelo) in enumerate(m.agrup_sazonalidade.items()):
            irr, lo, hi = irr_com_ic(modelo.params[termos].to_numpy(), modelo.bse[termos].to_numpy(), escala)
            ax.errorbar(irr, y + (1 - j) * 0.22, xerr=[irr - lo, hi - irr], fmt='o', color=cores[versao],
                        markersize=5, markeredgecolor='white', elinewidth=1.3, capsize=2, label=versao, zorder=3)
        ax.axvline(1, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
        ax.set_yticks(y, [rotulo(t) for t in termos])
        ax.set_ylim(-0.6, len(termos) - 0.4)
        ax.grid(axis='y', visible=False)

    referencia = linha_referencia(m)
    estilos = {'Sem sazonalidade': '-', 'Harmônicos': '--', 'Efeitos fixos de mês': ':'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, letra, c in zip(axes, 'abc', COVARIAVEIS):
        grade = grade_proporcao(m, c)
        for j, (versao, modelo) in enumerate(m.agrup_sazonalidade.items()):
            desenhar_efeito(ax, modelo, referencia, c, grade, cores[versao], versao, estilo=estilos[versao],
                            deslocamento=(j - 1) * 0.012 * grade.max())
        ax.axhline(1, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
        ax.axvline(referencia[c].iloc[0], color=TINTA_SECUNDARIA, linewidth=0.8, linestyle=':', zorder=1)
        ax.set_title(f"({letra}) {ROTULOS_CURTOS[c]}")
        ax.set_xlabel(ROTULOS_CURTOS[c])
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel("IRR em relação à mediana (IC 95% agrupado)")
    fig.suptitle("Efeitos das proporções com e sem termos de mês (BN NB2; quadrados: proporção = 0; "
                 "linha pontilhada vertical: mediana)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    salvar_figura(fig, "fig10_coeficientes_sazonalidade.png")

    fig, ax = plt.subplots(figsize=(9, 8.5))
    painel_irr(ax, termos_meso, 1.0)
    ax.set_xlabel(f"IRR em relação a {m.categoria_ref}, com IC 95% agrupado")
    fig.suptitle("Efeitos das mesorregiões com e sem termos de mês (BN NB2, ligação log)")
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    salvar_figura(fig, "fig10b_mesorregioes.png")


def gerar_figuras_extensoes(m, formas, mecanismo, variancia, exposicao):
    configurar_graficos()

    # Figura 17: forma funcional das proporções
    linear, flexivel = formas['Linear'], formas['Splines + I(zero)']
    defasada = mecanismo['Com mês anterior: proporções do mês anterior']['linear']
    series = [
        ('NB2 linear (versão anterior)', linear['padrao'], COR_LINEAR, '-', 'o'),
        ('NB2 com splines + I(zero) (modelo principal)', flexivel['padrao'], COR_SEM, '-', 's'),
        ('NB2 linear, proporções do mês anterior', defasada['padrao'], TINTA, '--', '^'),
    ]
    referencia = linha_referencia(m)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for j, c in enumerate(COVARIAVEIS):
        ax = axes[0, j]
        ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
        for k, (nome, padrao, cor, estilo, marcador) in enumerate(series):
            b = padrao[c]
            ax.errorbar(b['x'] + (k - 1) * 0.008, b['media'], yerr=b['ic'], fmt=marcador, linestyle=estilo, color=cor,
                        markersize=5, linewidth=1.5, capsize=2, markeredgecolor='white', label=nome, zorder=3)
        ax.set_title(f"({'abc'[j]}) {ROTULOS_CURTOS[c]}: $r_Q$ por decil")
        ax.set_xlabel("Posto percentual médio da proporção no decil")
        ax.grid(axis='x', visible=False)

        ax = axes[1, j]
        grade = grade_proporcao(m, c)
        desenhar_efeito(ax, linear['agrup'], referencia, c, np.r_[0.0, grade], COR_LINEAR, 'Linear (versão anterior)',
                        com_zero=False)
        desenhar_efeito(ax, flexivel['agrup'], referencia, c, grade, COR_SEM, 'Splines + I(zero) (principal)')
        ax.plot([], [], 's', color=COR_SEM, markersize=7, label='Proporção = 0 (principal)')   # entrada da legenda
        ax.axhline(1, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
        ax.axvline(referencia[c].iloc[0], color=TINTA_SECUNDARIA, linewidth=0.8, linestyle=':', zorder=1,
                   label='Mediana (referência do IRR)')
        ax.set_title(f"({'def'[j]}) {ROTULOS_CURTOS[c]}: efeito na taxa")
        ax.set_xlabel(ROTULOS_CURTOS[c])
        ax.grid(axis='x', visible=False)
    axes[0, 0].set_ylabel("$r_Q$ médio (IC 95%)")
    axes[1, 0].set_ylabel("IRR em relação à mediana (IC 95% agrupado)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.965))
    axes[1, 0].legend(loc='upper left', frameon=True, fontsize=9)
    fig.suptitle(f"Forma funcional das proporções na BN (NB2, ligação log, {NOMES_EXPOSICAO[EXPOSICAO]}; treino)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    salvar_figura(fig, "fig17_forma_funcional.png")

    # Figura 18: média x variância (escala log-log)
    faixas, (mu_cap, var_cap, n_cap) = media_variancia(m)
    v = variancia
    grade = np.logspace(np.log10(faixas['mu'].min() * 0.7), np.log10(max(mu_cap, faixas['mu'].max()) * 1.4), 300)
    curvas = [
        ('Poisson: $\\mu$', grade, COR_POISSON, ':'),
        (f"Quase-Poisson: $\\hat\\phi\\mu$ ($\\hat\\phi$ = {num(m.phi_qp, 1)})", m.phi_qp * grade, COR_QUASE, '-.'),
        (f"NB1: $(1 + \\hat\\alpha)\\mu$ ($\\hat\\alpha$ = {num(v['nb1'].params['alpha'], 1)})",
         (1 + v['nb1'].params['alpha']) * grade, COR_NB1, (0, (5, 2))),
        (f"NB2: $\\mu + \\hat\\alpha\\mu^2$ ($\\hat\\alpha$ = {num(m.alpha_hat, 3)})",
         grade + m.alpha_hat * grade ** 2, COR_SEM, '-'),
        (f"NB-P: $\\mu + \\hat\\alpha\\mu^{{\\hat p}}$ ($\\hat p$ = {num(v['p'], 2)})",
         grade + v['nbp'].params['alpha'] * grade ** v['p'], TINTA, '--'),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for nome, valores, cor, estilo in curvas:
        ax.plot(grade, valores, color=cor, linestyle=estilo, linewidth=2, label=nome, zorder=2)
    ax.scatter(faixas['mu'], faixas['var'], s=40, color=TINTA, edgecolors='white', linewidths=1, zorder=4,
               label=f"$(y - \\hat\\mu)^2$ médio por faixa de $\\hat\\mu$ ({len(faixas)} faixas)")
    ax.scatter([mu_cap], [var_cap], s=90, marker='D', color=TINTA, edgecolors='white', linewidths=1, zorder=4,
               label=f"Capital ({n_cap} meses)")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel("$\\hat\\mu$ da NB2 (escala log)")
    ax.set_ylabel("Variância (escala log)")
    ax.set_title("Média x variância: variância empírica e funções de variância ajustadas (treino)")
    ax.legend(loc='upper left', frameon=True, fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, "fig18_media_variancia.png")

    # Figura 21: exposição (elasticidade em relação à população e resíduos por decil de população)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    elasticidades = exposicao['elasticidades']
    y_pos = np.arange(len(elasticidades))[::-1]
    for y_i, (nome, r) in zip(y_pos, elasticidades.items()):
        principal = r is exposicao['principal']
        ax.errorbar(r['beta'], y_i, xerr=[[r['beta'] - r['ic'][0]], [r['ic'][1] - r['beta']]], fmt='o',
                    color=COR_SEM if principal else TINTA, markersize=8 if principal else 6, markeredgecolor='white',
                    elinewidth=1.5, capsize=3, zorder=3)
    ax.axvline(1, color=TINTA_SECUNDARIA, linewidth=1, linestyle='--', zorder=1)
    ax.text(0.995, 0.01, 'offset\n($\\beta = 1$)', transform=ax.get_xaxis_transform(), ha='right', va='bottom',
            fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_yticks(y_pos, [nome.replace('>=', '≥') + (' (principal)' if r is exposicao['principal'] else '')
                          for nome, r in elasticidades.items()], fontsize=9)
    ax.set_xlabel("$\\hat\\beta_{\\log N}$ com IC 95% agrupado")
    ax.set_title("(a) Elasticidade em relação à população")
    ax.grid(axis='y', visible=False)

    ax = axes[1]
    ax.axhline(0, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
    estilos = {NOMES_EXPOSICAO[EXPOSICAO]: (COR_SEM, '-', 'o'), NOMES_EXPOSICAO[OUTRA_EXPOSICAO]: (TINTA, '--', '^')}
    for k, (nome, b) in enumerate(exposicao['padrao_pop'].items()):
        cor, estilo, marcador = estilos[nome]
        rotulo_serie = nome + (' (principal)' if nome == NOMES_EXPOSICAO[EXPOSICAO] else '')
        ax.errorbar(b['x'] + (k - 0.5) * 0.01, b['media'], yerr=b['ic'], fmt=marcador, linestyle=estilo, color=cor,
                    markersize=6, linewidth=1.5, capsize=2, markeredgecolor='white', label=rotulo_serie, zorder=3)
    ax.set_xlabel("Posto percentual médio da população no decil")
    ax.set_ylabel("$r_Q$ médio (IC 95%)")
    ax.set_title("(b) Resíduo quantílico por decil de população")
    ax.legend(loc='lower left', frameon=True, fontsize=9)
    ax.grid(axis='x', visible=False)
    fig.suptitle("Exposição: offset $\\log N$ ou $\\log N$ como covariável livre (BN NB2, treino)")
    fig.tight_layout()
    salvar_figura(fig, "fig21_exposicao.png")


# RESUMO EM TEXTO E NOTAS DE MÉTODOS

def texto_resumo(ajuste):
    """summary() como texto. Nos modelos discretos, o summary() ajusta o modelo só com intercepto para o LL-Null;
    na NB-P e na truncada esse ajuste emite avisos de log(0) e de hessiana singular que não afetam o modelo."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ajuste.summary().as_text()


def escrever_resumo(m, sens, truncada, espec, selecao):
    with open(os.path.join(PASTA_TABELAS, "resumo_modelo_nb.txt"), "w", encoding="utf-8") as f:
        f.write(f"alpha (NB2, MV) = {m.alpha_hat:.6f}  EP = {m.alpha_ep:.6f}\n")
        f.write(f"Exposicao: {NOMES_EXPOSICAO[EXPOSICAO]} | formula: {FORMULA}\n")
        f.write(f"Mesorregiao de referencia: {m.categoria_ref}\n\n")
        f.write(m.modelo_nb.summary().as_text())
        f.write(f"\n\nERROS PADRAO AGRUPADOS POR MUNICIPIO ({m.n_municipios} grupos)\n\n")
        f.write(m.modelo_nb_agrup.summary().as_text())
        f.write("\n\nMODELO COMPARATIVO: LIGACAO CANONICA DA BN (log(N) como covariavel)\n")
        f.write(f"alpha (verossimilhanca perfilada) = {m.alpha_can:.6f}\n")
        f.write(f"log-verossimilhanca = {m.llf_can:.4f} | AIC = {m.aic_can:.4f} | BIC = {m.bic_can:.4f}\n\n")
        f.write(pd.Series(m.beta_can, index=m.X_df.columns, name='beta').to_string())
        f.write(f"\n\nMODELO COMPARATIVO: POISSON (ligacao log, {NOMES_EXPOSICAO[EXPOSICAO]})\n")
        f.write(f"AIC = {m.aic_poi:.4f} | BIC = {m.bic_poi:.4f}\n")
        f.write(f"TRV Poisson x NB2 (H0: alpha = 0): LR = {m.lr_stat:.4f} | p = {m.p_lr:.4e}\n\n")
        f.write(m.modelo_poi.summary().as_text())
        f.write(f"\n\nMODELO COMPARATIVO: QUASE-POISSON (phi = Pearson chi2 / gl = {m.phi_qp:.6f})\n\n")
        f.write(m.modelo_qp.summary().as_text())

        f.write(f"\n\nSAZONALIDADE (NB2, ligacao log, {NOMES_EXPOSICAO[EXPOSICAO]})\n")
        for versao, ajuste in m.versoes_sazonalidade.items():
            f.write(f"{versao}: k = {len(ajuste.params)} | alpha = {ajuste.params['alpha']:.6f} | "
                    f"llf = {ajuste.llf:.4f} | AIC = {ajuste.aic:.4f} | BIC = {ajuste.bic:.4f}\n")
        for versao, testes in m.testes_sazonalidade.items():
            lr, gl, p = testes['trv']
            w, gl_w, p_w = testes['wald']
            f.write(f"{versao} x sem sazonalidade: TRV = {lr:.4f} ({gl} gl, p = {p:.4e}) | "
                    f"Wald agrupado = {w:.4f} ({gl_w} gl, p = {p_w:.4e})\n")
        f.write(f"Harmonicos x efeitos fixos de mes: TRV = {m.trv_harm_mes[0]:.4f} "
                f"({m.trv_harm_mes[1]} gl, p = {m.trv_harm_mes[2]:.4e})\n")
        f.write(f"Ciclo harmonico: amplitude = {m.amplitude:.6f} | pico no mes {m.mes_pico:.2f} "
                f"({nome_mes(m.mes_pico)}) | razao pico/vale = {m.razao_pico_vale:.4f}\n\n")
        f.write("HARMONICOS (erros padrao agrupados por municipio)\n\n")
        f.write(m.agrup_harm.summary().as_text())
        f.write(f"\n\nEFEITOS FIXOS DE MES (referencia: mes {m.mes_ref}; erros padrao agrupados por municipio)\n\n")
        f.write(m.agrup_mes.summary().as_text())

        f.write("\n\nSENSIBILIDADE 1: SEM A CAPITAL (estimativa e EP agrupado)\n\n")
        termos = ordem_termos(m.modelo_nb.params)
        f.write(pd.DataFrame({nome: [f"{s['modelo'].params[t]:.4f} ({s['modelo'].bse[t]:.4f})" for t in termos]
                              for nome, s in sens.items()}, index=termos).to_string())
        f.write("\n\nSENSIBILIDADE 2: BN TRUNCADA EM ZERO (TruncatedLFNegativeBinomialP, p = 2)\n")
        if truncada['convergiu']:
            f.write(texto_resumo(truncada['ajuste']))
        elif truncada['erro']:
            f.write(f"Nao foi possivel ajustar: {truncada['erro']}\n")
        else:
            f.write("O ajuste nao convergiu; tabela_sensibilidade_truncada.tex nao foi gerada.\n")

        off, lig = espec['offset'], espec['ligacao']
        f.write("\n\nTESTES DE ESPECIFICACAO\n")
        f.write(f"Offset: beta_logN = {off['beta']:.6f} (EP agrup. {off['ep']:.6f}) | "
                f"Wald H0 beta = 1: {off['wald']:.4f} (p = {off['p_wald']:.4e}) | "
                f"TRV: {off['lr']:.4f} (p = {off['p_lr']:.4e})\n")
        f.write(f"Pregibon: gama(eta^2) = {lig['gama']:.6f} (EP agrup. {lig['ep']:.6f}) | "
                f"Wald: {lig['wald']:.4f} (p = {lig['p_wald']:.4e})\n")
        f.write("\nSELECAO DE COVARIAVEIS (retirada de cada termo)\n")
        f.write(selecao.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        f.write("\n")


def escrever_resumo_extensoes(m, formas, por_covariavel, mecanismo, gee, variancia, exposicao):
    with open(os.path.join(PASTA_TABELAS, "resumo_modelo_nb.txt"), "a", encoding="utf-8") as f:
        f.write("\n\nEXPOSICAO: ELASTICIDADE EM RELACAO A POPULACAO (log N livre, sem offset)\n")
        for nome, r in exposicao['elasticidades'].items():
            f.write(f"{nome}: n = {r['n']} | beta_logN = {r['beta']:.4f} (EP agrup. {r['ep']:.4f}) | "
                    f"Wald H0 beta = 1: p = {r['p_wald']:.3e} | dAIC = {r['dAIC']:.2f} | dBIC = {r['dBIC']:.2f}\n")
        for nome, b in exposicao['padrao_pop'].items():
            f.write(f"r_Q medio por decil de populacao, {nome}: {np.round(b['media'].to_numpy(), 3).tolist()}\n")
        f.write(f"\nForma principal com {NOMES_EXPOSICAO[OUTRA_EXPOSICAO]} (alternativa; EP agrupados por municipio):\n")
        f.write(exposicao['principal']['par'][OUTRA_EXPOSICAO][1].summary().as_text() + "\n")
        f.write("\n\nFORMA FUNCIONAL DAS PROPORCOES (NB2; testes contra a forma linear)\n")
        f.write(f"Nos da spline (quantis {QUANTIS_NOS} dos valores positivos no treino): {nos_splines()}\n")
        for nome, forma in formas.items():
            t = forma['testes']
            texto = "" if t is None else (f" | TRV = {t['trv'][0]:.3f} ({t['gl']} gl, p = {t['trv'][2]:.3e}) | "
                                          f"Wald agrup. = {t['wald'][0]:.3f} (p = {t['wald'][2]:.3e}) | "
                                          f"dAIC = {t['dAIC']:.2f} | dBIC = {t['dBIC']:.2f}")
            f.write(f"{nome}: AIC = {forma['ajuste'].aic:.2f} | BIC = {forma['ajuste'].bic:.2f} | "
                    f"maior |r_Q medio| por decil = {maior_desvio(forma['padrao']):.3f}{texto}\n")
        f.write("Splines + I(zero), por proporcao (Wald agrupado: estatistica, gl, p):\n")
        for c, t in por_covariavel.items():
            f.write(f"   {c}: nao linear {t['nl'][0]:.3f} ({t['nl'][1]}, {t['nl'][2]:.3e}) | zero {t['zero'][0]:.3f} "
                    f"({t['zero'][1]}, {t['zero'][2]:.3e}) | total {t['tudo'][0]:.3f} ({t['tudo'][1]}, {t['tudo'][2]:.3e})\n")
        f.write("\n" + formas['Splines + I(zero)']['agrup'].summary().as_text())

        f.write("\n\nMECANISMO DAS PROPORCOES (linear x splines + I(zero) em cada cenario)\n")
        for nome, r in mecanismo.items():
            t = r['testes']
            irr = ", ".join(f"{c}: {np.exp(0.1 * r['linear']['agrup'].params[c]):.4f}" for c in r['covariaveis'])
            f.write(f"{nome}: n = {r['n']} | municipios = {r['n_municipios']} | TRV = {t['trv'][0]:.3f} "
                    f"({t['gl']} gl, p = {t['trv'][2]:.3e}) | Wald agrup. p = {t['wald'][2]:.3e} | "
                    f"dAIC = {t['dAIC']:.2f} | dBIC = {t['dBIC']:.2f} | maior |r_Q| linear = "
                    f"{maior_desvio(r['linear']['padrao']):.3f}, splines = {maior_desvio(r['splines']['padrao']):.3f}"
                    f"\n   IRR por 10 p.p. (linear): {irr}\n")

        f.write("\n\nGEE (NB2 com alpha fixado em alpha_hat; EP robustos)\n")
        for nome, r in gee.items():
            f.write(f"\n{nome}: rho = {r['rho']} | QIC = {r['qic']:.3f} | QICu = {r['qicu']:.3f}\n")
            f.write(r['ajuste'].summary().tables[1].as_text())

        v = variancia
        f.write("\n\nFUNCAO DE VARIANCIA\n")
        f.write(f"NB1: alpha = {v['nb1'].params['alpha']:.4f} | llf = {v['nb1'].llf:.4f} | AIC = {v['nb1'].aic:.4f} | "
                f"BIC = {v['nb1'].bic:.4f}\n")
        f.write(f"NB-P: p = {v['p']:.4f} (IC 95% perfilado: {v['ic_p']}) | alpha = {v['nbp'].params['alpha']:.6f} | "
                f"llf = {v['nbp'].llf:.4f}{' | p no limite da busca' if v['perfil_no_limite'] else ''}\n")
        f.write(f"TRV NB-P x NB2 (H0: p = 2): {v['lr_nb2']:.4f} (p = {v['p_lr_nb2']:.3e}) | "
                f"NB-P x NB1 (H0: p = 1): {v['lr_nb1']:.4f} (p = {v['p_lr_nb1']:.3e})\n\n")
        f.write(texto_resumo(v['nb1']))
        f.write("\n\n" + texto_resumo(v['nbp']) + "\n")


def exposicao_nota(m, espec):
    """Frase das notas de métodos sobre a exposição do modelo principal."""
    off = espec['offset']
    if EXPOSICAO == 'offset':
        return (f"offset log(N) (coeficiente fixo em 1); com log(N) livre, beta_logN = {num(off['beta'], 3)} "
                f"[{num(off['ic'][0], 3)}; {num(off['ic'][1], 3)}] (tabela_testes_especificacao).")
    return (f"log(N) como covariável, mu = N^beta_logN exp(eta), com beta_logN = {num(off['beta'], 3)} "
            f"[{num(off['ic'][0], 3)}; {num(off['ic'][1], 3)}] (Wald agrupado de H0: beta = 1, p "
            f"{formatar_p(off['p_wald'])}); a taxa per capita varia com o tamanho do município como "
            f"N^(beta_logN - 1). Escolhida contra o offset log(N) (beta = 1) por AIC, BIC, validação cruzada e teste "
            f"(tabela_exposicao, tabela_exposicao_avaliacao); o offset é mantido como especificação alternativa. Nas "
            f"tabelas de coeficientes, o valor-p de log(N) é de H0: beta = 1.")


def registrar_notas_modelagem(m, sens, truncada, espec):
    registrar_notas("Modelagem.py", f"""
Estimação: NB2 por máxima verossimilhança (beta e alpha conjuntamente); para EP, testes de Wald e diagnóstico usa-se
o MLG BN com alpha fixado em alpha_hat = {num(m.alpha_hat, 4)}, que tem as mesmas estimativas de beta.
Exposição: {exposicao_nota(m, espec)}
Base de inferência única: EP, valores-p e IC agrupados por município ({m.n_municipios} grupos), porque cada município
aparece em vários meses. Preditor: cada proporção entra com spline cúbica restrita de 4 nós (termo linear e
{N_NAO_LINEARES} termos não lineares; Harrell, 2015) e indicadora de proporção nula, um bloco de
{len(termos_proporcao(COVARIAVEIS[0]))} parâmetros; a forma foi escolhida contra a linear por AIC, BIC, validação
cruzada e teste (tabela_forma_funcional e avaliacao.py). Como os coeficientes de um bloco só têm interpretação em
conjunto, o efeito de cada proporção é reportado como IRR em pontos da distribuição (0 e percentis 10, 25, 75 e 90
dos valores positivos) contra a mediana, com as demais proporções na mediana e IC agrupado (contraste L'beta com
variância L' V L). Testes de cada proporção: Wald agrupado do bloco inteiro. Nas mesorregiões, IRR por categoria em
relação a {m.categoria_ref}.
Ligação canônica: com alpha fixo, a ligação canônica restringe eta < 0 e não admite offset; log(N) entra como
covariável e alpha é estimado pela verossimilhança perfilada.
Sazonalidade: harmônicos sen/cos e efeitos fixos de mês comparados por TRV e por Wald agrupado; com um único ano
de dados, os efeitos de mês não separam sazonalidade recorrente de choques do próprio mês. Na figura 6 e na tabela
de efeitos, os efeitos são centrados na média dos meses de treino.
Sensibilidade: Poisson e NB2 reajustados sem a capital e BN truncada em zero
({'ajustada' if truncada['convergiu'] else 'não convergiu'}). Teste do offset: log(N) livre, H0: beta = 1 por Wald
agrupado e por TRV. Teste de Pregibon: eta_hat^2 (preditor ajustado sem offset) como covariável, Wald agrupado.
Seleção: retirada de cada termo com alpha reestimado (TRV, Wald agrupado, Delta AIC e Delta BIC). TRV, AIC e BIC
supõem observações independentes; com vários meses por município, o Wald agrupado é a referência para a
significância, e TRV/AIC/BIC servem para ordenar especificações.
""")


def registrar_notas_extensoes(m, formas, mecanismo, gee, variancia, exposicao):
    flex = formas['Splines + I(zero)']['testes']
    el = exposicao['elasticidades']
    principal = exposicao['principal']
    texto_elasticidades = "\n".join(
        f"  {nome}: {num(r['beta'], 3)} [{num(r['ic'][0], 3)}; {num(r['ic'][1], 3)}], p {formatar_p(r['p_wald'])}, "
        f"Delta AIC = {num(r['dAIC'], 1)}" for nome, r in el.items())
    v = variancia
    melhor_gee = min(gee, key=lambda nome: gee[nome]['qic'])
    linhas_mec = "\n".join(
        f"  {nome}: n = {r['n']}, TRV = {num(r['testes']['trv'][0], 1)} (p {formatar_p(r['testes']['trv'][2])}), "
        f"maior |r_Q médio| linear = {num(maior_desvio(r['linear']['padrao']), 2)}, splines = "
        f"{num(maior_desvio(r['splines']['padrao']), 2)}"
        for nome, r in mecanismo.items())
    registrar_notas("Modelagem.py (extensões)", f"""
Forma funcional das proporções: a forma do modelo principal (spline cúbica restrita, com nós nos quantis
{', '.join(num(q, 2) for q in QUANTIS_NOS)} dos valores positivos do treino, linear fora dos nós extremos, mais
indicadora de proporção nula; as proporções são 0 em 9% a 43% dos município-meses) foi comparada à forma linear (versão
anterior do modelo), à linear com indicadora e às splines sem indicadora. Splines + I(zero) contra a linear: TRV =
{num(flex['trv'][0], 1)} ({flex['gl']} gl, p
{formatar_p(flex['trv'][2])}), Wald agrupado p {formatar_p(flex['wald'][2])}, Delta AIC = {num(flex['dAIC'], 1)},
Delta BIC = {num(flex['dBIC'], 1)} (linear menos splines). O padrão dos resíduos é o r_Q médio por decil (posto) de
cada proporção.
Mecanismo: as proporções são calculadas com as mesmas multas que formam Y, e município-meses com poucas multas têm
proporções 0 ou extremas com mais frequência. Os cenários restringem pela população (>= {LIMIAR_POPULACAO} hab.;
não pela resposta, o que truncaria Y) ou usam as proporções do mês anterior do mesmo município:
{linhas_mec}
GEE: NB2 com alpha fixado em {num(m.alpha_hat, 4)}, correlação de trabalho independente, permutável e AR(1) entre os
meses de cada município (distância em meses), EP robustos e comparação pelo QIC (Pan, 2001) e pelo CIC = tr(Omega_I
V_R) (Hin e Wang, 2009); menor QIC: {melhor_gee}. A penalidade do QIC é calculada no script porque o qic() do
statsmodels 0.14 omite o peso 1/V(mu) na informação sob independência. O sanduíche da GEE usa a informação
esperada; o EP agrupado do MLG (statsmodels, cov_type='cluster') usa a observada, que sob a ligação log (não
canônica) difere da esperada; aqui a diferença é grande (para outra UF, EP {num(gee['Independente']['ajuste'].bse['PROP_OUTRA_UF'], 3)}
contra {num(m.modelo_nb_agrup.bse['PROP_OUTRA_UF'], 3)}), o que também sinaliza má especificação (White, 1982). Com
covariáveis que variam no tempo e podem não ser exógenas, só a correlação independente garante estimativas
consistentes (Pepe e Anderson, 1994); as demais estruturas dão mais peso à variação dentro de cada município.
Função de variância: NB1 (Var = mu + alpha mu), NB2 e NB-P (Var = mu + alpha mu^p, Greene, 2008), com p pela
verossimilhança perfilada em [{LIMITES_P[0]:g}; {LIMITES_P[1]:g}]: p = {num(v['p'], 2)}. TRV NB-P x NB2 (H0: p = 2)
= {num(v['lr_nb2'], 1)} (p {formatar_p(v['p_lr_nb2'])}). Figura 18: (y - mu_hat)^2 médio em 25 faixas de quantis de
log(mu_hat) da NB2 (capital à parte), contra as funções de variância de cada modelo (Ver Hoef e Boveng, 2007).
Exposição: o offset log(N) supõe média proporcional à população (beta_logN = 1). Com log(N) como covariável livre
(sem offset), mu = N^beta exp(eta), e a taxa per capita varia com o tamanho do município como N^(beta - 1).
Elasticidade estimada (IC 95% agrupado, Wald de H0: beta = 1 e Delta AIC = AIC com offset menos AIC livre):
{texto_elasticidades}
A elasticidade só fica abaixo de 1 quando a forma das proporções é flexível, sobretudo pelos municípios pequenos,
onde as proporções nulas são frequentes e dependem das próprias multas do mês; com as proporções do mês anterior,
o desvio diminui, mas não some. Resíduo quantílico médio por decil de população (figura 21): com offset, de
{num(exposicao['padrao_pop']['Offset log(N)']['media'].iloc[0], 2)} no menor decil a
{num(exposicao['padrao_pop']['Offset log(N)']['media'].iloc[-2], 2)} no penúltimo; com log(N) livre, de
{num(exposicao['padrao_pop']['log(N) livre']['media'].iloc[0], 2)} a
{num(exposicao['padrao_pop']['log(N) livre']['media'].iloc[-2], 2)}. alpha com log(N) livre =
{num(principal['par']['livre'][0].params['alpha'], 4)}; com offset = {num(principal['par']['offset'][0].params['alpha'], 4)}.
Modelo principal: {NOMES_EXPOSICAO[EXPOSICAO]}.
""")


if __name__ == "__main__":
    df_treino = carregar_treino()
    m = ajustar_modelos_treino(df_treino)
    print(f"Observações de treino: {m.n_obs} | Municípios: {m.n_municipios} | "
          f"Mesorregião de referência: {m.categoria_ref}")
    print(f"   -> NB2: alpha = {m.alpha_hat:.4f} (EP = {m.alpha_ep:.4f})")
    print(m.modelo_nb.summary())
    print(f"   -> Ligação canônica: alpha = {m.alpha_can:.4f} | log-verossimilhança = {m.llf_can:.2f} | "
          f"AIC = {m.aic_can:.2f} | BIC = {m.bic_can:.2f}")
    print(f"   -> Ligação log (principal): AIC = {m.ajuste_nb2.aic:.2f} | BIC = {m.ajuste_nb2.bic:.2f}")
    print(f"   -> Poisson: log-verossimilhança = {m.modelo_poi.llf:.2f} | AIC = {m.aic_poi:.2f} | BIC = {m.bic_poi:.2f}")
    print(f"   -> Quase-Poisson: phi = {m.phi_qp:.4f}")
    print(f"   -> TRV Poisson x BN (H0: alpha = 0): LR = {m.lr_stat:.2f} | p = {m.p_lr:.3e}")
    for versao, testes in m.testes_sazonalidade.items():
        lr, gl, p = testes['trv']
        w, gl_w, p_w = testes['wald']
        print(f"   -> Sazonalidade, {versao}: TRV = {lr:.2f} ({gl} gl, p = {p:.3e}) | "
              f"Wald agrupado = {w:.2f} ({gl_w} gl, p = {p_w:.3e})")

    print("Análises de sensibilidade e testes de especificação...")
    sens = sensibilidade_capital(m)
    truncada = ajustar_truncada(m)
    espec = testes_especificacao(m)
    selecao = selecao_covariaveis(m)
    nb_sem = sens['NB2 sem a capital']['modelo']
    print(f"   -> Sem a capital: PROP_MOTOS NB2 {m.modelo_nb.params['PROP_MOTOS']:.4f} -> "
          f"{nb_sem.params['PROP_MOTOS']:.4f}; Poisson {m.modelo_poi.params['PROP_MOTOS']:.4f} -> "
          f"{sens['Poisson sem a capital']['modelo'].params['PROP_MOTOS']:.4f}")
    print(f"   -> BN truncada em zero: {'convergiu' if truncada['convergiu'] else 'não convergiu'}"
          f"{' (' + truncada['erro'] + ')' if truncada['erro'] else ''}")
    off, lig = espec['offset'], espec['ligacao']
    print(f"   -> Offset: beta_logN = {off['beta']:.4f} (EP {off['ep']:.4f}) | Wald H0 beta = 1: p = {off['p_wald']:.3e}"
          f" | TRV: p = {off['p_lr']:.3e}")
    print(f"   -> Pregibon: gama = {lig['gama']:.5f} (EP {lig['ep']:.5f}) | p = {lig['p_wald']:.3e}")
    print(selecao.round(3).to_string(index=False))

    print("Forma funcional das proporções...")
    formas, por_covariavel = forma_funcional(m)
    for nome, f in formas.items():
        t = f['testes']
        extra = "" if t is None else f" | TRV = {t['trv'][0]:.1f} ({t['gl']} gl, p = {t['trv'][2]:.2e}) | " \
                                     f"Wald agrup. p = {t['wald'][2]:.2e}"
        print(f"   -> {nome}: AIC = {f['ajuste'].aic:.1f} | maior |r_Q| por decil = {maior_desvio(f['padrao']):.2f}{extra}")
    print("Mecanismo das proporções...")
    mecanismo = mecanismo_proporcoes(m)
    for nome, r in mecanismo.items():
        print(f"   -> {nome}: n = {r['n']} | TRV splines = {r['testes']['trv'][0]:.1f} (p = {r['testes']['trv'][2]:.2e}) | "
              f"maior |r_Q| linear = {maior_desvio(r['linear']['padrao']):.2f}, "
              f"splines = {maior_desvio(r['splines']['padrao']):.2f}")
    print("GEE...")
    gee = ajustar_gee(m)
    for nome, r in gee.items():
        print(f"   -> {nome}: rho = {r['rho']} | QIC = {r['qic']:.1f} | "
              f"PROP_OUTRA_UF = {r['ajuste'].params['PROP_OUTRA_UF']:.4f} (EP {r['ajuste'].bse['PROP_OUTRA_UF']:.4f})")
    print("Função de variância (NB1 e NB-P)...")
    variancia = funcao_variancia(m)
    print(f"   -> NB1: AIC = {variancia['nb1'].aic:.1f} | NB-P: p = {variancia['p']:.3f} {variancia['ic_p']} | "
          f"TRV x NB2 p = {variancia['p_lr_nb2']:.2e}")
    print("Exposição (log(N) livre)...")
    exposicao = exposicao_livre(m, formas)
    for nome, r in exposicao['elasticidades'].items():
        print(f"   -> {nome}: beta_logN = {r['beta']:.3f} [{r['ic'][0]:.3f}; {r['ic'][1]:.3f}] | "
              f"p (H0: 1) = {r['p_wald']:.2e} | dAIC = {r['dAIC']:.1f}")

    print("Exportando tabelas e figuras...")
    exportar_tabelas(m, sens, truncada, espec, selecao)
    exportar_tabelas_extensoes(m, formas, por_covariavel, mecanismo, gee, variancia, exposicao)
    gerar_figuras(m)
    gerar_figuras_extensoes(m, formas, mecanismo, variancia, exposicao)
    escrever_resumo(m, sens, truncada, espec, selecao)
    escrever_resumo_extensoes(m, formas, por_covariavel, mecanismo, gee, variancia, exposicao)
    registrar_notas_modelagem(m, sens, truncada, espec)
    registrar_notas_extensoes(m, formas, mecanismo, gee, variancia, exposicao)

    print("\n" + "=" * 65)
    print(f"Tabelas geradas em '{PASTA_TABELAS}':")
    for nome in ["tabela_coeficientes_nb.tex", "tabela_ajuste_nb.tex", "tabela_comparacao_ligacao.tex",
                 "tabela_coeficientes_comparacao.tex", "tabela_comparacao_modelos.tex",
                 "tabela_sazonalidade_ajuste.tex", "tabela_sazonalidade_testes.tex", "tabela_efeitos_mes.tex",
                 "tabela_coeficientes_sazonalidade.tex", "tabela_sensibilidade_capital.tex",
                 "tabela_sensibilidade_truncada.tex" if truncada['convergiu'] else None,
                 "tabela_testes_especificacao.tex", "tabela_selecao_covariaveis.tex", "tabela_efeitos_proporcoes.tex",
                 "tabela_forma_funcional.tex", "tabela_forma_funcional_termos.tex", "tabela_mecanismo_proporcoes.tex",
                 "tabela_mecanismo_coeficientes.tex", "tabela_gee.tex", "tabela_funcao_variancia.tex",
                 "tabela_exposicao.tex", "tabela_exposicao_efeitos.tex",
                 "resumo_modelo_nb.txt"]:
        if nome:
            print(f"  - {nome}")
    print("Imagens: fig6_sazonalidade.png, fig10_coeficientes_sazonalidade.png, fig10b_mesorregioes.png, "
          "fig17_forma_funcional.png, fig18_media_variancia.png, fig21_exposicao.png")
    print("=" * 65)
