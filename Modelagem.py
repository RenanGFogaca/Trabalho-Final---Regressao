"""
Ajuste dos MLGs para o número mensal de multas por município, no conjunto de treino.

Modelo principal: Binomial Negativa NB2 com ligação log e offset populacional
    Y_i ~ BN(mu_i, alpha),   Var(Y_i) = mu_i + alpha * mu_i^2
    log(mu_i) = log(N_i) + eta_i
    eta_i = b0 + b1*PROP_OUTRA_UF_i + b2*PROP_UTILITARIOS_i + b3*PROP_MOTOS_i
            + sum_{k=2}^{K} gamma_k * I(MESORREGIAO_i = k)

Comparativos:
    BN com ligação canônica:  log(alpha*mu_i / (1 + alpha*mu_i)) = eta_i + b4*log(N_i)
    Poisson:                  Var(Y_i) = mu_i         (mesma ligação, offset e preditor)
    Quase-Poisson:            Var(Y_i) = phi * mu_i
    Sazonalidade (NB2):       + d1*sen(2*pi*m_i/12) + d2*cos(2*pi*m_i/12)   ou   + efeito fixo de cada mês

Análises de sensibilidade e testes de especificação: modelos sem a capital, BN truncada em zero (a base só
contém Y >= 1), teste do offset (H0: coeficiente de log N = 1), teste da ligação (Pregibon) e seleção de
covariáveis por TRV e Wald. A inferência usa erros padrão agrupados por município.

Uso:
    python Modelagem.py       ajusta os modelos e exporta tabelas, figuras 6, 10 e 10b e o resumo
    import Modelagem as mod   só define as funções; nada é ajustado nem gravado na importação.
                              m = mod.ajustar_modelos_treino(mod.carregar_treino()) devolve os ajustes.
"""
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP
from patsy import dmatrices
from scipy import optimize, stats

from comum import (PASTA_DADOS, PASTA_TABELAS, CAPITAL, COVARIAVEIS, ROTULOS_CURTOS, COR_SEM, COR_HARM, COR_MES,
                   TINTA, TINTA_SECUNDARIA, COR_FAIXA, configurar_graficos, salvar_figura, salvar_latex,
                   registrar_notas, rotulo, rotulo_periodo, nome_mes, num, pct, formatar_p, est_ep)


# ESPECIFICAÇÕES

# Componente sistemático: Outra UF (b1), Utilitários/Pesados (b2), Motos (b3) e efeitos fixos de mesorregião
FORMULA = "TOTAL_MULTAS ~ PROP_OUTRA_UF + PROP_UTILITARIOS + PROP_MOTOS + C(MESORREGIAO)"
FORMULA_HARMONICOS = FORMULA + " + SEN_MES + COS_MES"
FORMULA_CANONICA = FORMULA + " + LOG_POP"   # na ligação canônica, log(N) entra como covariável
TERMOS_PREDITOR = ['PROP_OUTRA_UF', 'PROP_UTILITARIOS', 'PROP_MOTOS', 'C(MESORREGIAO)']
LIMITES_LOG_ALPHA = (np.log(1e-3), np.log(50))
Z_975 = stats.norm.ppf(0.975)
CAMINHO_TREINO = os.path.join(PASTA_DADOS, "df_treino.parquet")


def adiciona_termos_sazonais(df):
    """Mês numérico e harmônicos do ciclo anual (período de 12 meses)."""
    df = df.copy()
    df['MES_NUM'] = df['MES'].astype(int)
    angulo = 2 * np.pi * df['MES_NUM'] / 12
    df['SEN_MES'] = np.sin(angulo)
    df['COS_MES'] = np.cos(angulo)
    return df


def carregar_treino():
    if not os.path.exists(CAMINHO_TREINO):
        raise FileNotFoundError(f"Base de treino não encontrada em {CAMINHO_TREINO}. Rode EDA.py para gerá-la.")
    return adiciona_termos_sazonais(pd.read_parquet(CAMINHO_TREINO))


def formula_mes(mes_ref):
    """NB2 com um efeito fixo por mês (referência: mes_ref)."""
    return FORMULA + f" + C(MES_NUM, Treatment(reference={mes_ref}))"


def formula_sem(termo):
    """Preditor principal sem um dos termos (seleção de covariáveis)."""
    return "TOTAL_MULTAS ~ " + " + ".join(t for t in TERMOS_PREDITOR if t != termo)


def grupos_municipio(df):
    """Cada município aparece em vários meses: os EP agrupados tratam esses meses como correlacionados."""
    return pd.factorize(df['MUNICIPIO_CLEAN'])[0]


# FUNÇÕES DE AJUSTE

def ajusta_nb2(formula, df, start_params=None, com_offset=True):
    """NB2 com ligação log, estimando beta e alpha conjuntamente por máxima verossimilhança.

    start_params pode ser uma Series com nomes (por exemplo, as estimativas de outro modelo): ela é alinhada às
    colunas deste modelo, e termos ausentes começam em 0.
    """
    modelo = smf.negativebinomial(formula, data=df, offset=df['LOG_POP'] if com_offset else None,
                                  loglike_method='nb2')
    if isinstance(start_params, pd.Series):
        nomes = modelo.exog_names if 'alpha' in modelo.exog_names else modelo.exog_names + ['alpha']
        start_params = start_params.reindex(nomes).fillna(0).to_numpy()
    ajuste = modelo.fit(start_params=start_params, method='bfgs', maxiter=2000, disp=False)

    if not ajuste.mle_retvals['converged'] or not np.all(np.isfinite(ajuste.params)):
        raise RuntimeError("A estimação de máxima verossimilhança da NB2 não convergiu.")
    return ajuste


def glm_nb(formula, df, alpha, grupos=None, com_offset=True):
    """MLG BN com alpha fixado (mesmas estimativas de beta da NB2); EP agrupados se grupos for dado."""
    familia = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha)
    modelo = smf.glm(formula, data=df, family=familia, offset=df['LOG_POP'] if com_offset else None)
    if grupos is None:
        return modelo.fit()
    return modelo.fit(cov_type='cluster', cov_kwds={'groups': grupos})


def glm_poisson(formula, df, grupos=None, **kwargs):
    modelo = smf.glm(formula, data=df, family=sm.families.Poisson(), offset=df['LOG_POP'])
    if grupos is None:
        return modelo.fit(**kwargs)
    return modelo.fit(cov_type='cluster', cov_kwds={'groups': grupos})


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


def termos_do_bloco(params, termo):
    """Coeficientes de um termo da fórmula (a própria variável ou as indicadoras de um fator)."""
    return [t for t in params.index if t == termo or t.startswith(termo + '[')]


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

    # Sazonalidade: sem termos de mês  ⊂  harmônicos  ⊂  efeito fixo de cada mês. O offset já ajusta o tamanho
    # de cada município, então os termos de mês descrevem a variação da taxa per capita ao longo do ano.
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
        modelo = TruncatedLFNegativeBinomialP.from_formula(FORMULA, data=m.df, offset=m.df['LOG_POP'],
                                                           p=2, truncation=0)
        ajuste = modelo.fit(start_params=m.ajuste_nb2.params.to_numpy(), method='bfgs', maxiter=3000, disp=False,
                            cov_type='cluster', cov_kwds={'groups': m.grupos})
        convergiu = bool(ajuste.mle_retvals['converged']) and np.all(np.isfinite(ajuste.params))
        return {'ajuste': ajuste, 'convergiu': convergiu, 'erro': None}
    except Exception as erro:   # registrado no resumo; a análise principal segue sem a truncada
        return {'ajuste': None, 'convergiu': False, 'erro': f"{type(erro).__name__}: {erro}"}


def testes_especificacao(m):
    """Teste do offset (log N livre, H0: coeficiente = 1) e teste da ligação de Pregibon (eta^2)."""
    formula_livre = FORMULA + " + LOG_POP"
    # Ponto de partida: a solução com offset, que é o caso particular beta_logN = 1
    livre = ajusta_nb2(formula_livre, m.df, start_params=pd.concat([m.ajuste_nb2.params, pd.Series({'LOG_POP': 1.0})]),
                       com_offset=False)
    livre_agrup = glm_nb(formula_livre, m.df, livre.params['alpha'], m.grupos, com_offset=False)
    b, ep = livre_agrup.params['LOG_POP'], livre_agrup.bse['LOG_POP']
    wald_offset = ((b - 1) / ep) ** 2
    lr_offset = 2 * (livre.llf - m.ajuste_nb2.llf)

    # Pregibon: eta_hat (preditor linear ajustado, sem o offset) ao quadrado como covariável adicional
    eta = m.modelo_nb.model.exog @ m.modelo_nb.params.to_numpy()
    df_eta = m.df.assign(ETA2=eta ** 2)
    formula_eta = FORMULA + " + ETA2"
    com_eta = ajusta_nb2(formula_eta, df_eta, start_params=m.ajuste_nb2.params)   # ETA2 começa em 0
    com_eta_agrup = glm_nb(formula_eta, df_eta, com_eta.params['alpha'], m.grupos)
    g, ep_g = com_eta_agrup.params['ETA2'], com_eta_agrup.bse['ETA2']
    wald_link = (g / ep_g) ** 2

    return {
        'offset': {'livre': livre, 'beta': b, 'ep': ep, 'ic': (b - Z_975 * ep, b + Z_975 * ep),
                   'wald': wald_offset, 'p_wald': stats.chi2.sf(wald_offset, 1),
                   'lr': lr_offset, 'p_lr': stats.chi2.sf(lr_offset, 1)},
        'ligacao': {'ajuste': com_eta, 'gama': g, 'ep': ep_g, 'ic': (g - Z_975 * ep_g, g + Z_975 * ep_g),
                    'wald': wald_link, 'p_wald': stats.chi2.sf(wald_link, 1)},
    }


def selecao_covariaveis(m):
    """Retirada de cada termo do preditor, com alpha reestimado: TRV, Wald agrupado, Delta AIC e Delta BIC."""
    linhas = []
    for termo in TERMOS_PREDITOR:
        reduzido = ajusta_nb2(formula_sem(termo), m.df)
        lr, gl, p = trv(reduzido, m.ajuste_nb2)
        w, gl_w, p_w = wald_agrupado(m.modelo_nb_agrup, termos_do_bloco(m.modelo_nb_agrup.params, termo))
        linhas.append({'termo': termo, 'gl': gl, 'trv': lr, 'p_trv': p, 'wald': w, 'p_wald': p_w,
                       'dAIC': reduzido.aic - m.ajuste_nb2.aic, 'dBIC': reduzido.bic - m.ajuste_nb2.bic})
    return pd.DataFrame(linhas)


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
    """Intercepto, covariáveis e depois os demais termos, na ordem do preditor."""
    ordem = ['Intercept'] + COVARIAVEIS
    return [t for t in ordem if t in params.index] + [t for t in params.index if t not in ordem]


def exportar_tabelas(m, sens, truncada, espec, selecao):
    termos = [t for t in ordem_termos(m.modelo_nb.params)]
    termos_meso = [t for t in termos if t.startswith('C(MESORREGIAO)')]

    # Coeficientes da NB2: inferência agrupada por município; IRR por 10 p.p. nas proporções
    linhas = []
    for t in termos:
        est, ep_ag = m.modelo_nb.params[t], m.modelo_nb_agrup.bse[t]
        if t == 'Intercept':
            irr = ic = '--'
        else:
            v, lo, hi = irr_com_ic(est, ep_ag, 0.1 if t in COVARIAVEIS else 1.0)
            irr, ic = num(v, 3), f"[{num(lo, 3)}; {num(hi, 3)}]"
        linhas.append([rotulo(t), num(est, 4), num(m.modelo_nb.bse[t], 4), num(ep_ag, 4),
                       formatar_p(m.modelo_nb_agrup.pvalues[t]), irr, ic])
    taxa_ref = np.exp(m.modelo_nb.params['Intercept']) * 1e4
    salvar_latex(
        pd.DataFrame(linhas, columns=['Termo', 'Estimativa', 'EP (modelo)', 'EP agrup.', 'Valor-$p$ agrup.',
                                      'IRR', 'IC 95\\% agrup.']),
        "tabela_coeficientes_nb.tex",
        caption=(f"NB2 (ligação log, offset $\\log N_i$), treino. EP, valor-$p$ e IC agrupados por município "
                 f"({m.n_municipios}). IRR por 10 p.p. nas proporções e por categoria nas mesorregiões "
                 f"(ref.: {m.categoria_ref}). Taxa de referência: $e^{{\\hat\\beta_0}} \\cdot 10^4 = "
                 f"{num(taxa_ref, 1, matematico=True)}$ multas por 10 mil hab. por mês."),
        label="tab:coeficientes_nb",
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
            'Exposição $N_i$': ['offset $\\log(N_i)$', 'covariável $\\log(N_i)$'],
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
            'Valor-$p$': [formatar_p(modelo.pvalues[t]) for t in termos],
        }, index=[rotulo(t) for t in termos])

    salvar_latex(
        pd.concat({'Poisson': bloco(m.modelo_poi_agrup), 'Binomial Negativa (NB2)': bloco(m.modelo_nb_agrup)},
                  axis=1),
        "tabela_coeficientes_comparacao.tex", index=True,
        caption=("Estimativas do Poisson e da NB2 (ligação log, offset, treino), com EP e valores-$p$ agrupados por "
                 "município. O quase-Poisson tem as mesmas estimativas do Poisson e, com EP agrupados, os mesmos EP."),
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
        caption=(f"NB2 (ligação log, offset) com e sem termos de mês, no treino ({len(periodos_treino)} meses, de "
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
    termos_saz = ['Intercept'] + COVARIAVEIS + ['SEN_MES', 'COS_MES'] + termos_meso

    def bloco_saz(versao):
        modelo, ajuste = m.agrup_sazonalidade[versao], m.versoes_sazonalidade[versao]
        gl = modelo.df_resid
        corpo = [[est_ep(modelo.params.get(t, np.nan), modelo.bse.get(t, np.nan)),
                  formatar_p(modelo.pvalues.get(t, np.nan))] for t in termos_saz]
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
                 "agrupados por município. Deviance e Pearson com $\\alpha$ fixado em $\\hat\\alpha$."),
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
            caption=("NB2 e BN (NB2) truncada em zero, com a mesma fórmula e offset, no treino (a base só tem "
                     "$Y \\geq 1$). EP agrupados por município."),
            label="tab:sensibilidade_truncada",
        )

    # Testes de especificação: offset e ligação
    off, lig = espec['offset'], espec['ligacao']
    salvar_latex(
        pd.DataFrame([
            ['Modelo principal (offset)', '--', '--', '--', '--', '--', '--',
             num(m.ajuste_nb2.aic, 2), num(m.ajuste_nb2.bic, 2)],
            ['Offset, $H_0$: $\\beta_{\\log N} = 1$ (Wald agrup.)', num(off['beta'], 4), num(off['ep'], 4),
             f"[{num(off['ic'][0], 4)}; {num(off['ic'][1], 4)}]", num(off['wald'], 2), '1',
             formatar_p(off['p_wald']), num(off['livre'].aic, 2), num(off['livre'].bic, 2)],
            ['Offset, $H_0$: $\\beta_{\\log N} = 1$ (TRV)', '--', '--', '--', num(off['lr'], 2), '1',
             formatar_p(off['p_lr']), num(off['livre'].aic, 2), num(off['livre'].bic, 2)],
            ['Ligação (Pregibon), $H_0$: $\\gamma = 0$', num(lig['gama'], 4), num(lig['ep'], 4),
             f"[{num(lig['ic'][0], 4)}; {num(lig['ic'][1], 4)}]", num(lig['wald'], 2), '1',
             formatar_p(lig['p_wald']), num(lig['ajuste'].aic, 2), num(lig['ajuste'].bic, 2)],
        ], columns=['Teste', 'Estimativa', 'EP agrup.', 'IC 95\\%', 'Estatística', 'gl', 'Valor-$p$', 'AIC',
                    'BIC']),
        "tabela_testes_especificacao.tex",
        caption=("Testes de especificação da NB2 (treino). Offset: $\\log N_i$ como covariável livre, sem offset. "
                 "Pregibon: $\\hat\\eta_i^2$ (preditor ajustado, sem offset) como covariável. AIC e BIC do modelo "
                 "alternativo."),
        label="tab:testes_especificacao",
    )

    # Seleção de covariáveis
    salvar_latex(
        pd.DataFrame({
            'Termo retirado': [rotulo(t).replace(' ($\\beta_1$)', '').replace(' ($\\beta_2$)', '')
                               .replace(' ($\\beta_3$)', '') for t in selecao['termo']],
            'gl': [num(v, 0) for v in selecao['gl']],
            'TRV': [num(v, 2) for v in selecao['trv']],
            'Valor-$p$': [formatar_p(v) for v in selecao['p_trv']],
            'Wald agrup.': [num(v, 2) for v in selecao['wald']],
            'Valor-$p$ agrup.': [formatar_p(v) for v in selecao['p_wald']],
            '$\\Delta$AIC': [num(v, 2) for v in selecao['dAIC']],
            '$\\Delta$BIC': [num(v, 2) for v in selecao['dBIC']],
        }),
        "tabela_selecao_covariaveis.tex",
        caption=("Retirada de cada termo da NB2, com $\\alpha$ reestimado (treino). $\\Delta$: modelo sem o termo "
                 "menos o modelo completo; valores positivos favorecem manter o termo."),
        label="tab:selecao_covariaveis",
    )


# FIGURAS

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
    ax.set_title("Efeito do mês na taxa de multas (BN NB2, ligação log, offset populacional)")
    ax.legend(loc='lower left', frameon=True, fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, "fig6_sazonalidade.png")

    # Figuras 10 e 10b: IRR nas três versões (a sazonalidade altera os demais efeitos?)
    cores = {'Sem sazonalidade': COR_SEM, 'Harmônicos': COR_HARM, 'Efeitos fixos de mês': COR_MES}
    termos_meso = [t for t in ordem_termos(m.modelo_nb.params) if t.startswith('C(MESORREGIAO)')]

    def painel_irr(ax, termos, escala):
        y = np.arange(len(termos))[::-1]   # primeiro termo no topo
        for j, (versao, modelo) in enumerate(m.agrup_sazonalidade.items()):
            irr, lo, hi = irr_com_ic(modelo.params[termos].to_numpy(), modelo.bse[termos].to_numpy(), escala)
            ax.errorbar(irr, y + (1 - j) * 0.22, xerr=[irr - lo, hi - irr], fmt='o', color=cores[versao],
                        markersize=5, markeredgecolor='white', elinewidth=1.3, capsize=2, label=versao, zorder=3)
        ax.axvline(1, color=TINTA_SECUNDARIA, linewidth=1, zorder=1)
        ax.set_yticks(y, [rotulo(t) for t in termos])
        ax.set_ylim(-0.6, len(termos) - 0.4)
        ax.grid(axis='y', visible=False)

    fig, ax = plt.subplots(figsize=(9, 3.9))
    painel_irr(ax, COVARIAVEIS, 0.1)
    ax.set_xlabel("IRR por 10 pontos percentuais, $\\exp(0{,}1\\,\\hat\\beta)$, com IC 95% agrupado")
    fig.suptitle("Efeitos das covariáveis com e sem termos de mês (BN NB2, ligação log)")
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.925))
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


# RESUMO EM TEXTO E NOTAS DE MÉTODOS

def escrever_resumo(m, sens, truncada, espec, selecao):
    with open(os.path.join(PASTA_TABELAS, "resumo_modelo_nb.txt"), "w", encoding="utf-8") as f:
        f.write(f"alpha (NB2, MV) = {m.alpha_hat:.6f}  EP = {m.alpha_ep:.6f}\n")
        f.write(f"Mesorregiao de referencia: {m.categoria_ref}\n\n")
        f.write(m.modelo_nb.summary().as_text())
        f.write(f"\n\nERROS PADRAO AGRUPADOS POR MUNICIPIO ({m.n_municipios} grupos)\n\n")
        f.write(m.modelo_nb_agrup.summary().as_text())
        f.write("\n\nMODELO COMPARATIVO: LIGACAO CANONICA DA BN (log(N) como covariavel)\n")
        f.write(f"alpha (verossimilhanca perfilada) = {m.alpha_can:.6f}\n")
        f.write(f"log-verossimilhanca = {m.llf_can:.4f} | AIC = {m.aic_can:.4f} | BIC = {m.bic_can:.4f}\n\n")
        f.write(pd.Series(m.beta_can, index=m.X_df.columns, name='beta').to_string())
        f.write("\n\nMODELO COMPARATIVO: POISSON (ligacao log, offset log(N))\n")
        f.write(f"AIC = {m.aic_poi:.4f} | BIC = {m.bic_poi:.4f}\n")
        f.write(f"TRV Poisson x NB2 (H0: alpha = 0): LR = {m.lr_stat:.4f} | p = {m.p_lr:.4e}\n\n")
        f.write(m.modelo_poi.summary().as_text())
        f.write(f"\n\nMODELO COMPARATIVO: QUASE-POISSON (phi = Pearson chi2 / gl = {m.phi_qp:.6f})\n\n")
        f.write(m.modelo_qp.summary().as_text())

        f.write("\n\nSAZONALIDADE (NB2, ligacao log, offset log(N))\n")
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
            f.write(truncada['ajuste'].summary().as_text())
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


def registrar_notas_modelagem(m, sens, truncada, espec):
    registrar_notas("Modelagem.py", f"""
Estimação: NB2 por máxima verossimilhança (beta e alpha conjuntamente); para EP, testes de Wald e diagnóstico usa-se
o MLG BN com alpha fixado em alpha_hat = {num(m.alpha_hat, 4)}, que tem as mesmas estimativas de beta.
Base de inferência única: EP, valores-p e IC agrupados por município ({m.n_municipios} grupos), porque cada município
aparece em vários meses. Nas proporções, o IRR é reportado por 10 pontos percentuais, exp(0,1 beta); nas
mesorregiões, por categoria em relação a {m.categoria_ref}. A taxa de referência exp(beta0)*10^4 vale
{num(np.exp(m.modelo_nb.params['Intercept']) * 1e4, 1)} multas por 10 mil hab. por mês (mesorregião de referência,
proporções iguais a zero).
Ligação canônica: com alpha fixo, a ligação canônica restringe eta < 0 e não admite offset; log(N) entra como
covariável e alpha é estimado pela verossimilhança perfilada.
Sazonalidade: harmônicos sen/cos e efeitos fixos de mês comparados por TRV e por Wald agrupado; com um único ano
de dados, os efeitos de mês não separam sazonalidade recorrente de choques do próprio mês. Na figura 6 e na tabela
de efeitos, os efeitos são centrados na média dos meses de treino.
Sensibilidade: Poisson e NB2 reajustados sem a capital e BN truncada em zero
({'ajustada' if truncada['convergiu'] else 'não convergiu'}). Teste do offset: log(N) livre, H0: beta = 1 por Wald
agrupado e por TRV. Teste de Pregibon: eta_hat^2 (preditor ajustado sem offset) como covariável, Wald agrupado.
Seleção: retirada de cada termo com alpha reestimado (TRV, Wald agrupado, Delta AIC e Delta BIC).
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

    print("Exportando tabelas e figuras...")
    exportar_tabelas(m, sens, truncada, espec, selecao)
    gerar_figuras(m)
    escrever_resumo(m, sens, truncada, espec, selecao)
    registrar_notas_modelagem(m, sens, truncada, espec)

    print("\n" + "=" * 65)
    print(f"Tabelas geradas em '{PASTA_TABELAS}':")
    for nome in ["tabela_coeficientes_nb.tex", "tabela_ajuste_nb.tex", "tabela_comparacao_ligacao.tex",
                 "tabela_coeficientes_comparacao.tex", "tabela_comparacao_modelos.tex",
                 "tabela_sazonalidade_ajuste.tex", "tabela_sazonalidade_testes.tex", "tabela_efeitos_mes.tex",
                 "tabela_coeficientes_sazonalidade.tex", "tabela_sensibilidade_capital.tex",
                 "tabela_sensibilidade_truncada.tex" if truncada['convergiu'] else None,
                 "tabela_testes_especificacao.tex", "tabela_selecao_covariaveis.tex", "resumo_modelo_nb.txt"]:
        if nome:
            print(f"  - {nome}")
    print("Imagens: fig6_sazonalidade.png, fig10_coeficientes_sazonalidade.png, fig10b_mesorregioes.png")
    print("=" * 65)
