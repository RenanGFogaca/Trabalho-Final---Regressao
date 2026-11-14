"""
Ajuste do MLG Binomial Negativa (NB2) com offset populacional.

Modelo principal (ligação log):
    Y_i ~ BN(mu_i, alpha),   Var(Y_i) = mu_i + alpha * mu_i^2
    log(mu_i) = log(N_i) + eta_i
    eta_i = b0 + b1*PROP_OUTRA_UF_i + b2*PROP_UTILITARIOS_i + b3*PROP_MOTOS_i
            + sum_{k=2}^{K} gamma_k * I(MESORREGIAO_i = k)

Modelo comparativo (ligação canônica da BN):
    log(alpha*mu_i / (1 + alpha*mu_i)) = eta_i + b4*log(N_i)

O modelo é ajustado no conjunto de treino gerado por EDA.py.
"""
import os
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from scipy import optimize


# Caminhos relativos à pasta do script (funciona em qualquer máquina que clonar o repositório)
PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS = os.path.join(PASTA_BASE, "Dados")
PASTA_TABELAS = os.path.join(PASTA_BASE, "Tabelas")
os.makedirs(PASTA_TABELAS, exist_ok=True)

caminho_treino = os.path.join(PASTA_DADOS, "df_treino.parquet")
if not os.path.exists(caminho_treino):
    raise FileNotFoundError(f"Base de treino não encontrada em {caminho_treino}. Rode EDA.py para gerá-la.")

df_treino = pd.read_parquet(caminho_treino)

# Componente sistemático: Outra UF (b1), Utilitários/Pesados (b2), Motos (b3) e efeitos fixos de mesorregião (gamma_k)
FORMULA = "TOTAL_MULTAS ~ PROP_OUTRA_UF + PROP_UTILITARIOS + PROP_MOTOS + C(MESORREGIAO)"
OFFSET = df_treino['LOG_POP']   # log(N_i), coeficiente fixado em 1

# Cada município aparece em vários meses: os erros padrão agrupados tratam essas observações como correlacionadas
GRUPOS_MUNICIPIO = pd.factorize(df_treino['MUNICIPIO_CLEAN'])[0]
n_municipios = len(np.unique(GRUPOS_MUNICIPIO))

categoria_ref = sorted(df_treino['MESORREGIAO'].unique())[0]
print(f"Observações de treino: {len(df_treino)} | Municípios: {n_municipios} | Mesorregião de referência: {categoria_ref}")


# 1. ESTIMAÇÃO DE ALPHA POR MÁXIMA VEROSSIMILHANÇA
# A família NegativeBinomial do GLM trata alpha como conhecido (padrão alpha = 1).
# Por isso alpha é estimado antes, conjuntamente com beta, pela verossimilhança completa da NB2.
# BFGS é usado porque Newton-Raphson diverge com as contagens muito altas da capital (Y > 180 mil).
print("1/4 - Estimando o parâmetro de dispersão alpha (NB2, máxima verossimilhança)...")

ajuste_nb2 = smf.negativebinomial(
    FORMULA, data=df_treino, offset=OFFSET, loglike_method='nb2'
).fit(method='bfgs', maxiter=2000, disp=False)

if not ajuste_nb2.mle_retvals['converged'] or not np.all(np.isfinite(ajuste_nb2.params)):
    raise RuntimeError("A estimação de máxima verossimilhança da NB2 não convergiu.")

alpha_hat = ajuste_nb2.params['alpha']
alpha_ep = ajuste_nb2.bse['alpha']
print(f"   -> alpha = {alpha_hat:.4f} (EP = {alpha_ep:.4f})")


# 2. AJUSTE DO MLG BINOMIAL NEGATIVO (ALPHA FIXADO EM alpha_hat)
print("2/4 - Ajustando o MLG Binomial Negativo com ligação log e offset log(População)...")

familia = sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=alpha_hat)
modelo_nb = smf.glm(FORMULA, data=df_treino, family=familia, offset=OFFSET).fit()

# Mesmas estimativas, com erros padrão robustos agrupados por município
modelo_nb_agrup = smf.glm(FORMULA, data=df_treino, family=familia, offset=OFFSET).fit(
    cov_type='cluster', cov_kwds={'groups': GRUPOS_MUNICIPIO}
)

print(modelo_nb.summary())


# 3. MODELO COMPARATIVO: LIGAÇÃO CANÔNICA DA BN
# g(mu) = log(alpha*mu / (1 + alpha*mu)). Com essa ligação, somar log(N_i) ao preditor não torna mu_i
# proporcional a N_i, então a população entra como covariável (coeficiente livre) e não como offset.
# A ligação exige eta_i < 0 e o IRLS do statsmodels sai desse domínio; por isso beta é estimado por
# Newton-Raphson amortecido (mantendo eta < 0) e alpha pela verossimilhança perfilada.
print("3/4 - Ajustando o modelo comparativo com a ligação canônica da BN...")

FORMULA_CANONICA = FORMULA + " + LOG_POP"
y_df, X_df = dmatrices(FORMULA_CANONICA, df_treino, return_type='dataframe')
y_can = y_df.iloc[:, 0].to_numpy(dtype=float)
X_can = X_df.to_numpy(dtype=float)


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


LIMITES_LOG_ALPHA = (np.log(1e-3), np.log(50))
perfil = optimize.minimize_scalar(
    lambda log_a: -ajusta_beta_canonica(y_can, X_can, np.exp(log_a))[1],
    bounds=LIMITES_LOG_ALPHA, method='bounded', options={'xatol': 1e-8}
)
if not perfil.success or np.isclose(perfil.x, LIMITES_LOG_ALPHA).any():
    raise RuntimeError("A verossimilhança perfilada de alpha (ligação canônica) não convergiu.")

alpha_can = np.exp(perfil.x)
beta_can, llf_can = ajusta_beta_canonica(y_can, X_can, alpha_can)

n_obs = len(y_can)
k_log = len(ajuste_nb2.params)        # betas + alpha
k_can = len(beta_can) + 1             # betas (inclui log(N)) + alpha
aic_can = -2 * llf_can + 2 * k_can
bic_can = -2 * llf_can + np.log(n_obs) * k_can

print(f"   -> alpha = {alpha_can:.4f} | log-verossimilhança = {llf_can:.2f} | AIC = {aic_can:.2f} | BIC = {bic_can:.2f}")
print(f"   -> Ligação log (principal):  AIC = {ajuste_nb2.aic:.2f} | BIC = {ajuste_nb2.bic:.2f}")


# 4. TABELAS PARA O RELATÓRIO
print("4/4 - Exportando tabelas...")

ROTULOS = {
    'Intercept': 'Intercepto ($\\beta_0$)',
    'PROP_OUTRA_UF': 'Prop. Placas Outra UF ($\\beta_1$)',
    'PROP_UTILITARIOS': 'Prop. Utilitários/Pesados ($\\beta_2$)',
    'PROP_MOTOS': 'Prop. Motocicletas ($\\beta_3$)',
}

def rotulo(termo):
    if termo in ROTULOS:
        return ROTULOS[termo]
    m = re.match(r"C\(MESORREGIAO\)\[T\.(.+)\]", termo)
    return f"Meso.: {m.group(1)}" if m else termo

def formatar_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"

def ajustar_largura(latex):
    """Redimensiona a tabela para a largura do texto (requer \\usepackage{graphicx})."""
    return (latex.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
                 .replace("\\end{tabular}", "\\end{tabular}%\n}"))

# Tabela de coeficientes com Razão de Taxas de Incidência (IRR = exp(beta))
ic = modelo_nb.conf_int()
tab_coef = pd.DataFrame({
    'Estimativa': modelo_nb.params,
    'EP': modelo_nb.bse,
    '$z$': modelo_nb.tvalues,
    'Valor-$p$': modelo_nb.pvalues.map(formatar_p),
    'EP Agrup.': modelo_nb_agrup.bse,
    'Valor-$p$ Agrup.': modelo_nb_agrup.pvalues.map(formatar_p),
    'IRR': np.exp(modelo_nb.params),
    'IC 95\\% Inf.': np.exp(ic[0]),
    'IC 95\\% Sup.': np.exp(ic[1]),
})
# Mesma ordem do preditor linear: intercepto, b1, b2, b3 e depois os gamma_k
ordem = ['Intercept', 'PROP_OUTRA_UF', 'PROP_UTILITARIOS', 'PROP_MOTOS']
ordem += [t for t in tab_coef.index if t not in ordem]
tab_coef = tab_coef.loc[ordem]
tab_coef.index = [rotulo(t) for t in tab_coef.index]

latex_coef = tab_coef.to_latex(
    float_format="%.4f",
    caption=(
        "Estimativas do MLG Binomial Negativo (NB2) com ligação log e offset $\\log(N_i)$. "
        f"Mesorregião de referência: {categoria_ref}. IRR $= \\exp(\\hat\\beta_j)$; o IC 95\\% usa o EP do modelo. "
        f"EP Agrup.: erros padrão robustos agrupados por município ({n_municipios} grupos)."
    ),
    label="tab:coeficientes_nb"
)
with open(os.path.join(PASTA_TABELAS, "tabela_coeficientes_nb.tex"), "w", encoding="utf-8") as f:
    f.write(ajustar_largura(latex_coef))

# Tabela de qualidade do ajuste
# Log-verossimilhança, AIC e BIC vêm da NB2 completa (contam alpha como parâmetro);
# deviance e Pearson vêm do MLG com alpha fixado.
gl_resid = modelo_nb.df_resid
tab_ajuste = pd.DataFrame({
    'Estatística': [
        'Observações ($n$)',
        'Parâmetros (incluindo $\\alpha$)',
        '$\\hat\\alpha$ (EP)',
        'Log-verossimilhança',
        'AIC',
        'BIC',
        'Deviance',
        'Graus de liberdade residuais',
        'Deviance / gl',
        'Pearson $\\chi^2$ / gl',
    ],
    'Valor': [
        f"{n_obs}",
        f"{k_log}",
        f"{alpha_hat:.4f} ({alpha_ep:.4f})",
        f"{ajuste_nb2.llf:.2f}",
        f"{ajuste_nb2.aic:.2f}",
        f"{ajuste_nb2.bic:.2f}",
        f"{modelo_nb.deviance:.2f}",
        f"{gl_resid:.0f}",
        f"{modelo_nb.deviance / gl_resid:.4f}",
        f"{modelo_nb.pearson_chi2 / gl_resid:.4f}",
    ],
})

tab_ajuste.to_latex(
    os.path.join(PASTA_TABELAS, "tabela_ajuste_nb.tex"),
    index=False,
    caption="Medidas de qualidade do ajuste do MLG Binomial Negativo (conjunto de treino).",
    label="tab:ajuste_nb"
)

# Tabela comparativa das funções de ligação
tab_comp = pd.DataFrame({
    'Ligação': [
        '$\\log(\\mu_i)$',
        '$\\log\\{\\alpha\\mu_i / (1 + \\alpha\\mu_i)\\}$ (canônica)',
    ],
    'Exposição $N_i$': ['offset $\\log(N_i)$', 'covariável $\\log(N_i)$'],
    '$\\hat\\alpha$': [f"{alpha_hat:.4f}", f"{alpha_can:.4f}"],
    'Parâmetros': [f"{k_log}", f"{k_can}"],
    'Log-verossimilhança': [f"{ajuste_nb2.llf:.2f}", f"{llf_can:.2f}"],
    'AIC': [f"{ajuste_nb2.aic:.2f}", f"{aic_can:.2f}"],
    'BIC': [f"{ajuste_nb2.bic:.2f}", f"{bic_can:.2f}"],
})

latex_comp = tab_comp.to_latex(
    index=False,
    caption=(
        "Comparação entre a ligação log (modelo principal) e a ligação canônica da Binomial Negativa, "
        "ambas com as mesmas covariáveis e efeitos de mesorregião (conjunto de treino)."
    ),
    label="tab:comparacao_ligacao"
)
with open(os.path.join(PASTA_TABELAS, "tabela_comparacao_ligacao.tex"), "w", encoding="utf-8") as f:
    f.write(ajustar_largura(latex_comp))

# Resumo completo para consulta
with open(os.path.join(PASTA_TABELAS, "resumo_modelo_nb.txt"), "w", encoding="utf-8") as f:
    f.write(f"alpha (NB2, MV) = {alpha_hat:.6f}  EP = {alpha_ep:.6f}\n")
    f.write(f"Mesorregiao de referencia: {categoria_ref}\n\n")
    f.write(modelo_nb.summary().as_text())
    f.write(f"\n\nERROS PADRAO AGRUPADOS POR MUNICIPIO ({n_municipios} grupos)\n\n")
    f.write(modelo_nb_agrup.summary().as_text())
    f.write("\n\nMODELO COMPARATIVO: LIGACAO CANONICA DA BN (log(N) como covariavel)\n")
    f.write(f"alpha (verossimilhanca perfilada) = {alpha_can:.6f}\n")
    f.write(f"log-verossimilhanca = {llf_can:.4f} | AIC = {aic_can:.4f} | BIC = {bic_can:.4f}\n\n")
    f.write(pd.Series(beta_can, index=X_df.columns, name='beta').to_string())

print("\n" + "=" * 65)
print(f"Tabelas geradas em '{PASTA_TABELAS}':")
print("  - tabela_coeficientes_nb.tex")
print("  - tabela_ajuste_nb.tex")
print("  - tabela_comparacao_ligacao.tex")
print("  - resumo_modelo_nb.txt")
print("=" * 65)
