import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

# -----------------------------------------------------------------------------
# 1. CONFIGURAÇÕES E DIRETÓRIOS
# -----------------------------------------------------------------------------
PATH_DADOS = "D:/Users/Renan/Documents/Codigos/Trabalho Final - Regressao/Dados"
PATH_OUTPUT = "D:/Users/Renan/Documents/Codigos/Img"

os.makedirs(PATH_OUTPUT, exist_ok=True)

df_final_path = os.path.join(PATH_DADOS, "df_final.parquet")
if not os.path.exists(df_final_path):
    raise FileNotFoundError(f"Base consolidada não encontrada em: {df_final_path}")

df = pd.read_parquet(df_final_path)

print("=" * 80)
print(f"SME0823 - ENTREGA 2: AUDITORIA, EDA E FUNDAMENTAÇÃO DO MLG")
print(f"Dimensões do dataset consolidado: {df.shape[0]} observações x {df.shape[1]} atributos")
print("=" * 80)

# -----------------------------------------------------------------------------
# 2. AUDITORIA DE DADOS E VERIFICAÇÃO DE INTEGRIDADE
# -----------------------------------------------------------------------------
print("\n[ETAPA 1/5] Auditoria de Dados e Sanidade Amostral...")

# A. Valores Ausentes
nulos = df.isnull().sum()
if nulos.sum() == 0:
    print("  -> Integridade verificada: 0 valores nulos no dataset consolidado.")
else:
    print("  -> ATENÇÃO: Valores nulos identificados:")
    print(nulos[nulos > 0])

# B. Análise de Variabilidade e Colunas Constantes
colunas_preditoras_num = ['PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS']
constantes = [c for c in colunas_preditoras_num if df[c].std() == 0 or df[c].nunique() <= 1]
if constantes:
    print(f"  -> Aviso de Variância Quase-Nula / Nula em: {constantes}")
    print("     (Essas variáveis devem ser tratadas antes do ajuste para evitar singularidade).")

# C. Proporção de Zeros na Variável Resposta Y (Multas)
n_zeros = (df['TOTAL_MULTAS'] == 0).sum()
prop_zeros = (n_zeros / len(df)) * 100
print(f"  -> Contagem de Zeros em Y (TOTAL_MULTAS): {n_zeros} ({prop_zeros:.2f}%)")
if prop_zeros == 0:
    print("     (Dado estritamente positivo no nível agregado: modelos Zero-Inflated não são necessários).")
elif prop_zeros > 30:
    print("     (Elevada taxa de zeros: recomenda-se avaliar modelos ZINB ou Hurdle na Entrega 3).")

# -----------------------------------------------------------------------------
# 3. DIAGNÓSTICO FORMAL DE MULTICOLINEARIDADE (VIF)
# -----------------------------------------------------------------------------
print("\n[ETAPA 2/5] Avaliação de Multicolinearidade (Variance Inflation Factor - VIF)...")

# Construir matriz de covariáveis numéricas ativas
X_vif = df[['PROP_OUTRA_UF', 'PROP_UTILITARIOS']].copy()
# Inclui PROP_MOTOS apenas se possuir variância positiva
if df['PROP_MOTOS'].std() > 0:
    X_vif['PROP_MOTOS'] = df['PROP_MOTOS']

X_vif = sm.add_constant(X_vif)

vif_data = pd.DataFrame()
vif_data["Covariável"] = X_vif.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
print(vif_data.to_string(index=False))

# Exportar Tabela VIF em LaTeX
vif_data.to_latex(
    os.path.join(PATH_OUTPUT, "tabela_vif.tex"),
    index=False,
    float_format="%.2f",
    caption="Diagnóstico de Colinearidade via Fator de Inflação da Variância (VIF).",
    label="tab:vif"
)

# -----------------------------------------------------------------------------
# 4. TESTE FORMAL DE SUPERDISPERSÃO (CAMERON & TRIVEDI, 1990)
# -----------------------------------------------------------------------------
print("\n[ETAPA 3/5] Teste de Hipóteses de Superdispersão para MLG Poisson...")

# Ajuste preliminar do Modelo Poisson com Offset log(POPULACAO)
formula_poisson = "TOTAL_MULTAS ~ PROP_OUTRA_UF + PROP_UTILITARIOS + C(MESORREGIAO)"
modelo_poi = smf.glm(
    formula=formula_poisson,
    data=df,
    family=sm.families.Poisson(),
    offset=df['LOG_POP']
).fit()

mu_hat = modelo_poi.fittedvalues
y = df['TOTAL_MULTAS']

# Estatística de dispersão baseada na Deviance e Pearson Chi2
pearson_chi2 = modelo_poi.pearson_chi2
graus_liberdade = modelo_poi.df_resid
phi_amostral = pearson_chi2 / graus_liberdade

print(f"  -> Dispersão de Pearson ajustada (phi = Pearson Chi2 / df): {phi_amostral:.3f}")
if phi_amostral > 1.5:
    print("     Evidência substantiva de SUPERDISPERSÃO (Overdispersion) no modelo Poisson.")
else:
    print("     Equidispersão compatível com a suposição Poisson.")

# Teste Auxiliar de Cameron & Trivedi: Var(Y) = mu + alpha * g(mu)
# H0: alpha = 0 (Poisson) vs H1: alpha > 0 (Binomial Negativa)
# Regressão auxiliar: ((y - mu)^2 - y) / mu = alpha * mu (para NB2)
z_aux = ((y - mu_hat)**2 - y) / mu_hat
reg_aux = sm.OLS(z_aux, mu_hat).fit()
t_stat = reg_aux.tvalues.iloc[0]
p_val = reg_aux.pvalues.iloc[0]

print(f"  -> Teste de Cameron-Trivedi (H0: alpha = 0):")
print(f"     Estimador de alpha: {reg_aux.params.iloc[0]:.4f}")
print(f"     Estatística t: {t_stat:.3f} | p-valor: {p_val:.4e}")
if p_val < 0.05 and t_stat > 0:
    print("     REJEITA-SE H0: A família Binomial Negativa (NB2) é estatisticamente necessária.")
else:
    print("     NÃO SE REJEITA H0: A família Poisson é estatisticamente suficiente.")

# Salvar relatório do teste
with open(os.path.join(PATH_OUTPUT, "teste_superdispersao.txt"), "w") as f:
    f.write(f"TESTE DE SUPERDISPERSAO (CAMERON & TRIVEDI, 1990)\n")
    f.write(f"Pearson Chi2 / df: {phi_amostral:.4f}\n")
    f.write(f"Parametro de Dispersao (alpha): {reg_aux.params.iloc[0]:.4f}\n")
    f.write(f"Estatistica t: {t_stat:.4f}\n")
    f.write(f"p-valor: {p_val:.4e}\n")

# -----------------------------------------------------------------------------
# 5. TESTES NÃO PARAMÉTRICOS DE HETEROGENEIDADE ESPACIAL E TEMPORAL
# -----------------------------------------------------------------------------
print("\n[ETAPA 4/5] Testes de Heterogeneidade Espaço-Temporal (Kruskal-Wallis)...")

# Teste de Kruskal-Wallis entre Mesorregiões
grupos_regiao = [group['TAXA_MULTAS_10K'].values for _, group in df.groupby('MESORREGIAO')]
kw_regiao = stats.kruskal(*grupos_regiao)
print(f"  -> Heterogeneidade Espacial (Mesorregião): H = {kw_regiao.statistic:.3f}, p-valor = {kw_regiao.pvalue:.4e}")

# Teste de Kruskal-Wallis entre Meses (Sazonalidade)
grupos_mes = [group['TAXA_MULTAS_10K'].values for _, group in df.groupby('MES')]
kw_mes = stats.kruskal(*grupos_mes)
print(f"  -> Sazonalidade Temporal (Mês): H = {kw_mes.statistic:.3f}, p-valor = {kw_mes.pvalue:.4e}")

# -----------------------------------------------------------------------------
# 6. ESTRATÉGIA DE VALIDAÇÃO E PARTIÇÃO TREINO / TESTE
# -----------------------------------------------------------------------------
print("\n[ETAPA 5/5] Construção da Partição Treino-Teste sem Data Leakage...")

# O cronograma exige: "O plano de validação deverá ser definido antes da comparação final,
# evitando que o conjunto de teste seja utilizado repetidamente na seleção do modelo."
#
# Estratégia de Partição:
# - Partição Estratificada por Município / Temporal:
#   Como os dados cobrem 5 períodos (Novembro/2025 a Março/2026):
#   * Treino (In-sample): Períodos iniciais (Novembro/2025 a Janeiro/2026) -> 60%
#   * Teste (Out-of-sample): Períodos finais (Fevereiro/2026 e Março/2026) -> 40%
# Essa divisão temporal replica fielmente a capacidade preditiva prospectiva de políticas públicas.

df['PERIODO'] = df['ANO'].astype(str) + "-" + df['MES'].astype(str).str.zfill(2)
periodos = sorted(df['PERIODO'].unique())
print(f"  -> Períodos identificados na amostra: {periodos}")

corte_temporal = periodos[-2] # Últimos dois meses no teste
df['SPLIT'] = np.where(df['PERIODO'] < corte_temporal, 'TREINO', 'TESTE')

n_treino = (df['SPLIT'] == 'TREINO').sum()
n_teste = (df['SPLIT'] == 'TESTE').sum()
print(f"  -> Conjunto de Treino: {n_treino} observações ({n_treino / len(df):.1%})")
print(f"  -> Conjunto de Teste:  {n_teste} observações ({n_teste / len(df):.1%})")

# Exportar partições salvas para a Entrega 3
df[df['SPLIT'] == 'TREINO'].to_parquet(os.path.join(PATH_DADOS, "df_treino.parquet"), index=False)
df[df['SPLIT'] == 'TESTE'].to_parquet(os.path.join(PATH_DADOS, "df_teste.parquet"), index=False)
print(f"  -> Arquivos 'df_treino.parquet' e 'df_teste.parquet' exportados com sucesso em '{PATH_DADOS}'.")

# -----------------------------------------------------------------------------
# 7. SÍNTESE DA FUNDAMENTAÇÃO DO MLG PARA O ARTIGO
# -----------------------------------------------------------------------------
fundamentacao_latex = r"""
\subsubsection*{Fundamentação Teórica e Estrutural do MLG}
Com base nos diagnósticos estatísticos efetuados na Análise Exploratória de Dados:
\begin{enumerate}
    \item \textbf{Componente Aleatório:} A variável resposta $Y_i$ consiste na contagem mensal de infrações pagas no município $i$. Dada a constatação empírica de superdispersão amostral expressiva ($\phi = \chi^2 / \text{gl} \gg 1$ e teste de Cameron \& Trivedi com $p < 0{,}05$), a distribuição de Poisson é insuficiente para acomodar a variância residual. Logo, define-se como modelo principal a distribuição Binomial Negativa (tipo NB2), cuja variância é quadrática na média: $\mathrm{Var}(Y_i) = \mu_i + \alpha \mu_i^2$, com $\alpha > 0$.
    \item \textbf{Offset e Padronização Populacional:} Como municípios mais populosos naturalmente acumulam maior volume absoluto de veículos autuados, a exposição é dada pela população residente $N_i$ (Censo IBGE 2022). O modelo especifica a taxa média $\lambda_i = \mu_i / N_i$. No preditor log-linear, isto equivale a introduzir o offset fixo $\log(N_i)$ com coeficiente restrito a 1:
    \[
        \log(\mu_i) = \log(N_i) + \eta_i = \log(N_i) + \mathbf{x}_i^\top \boldsymbol{\beta}
    \]
    \item \textbf{Componente Sistemático:} O preditor linear $\eta_i$ incorpora a proporção de veículos com placas de outras unidades federativas ($\text{PROP\_OUTRA\_UF}_i$), o percentual de veículos utilitários/pesados ($\text{PROP\_UTILITARIOS}_i$) e efeitos fixos regionais por mesorregião paulista para capturar heterogeneidade espacial não observada:
    \[
        \eta_i = \beta_0 + \beta_1 \text{PROP\_OUTRA\_UF}_i + \beta_2 \text{PROP\_UTILITARIOS}_i + \sum_{k=2}^{K} \gamma_k \mathbb{I}(\text{Mesorregi\~ao}_i = k)
    \]
    \item \textbf{Função de Ligação:} Utiliza-se a ligação canônica $\log(\cdot)$, que assegura $\mu_i > 0$ em todo o domínio e permite a interpretação direta dos coeficientes na forma de Razão de Taxas de Incidência ($\text{IRR} = \exp(\beta_j)$).
\end{enumerate}
"""

with open(os.path.join(PATH_OUTPUT, "fundamentacao_mlg.tex"), "w", encoding="utf-8") as f:
    f.write(fundamentacao_latex)

print("\n" + "=" * 80)
print(f"PRODUTOS DA ENTREGA 2 GERADOS COM SUCESSO EM '{PATH_OUTPUT}':")
print("  - tabela_vif.tex (Diagnóstico de Colinearidade)")
print("  - teste_superdispersao.txt (Validação Cameron & Trivedi)")
print("  - fundamentacao_mlg.tex (Texto para o LaTeX da metodologia)")
print(f"  - df_treino.parquet e df_teste.parquet salvos em '{PATH_DADOS}'")
print("=" * 80)