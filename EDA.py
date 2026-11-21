"""
Renan Gabriel Fogaça 21/11/2026

Análise exploratória confirmatória: divisão treino/teste, colinearidade (VIF), superdispersão
(Cameron e Trivedi, 1990) e heterogeneidade espacial e temporal (Kruskal-Wallis).

A divisão temporal vem antes dos testes: os dois últimos meses (set e out/2026) formam a base de teste, e o VIF,
o Poisson preliminar e o teste de Cameron-Trivedi usam só o treino. Os Kruskal-Wallis são descritivos e usam a
base completa.

Saídas:
    Dados/df_treino.parquet, Dados/df_teste.parquet   partições usadas pelos scripts seguintes
    Tabelas/tabela_vif.tex                             fator de inflação da variância (treino)
    Tabelas/teste_superdispersao.txt                   dispersão de Pearson e teste de Cameron-Trivedi (treino)
    Tabelas/fundamentacao_mlg.tex                      texto da fundamentação do MLG para a metodologia
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from comum import (PASTA_DADOS, PASTA_TABELAS, CAPITAL, COVARIAVEIS, ROTULOS_CURTOS, rotulo_periodo, num,
                   salvar_latex, registrar_notas)
from Modelagem import FORMULA, EXPOSICAO, NOMES_EXPOSICAO, ajusta_nb2, glm_poisson, adiciona_termos_proporcoes


# 1. LEITURA E CHECAGENS DA BASE

caminho_final = os.path.join(PASTA_DADOS, "df_final.parquet")
if not os.path.exists(caminho_final):
    raise FileNotFoundError(f"Base consolidada não encontrada em: {caminho_final}")
df = pd.read_parquet(caminho_final)

nulos = df.isnull().sum()
print("Valores ausentes por coluna:", "nenhum" if nulos.sum() == 0 else nulos[nulos > 0].to_dict())

constantes = [c for c in COVARIAVEIS if df[c].std() == 0 or df[c].nunique() <= 1]
print("Covariáveis constantes:", ", ".join(constantes) if constantes else "nenhuma")
covariaveis_vif = [c for c in COVARIAVEIS if c not in constantes]

# A base de modelagem só tem município-meses com Y >= 1; as células sem registro ficam no painel completo
n_zeros = int((df['TOTAL_MULTAS'] == 0).sum())
painel = pd.read_parquet(os.path.join(PASTA_DADOS, "df_painel_completo.parquet"))
print(f"Zeros em Y (TOTAL_MULTAS) na base de modelagem: {n_zeros}; células sem registro no painel completo: "
      f"{int(painel['AUSENTE'].sum())} (modelos condicionais a Y >= 1)")


# 2. DIVISÃO TREINO/TESTE (antes de qualquer teste)

df['PERIODO'] = df['ANO'].astype(str) + "-" + df['MES'].astype(str).str.zfill(2)
periodos = sorted(df['PERIODO'].unique())
corte_temporal = periodos[-2]   # os dois últimos meses formam a base de teste
df['SPLIT'] = np.where(df['PERIODO'] < corte_temporal, 'TREINO', 'TESTE')

df_treino = df[df['SPLIT'] == 'TREINO'].reset_index(drop=True)
df_teste = df[df['SPLIT'] == 'TESTE'].reset_index(drop=True)
df_treino.to_parquet(os.path.join(PASTA_DADOS, "df_treino.parquet"), index=False)
df_teste.to_parquet(os.path.join(PASTA_DADOS, "df_teste.parquet"), index=False)
# Termos das proporções no preditor principal (splines e indicadoras de zero); os nós vêm do treino recém-gravado
df_treino = adiciona_termos_proporcoes(df_treino)

print(f"\nPeríodos: {rotulo_periodo(periodos[0])} a {rotulo_periodo(periodos[-1])} ({len(periodos)} meses)")
print(f"Treino: {len(df_treino)} observações ({len(df_treino) / len(df):.1%}), "
      f"{rotulo_periodo(periodos[0])} a {rotulo_periodo(periodos[-3])}")
print(f"Teste:  {len(df_teste)} observações ({len(df_teste) / len(df):.1%}), "
      f"{rotulo_periodo(periodos[-2])} e {rotulo_periodo(periodos[-1])}")


# 3. COLINEARIDADE: VIF DAS COVARIÁVEIS NUMÉRICAS (treino)

# O intercepto entra na matriz para que o VIF seja calculado sobre covariáveis centradas; a linha do
# intercepto não tem interpretação e fica fora da tabela.
X_vif = sm.add_constant(df_treino[covariaveis_vif])
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])], index=X_vif.columns)
vif = vif.drop('const')
print("\nVIF (treino):")
print(vif.round(3).to_string())

salvar_latex(
    pd.DataFrame({'Covariável': [ROTULOS_CURTOS[c] for c in vif.index], 'VIF': [num(v) for v in vif]}),
    "tabela_vif.tex",
    caption=f"Fator de inflação da variância (VIF) das covariáveis numéricas, calculado no treino "
            f"(n = {num(len(df_treino), 0)}).",
    label="tab:vif",
)


# 4. SUPERDISPERSÃO: POISSON PRELIMINAR E TESTE DE CAMERON-TRIVEDI (treino)

def p_texto(p):
    """Valor-p para os arquivos .txt (vírgula decimal)."""
    return "< 0,001" if p < 0.001 else "= " + num(p, 3)


modelo_poi = glm_poisson(FORMULA, df_treino)   # preditor e exposição do modelo principal
mu_hat = modelo_poi.fittedvalues
y = df_treino['TOTAL_MULTAS']
phi_amostral = modelo_poi.pearson_chi2 / modelo_poi.df_resid
print(f"\nDispersão de Pearson do Poisson preliminar (Pearson Chi2 / gl): {phi_amostral:.3f}")

# Regressão auxiliar (MQO sem intercepto): z_i = [(y_i - mu_i)^2 - y_i] / mu_i = alpha * mu_i + erro.
# Sob H0 (Poisson), alpha = 0; alpha > 0 corresponde à variância da NB2, mu + alpha * mu^2.
z_aux = ((y - mu_hat) ** 2 - y) / mu_hat
reg_aux = sm.OLS(z_aux, mu_hat).fit()
alpha_ct = reg_aux.params.iloc[0]
t_stat = reg_aux.tvalues.iloc[0]
p_val = reg_aux.pvalues.iloc[0]

# alpha_CT = sum(z_i mu_i) / sum(mu_i^2): média dos alpha_i individuais com pesos mu_i^2. A fração de
# sum(mu_i^2) que vem da capital e o alpha_CT sem a capital mostram quanto a estimativa depende dos maiores mu.
capital = (df_treino['MUNICIPIO_CLEAN'] == CAPITAL).to_numpy()
peso_capital = (mu_hat[capital] ** 2).sum() / (mu_hat ** 2).sum()
alpha_ct_sem_capital = sm.OLS(z_aux[~capital], mu_hat[~capital]).fit().params.iloc[0]
alpha_mv = ajusta_nb2(FORMULA, df_treino).params['alpha']

print("Teste de Cameron-Trivedi (H0: alpha = 0):")
print(f"   alpha de Cameron-Trivedi: {alpha_ct:.4f} (sem a capital: {alpha_ct_sem_capital:.4f})")
print(f"   Estatística t: {t_stat:.3f} | p-valor: {p_val:.4e}")
print(f"   alpha de máxima verossimilhança da NB2: {alpha_mv:.4f}")
if p_val < 0.05 and t_stat > 0:
    print("   Rejeita-se H0: há superdispersão e a família Binomial Negativa (NB2) é necessária.")
else:
    print("   Não se rejeita H0: a família Poisson é suficiente.")

with open(os.path.join(PASTA_TABELAS, "teste_superdispersao.txt"), "w", encoding="utf-8") as f:
    f.write(f"TESTE DE SUPERDISPERSÃO (CAMERON E TRIVEDI, 1990), base de treino (n = {len(df_treino)})\n")
    f.write(f"Poisson preliminar com a fórmula e a exposição do modelo principal ({NOMES_EXPOSICAO[EXPOSICAO]}).\n\n")
    f.write(f"Pearson Chi2 / gl: {num(phi_amostral, 4, milhar=False)}\n")
    f.write("Regressão auxiliar (MQO sem intercepto): z = [(y - mu)^2 - y] / mu = alpha * mu + erro\n")
    f.write(f"Parâmetro de dispersão (alpha de Cameron-Trivedi): {num(alpha_ct, 4)}\n")
    f.write(f"Estatística t: {num(t_stat, 4, milhar=False)}\n")
    f.write(f"p-valor {p_texto(p_val)}\n\n")
    f.write(
        f"Observação: o alpha de Cameron-Trivedi ({num(alpha_ct, 4)}) difere do alpha de máxima verossimilhança da\n"
        f"NB2 ({num(alpha_mv, 4)}, Modelagem.py). A regressão auxiliar dá alpha_CT = sum(z_i mu_i) / sum(mu_i^2),\n"
        f"uma média dos alpha_i = z_i / mu_i individuais ponderada por mu_i^2, de modo que a estimativa é dominada\n"
        f"pelos municípios com mu grande: só a capital responde por {num(100 * peso_capital, 1)}% de sum(mu_i^2) e, sem\n"
        f"ela, alpha_CT = {num(alpha_ct_sem_capital, 4)}. O teste serve para rejeitar alpha = 0 (Poisson); o alpha usado\n"
        f"no modelo é o de máxima verossimilhança, estimado junto com os coeficientes da NB2.\n"
    )


# 5. HETEROGENEIDADE ESPACIAL E TEMPORAL: KRUSKAL-WALLIS (base completa, uso descritivo)

grupos_regiao = [g['TAXA_MULTAS_10K'].values for _, g in df.groupby('MESORREGIAO')]
kw_regiao = stats.kruskal(*grupos_regiao)
grupos_mes = [g['TAXA_MULTAS_10K'].values for _, g in df.groupby('MES')]
kw_mes = stats.kruskal(*grupos_mes)
print(f"\nKruskal-Wallis na base completa (treino + teste, n = {len(df)}; uso descritivo), taxa por 10 mil hab.:")
print(f"   entre mesorregiões: H = {kw_regiao.statistic:.3f}, p-valor = {kw_regiao.pvalue:.4e}")
print(f"   entre meses:        H = {kw_mes.statistic:.3f}, p-valor = {kw_mes.pvalue:.4e}")


# 6. TEXTO DA FUNDAMENTAÇÃO DO MLG (LaTeX)

fundamentacao_latex = r"""
\subsubsection*{Fundamentação Teórica e Estrutural do MLG}
Com base nos diagnósticos estatísticos efetuados na Análise Exploratória de Dados:
\begin{enumerate}
    \item \textbf{Componente Aleatório:} A variável resposta $Y_i$ consiste na contagem mensal de infrações lavradas no município $i$. Dada a constatação empírica de superdispersão amostral expressiva ($\phi = \chi^2 / \text{gl} \gg 1$ e teste de Cameron \& Trivedi com $p < 0{,}05$), a distribuição de Poisson é insuficiente para acomodar a variância residual. Logo, define-se como modelo principal a distribuição Binomial Negativa (tipo NB2), cuja variância é quadrática na média: $\mathrm{Var}(Y_i) = \mu_i + \alpha \mu_i^2$, com $\alpha > 0$.
<<EXPOSICAO>>
    \item \textbf{Componente Sistemático:} O preditor linear $\eta_i$ incorpora a proporção das multas do município-mês aplicadas a veículos com placas de outras unidades federativas ($x_{i1}$), a utilitários/pesados ($x_{i2}$) e a motocicletas ($x_{i3}$), além de efeitos fixos regionais por mesorregião paulista para capturar heterogeneidade espacial não observada. Como a análise de resíduos mostrou que a forma linear é inadequada, cada proporção entra por uma spline cúbica restrita $f_j$ com quatro nós (um termo linear e dois não lineares; Harrell, 2015) e por uma indicadora de proporção nula, que ocorre em 9\% a 43\% dos município-meses:
    \[
        \eta_i = \beta_0 + \sum_{j=1}^{3} \left[ f_j(x_{ij}) + \delta_j \mathbb{I}(x_{ij} = 0) \right] + \sum_{k=2}^{K} \gamma_k \mathbb{I}(\text{Mesorregi\~ao}_i = k)
    \]
    Os coeficientes de cada bloco só têm interpretação em conjunto; o efeito de cada proporção é apresentado como razão de taxas em pontos da sua distribuição, em relação à mediana.
    \item \textbf{Função de Ligação:} Utiliza-se a ligação logarítmica, $g(\mu_i) = \log(\mu_i)$. Ressalta-se que ela não é a ligação canônica da Binomial Negativa: com $\alpha$ fixo, a ligação canônica é $g(\mu_i) = \log\{\alpha\mu_i / (1 + \alpha\mu_i)\}$, que restringe o preditor a $\eta_i < 0$. <<LIGACAO_EXPOSICAO>> e permite a interpretação dos efeitos na forma de Razão de Taxas de Incidência ($\text{IRR} = \exp(\eta_i - \eta_{i'})$ entre dois perfis de covariáveis; $\exp(\beta_j)$ para uma indicadora). Como verificação, ajustou-se também o modelo com a ligação canônica, incluindo $\log(N_i)$ como covariável; a comparação por AIC e BIC é apresentada na Tabela~\ref{tab:comparacao_ligacao}.
\end{enumerate}
"""

# Exposição populacional: o texto segue a especificação do modelo principal (Modelagem.EXPOSICAO)
TEXTO_EXPOSICAO = {
    'livre': r"""    \item \textbf{Exposição Populacional:} Como municípios mais populosos naturalmente acumulam maior volume absoluto de veículos autuados, a exposição é medida pela população residente $N_i$ (Censo IBGE 2022). A especificação usual introduz $\log(N_i)$ como offset, com coeficiente restrito a 1, o que torna a média proporcional à população. Aqui, $\log(N_i)$ entra como covariável, com coeficiente $\beta_N$ estimado:
    \[
        \log(\mu_i) = \beta_N \log(N_i) + \eta_i, \qquad \mu_i = N_i^{\beta_N} e^{\eta_i},
    \]
    de modo que $\beta_N$ é a elasticidade da contagem em relação à população e a taxa per capita $\mu_i / N_i$ varia com o tamanho do município como $N_i^{\beta_N - 1}$. O offset é o caso particular $\beta_N = 1$, testado por Wald e por razão de verossimilhanças (Tabela~\ref{tab:testes_especificacao}); a escolha entre as duas especificações considera AIC, BIC, validação cruzada e teste (Tabelas~\ref{tab:exposicao} e \ref{tab:exposicao_avaliacao}). A elasticidade livre acomoda uma exposição que a população residente não mede inteiramente, como o tráfego de passagem em municípios cortados por rodovias.""",
    'offset': r"""    \item \textbf{Offset e Padronização Populacional:} Como municípios mais populosos naturalmente acumulam maior volume absoluto de veículos autuados, a exposição é dada pela população residente $N_i$ (Censo IBGE 2022). O modelo especifica a taxa média $\lambda_i = \mu_i / N_i$. No preditor log-linear, isto equivale a introduzir o offset fixo $\log(N_i)$ com coeficiente restrito a 1:
    \[
        \log(\mu_i) = \log(N_i) + \eta_i = \log(N_i) + \mathbf{x}_i^\top \boldsymbol{\beta}
    \]""",
}
TEXTO_LIGACAO_EXPOSICAO = {
    'livre': r"Sob a ligação canônica, $\log(N_i)$ no preditor não dá $\mu_i \propto N_i^{\beta_N}$, de modo que a exposição não pode ser tratada como offset nem tem interpretação de elasticidade. A ligação log assegura $\mu_i > 0$ em todo o domínio, faz de $\beta_N$ uma elasticidade (com o offset como caso particular $\beta_N = 1$)",
    'offset': r"Sob a ligação canônica, somar $\log(N_i)$ ao preditor não torna $\mu_i$ proporcional a $N_i$, de modo que a exposição populacional não pode ser tratada como offset e o modelo deixa de descrever uma taxa. A ligação log assegura $\mu_i > 0$ em todo o domínio, incorpora a exposição como offset",
}
fundamentacao_latex = (fundamentacao_latex.replace("<<EXPOSICAO>>", TEXTO_EXPOSICAO[EXPOSICAO])
                       .replace("<<LIGACAO_EXPOSICAO>>", TEXTO_LIGACAO_EXPOSICAO[EXPOSICAO]))

with open(os.path.join(PASTA_TABELAS, "fundamentacao_mlg.tex"), "w", encoding="utf-8") as f:
    f.write(fundamentacao_latex)


# 7. NOTAS DE MÉTODOS

registrar_notas("EDA.py", f"""
Divisão temporal, feita antes de qualquer teste: treino = {rotulo_periodo(periodos[0])} a
{rotulo_periodo(periodos[-3])} ({len(df_treino)} obs.) e teste = {rotulo_periodo(periodos[-2])} e
{rotulo_periodo(periodos[-1])} ({len(df_teste)} obs.). VIF, Poisson preliminar e teste de Cameron-Trivedi usam só o treino.
VIF: covariáveis numéricas com intercepto na matriz de regressão (linha do intercepto omitida da tabela); os
efeitos fixos de mesorregião não entram no cálculo.
Superdispersão: Pearson Chi2 / gl do Poisson preliminar = {num(phi_amostral, 1)}. Teste de Cameron e Trivedi
(1990): MQO sem intercepto de [(y - mu)^2 - y] / mu em mu, com alpha_CT = {num(alpha_ct, 4)} (t = {num(t_stat, 1)}).
O alpha_CT é uma média dos alpha_i individuais ponderada por mu_i^2 e, por isso, dominado pelos maiores
municípios: a capital responde por {num(100 * peso_capital, 1)}% de sum(mu_i^2) e, sem ela, alpha_CT = {num(alpha_ct_sem_capital, 4)}.
O teste serve para rejeitar a Poisson; o alpha do modelo é o de máxima verossimilhança ({num(alpha_mv, 4)}).
Kruskal-Wallis (descritivo, base completa): a taxa por 10 mil hab. difere entre mesorregiões
(H = {num(kw_regiao.statistic, 1)}, p {p_texto(kw_regiao.pvalue)}) e entre meses (H = {num(kw_mes.statistic, 1)}, p {p_texto(kw_mes.pvalue)}).
""")

print("\nArquivos gerados:")
print("   Dados/df_treino.parquet e Dados/df_teste.parquet")
print("   Tabelas/tabela_vif.tex, Tabelas/teste_superdispersao.txt e Tabelas/fundamentacao_mlg.tex")
