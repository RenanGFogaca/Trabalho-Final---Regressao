import os
import re
import unicodedata
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


PASTA_BASE = "D:\\Users\\Renan\\Documents\\Codigos\\Trabalho Final_-_Regressao"
PASTA_IMAGENS = os.path.join(PASTA_BASE, "Imagens")
PASTA_TABELAS = os.path.join(PASTA_BASE, "Tabelas")
os.makedirs(PASTA_IMAGENS, exist_ok=True)
os.makedirs(PASTA_TABELAS, exist_ok=True)

# Configuração estética para artigos científicos
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['figure.dpi'] = 300



df_final = pd.read_parquet("D:/Users/Renan/Documents/Codigos/Trabalho Final - Regressao/Dados/df_final.parquet")
df_detran = pd.read_parquet("D:/Users/Renan/Documents/Codigos/Trabalho Final - Regressao/Dados/df_detran.parquet")




# Tabela 1: Estatísticas Descritivas
cols_num = ['TOTAL_MULTAS', 'POPULACAO', 'TAXA_MULTAS_10K', 'PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS']
labels_num = {
    'TOTAL_MULTAS': 'Total de Multas ($Y$)',
    'POPULACAO': 'População Residente',
    'TAXA_MULTAS_10K': 'Taxa (por 10k hab.)',
    'PROP_OUTRA_UF': 'Prop. Placas Outra UF',
    'PROP_MOTOS': 'Prop. Motocicletas',
    'PROP_UTILITARIOS': 'Prop. Utilitários/Pesados'
}

tab_desc = df_final[cols_num].describe().T
tab_desc['var'] = df_final[cols_num].var()
tab_desc['skew'] = df_final[cols_num].skew()
tab_desc['kurt'] = df_final[cols_num].kurtosis()
tab_desc = tab_desc[['mean', 'std', 'var', 'min', '50%', 'max', 'skew', 'kurt']]
tab_desc.index = [labels_num[c] for c in tab_desc.index]
tab_desc.columns = ['Média', 'Desv. Padrão', 'Variância', 'Mínimo', 'Mediana', 'Máximo', 'Assimetria', 'Curtose']

tab_desc.to_latex(
    f"{PASTA_TABELAS}/tabela_descritiva.tex",
    float_format="%.2f",
    caption="Estatísticas descritivas das variáveis quantitativas da base agregada.",
    label="tab:descritiva"
)

# Tabela 2: Diagnóstico Numérico de Superdispersão
disp_regiao = df_final.groupby('MESORREGIAO').agg(
    N_OBS=('TOTAL_MULTAS', 'count'),
    MEDIA_Y=('TOTAL_MULTAS', 'mean'),
    VAR_Y=('TOTAL_MULTAS', 'var')
).reset_index()
disp_regiao['RAZAO_DISP'] = disp_regiao['VAR_Y'] / disp_regiao['MEDIA_Y']
disp_regiao.columns = ['Mesorregião', '$n$', 'Média $\\bar{y}$', 'Variância $s^2$', 'Razão $s^2 / \\bar{y}$']

disp_regiao.to_latex(
    f"{PASTA_TABELAS}/tabela_superdispersao.tex",
    index=False,
    float_format="%.2f",
    caption="Diagnóstico de superdispersão amostral da variável resposta $Y$ por mesorregião.",
    label="tab:superdispersao"
)

# =============================================================================
# 7. GERAÇÃO DE FIGURAS EM ALTA RESOLUÇÃO (300 DPI)
# =============================================================================

# Figura 1: Distribuições da Resposta
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
sns.histplot(df_final['TOTAL_MULTAS'], kde=True, color='#2b5c8f', bins=20, ax=axes[0])
axes[0].set_title("(a) Contagem Bruta ($Y$)")
axes[0].set_xlabel("Número de Multas")
axes[0].set_ylabel("Densidade / Frequência")

sns.histplot(np.log(df_final['TOTAL_MULTAS'] + 1), kde=True, color='#2e7d32', bins=20, ax=axes[1])
axes[1].set_title("(b) Escala Logarítmica $\\log(Y + 1)$")
axes[1].set_xlabel("$\\log(Y + 1)$")
axes[1].set_ylabel("")

sns.histplot(df_final['TAXA_MULTAS_10K'], kde=True, color='#c62828', bins=20, ax=axes[2])
axes[2].set_title("(c) Taxa Padronizada por 10k Hab.")
axes[2].set_xlabel("Multas por 10.000 Habitantes")
axes[2].set_ylabel("")

plt.tight_layout()
plt.savefig(f"{PASTA_IMAGENS}/fig1_distribuicao_resposta.png", dpi=300)
plt.close()

# Figura 2: Justificativa do Offset
top_volume = df_final.groupby('MUNICIPIO_CLEAN')['TOTAL_MULTAS'].sum().nlargest(8).reset_index()
top_taxa = df_final.groupby('MUNICIPIO_CLEAN')['TAXA_MULTAS_10K'].mean().nlargest(8).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.barplot(data=top_volume, y='MUNICIPIO_CLEAN', x='TOTAL_MULTAS', color='#3b6998', ax=axes[0])
axes[0].set_title("(a) Top 8 Municípios em Volume Absoluto de Multas")
axes[0].set_xlabel("Total Acumulado de Multas")
axes[0].set_ylabel("Município")

sns.barplot(data=top_taxa, y='MUNICIPIO_CLEAN', x='TAXA_MULTAS_10K', color='#b23b3b', ax=axes[1])
axes[1].set_title("(b) Top 8 Municípios em Taxa Relativa (por 10k Hab.)")
axes[1].set_xlabel("Média de Multas / 10k Habitantes")
axes[1].set_ylabel("")

plt.tight_layout()
plt.savefig(f"{PASTA_IMAGENS}/fig2_offset_justificativa.png", dpi=300)
plt.close()

# Figura 3: Relações Bivariadas
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.regplot(
    data=df_final, x='PROP_OUTRA_UF', y='TAXA_MULTAS_10K', ax=axes[0],
    scatter_kws={'alpha':0.4, 'color':'#1f4e79'}, line_kws={'color':'#c00000', 'linewidth':2}
)
axes[0].set_title("(a) Taxa vs. Placas Outra UF")
axes[0].set_xlabel("Proporção de Placas de Fora de SP")
axes[0].set_ylabel("Taxa de Multas (por 10k hab.)")

sns.regplot(
    data=df_final, x='PROP_MOTOS', y='TAXA_MULTAS_10K', ax=axes[1],
    scatter_kws={'alpha':0.4, 'color':'#2e75b6'}, line_kws={'color':'#c00000', 'linewidth':2}
)
axes[1].set_title("(b) Taxa vs. Motocicletas")
axes[1].set_xlabel("Proporção de Motocicletas")
axes[1].set_ylabel("")

sns.regplot(
    data=df_final, x='PROP_UTILITARIOS', y='TAXA_MULTAS_10K', ax=axes[2],
    scatter_kws={'alpha':0.4, 'color':'#5b9bd5'}, line_kws={'color':'#c00000', 'linewidth':2}
)
axes[2].set_title("(c) Taxa vs. Veículos Pesados/Utilitários")
axes[2].set_xlabel("Proporção de Utilitários e Pesados")
axes[2].set_ylabel("")

plt.tight_layout()
plt.savefig(f"{PASTA_IMAGENS}/fig3_relacoes_bivariadas.png", dpi=300)
plt.close()

# Figura 4: Heterogeneidade Espaço-Temporal
fig, axes = plt.subplots(2, 1, figsize=(13, 9))
ordem_regiao = df_final.groupby('MESORREGIAO')['TAXA_MULTAS_10K'].median().sort_values(ascending=False).index
sns.boxplot(data=df_final, x='MESORREGIAO', y='TAXA_MULTAS_10K', order=ordem_regiao, color='#9dc3e6', ax=axes[0])
axes[0].set_title("(a) Distribuição da Taxa de Multas por Mesorregião do Estado de SP")
axes[0].set_xlabel("Mesorregião")
axes[0].set_ylabel("Taxa por 10k Hab.")
axes[0].tick_params(axis='x', rotation=30)

sns.boxplot(data=df_final, x='MES', y='TAXA_MULTAS_10K', hue='ANO', palette='Blues', ax=axes[1])
axes[1].set_title("(b) Variação Sazonal da Taxa de Autuações por Mês e Ano")
axes[1].set_xlabel("Mês")
axes[1].set_ylabel("Taxa por 10k Hab.")
axes[1].legend(title="Ano", loc='upper right')

plt.tight_layout()
plt.savefig(f"{PASTA_IMAGENS}/fig4_espaco_tempo.png", dpi=300)
plt.close()

# Figura 5: Matriz de Correlação
plt.figure(figsize=(7, 5))
corr_cols = ['TAXA_MULTAS_10K', 'PROP_OUTRA_UF', 'PROP_MOTOS', 'PROP_UTILITARIOS', 'LOG_POP']
labels_corr = ['Taxa 10k', 'Prop. Outra UF', 'Prop. Motos', 'Prop. Pesados', 'log(Pop)']

corr_matrix = df_final[corr_cols].corr()
corr_matrix.columns = labels_corr
corr_matrix.index = labels_corr

sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
    linewidths=0.8, cbar_kws={'label': 'Correlação de Pearson'}
)
plt.title("Matriz de Correlação Linear entre as Covariáveis")
plt.tight_layout()
plt.savefig(f"{PASTA_IMAGENS}/fig5_matriz_correlacao.png", dpi=300)
plt.close()

print("\n" + "=" * 65)
print("PIPELINE CONCLUÍDO COM SUCESSO!")
print(f"Tabelas geradas em '{PASTA_TABELAS}/':")
print("  - tabela_descritiva.tex")
print("  - tabela_superdispersao.tex")
print(f"Imagens geradas em '{PASTA_IMAGENS}/':")
print("  - fig1_distribuicao_resposta.png")
print("  - fig2_offset_justificativa.png")
print("  - fig3_relacoes_bivariadas.png")
print("  - fig4_espaco_tempo.png")
print("  - fig5_matriz_correlacao.png")
print("=" * 65)