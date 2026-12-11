# Taxa de infrações de trânsito nos municípios paulistas: MLG para dados de contagem

Código, dados e resultados do trabalho final da disciplina **SME0823 – Modelos de Regressão e Aprendizado
Supervisionado II** (ICMC/USP, 2º semestre de 2026, Prof. Dr. Vicente G. Cancho).

**Autor:** Renan Gabriel Fogaça

**Artigo:** *Modelagem da Taxa de Infrações de Trânsito nos Municípios Paulistas: Uma Abordagem via Modelos
Lineares Generalizados para Dados de Contagem* (`main.tex`, `main.pdf`).

Todas as tabelas (`Tabelas/`) e figuras (`Imagens/`) do artigo são geradas pelos scripts deste repositório.

---

## Sumário

1. [Pergunta de pesquisa e modelo](#1-pergunta-de-pesquisa-e-modelo)
2. [Origem dos dados](#2-origem-dos-dados)
3. [Estrutura do repositório](#3-estrutura-do-repositório)
4. [Ambiente computacional](#4-ambiente-computacional)
5. [Como reproduzir](#5-como-reproduzir)
6. [Correspondência entre scripts, tabelas e figuras](#6-correspondência-entre-scripts-tabelas-e-figuras)
7. [Decisões de reprodutibilidade](#7-decisões-de-reprodutibilidade)
8. [Compilação do artigo](#8-compilação-do-artigo)

---

## 1. Pergunta de pesquisa e modelo

> Quais fatores associados à composição do tráfego municipal (como tráfego externo e de veículos pesados) e à
> escala demográfica explicam a variabilidade da taxa de autuações de trânsito nos municípios do estado de
> São Paulo, e como essa variabilidade se comporta ao longo do tempo?

* **Unidade de análise:** município paulista × mês (645 municípios, novembro/2025 a outubro/2026).
* **Resposta:** número de multas lavradas no município-mês (contagem; 7.477 município-meses com ao menos uma
  multa).
* **Preditoras:** proporções das multas do município-mês aplicadas a veículos com placa de outra UF, a
  utilitários/pesados e a motocicletas; mesorregião do IBGE; termos sazonais.
* **Exposição:** população residente (Censo 2022), com `log(N)` como covariável (elasticidade estimada) ou como
  *offset*.
* **Modelo principal:** Binomial Negativa NB2 com ligação log, splines cúbicas restritas e indicadoras de
  proporção nula nas proporções, efeitos fixos de mesorregião e erros padrão agrupados por município.
* **Comparações:** Poisson, quase-Poisson, NB1, NB-P, ligação canônica, *offset* × `log(N)` livre, formas
  funcionais, termos de mês, GEE.
* **Validação:** partição temporal (treino: nov/2025 a ago/2026; teste: set e out/2026) e validação cruzada
  10-fold repetida 5 vezes por grupos de municípios no treino.

---

## 2. Origem dos dados

| Fonte | Conteúdo | Obtenção | Arquivo no repositório |
|---|---|---|---|
| DETRAN-SP, Portal de Dados Abertos: base de **infrações lavradas** | Uma linha por município × infração × UF da placa × tipo de veículo × mês, com a quantidade de autuações (`QTDE`) | Download manual dos CSVs mensais (ver abaixo) | `Dados/multas_lavradas*.parquet` |
| IBGE, API de agregados (tabela 4714, variável 93) | População residente do Censo 2022 por município de SP | Automática, em `Processamento.py` | `Dados/ibge_municipios.parquet` (cache) |
| IBGE, API de localidades | Mesorregião e microrregião de cada município | Automática, em `Processamento.py` | `Dados/ibge_municipios.parquet` (cache) |

**Endereço dos dados do DETRAN-SP:** `<URL da página de download no portal do DETRAN-SP>`
**Licença de uso:** `<licença informada no portal>`

Endereços das APIs do IBGE usadas por `Processamento.py`:

```
https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93?localidades=N6[N3[35]]
https://servicodados.ibge.gov.br/api/v1/localidades/estados/35/municipios
```

### Arquivos mensais do DETRAN-SP

Os CSVs originais não são versionados (`.gitignore`); o repositório guarda a conversão para *parquet* feita por
`Conversao_CSV.py`, com os nomes atribuídos pelo navegador no download. Cada arquivo contém um único mês:

| Arquivo | Mês | Multas (soma de `QTDE`) |
|---|---|---:|
| `multas_lavradas(11).parquet` | nov/2025 | 271.346 |
| `multas_lavradas(10).parquet` | dez/2025 | 295.091 |
| `multas_lavradas(9).parquet` | jan/2026 | 267.229 |
| `multas_lavradas(8).parquet` | fev/2026 | 244.850 |
| `multas_lavradas(7).parquet` | mar/2026 | 254.418 |
| `multas_lavradas(5).parquet` | abr/2026 | 255.205 |
| `multas_lavradas(4).parquet` | mai/2026 | 241.303 |
| `multas_lavradas(3).parquet` | jun/2026 | 235.190 |
| `multas_lavradas(6).parquet` | jul/2026 | 169.051 |
| `multas_lavradas(2).parquet` | ago/2026 | 194.386 |
| `multas_lavradas(1).parquet` | set/2026 | 266.906 |
| `multas_lavradas.parquet` | out/2026 | 309.116 |

Colunas dos arquivos brutos: `ID_MUNICIPIO`, `NOME_MUNICIPIO`, `CODIGO_INFRACAO`, `DESCRICAO_INFRACAO`,
`UF_PLACA_VEICULO`, `TIPO_VEICULO`, `CATEGORIA_VEICULO`, `QTDE`, `MES`, `ANO`.

> A base registra **autuações lavradas** (pagas ou não), e não multas pagas. A resposta mede, portanto, a
> atividade de autuação registrada no município.

### Bases derivadas (geradas pelos scripts e versionadas)

| Arquivo | Linhas | Conteúdo |
|---|---:|---|
| `Dados/df_detran.parquet` | 330.124 | Base bruta concatenada, com nomes normalizados e indicadores por registro |
| `Dados/df_final.parquet` | 7.477 | Painel Município × Mês com Y ≥ 1: base de modelagem |
| `Dados/df_painel_completo.parquet` | 7.740 | Grade completa 645 × 12, com Y = 0 nas 263 células sem registro |
| `Dados/df_treino.parquet` | 6.220 | Treino (nov/2025 a ago/2026) |
| `Dados/df_teste.parquet` | 1.257 | Teste (set e out/2026) |
| `Dados/ibge_municipios.parquet` | 645 | População, mesorregião e microrregião (cache das APIs do IBGE) |

Variáveis da base de modelagem (`df_final`):

| Variável | Papel | Descrição |
|---|---|---|
| `TOTAL_MULTAS` | Resposta (Y) | Total de multas lavradas no município-mês (soma de `QTDE`) |
| `POPULACAO`, `LOG_POP` | Exposição (N) | População residente (Censo 2022) e seu logaritmo |
| `PROP_OUTRA_UF` | Preditora | Fração das multas aplicadas a veículos com placa de outra UF |
| `PROP_UTILITARIOS` | Preditora | Fração das multas aplicadas a utilitários, caminhonetes, caminhões, ônibus, tratores e reboques |
| `PROP_MOTOS` | Preditora | Fração das multas aplicadas a motocicletas, motonetas, ciclomotores, triciclos e *side cars* |
| `MESORREGIAO` | Preditora | Mesorregião do IBGE (15 níveis; referência: Araçatuba) |
| `MICRORREGIAO` | Auxiliar | Microrregião do IBGE (estratificação da validação cruzada e análise de granularidade) |
| `ANO`, `MES` | Temporal | Período do painel |
| `TAXA_MULTAS_10K` | Descritiva | Multas por 10 mil habitantes |

---

## 3. Estrutura do repositório

```
.
├── README.md
├── requirements.txt          versões dos pacotes Python usados
├── executar_tudo.py          executa o pipeline completo na ordem correta
├── comum.py                  caminhos, paleta, rótulos e exportação de tabelas LaTeX (módulo compartilhado)
├── Conversao_CSV.py          (opcional) CSVs do DETRAN-SP -> parquet
├── Processamento.py          agregação município-mês, proporções e integração com o IBGE
├── EDA.py                    partição treino/teste, VIF, superdispersão, Kruskal-Wallis
├── Graf_Tabela.py            tabelas descritivas e figuras 1 a 5
├── Modelagem.py              ajuste dos modelos, testes, forma funcional, exposição, GEE, sensibilidade
├── Diagnostico.py            resíduos, envelope, alavancagem e influência
├── avaliacao.py              teste, validação cruzada, curvas de complexidade e viés-variância
├── info_sessao.py            grava as versões do Python e dos pacotes em Tabelas/sessao.txt
├── main.tex, referencias.bib, main.pdf   artigo
├── Dados/                    dados de entrada (parquet) e bases derivadas
├── Tabelas/                  tabelas .tex e resumos .txt/.csv gerados
└── Imagens/                  figuras .png geradas (300 dpi)
```

---

## 4. Ambiente computacional

Os resultados do artigo foram gerados com **Python 3.13.14** e as versões fixadas em `requirements.txt`:

| Pacote | Versão |
|---|---|
| pandas | 2.3.3 |
| numpy | 2.3.4 |
| scipy | 1.16.3 |
| statsmodels | 0.14.5 |
| patsy | 1.0.2 |
| matplotlib | 3.10.7 |
| seaborn | 0.13.2 |
| pyarrow | 26.0.0 |
| requests | 2.32.5 |

Ao final de cada execução completa, `info_sessao.py` grava em `Tabelas/sessao.txt` o sistema operacional, a
versão do Python e as versões efetivamente instaladas.

---

## 5. Como reproduzir

```bash
git clone https://github.com/RenanGFogaca/Trabalho-Final---Regressao.git
cd Trabalho-Final---Regressao

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python executar_tudo.py
```

O `executar_tudo.py` roda as etapas abaixo, nesta ordem, e para no primeiro erro:

| Etapa | Script | Entrada | Saída principal |
|---|---|---|---|
| 0 (opcional) | `Conversao_CSV.py` | `Dados/multas_lavradas*.csv` | `Dados/multas_lavradas*.parquet` |
| 1 | `Processamento.py` | parquets do DETRAN-SP e APIs do IBGE (ou cache) | `df_detran`, `df_final`, `df_painel_completo` |
| 2 | `EDA.py` | `df_final` | `df_treino`, `df_teste`, VIF, teste de superdispersão |
| 3 | `Graf_Tabela.py` | `df_final`, treino, painel completo | figuras 1 a 5 e tabelas descritivas |
| 4 | `Modelagem.py` | treino | ajustes, testes e tabelas de coeficientes |
| 5 | `Diagnostico.py` | treino | diagnóstico de resíduos e influência |
| 6 | `avaliacao.py` | treino e teste | avaliação preditiva e viés-variância |
| 7 | `info_sessao.py` | — | `Tabelas/sessao.txt` |

Opções:

```bash
python executar_tudo.py --converter        # converte antes os CSVs do DETRAN-SP (exige os CSVs em Dados/)
python executar_tudo.py --atualizar-ibge   # consulta de novo as APIs do IBGE em vez de usar o cache
```

Como os *parquets* do DETRAN-SP e o cache do IBGE estão versionados, o pipeline roda sem acesso à internet e
sem baixar nenhum arquivo. Para partir dos dados originais, baixe os CSVs mensais do portal do DETRAN-SP, salve-os
em `Dados/` com nomes `multas_lavradas*.csv` e use `--converter`.

Cada script também pode ser rodado isoladamente, desde que os anteriores já tenham sido executados
(por exemplo, `python Diagnostico.py` depois de `EDA.py`).

**Tempo de execução:** cerca de 37 minutos em uma máquina com 2 núcleos (Processamento, EDA e Graf_Tabela:
segundos; Modelagem: 40 s; Diagnostico: 1,3 min; avaliacao: 35 min). A validação cruzada (50 ajustes de cada
modelo) e os *bootstraps* paramétricos (200 réplicas em cada eixo) de `avaliacao.py` respondem por quase todo o
tempo.

**Verificação:** uma execução completa a partir de um clone limpo, com as versões de `requirements.txt`,
reproduziu as tabelas do repositório; as únicas diferenças são da ordem da 4ª casa decimal (arredondamento de
ponto flutuante) e nos erros padrão do modelo truncado em zero (3ª e 4ª casas).

---

## 6. Correspondência entre scripts, tabelas e figuras

Numeração conforme o artigo (tabelas e figuras com letra estão nos apêndices A e B).

### Figuras (`Imagens/`)

| Arquivo | Script | Artigo |
|---|---|---|
| `fig1_distribuicao_resposta.png` | `Graf_Tabela.py` | Figura B.3 |
| `fig2_offset_justificativa.png` | `Graf_Tabela.py` | Figura 1 |
| `fig3_relacoes_bivariadas.png` | `Graf_Tabela.py` | Figura B.1 |
| `fig4_espaco_tempo.png` | `Graf_Tabela.py` | Figura B.4 |
| `fig5_matriz_correlacao.png` | `Graf_Tabela.py` | Figura B.5 |
| `fig6_sazonalidade.png` | `Modelagem.py` | Figura 3 |
| `fig7_cv_metricas.png` | `avaliacao.py` | Figura B.2 |
| `fig8_cv_observado_previsto.png` | `avaliacao.py` | Figura B.12 |
| `fig9_cv_sazonalidade.png` | `avaliacao.py` | Figura B.11 |
| `fig10_coeficientes_sazonalidade.png` | `Modelagem.py` | Figura B.9 |
| `fig10b_mesorregioes.png` | `Modelagem.py` | Figura B.8 |
| `fig11_residuos_mes.png` | `avaliacao.py` | Figura B.10 |
| `fig12_curva_complexidade.png` | `avaliacao.py` | Figura B.13 |
| `fig13_vies_variancia.png` | `avaliacao.py` | Figura 5 |
| `fig14_diagnostico_residuos.png` | `Diagnostico.py` | Figura 4 |
| `fig15_envelope_meio_normal.png` | `Diagnostico.py` | Figura B.14 |
| `fig16_influencia.png` | `Diagnostico.py` | Figura B.15 |
| `fig17_forma_funcional.png` | `Modelagem.py` | Figura 2 |
| `fig18_media_variancia.png` | `Modelagem.py` | Figura B.6 |
| `fig19_influencia_municipios.png` | `Diagnostico.py` | Figura B.16 |
| `fig20_granularidade.png` | `avaliacao.py` | Figura 6 |
| `fig21_exposicao.png` | `Modelagem.py` | Figura B.7 |

### Tabelas (`Tabelas/`)

| Arquivo | Script | Artigo |
|---|---|---|
| `variaveis.tex` | (escrita à mão) | Tabela 1 |
| `tabela_descritiva.tex` | `Graf_Tabela.py` | Tabela 2 |
| `tabela_comparacao_modelos.tex` | `Modelagem.py` | Tabela 3 |
| `tabela_forma_funcional.tex` | `Modelagem.py` | Tabela 4 |
| `tabela_efeitos_proporcoes.tex` | `Modelagem.py` | Tabela 5 |
| `tabela_diagnostico_resumo.tex` | `Diagnostico.py` | Tabela 6 |
| `tabela_cv_verossimilhanca.tex` | `avaliacao.py` | Tabela 7 |
| `tabela_selecao_covariaveis.tex` | `Modelagem.py` | Tabela A.1 |
| `tabela_cv_previsao.tex` | `avaliacao.py` | Tabela A.2 |
| `tabela_vies_variancia.tex` | `avaliacao.py` | Tabela A.3 |
| `tabela_coeficientes_nb.tex` | `Modelagem.py` | Tabela A.4 |
| `tabela_sazonalidade_ajuste.tex` | `Modelagem.py` | Tabela A.5 |
| `tabela_efeitos_mes.tex` | `Modelagem.py` | Tabela A.6 |
| `tabela_comparacao_teste.tex` | `avaliacao.py` | Tabela A.7 |
| `tabela_covariaveis_avaliacao.tex` | `avaliacao.py` | Tabela A.8 |
| `tabela_granularidade.tex` | `avaliacao.py` | Tabela A.9 |
| `tabela_totais_mensais.tex` | `Graf_Tabela.py` | Tabela A.10 |
| `tabela_vif.tex` | `EDA.py` | Tabela A.11 |
| `tabela_superdispersao.tex` | `Graf_Tabela.py` | Tabela A.12 |
| `tabela_ajuste_nb.tex` | `Modelagem.py` | Tabela A.13 |
| `tabela_funcao_variancia.tex` | `Modelagem.py` | Tabela A.14 |
| `tabela_comparacao_ligacao.tex` | `Modelagem.py` | Tabela A.15 |
| `tabela_coeficientes_comparacao.tex` | `Modelagem.py` | Tabela A.16 |
| `tabela_forma_funcional_termos.tex` | `Modelagem.py` | Tabela A.17 |
| `tabela_exposicao.tex` | `Modelagem.py` | Tabela A.18 |
| `tabela_exposicao_avaliacao.tex` | `avaliacao.py` | Tabela A.19 |
| `tabela_exposicao_efeitos.tex` | `Modelagem.py` | Tabela A.20 |
| `tabela_testes_especificacao.tex` | `Modelagem.py` | Tabela A.21 |
| `tabela_sazonalidade_testes.tex` | `Modelagem.py` | Tabela A.22 |
| `tabela_sazonalidade_cv.tex` | `avaliacao.py` | Tabela A.23 |
| `tabela_sazonalidade_teste.tex` | `avaliacao.py` | Tabela A.24 |
| `tabela_coeficientes_sazonalidade.tex` | `Modelagem.py` | Tabela A.25 |
| `tabela_envelope.tex` | `Diagnostico.py` | Tabela A.26 |
| `tabela_dependencia_residuos.tex` | `Diagnostico.py` | Tabela A.27 |
| `tabela_gee.tex` | `Modelagem.py` | Tabela A.28 |
| `tabela_influentes.tex` | `Diagnostico.py` | Tabela A.29 |
| `tabela_influencia_reajuste.tex` | `Diagnostico.py` | Tabela A.30 |
| `tabela_curva_complexidade.tex` | `avaliacao.py` | Tabela A.31 |
| `tabela_granularidade_vies_variancia.tex` | `avaliacao.py` | Tabela A.32 |
| `tabela_sensibilidade_truncada.tex` | `Modelagem.py` | Tabela A.33 |
| `tabela_sensibilidade_capital.tex` | `Modelagem.py` | Tabela A.34 |
| `tabela_mecanismo_proporcoes.tex` | `Modelagem.py` | Tabela A.35 |
| `tabela_mecanismo_coeficientes.tex` | `Modelagem.py` | Tabela A.36 |

### Saídas em texto

| Arquivo | Script | Conteúdo |
|---|---|---|
| `resumo_dados.txt`, `celulas_ausentes.csv` | `Processamento.py` | Município-meses sem registro (Y = 0) |
| `teste_superdispersao.txt` | `EDA.py` | Pearson χ²/gl e teste de Cameron e Trivedi |
| `fundamentacao_mlg.tex` | `EDA.py` | Texto da formulação do MLG |
| `resumo_modelo_nb.txt` | `Modelagem.py` | Saídas completas dos ajustes (statsmodels) |
| `resumo_avaliacao.txt`, `cv_resultados_folds.csv` | `avaliacao.py` | Métricas de teste e de cada fold da validação cruzada |
| `notas_metodos.txt` | todos | Notas metodológicas de cada etapa, escritas pelos scripts |
| `sessao.txt` | `info_sessao.py` | Versões do Python e dos pacotes |

---

## 7. Decisões de reprodutibilidade

* **Semente:** `SEMENTE = 2026` (`comum.py`), usada na validação cruzada, nos resíduos quantílicos, no envelope e
  nos *bootstraps*.
* **Partição fixada antes da modelagem:** `EDA.py` grava `df_treino` e `df_teste` antes de qualquer teste; os
  nós das splines são quantis do treino e são reutilizados em todos os ajustes e previsões.
* **Teste usado uma única vez:** a base de teste não entra em nenhuma escolha de especificação.
* **Validação cruzada por municípios:** cada fold contém municípios inteiros, estratificados por microrregião, e
  as mesmas partições são usadas para todos os modelos (comparações pareadas).
* **Caminhos relativos:** todos os caminhos partem da pasta do repositório (`comum.PASTA_BASE`).
* **Notas automáticas:** os valores citados no texto do artigo podem ser conferidos em `Tabelas/notas_metodos.txt`
  e nos arquivos `resumo_*.txt`, todos regravados a cada execução.

---

## 8. Compilação do artigo

O artigo usa as tabelas de `Tabelas/`, as figuras de `Imagens/` e `referencias.bib`:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Pacotes LaTeX necessários: `babel` (opção `brazilian`), `natbib`, `booktabs`, `tabularx`, `ragged2e`,
`placeins`, `caption`, `hyperref` e `microtype`.
