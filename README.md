# Pipeline de dados e modelagem de multas de trânsito em São Paulo (DETRAN-SP + IBGE)

Pipeline em Python que coleta, integra, valida e modela **12 meses de multas de trânsito lavradas nos 645 municípios do estado de São Paulo** (nov/2025 a out/2026). Os dados públicos do DETRAN-SP são cruzados com dados do Censo 2022 e da divisão regional do IBGE, obtidos por API, e o resultado alimenta um modelo de regressão (Binomial Negativa) que explica e prevê a taxa de multas por município e mês.

O projeto foi desenvolvido como trabalho final da disciplina de Modelos de Regressão do Bacharelado em Estatística e Ciência de Dados da USP.

![Taxa de multas por mesorregião, por município-mês e taxa estadual ao longo do tempo](Imagens/fig4_espaco_tempo.png)

## Em números

| | |
|---|---|
| Arquivos de origem (DETRAN-SP) | 12 arquivos mensais, 330.124 linhas |
| Multas processadas | 3.004.091 |
| Municípios | 645 (todos os municípios de SP) |
| Grade município × mês | 7.740 células, sendo 7.477 com registro e 263 sem nenhuma multa |
| Partição temporal | treino nov/2025 a ago/2026 (6.220 obs.) · teste set e out/2026 (1.257 obs.) |
| Etapas do pipeline | 6 scripts orquestrados por um único comando |

## Arquitetura do pipeline

```mermaid
flowchart LR
    A["CSVs mensais<br/>DETRAN-SP"] -->|Conversao_CSV.py| B["Parquet<br/>schema fixo, zstd"]
    C["APIs REST do IBGE<br/>população e regiões"] -->|cache local| D["ibge_municipios.parquet"]
    B --> E["Processamento.py<br/>padronização, agregação,<br/>integração e validação"]
    D --> E
    E --> F["df_final.parquet<br/>df_painel_completo.parquet"]
    E --> Q["Relatórios de qualidade<br/>celulas_ausentes.csv<br/>resumo_dados.txt"]
    F --> G["EDA.py<br/>treino / teste"]
    G --> H["Graf_Tabela.py<br/>figuras e tabelas"]
    G --> I["Modelagem.py<br/>MLGs"]
    I --> J["Diagnostico.py"]
    I --> K["avaliacao.py<br/>teste e validação cruzada"]
```

### 1. Ingestão
- **DETRAN-SP:** `Conversao_CSV.py` converte os CSVs mensais de multas lavradas para Parquet com **tipos fixos por coluna**, para que todos os arquivos tenham o mesmo schema, e compressão zstd. Os CSVs brutos ficam fora do controle de versão (`.gitignore`); os Parquets gerados são versionados.
- **IBGE:** `Processamento.py` consulta duas APIs REST, uma com a população do Censo 2022 e outra com as mesorregiões e microrregiões de cada município. A resposta é salva num **cache local em Parquet**, que é refeito automaticamente se faltar alguma coluna esperada ou quando se usa `--atualizar-ibge`.

### 2. Transformação e integração
- Padronização dos nomes de municípios entre as duas fontes: remoção de acentos, pontuação e sufixos de UF, além de um dicionário de grafias que diferem entre DETRAN e IBGE.
- Classificação dos veículos em grupos (motocicletas, utilitários e pesados) e identificação de placas de outra UF.
- Agregação no nível **município × mês**, a unidade de análise, com o total de multas e as proporções de cada grupo.
- Junção com os dados do IBGE e criação das variáveis de exposição (log da população) e da taxa por 10 mil habitantes.

### 3. Qualidade e confiabilidade dos dados
- **Verificações automáticas (`assert`)** garantem que os 645 municípios de SP estão presentes após o cruzamento das bases e que toda observação agregada aparece no painel completo.
- O terminal lista os nomes do DETRAN sem correspondência no IBGE e os municípios do IBGE sem nenhum registro no DETRAN.
- A grade completa (645 municípios × 12 meses) identifica as **263 células sem registro**. O relatório `Tabelas/resumo_dados.txt` mostra a distribuição dessas células por mês e o porte dos municípios afetados, e `Tabelas/celulas_ausentes.csv` lista cada uma.
- As contagens das categorias de veículo e de placas de outra UF são conferidas na saída, ponderadas pela quantidade de multas.

### 4. Orquestração e reprodutibilidade
- `executar_tudo.py` roda as etapas na ordem certa, **interrompe na primeira falha** com o código de erro e mostra o tempo de cada etapa e o total.
- Caminhos relativos à pasta do projeto, configurações centralizadas em `comum.py` e semente aleatória fixa: o resultado é o mesmo em qualquer máquina que clonar o repositório.
- Cada script registra as decisões de método em `Tabelas/notas_metodos.txt`, um bloco por etapa, para que a documentação acompanhe o código.

## Modelagem e resultados

O modelo principal é uma **Binomial Negativa (NB2) com ligação log**. A população entra como covariável, e as proporções de multas em placas de outra UF, em utilitários/pesados e em motocicletas entram como splines cúbicas restritas. O modelo inclui ainda efeitos de mesorregião e erros-padrão agrupados por município. Ele foi comparado com Poisson, quase-Poisson, NB1, ligação canônica e especificações com sazonalidade, por AIC/BIC, validação cruzada 10-fold repetida 5 vezes e desempenho na base de teste.

| Base de teste (set e out/2026) | RMSE da taxa por 10 mil hab. | Cobertura do intervalo de predição de 95% |
|---|---|---|
| Poisson | 32,2 | 30,7% |
| Binomial Negativa (NB2), modelo principal | **25,9** | **96,3%** |

Os dados são superdispersos: a razão de Pearson do Poisson preliminar é 92,9. Por isso a Poisson subestima a incerteza, e a NB2 entrega intervalos de predição com a cobertura esperada. O número de multas cresce menos que proporcionalmente à população (elasticidade de 0,78, IC 95% de 0,67 a 0,90). As tabelas completas estão em `Tabelas/` e as 22 figuras em `Imagens/`.

## Como executar

Requer Python 3.13 (versões das bibliotecas em `requirements.txt`).

```bash
git clone https://github.com/RenanGFogaca/Trabalho-Final---Regressao.git
cd Trabalho-Final---Regressao
pip install -r requirements.txt

python executar_tudo.py                    # pipeline completo a partir dos Parquets versionados
python executar_tudo.py --converter        # reconverte antes os CSVs do DETRAN-SP salvos em Dados/
python executar_tudo.py --atualizar-ibge   # força nova consulta às APIs do IBGE
```

Cada etapa também pode ser executada isoladamente, na ordem: `Processamento.py`, `EDA.py`, `Graf_Tabela.py`, `Modelagem.py`, `Diagnostico.py`, `avaliacao.py`.

## Estrutura do repositório

```
├── Dados/               Parquets de origem (DETRAN-SP), cache do IBGE e bases processadas
├── Imagens/             Figuras geradas (PNG, 300 dpi)
├── Tabelas/             Tabelas LaTeX, relatórios de qualidade e notas de método
├── Conversao_CSV.py     CSV → Parquet com schema fixo
├── Processamento.py     Ingestão, integração com o IBGE, agregação e validação
├── EDA.py               Partição treino/teste, VIF, superdispersão, Kruskal-Wallis
├── Graf_Tabela.py       Figuras e tabelas descritivas
├── Modelagem.py         Ajuste e comparação dos modelos
├── Diagnostico.py       Resíduos, envelope simulado, alavancagem e influência
├── avaliacao.py         Base de teste, validação cruzada e viés-variância
├── comum.py             Caminhos, estilo dos gráficos e funções compartilhadas
├── executar_tudo.py     Orquestrador do pipeline
└── requirements.txt
```

## Tecnologias

Python · Pandas · NumPy · PyArrow (Parquet) · Requests (APIs REST) · statsmodels · SciPy · patsy · Matplotlib · Seaborn

## Fontes dos dados

- **DETRAN-SP:** base pública de multas lavradas, por município, infração, UF da placa e tipo de veículo.
- **IBGE:** população residente do Censo 2022 (API de agregados, tabela 4714) e divisão regional dos municípios (API de localidades).

## Autor

**Renan Gabriel Fogaça** · [LinkedIn](https://www.linkedin.com/in/renangabriel-fogaca-365760186) · renangabriel.f@gmail.com
