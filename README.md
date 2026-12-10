# Previsão de volatilidade do Ibovespa: GARCH versus redes LSTM e *machine learning*

Projeto aplicado da disciplina **Introdução à Modelagem Econômica e Ciência de Dados (2026)**, FE/UFJF, Prof. Paulo C. Coimbra.

Repositório: https://github.com/brunodln/volatilidade-ibovespa-garch-ml

Pergunta: modelos de *machine learning* e redes LSTM preveem a volatilidade do Ibovespa fora da amostra melhor do que um GARCH(1,1)?

## Estrutura

```
data/raw/          dados brutos baixados (versão congelada)
data/processed/    base tratada e alinhada ao calendário da B3
src/coleta.py      coleta (Yahoo Finance + BCB/SGS) e tratamento
src/modelos.py     features, alvo, GARCH e GJR-GARCH em janela móvel, HAR, random forest
src/lstm.py        rede LSTM (PyTorch) treinada com perda QLIKE
src/avaliacao.py   MSE, QLIKE, Mincer-Zarnowitz, Diebold-Mariano, Holm, bootstrap em blocos, MCS
notebooks/         etapa2_eda_modelagem.ipynb (EDA + GARCH + RF)
                   etapa3_resultados.ipynb (GJR, HAR, LSTM, testes, regimes, janelas, exógenas)
ferramentas/       geradores do notebook, do script do Colab e do artigo (.docx)
etapa3_colab.py    script único para colar numa célula do Google Colab
figures/           figuras geradas pelo notebook
results/           tabelas e previsões geradas pelo notebook
relatorio/         relatório da Etapa 2, draft da Etapa 3 e artigo final
```

## Como reproduzir

```bash
pip install -r requirements.txt
python src/coleta.py              # baixa os dados (pula o que já existe em data/raw/)
jupyter notebook notebooks/etapa2_eda_modelagem.ipynb   # Run All
jupyter notebook notebooks/etapa3_resultados.ipynb      # Run All (30 a 50 min na 1ª vez)
python ferramentas/gerar_artigo.py final                # artigo em relatorio/
```

No Google Colab: cole todo o `etapa3_colab.py` numa única célula e execute.

A previsão do GARCH reestimado a cada pregão leva cerca de 4 minutos na primeira execução; o resultado fica em `results/prev_*.csv` e é reaproveitado. Para refazer do zero, apague esses arquivos.

## Dados

| Variável | Fonte | Código |
|---|---|---|
| Ibovespa (fechamento e volume) | Yahoo Finance | `^BVSP` |
| VIX | Yahoo Finance | `^VIX` |
| Dólar comercial, venda (PTAX) | BCB/SGS | série 1 |
| Meta Selic (% a.a.) | BCB/SGS | série 432 |

Período: jan/2005 a dez/2025. Treino 2005–2016, validação 2017–2019, teste 2020–2025.

## Uso de IA generativa

O Claude (Anthropic), via Claude Code, foi usado na escrita e depuração do código, na redação das versões preliminares do relatório e do artigo e na implementação das revisões pedidas pelo professor. Todos os números do artigo são lidos dos arquivos gerados pelo código executado. A declaração completa está no fim do artigo.
