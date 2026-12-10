"""Gera notebooks/etapa3_resultados.ipynb a partir do notebook da Etapa 2 + seções novas."""
import sys
from pathlib import Path

import nbformat as nbf

RAIZ = Path(sys.argv[1])
nb2 = nbf.read(RAIZ / "notebooks" / "etapa2_eda_modelagem.ipynb", 4)

md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())

# ---- reaproveita a Etapa 2 até a importância do RF (antes da avaliação)
corte = next(i for i, c in enumerate(nb2.cells)
             if c.cell_type == "markdown" and c.source.lstrip().startswith("## 5. Avaliação"))
C = []
for c in nb2.cells[:corte]:
    c = nbf.from_dict(c)
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
        c.source = c.source.replace("import coleta, modelos, avaliacao",
                                    "import coleta, modelos, avaliacao, lstm\nimport torch\ntorch.set_num_threads(max(1, torch.get_num_threads()))")
        c.source = c.source.replace("# !pip install -q arch yfinance", "# !pip install -q arch yfinance torch")
    C.append(c)

C[0] = md(r"""
# Previsão de volatilidade do Ibovespa: GARCH, *random forest* e LSTM
## Etapa 3: resultados, robustez e variáveis exógenas

**Disciplina:** Introdução à Modelagem Econômica e Ciência de Dados (2026), Prof. Paulo C. Coimbra, PhD (FE/UFJF)
**Autor:** Bruno de Lima Navarro (matrícula 202505036)

**Pergunta:** modelos de *machine learning* conseguem prever a volatilidade diária do Ibovespa com maior precisão do que um GARCH(1,1)?

Este notebook reproduz a análise da Etapa 2 (seções 1 a 4) e acrescenta o que foi pedido na correção da Etapa 2:

1. **LSTM** nas mesmas condições do Quadro 2 (mesmo alvo, janela móvel de 2.500 pregões, reestimação mensal, hiperparâmetros na validação, teste 2020–2025);
2. **correção de Holm** para as comparações múltiplas;
3. **bootstrap estacionário em blocos** para o diferencial de perdas (caudas pesadas), e o *Model Confidence Set*;
4. **tabela de robustez à janela de estimação** (móvel de 1.000 e de 2.500 pregões e expansiva);
5. **GJR-GARCH(1,1)**, por causa do efeito alavancagem e do ARCH residual;
6. **variáveis exógenas** (VIX defasado, câmbio, Selic) para testar a H2.

**Como rodar:** `pip install -r requirements.txt` e *Run All*. As previsões ficam em `results/prev_*.csv` e são reaproveitadas; a primeira execução completa leva de 20 a 40 minutos (GARCH reestimado a cada pregão em três janelas e quatro ajustes mensais da LSTM).
""")

C.append(md(r"""
## 5. Novos modelos da Etapa 3

### 5.1 Função auxiliar de cache
Cada previsão fora da amostra é salva em `results/prev_<nome>.csv`. Se o arquivo existe, é lido em vez de recalculado.
"""))
C.append(code(r"""
def em_cache(nome, funcao):
    arq = RES / f"prev_{nome}.csv"
    if arq.exists():
        return pd.read_csv(arq, index_col=0, parse_dates=True).iloc[:, 0].rename(nome)
    print(f"Calculando {nome}...", flush=True)
    s = funcao().rename(nome)
    s.to_csv(arq)
    return s

prev = {"GARCH": prev_garch.rename("GARCH"), "RF": prev_rf.rename("RF")}
"""))

C.append(md(r"""
### 5.2 GJR-GARCH(1,1)
$$\sigma^2_t = \omega + (\alpha + \gamma\,\mathbb{1}[\varepsilon_{t-1}<0])\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}$$
O termo $\gamma$ deixa um choque negativo aumentar a variância mais que um positivo de mesmo tamanho (Glosten, Jagannathan e Runkle, 1993), o efeito alavancagem documentado na seção 3.4. Primeiro, a estimação no treino, comparada com o GARCH simétrico.
"""))
C.append(code(r"""
res_gjr = arch_model(base["ret"][:FIM_TREINO], mean="Constant", vol="GARCH", p=1, o=1, q=1).fit(disp="off")
z_gjr = res_gjr.std_resid.dropna()
p_, t_ = res_gjr.params, res_gjr.tvalues
pers_gjr = p_["alpha[1]"] + p_["gamma[1]"] / 2 + p_["beta[1]"]
tab_gjr = pd.DataFrame({
    "GARCH(1,1)": {**{k: f"{res_tr.params[k]:.4f} ({res_tr.tvalues[k]:.2f})" for k in res_tr.params.index},
                   "persistência": f"{res_tr.params['alpha[1]'] + res_tr.params['beta[1]']:.4f}",
                   "log-verossimilhança": f"{res_tr.loglikelihood:.1f}", "BIC": f"{res_tr.bic:.1f}",
                   "Ljung-Box z² (10) p-valor": f"{acorr_ljungbox(z_tr**2, lags=[10])['lb_pvalue'].iloc[0]:.3f}",
                   "ARCH-LM z (5) p-valor": f"{het_arch(z_tr, nlags=5)[1]:.3f}"},
    "GJR-GARCH(1,1)": {**{k: f"{p_[k]:.4f} ({t_[k]:.2f})" for k in p_.index},
                       "persistência": f"{pers_gjr:.4f}",
                       "log-verossimilhança": f"{res_gjr.loglikelihood:.1f}", "BIC": f"{res_gjr.bic:.1f}",
                       "Ljung-Box z² (10) p-valor": f"{acorr_ljungbox(z_gjr**2, lags=[10])['lb_pvalue'].iloc[0]:.3f}",
                       "ARCH-LM z (5) p-valor": f"{het_arch(z_gjr, nlags=5)[1]:.3f}"},
}).fillna("—")
lr = 2 * (res_gjr.loglikelihood - res_tr.loglikelihood)
print(f"Teste de razão de verossimilhança, H0: γ = 0: LR = {lr:.1f}, p-valor = {stats.chi2.sf(lr, 1):.2e}")
tab_gjr.to_csv(RES / "e3_tab_gjr_treino.csv")
tab_gjr
"""))
C.append(code(r"""
prev["GJR"] = em_cache("GJR", lambda: modelos.prever_garch_rolling(
    base["ret"], INICIO_TESTE, FIM_TESTE, assimetrico=True)[0])
print(f"{len(prev['GJR'])} previsões do GJR-GARCH")
"""))

C.append(md(r"""
### HAR linear: mesma informação do RF, forma funcional linear
Prometido no relatório da Etapa 2 como referência intermediária entre o GARCH e o ML. O HAR (Corsi, 2009) prevê $h_{t+1} = b_0 + b_1 r^2_t + b_2\,rv5_t + b_3\,rv22_t$. As três variáveis estão entre as do *random forest*, e o HAR segue as mesmas condições do RF (janela de 2.500 pregões, reestimação no início de cada mês). Só a forma funcional muda: linear, e portanto capaz de extrapolar. Os coeficientes são estimados por quase-máxima verossimilhança gaussiana (minimizando a QLIKE, o mesmo critério do GARCH e da LSTM) e restritos a valores não negativos, como no GARCH. A versão por MQO em níveis é instável: a reestimação de abril de 2020 produz previsões perto de zero logo depois do choque.
"""))
C.append(code(r"""
prev["HAR"] = em_cache("HAR", lambda: modelos.prever_har_teste(X, y)[0])
_, coef_har = modelos.prever_har_teste(X, y)
coef_har.to_csv(RES / "e3_har_coeficientes.csv")
har_mqo, _ = modelos.prever_har_teste(X, y, metodo="mqo")
y_tmp = y.loc[prev["HAR"].index]
print(f"HAR (QML): {len(prev['HAR'])} previsões; QLIKE {avaliacao.qlike(y_tmp, prev['HAR']):.4f}; "
      f"máximo em mar/2020 {prev['HAR'].loc['2020-03'].max():.1f} %²")
print(f"HAR (MQO, só para comparação): QLIKE {avaliacao.qlike(y_tmp, har_mqo):.4f}; MSE {avaliacao.mse(y_tmp, har_mqo):.2f}")
coef_har.describe().round(3)
"""))

C.append(md(r"""
### 5.3 LSTM
Rede recorrente com uma camada LSTM e uma saída linear (`src/lstm.py`). Na origem $t$, a entrada é a sequência dos últimos 22 pregões de $r_t$ e $\ln(r^2_t + 0{,}01)$, padronizados com a média e o desvio da janela de treino: a mesma informação do GARCH e do RF. A saída é $\ln \hat h_{t+1|t}$, de modo que a previsão é sempre positiva, e a rede é treinada minimizando a **QLIKE**, a mesma perda da avaliação. A parada antecipada usa os últimos 10% da janela, em ordem cronológica.

**Mesmas condições do Quadro 2:** janela móvel de 2.500 pregões, reestimação no início de cada mês (partindo dos pesos do mês anterior, só para reduzir o custo), hiperparâmetros (tamanho da camada oculta e taxa de aprendizado) escolhidos pela QLIKE na validação 2017–2019 e teste 2020–2025.
"""))
C.append(code(r"""
F_uni = lstm.features_lstm(base, exogenas=False)
arq_hp = RES / "e3_lstm_hiperparametros.csv"
if arq_hp.exists():
    grade_lstm = pd.read_csv(arq_hp)
else:
    _, grade_lstm = lstm.ajustar_lstm_validacao(F_uni, y, avaliacao.qlike, FIM_TREINO,
                                                INICIO_VALID, FIM_VALID, JANELA)
    grade_lstm.to_csv(arq_hp, index=False)
hp_lstm = {"oculto": int(grade_lstm.loc[0, "oculto"]), "lr": float(grade_lstm.loc[0, "lr"])}
print("Hiperparâmetros escolhidos:", hp_lstm)
grade_lstm
"""))
C.append(code(r"""
prev["LSTM"] = em_cache("LSTM", lambda: lstm.prever_lstm_teste(
    F_uni, y, hp_lstm, INICIO_TESTE, FIM_TESTE, JANELA))
print(f"{len(prev['LSTM'])} previsões da LSTM; mínimo {prev['LSTM'].min():.3f}, máximo {prev['LSTM'].max():.2f}")
"""))

C.append(md(r"""
## 6. Avaliação fora da amostra (2020–2025)

**Comparações múltiplas.** Cada modelo é comparado com o GARCH(1,1), o *benchmark*. Para cada perda há quatro comparações (GJR, HAR, RF e LSTM contra GARCH), e a **correção de Holm** (1979) ajusta os p-valores dessa família para controlar a probabilidade de qualquer falso positivo.

**Caudas pesadas.** O diferencial de perdas tem caudas muito pesadas (dias como março de 2020 dominam o MSE). Por isso, além do DM com variância HAC, cada comparação é testada por **bootstrap estacionário em blocos** (Politis e Romano, 1994), com tamanho médio de bloco escolhido pelo método de Politis e White (2004). O bootstrap preserva a dependência temporal e não supõe normalidade.

**Model Confidence Set.** Como verificação conjunta, o MCS de Hansen, Lunde e Nason (2011) identifica o conjunto de modelos que não pode ser distinguido do melhor a 90% de confiança, sem escolher um *benchmark*.
"""))
C.append(code(r"""
y_te = y.loc[INICIO_TESTE:FIM_TESTE].dropna()
principais = {k: prev[k] for k in ["GARCH", "GJR", "HAR", "RF", "LSTM"]}
met3 = avaliacao.tabela_metricas(y_te, principais)
met3.to_csv(RES / "e3_tab_metricas.csv")
comp3 = avaliacao.tabela_comparacoes(y_te, principais, "GARCH")
comp3.to_csv(RES / "e3_tab_comparacoes.csv")
display(met3)
display(comp3.round(4))
"""))
C.append(code(r"""
mcs = {p: avaliacao.model_confidence_set(y_te, principais, perda=p) for p in ["QLIKE", "MSE"]}
for p, t in mcs.items():
    t.to_csv(RES / f"e3_tab_mcs_{p}.csv")
    print(f"\nMCS (90%) com perda {p}:")
    display(t)
"""))

C.append(md(r"""
### 6.1 Regimes de instabilidade definidos *ex ante*
Mesma regra da Etapa 2: alta instabilidade quando a variância média dos últimos 22 pregões, conhecida em $t$, supera o percentil 80 dessa medida no treino.
"""))
C.append(code(r"""
regime = modelos.regime_ex_ante(base)
reg_te = regime.loc[y_te.index]
linhas = []
for nome_reg in ["alta", "baixa"]:
    idx = reg_te.index[reg_te == nome_reg]
    yy = y_te.loc[idx]
    sub = {k: v.loc[idx] for k, v in principais.items()}
    comp = avaliacao.tabela_comparacoes(yy, sub, "GARCH", reps=1000)
    for p in ["MSE", "QLIKE"]:
        f = avaliacao.mse if p == "MSE" else avaliacao.qlike
        for k in principais:
            linha = {"regime": nome_reg, "dias": len(idx), "perda": p, "modelo": k, "perda_media": f(yy, sub[k])}
            if k != "GARCH":
                linha.update(comp.loc[(p, k), ["p_bootstrap", "p_bootstrap_Holm"]].to_dict())
            linhas.append(linha)
tab_reg3 = pd.DataFrame(linhas)
tab_reg3.to_csv(RES / "e3_tab_regimes.csv", index=False)
tab_reg3.pivot_table(index=["regime", "perda"], columns="modelo", values="perda_media")[["GARCH", "GJR", "HAR", "RF", "LSTM"]]
"""))
C.append(code(r"""
display(tab_reg3.dropna().set_index(["regime", "perda", "modelo"])[["p_bootstrap", "p_bootstrap_Holm"]].round(3))
"""))
C.append(code(r"""
COR.update({"GJR": "#4a90c2", "LSTM": "#7030a0", "HAR": "#2e8b57"})
fig, ax = plt.subplots(2, 1, figsize=(11, 7))
for a, (ini, fim, tit, logy) in zip(ax, [("2020-02-01", "2020-07-31", "fev.–jul. 2020", False),
                                         ("2021-01-01", "2025-12-31", "2021–2025 (escala log)", True)]):
    yy = y.loc[ini:fim]
    alta = (regime.loc[ini:fim] == "alta")
    a.fill_between(alta.index, 0, 1, where=alta.values, transform=a.get_xaxis_transform(),
                   color="#c55a11", alpha=0.08, lw=0, label="alta instabilidade (ex ante)")
    a.scatter(yy.index, yy.clip(lower=1e-3), s=4, color=COR["proxy"], label=r"proxy $r^2_{t+1}$")
    for k in ["GARCH", "GJR", "HAR", "RF", "LSTM"]:
        a.plot(principais[k].loc[ini:fim], color=COR[k], lw=1.1 if k in ("GARCH", "LSTM") else 0.9, label=k)
    if logy:
        a.set_yscale("log"); a.set_ylim(1e-3, 100)
    a.set_title(tit, loc="left"); a.set_ylabel("variância diária (%²)")
ax[0].legend(fontsize=8, ncol=3, loc="upper right")
salvar(fig, "e3_fig_previsoes")
"""))

C.append(md(r"""
## 7. Robustez à janela de estimação

A comparação principal usa a janela móvel de 2.500 pregões para todos os modelos (Quadro 2). Aqui, GARCH, HAR, RF e LSTM são reestimados também com janela móvel de **1.000 pregões** (~4 anos) e com **janela expansiva** (todos os dados desde 2005, que incluem a crise de 2008), mantendo os hiperparâmetros escolhidos na validação e a mesma frequência de reestimação de cada modelo.
"""))
C.append(code(r"""
janelas = {"móvel 1.000": 1000, "móvel 2.500": JANELA, "expansiva": None}
sufixo = {1000: "_j1000", JANELA: "", None: "_jexp"}
for rot, jan in janelas.items():
    s = sufixo[jan]
    if s:
        prev["GARCH" + s] = em_cache("GARCH" + s, lambda jan=jan: modelos.prever_garch_rolling(
            base["ret"], INICIO_TESTE, FIM_TESTE, janela=jan)[0])
        prev["HAR" + s] = em_cache("HAR" + s, lambda jan=jan: modelos.prever_har_teste(X, y, janela=jan)[0])
        prev["RF" + s] = em_cache("RF" + s, lambda jan=jan: modelos.prever_rf_teste(
            X, y, FEATURES_UNIVARIADAS, melhor_rf, janela=jan)[0])
        prev["LSTM" + s] = em_cache("LSTM" + s, lambda jan=jan: lstm.prever_lstm_teste(
            F_uni, y, hp_lstm, INICIO_TESTE, FIM_TESTE, jan))

linhas = []
for rot, jan in janelas.items():
    s = sufixo[jan]
    for m in ["GARCH", "HAR", "RF", "LSTM"]:
        p = prev[m + s]
        linhas.append({"janela": rot, "modelo": m, "MSE": avaliacao.mse(y_te, p), "QLIKE": avaliacao.qlike(y_te, p)})
tab_jan = pd.DataFrame(linhas)
# p-valores (bootstrap, Holm) de RF e LSTM contra o GARCH da mesma janela
for rot, jan in janelas.items():
    s = sufixo[jan]
    comp = avaliacao.tabela_comparacoes(y_te, {"GARCH": prev["GARCH" + s], "HAR": prev["HAR" + s],
                                                "RF": prev["RF" + s], "LSTM": prev["LSTM" + s]}, "GARCH", reps=1000)
    for m in ["HAR", "RF", "LSTM"]:
        for p in ["MSE", "QLIKE"]:
            tab_jan.loc[(tab_jan.janela == rot) & (tab_jan.modelo == m), f"p_{p}_Holm"] = comp.loc[(p, m), "p_bootstrap_Holm"]
tab_jan.to_csv(RES / "e3_tab_janelas.csv", index=False)
tab_jan.pivot(index="modelo", columns="janela", values="QLIKE")[list(janelas)]
"""))
C.append(code(r"""
display(tab_jan.pivot(index="modelo", columns="janela", values="MSE")[list(janelas)])
display(tab_jan.round(4))
"""))

C.append(md(r"""
### 7.1 O teto das previsões do ML
Uma árvore prevê médias de valores do alvo vistos no treino, e a saída da LSTM depende de estados internos limitados (as ativações da LSTM ficam entre −1 e 1). Por isso, quanto mais extremo o choque em relação à janela de treino, mais o ML subestima. A tabela compara a maior previsão de cada modelo em março de 2020 com o maior r² observado na janela de treino disponível no início do mês.
"""))
C.append(code(r"""
r2_max_movel = base["ret2"].loc[:"2020-02-28"].iloc[-JANELA:].max()
r2_max_exp = base["ret2"].loc[:"2020-02-28"].max()
linhas = []
for m in ["GARCH", "GJR", "HAR", "RF", "LSTM"]:
    for rot, s in [("móvel 2.500", ""), ("expansiva", "_jexp")]:
        if m + s in prev:
            linhas.append({"modelo": m, "janela": rot, "previsão máxima em mar/2020": prev[m + s].loc["2020-03"].max()})
tab_teto = pd.DataFrame(linhas).pivot(index="modelo", columns="janela", values="previsão máxima em mar/2020")
tab_teto = tab_teto.loc[["GARCH", "GJR", "HAR", "RF", "LSTM"]]
tab_teto.to_csv(RES / "e3_tab_teto.csv")
print(f"Maior r² observado: janela móvel {r2_max_movel:.1f} %²; janela expansiva {r2_max_exp:.1f} %²; "
      f"máximo de r²(t+1) em mar/2020: {y.loc['2020-03'].max():.1f} %²")
tab_teto
"""))

C.append(md(r"""
### 7.2 Random forest treinado no log da variância
Prometido no relatório da Etapa 2. O RF passa a ser treinado em $z = \ln(r^2_{t+1} + 0{,}01)$, o que reduz o peso dos dias extremos no ajuste, e a previsão volta ao nível com a correção de viés de Duan (1983): $\hat h = e^{\hat z}\cdot\overline{e^{\hat u}} - 0{,}01$, com resíduos fora da sacola (OOB). Mesmas variáveis, janela, reestimação mensal e grade de hiperparâmetros do RF, escolhidos pela QLIKE na validação. Se o problema do RF fosse só a influência dos extremos no treino, o log deveria ajudar; se for a incapacidade de extrapolar, não deve.
"""))
C.append(code(r"""
arq_hp_rflog = RES / "e3_rflog_hiperparametros.csv"
if arq_hp_rflog.exists():
    grade_rflog = pd.read_csv(arq_hp_rflog)
else:
    _, grade_rflog = modelos.ajustar_rf_validacao(X, y, FEATURES_UNIVARIADAS, avaliacao.qlike, log=True)
    grade_rflog.to_csv(arq_hp_rflog, index=False)
hp_rflog = grade_rflog.iloc[0][list(modelos.GRADE_RF)].to_dict()
hp_rflog["max_depth"] = None if pd.isna(hp_rflog["max_depth"]) else int(hp_rflog["max_depth"])
hp_rflog["min_samples_leaf"] = int(hp_rflog["min_samples_leaf"])
print("RF-log:", hp_rflog)
prev["RF-log"] = em_cache("RF-log", lambda: modelos.prever_rf_teste(X, y, FEATURES_UNIVARIADAS, hp_rflog, log=True)[0])
prev["RF-log_jexp"] = em_cache("RF-log_jexp", lambda: modelos.prever_rf_teste(
    X, y, FEATURES_UNIVARIADAS, hp_rflog, janela=None, log=True)[0])

linhas = []
for nome, chave in [("GARCH", "GARCH"), ("RF (nível)", "RF"), ("RF (log)", "RF-log"),
                    ("RF (nível), expansiva", "RF_jexp"), ("RF (log), expansiva", "RF-log_jexp")]:
    p_ = prev[chave]
    mz = avaliacao.mincer_zarnowitz(y_te, p_)
    linhas.append({"modelo": nome, "MSE": avaliacao.mse(y_te, p_), "QLIKE": avaliacao.qlike(y_te, p_),
                   "MZ_b": mz["b"], "MZ_R2": mz["R2"], "max_mar2020": p_.loc["2020-03"].max()})
tab_rflog = pd.DataFrame(linhas).set_index("modelo")
# RF (log) contra RF (nível), mesma janela: bootstrap em blocos
for jan_s, nome in [("", "RF (log)"), ("_jexp", "RF (log), expansiva")]:
    for p, fp in [("MSE", avaliacao.perdas_mse), ("QLIKE", avaliacao.perdas_qlike)]:
        bs = avaliacao.bootstrap_dm(fp(y_te, prev["RF-log" + jan_s]), fp(y_te, prev["RF" + jan_s]))
        tab_rflog.loc[nome, f"p_{p}_vs_RF"] = bs["p_valor"]
tab_rflog.to_csv(RES / "e3_tab_rflog.csv")
tab_rflog.round(4)
"""))

C.append(md(r"""
## 8. Variáveis exógenas (H2)

Só agora, depois de avaliados os modelos univariados, entram VIX, câmbio e Selic. O **VIX é defasado em um dia** ($\ln VIX_{t-1}$ e sua variação), porque o pregão americano fecha depois do brasileiro; câmbio (PTAX) e Selic são conhecidos no fechamento de $t$. A H2 compara cada modelo de ML com e sem exógenas, nas mesmas condições (janela de 2.500 pregões, reestimação mensal, hiperparâmetros na validação). O GARCH fica de fora desta comparação porque a H2, como formulada na Etapa 1, é sobre os modelos de ML.
"""))
C.append(code(r"""
feats_exog = FEATURES_UNIVARIADAS + modelos.FEATURES_EXOG
arq_hp_rf = RES / "e3_rf_exog_hiperparametros.csv"
if arq_hp_rf.exists():
    grade_rf_exog = pd.read_csv(arq_hp_rf)
else:
    _, grade_rf_exog = modelos.ajustar_rf_validacao(X, y, feats_exog, avaliacao.qlike)
    grade_rf_exog.to_csv(arq_hp_rf, index=False)
hp_rf_exog = grade_rf_exog.iloc[0][list(modelos.GRADE_RF)].to_dict()
hp_rf_exog["max_depth"] = None if pd.isna(hp_rf_exog["max_depth"]) else int(hp_rf_exog["max_depth"])
hp_rf_exog["min_samples_leaf"] = int(hp_rf_exog["min_samples_leaf"])
print("RF-exog:", hp_rf_exog)
prev["RF-exog"] = em_cache("RF-exog", lambda: modelos.prever_rf_teste(X, y, feats_exog, hp_rf_exog)[0])

F_exog = lstm.features_lstm(base, exogenas=True)
arq_hp_l = RES / "e3_lstm_exog_hiperparametros.csv"
if arq_hp_l.exists():
    grade_lstm_exog = pd.read_csv(arq_hp_l)
else:
    _, grade_lstm_exog = lstm.ajustar_lstm_validacao(F_exog, y, avaliacao.qlike, FIM_TREINO,
                                                     INICIO_VALID, FIM_VALID, JANELA)
    grade_lstm_exog.to_csv(arq_hp_l, index=False)
hp_lstm_exog = {"oculto": int(grade_lstm_exog.loc[0, "oculto"]), "lr": float(grade_lstm_exog.loc[0, "lr"])}
print("LSTM-exog:", hp_lstm_exog)
prev["LSTM-exog"] = em_cache("LSTM-exog", lambda: lstm.prever_lstm_teste(
    F_exog, y, hp_lstm_exog, INICIO_TESTE, FIM_TESTE, JANELA))
"""))
C.append(code(r"""
linhas = []
pares = [("RF", "RF-exog"), ("LSTM", "LSTM-exog")]
for uni, exo in pares:
    for p in ["MSE", "QLIKE"]:
        f, fp = (avaliacao.mse, avaliacao.perdas_mse) if p == "MSE" else (avaliacao.qlike, avaliacao.perdas_qlike)
        dm = avaliacao.diebold_mariano(fp(y_te, prev[exo]), fp(y_te, prev[uni]))
        bs = avaliacao.bootstrap_dm(fp(y_te, prev[exo]), fp(y_te, prev[uni]))
        linhas.append({"modelo": uni, "perda": p, "sem exógenas": f(y_te, prev[uni]),
                       "com exógenas": f(y_te, prev[exo]), "diferença": f(y_te, prev[exo]) - f(y_te, prev[uni]),
                       "p_DM": dm["p_valor"], "p_bootstrap": bs["p_valor"]})
tab_h2 = pd.DataFrame(linhas)
for col in ["p_DM", "p_bootstrap"]:
    tab_h2[col + "_Holm"] = tab_h2.groupby("perda")[col].transform(avaliacao.holm)
tab_h2.to_csv(RES / "e3_tab_h2.csv", index=False)
mz_exog = avaliacao.tabela_metricas(y_te, {k: prev[k] for k in ["RF", "RF-exog", "LSTM", "LSTM-exog", "GARCH"]})
mz_exog.to_csv(RES / "e3_tab_metricas_exog.csv")
display(tab_h2.round(4))
display(mz_exog)
"""))
C.append(code(r"""
# Importância por permutação na validação (2017–2019), RF-exog treinado até 2016
from sklearn.inspection import permutation_importance
Xtr_e, ytr_e = modelos._janela_treino(X[feats_exog], y, pd.Timestamp(FIM_TREINO) + pd.Timedelta(days=1))
rf_e = modelos._rf(hp_rf_exog).fit(Xtr_e, ytr_e)
Xva_e, yva_e = X.loc[INICIO_VALID:FIM_VALID, feats_exog], y.loc[INICIO_VALID:FIM_VALID]
pi = permutation_importance(rf_e, Xva_e, yva_e, n_repeats=20, random_state=42, scoring="neg_mean_squared_error")
imp_perm = pd.Series(pi.importances_mean, index=feats_exog).sort_values()
imp_perm.to_csv(RES / "e3_importancia_permutacao.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(imp_perm.index, imp_perm.values,
        color=["#548235" if c in modelos.FEATURES_EXOG else "#c55a11" for c in imp_perm.index])
ax.set_xlabel("aumento do MSE na validação ao permutar a variável")
salvar(fig, "e3_fig_importancia_permutacao")
"""))
C.append(md(r"""
## 9. Modelo híbrido GARCH + random forest

A Discussão recomenda usar o ML sobre a estrutura econométrica, e não no lugar dela, como em Kim e Won (2018). O híbrido testa essa recomendação: o RF prevê a razão $u = r^2_{t+1}/h^{GARCH}_{t+1|t}$, isto é, o erro proporcional do GARCH, e a previsão final é $\hat h = h^{GARCH}\cdot\hat u$. O GARCH dá o nível e a capacidade de extrapolar; o RF só corrige. O RF usa as mesmas variáveis do RF original mais $\ln h^{GARCH}$, a mesma grade de hiperparâmetros (escolhidos pela QLIKE na validação), a janela de 2.500 pregões e a reestimação mensal. Para o GARCH do híbrido, os parâmetros também são reestimados no início do mês e mantidos fixos durante o mês; por isso o híbrido é comparado também com esse **GARCH mensal**, para separar o efeito da correção do efeito da frequência de reestimação.
"""))
C.append(code(r"""
arq_hp_hib = RES / "e3_hibrido_hiperparametros.csv"
if arq_hp_hib.exists():
    grade_hib = pd.read_csv(arq_hp_hib)
else:
    _, grade_hib = modelos.ajustar_hibrido_validacao(base["ret"], X, y, avaliacao.qlike)
    grade_hib.to_csv(arq_hp_hib, index=False)
hp_hib = grade_hib.iloc[0][list(modelos.GRADE_RF)].to_dict()
hp_hib["max_depth"] = None if pd.isna(hp_hib["max_depth"]) else int(hp_hib["max_depth"])
hp_hib["min_samples_leaf"] = int(hp_hib["min_samples_leaf"])
print("Híbrido:", hp_hib)
if (RES / "prev_Hibrido.csv").exists() and (RES / "prev_GARCH-mensal.csv").exists():
    prev["Hibrido"] = em_cache("Hibrido", None)
    prev["GARCH-mensal"] = em_cache("GARCH-mensal", None)
else:
    _hib, _gm = modelos.prever_hibrido_teste(base["ret"], X, y, hp_hib)
    prev["Hibrido"] = em_cache("Hibrido", lambda: _hib)
    prev["GARCH-mensal"] = em_cache("GARCH-mensal", lambda: _gm)

comparados = {"GARCH": prev["GARCH"], "GARCH-mensal": prev["GARCH-mensal"], "Hibrido": prev["Hibrido"],
              "RF": prev["RF"]}
tab_hib = avaliacao.tabela_metricas(y_te, comparados)
tab_hib["max_mar2020"] = [v.loc["2020-03"].max() for v in comparados.values()]
for ref in ["GARCH", "GARCH-mensal"]:
    for p, fp in [("MSE", avaliacao.perdas_mse), ("QLIKE", avaliacao.perdas_qlike)]:
        bs = avaliacao.bootstrap_dm(fp(y_te, prev["Hibrido"]), fp(y_te, prev[ref]))
        tab_hib.loc["Hibrido", f"p_{p}_vs_{ref}"] = bs["p_valor"]
# por regime (QLIKE)
for nome_reg in ["alta", "baixa"]:
    idx = reg_te.index[reg_te == nome_reg]
    for k, v in comparados.items():
        tab_hib.loc[k, f"QLIKE_{nome_reg}"] = avaliacao.qlike(y_te.loc[idx], v.loc[idx])
tab_hib.to_csv(RES / "e3_tab_hibrido.csv")
tab_hib.round(4)
"""))

C.append(md(r"""
## 10. Valor econômico: backtest do Value-at-Risk

As perdas MSE e QLIKE medem a qualidade estatística da previsão; o VaR mede a consequência para a gestão de risco. Para cada modelo, o VaR de um dia ao nível $\alpha$ é $VaR_t = -\Phi^{-1}(\alpha)\sqrt{\hat h_{t+1|t}}$, com média zero e quantil normal: a mesma regra para todos, de modo que só a previsão da variância muda. Há violação quando $r_{t+1} < -VaR_t$. Testes: Kupiec (1995), se a taxa de violações é igual a $\alpha$; Christoffersen (1998), se as violações são independentes no tempo e, conjuntamente, a cobertura condicional. A perda quantílica (*tick loss*) ordena os modelos pela qualidade do quantil, e cada modelo é comparado com o GARCH por bootstrap em blocos, com Holm.
"""))
C.append(code(r"""
ret_seg = base["ret"].shift(-1).loc[y_te.index]
modelos_var = {k: prev[k] for k in ["GARCH", "GJR", "HAR", "RF", "LSTM", "Hibrido"]}
tab_var = avaliacao.tabela_var(ret_seg, modelos_var)
for alfa in [0.01, 0.05]:
    pv = {}
    for k in modelos_var:
        if k == "GARCH":
            continue
        pv[k] = avaliacao.bootstrap_dm(avaliacao.perdas_quantilicas(ret_seg, modelos_var[k], alfa),
                                       avaliacao.perdas_quantilicas(ret_seg, modelos_var["GARCH"], alfa))["p_valor"]
    pv = pd.Series(pv)
    ph = avaliacao.holm(pv)
    for k in pv.index:
        tab_var.loc[(alfa, k), "p_tick_vs_GARCH_Holm"] = ph[k]
    # violações no choque de fevereiro a abril de 2020
    for k, h in modelos_var.items():
        q = stats.norm.ppf(alfa) * np.sqrt(h.loc["2020-02-15":"2020-04-30"])
        tab_var.loc[(alfa, k), "violacoes_crise2020"] = int((ret_seg.loc[q.index] < q).sum())
tab_var.to_csv(RES / "e3_tab_var.csv")
tab_var[["violacoes", "taxa", "p_Kupiec", "p_ind", "p_cc", "perda_quantilica",
         "p_tick_vs_GARCH_Holm", "violacoes_crise2020"]].round(4)
"""))

C.append(md(r"""
## 9. Síntese

A interpretação completa está no artigo (`relatorio/`). As tabelas `results/e3_*.csv` alimentam o texto.
"""))

nb = nbf.v4.new_notebook()
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, RAIZ / "notebooks" / "etapa3_resultados.ipynb")
print("ok", len(C), "células")
