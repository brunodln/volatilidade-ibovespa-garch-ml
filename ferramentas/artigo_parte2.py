# ===================================================================== PARTE 2
# Resultados, discussão, conclusão, declaração de uso de IA e referências.

base_ = pd.read_csv(RAIZ / "data" / "processed" / "base.csv", index_col=0, parse_dates=True)
r2_ = base_["ret2"]
R2_MAX_MOVEL = r2_.loc[:"2020-02-28"].iloc[-2500:].max()
R2_MAX_EXP = r2_.loc[:"2020-02-28"].max()
R2_MAX_MAR20 = r2_.loc["2020-03"].max()
prev_ = {m: pd.read_csv(RES / f"prev_{m}.csv", index_col=0, parse_dates=True).iloc[:, 0]
         for m in ["GARCH", "GJR", "HAR", "RF", "LSTM", "GARCH_jexp", "HAR_jexp", "RF_jexp", "LSTM_jexp", "LSTM-exog"]}
TETO = {m: s.loc["2020-03"].max() for m, s in prev_.items()}
MAXIMO = {m: s.max() for m, s in prev_.items()}
SELIC_MIN_ATE19 = base_["selic"].loc[:"2019"].min()
SELIC_MIN_TESTE = base_["selic"].loc["2020":].min()
hp_rf_ex = pd.read_csv(RES / "e3_rf_exog_hiperparametros.csv").iloc[0]
hp_l_ex = pd.read_csv(RES / "e3_lstm_exog_hiperparametros.csv").iloc[0]
rflog = pd.read_csv(RES / "e3_tab_rflog.csv", index_col=0)
hib = pd.read_csv(RES / "e3_tab_hibrido.csv", index_col=0)
hp_hib = pd.read_csv(RES / "e3_hibrido_hiperparametros.csv").iloc[0]
var = pd.read_csv(RES / "e3_tab_var.csv").set_index(["alfa", "modelo"])
hp_rflog = pd.read_csv(RES / "e3_rflog_hiperparametros.csv").iloc[0]
NOMES = {"Hibrido": "Híbrido GARCH + RF", "GARCH-mensal": "GARCH mensal", "GARCH": "GARCH(1,1)", "GJR": "GJR-GARCH(1,1)", "HAR": "HAR", "RF": "Random forest", "LSTM": "LSTM",
         "RF-exog": "RF com exógenas", "LSTM-exog": "LSTM com exógenas"}
cq = comp.xs("QLIKE")
cm = comp.xs("MSE")
num_tab = iter(range(2, 30))
num_fig = iter(range(3, 30))

# --------------------------------------------------------------- 5 resultados
titulo("5 Resultados")
titulo("5.1 Assimetria na amostra de treino", 2)
par(f"Antes da avaliação fora da amostra, os dois modelos econométricos foram estimados no treino "
    f"(2005–2016). O termo de assimetria do GJR-GARCH é positivo e significativo (γ = "
    f"{gjr.loc['gamma[1]', 'GJR-GARCH(1,1)'].replace('.', ',')}, com estatística t entre parênteses), e o "
    f"coeficiente α dos choques positivos cai para perto de zero: no Ibovespa, quase todo o efeito de um choque "
    f"sobre a variância vem dos dias de queda. O teste de razão de verossimilhança contra o GARCH(1,1) rejeita "
    f"a simetria com folga (LR = 53,7; p < 0,001), e o BIC também prefere o GJR. Os dois modelos têm "
    f"persistência próxima de 0,98, o que implica choques de volatilidade com meia-vida de cerca de 30 pregões. Os "
    f"resíduos padronizados ao quadrado ainda mostram alguma autocorrelação, menor no GJR.")
legenda(f"Tabela {next(num_tab)} — GARCH(1,1) e GJR-GARCH(1,1) estimados no treino (2005–2016)")
tg = gjr.copy()
tg = tg.loc[["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "persistência", "log-verossimilhança", "BIC",
             "Ljung-Box z² (10) p-valor", "ARCH-LM z (5) p-valor"]]
tg = tg.apply(lambda c: [str(v).replace(".", ",") for v in c])
tg.insert(0, "Parâmetro", ["μ", "ω", "α", "γ", "β", "persistência", "log-verossimilhança", "BIC",
                           "Ljung-Box z², 10 def. (p)", "ARCH-LM z, 5 def. (p)"])
tabela(tg.reset_index(drop=True), [5, 4.5, 4.5])
fonte("Nota: estatística t robusta entre parênteses. Persistência: α + β (GARCH) e α + γ/2 + β (GJR). "
      "Fonte: elaboração própria.")

titulo("5.2 Desempenho fora da amostra", 2)
n_teste = len(prev_["GARCH"].dropna())
par(f"A Tabela {(T := next(num_tab))} resume o desempenho no teste (2020–2025, {f(n_teste, 0)} previsões por "
    f"modelo). O GJR-GARCH tem as menores perdas nos dois critérios, seguido do GARCH(1,1). Os dois modelos de "
    f"ML ficam bem atrás: na QLIKE, o _random forest_ perde {f(100 * (met.loc['RF', 'QLIKE'] / met.loc['GARCH', 'QLIKE'] - 1), 1)}% "
    f"para o GARCH e a LSTM {f(100 * (met.loc['LSTM', 'QLIKE'] / met.loc['GARCH', 'QLIKE'] - 1), 1)}%; no MSE, "
    f"a perda é cerca de {f(100 * (met.loc['RF', 'MSE'] / met.loc['GARCH', 'MSE'] - 1), 0)}% maior para "
    f"ambos. A regressão de Mincer-Zarnowitz mostra a origem da diferença. Os modelos econométricos explicam "
    f"perto de {f(100 * met.loc['GARCH', 'MZ_R2'], 0)}% da variação de r², um valor alto para uma proxy tão "
    f"ruidosa, e o GJR é quase perfeitamente calibrado (b = {f(met.loc['GJR', 'MZ_b'], 2)}). O RF e a LSTM "
    f"explicam entre 3% e 6% e têm b bem acima de 1 (b = {f(met.loc['RF', 'MZ_b'], 2)} e "
    f"{f(met.loc['LSTM', 'MZ_b'], 2)}): suas previsões variam pouco, e quando a volatilidade sobe elas sobem "
    f"menos do que deveriam. O HAR, que usa um subconjunto das mesmas variáveis do RF, fica muito perto do "
    f"GARCH (QLIKE de {f(met.loc['HAR', 'QLIKE'], 4)}; R² de Mincer-Zarnowitz de "
    f"{f(100 * met.loc['HAR', 'MZ_R2'], 0)}%).")
legenda(f"Tabela {T} — Desempenho fora da amostra, 2020–2025")
tm = pd.DataFrame({"Modelo": [NOMES[m] for m in met.index],
                   "MSE": [f(v, 2) for v in met["MSE"]],
                   "QLIKE": [f(v, 4) for v in met["QLIKE"]],
                   "MZ a": [f(v, 2) for v in met["MZ_a"]],
                   "MZ b": [f(v, 2) for v in met["MZ_b"]],
                   "MZ R²": [f(v, 3) for v in met["MZ_R2"]]})
tabela(tm, [3.8, 2.4, 2.4, 2.2, 2.2, 2.2])
fonte("Nota: MSE em (%²)²; QLIKE = ln ĥ + r²/ĥ. MZ: regressão r²_{t+1} = a + b·ĥ, com erros-padrão HAC. "
      "Fonte: elaboração própria.")
par(f"A Figura {(F := next(num_fig))} mostra o padrão. No choque de março de 2020, o GARCH e o GJR elevam a previsão "
    f"para {f(TETO['GARCH'], 0)} %² e {f(TETO['GJR'], 0)} %², e o HAR para {f(TETO['HAR'], 0)} %², enquanto o RF não passa de "
    f"{f(TETO['RF'], 1)} %² e a LSTM de {f(TETO['LSTM'], 1)} %². No resto do período, mais calmo, todas as "
    f"previsões ficam próximas, e a LSTM oscila mais de um dia para o outro.")
legenda(f"Figura {F} — Previsões da variância do dia seguinte no teste, 2020–2025")
figura("e3_fig_previsoes.png", 15.5)
fonte()

titulo("5.3 Testes de igual acurácia", 2)
par(f"A Tabela {(T := next(num_tab))} compara cada modelo com o GARCH(1,1). Uma diferença média positiva indica perda "
    f"maior que a do GARCH. O HAR perde pouco e sem significância (p do bootstrap = {f(cq.loc['HAR', 'p_bootstrap'], 3)} na QLIKE). O ganho do GJR não é significativo em nenhum critério (p ≥ "
    f"{f(min(cq.loc['GJR', 'p_DM'], cm.loc['GJR', 'p_DM']), 2)}). A pior previsão da LSTM na QLIKE é "
    f"significativa a 5% pelo DM isolado (p = {f(cq.loc['LSTM', 'p_DM'], 3)}), mas fica no limite pelo "
    f"bootstrap em blocos (p = {f(cq.loc['LSTM', 'p_bootstrap'], 3)}) e deixa de ser significativa depois da "
    f"correção de Holm (p = {f(cq.loc['LSTM', 'p_DM_Holm'], 3)} pelo DM e "
    f"{f(cq.loc['LSTM', 'p_bootstrap_Holm'], 3)} pelo bootstrap). No MSE, nenhuma diferença é significativa: os "
    f"poucos dias extremos dominam o diferencial de perdas e inflam sua variância. Os tamanhos médios de bloco "
    f"escolhidos pelo método de Politis e White (2004) vão de {f(comp['bloco_medio'].min(), 0)} a "
    f"{f(comp['bloco_medio'].max(), 0)} pregões, o que confirma a forte dependência temporal do diferencial.")
legenda(f"Tabela {T} — Comparação com o GARCH(1,1): Diebold-Mariano, bootstrap em blocos e Holm")
tc = comp.reset_index()
tc = pd.DataFrame({"Perda": tc["perda"], "Modelo": [NOMES[m] for m in tc["modelo"]],
                   "Dif. média": [f(v, 3, sinal=True) for v in tc["dif_media"]],
                   "DM": [f(v, 2) for v in tc["DM"]],
                   "p DM": [p(v) for v in tc["p_DM"]], "p DM Holm": [p(v) for v in tc["p_DM_Holm"]],
                   "p boot.": [p(v) for v in tc["p_bootstrap"]],
                   "p boot. Holm": [p(v) for v in tc["p_bootstrap_Holm"]],
                   "Bloco": [f(v, 0) for v in tc["bloco_medio"]]})
tabela(tc, [1.5, 3.2, 1.9, 1.4, 1.5, 1.7, 1.5, 1.7, 1.3], tam=8)
fonte("Nota: diferença média = perda do modelo − perda do GARCH. DM com correção HLN e variância de Newey-West. "
      "Bootstrap estacionário com 2.000 réplicas; bloco = tamanho médio do bloco. Holm aplicado aos quatro testes "
      "de cada perda. Fonte: elaboração própria.")
par(f"O _Model Confidence Set_ (Tabela {(T := next(num_tab))}) leva à mesma conclusão sem fixar uma referência. Pela "
    f"QLIKE, o conjunto de melhores modelos a 90% contém o GJR, o GARCH, o HAR e o RF; a LSTM é excluída (p = "
    f"{f(mcs_q.loc['LSTM', 'p_MCS'], 3)}). Pelo MSE, os quatro modelos permanecem, outra vez pelo ruído dos "
    f"dias extremos. Em nenhum critério um modelo de ML fica à frente de um modelo econométrico ou do HAR.")
legenda(f"Tabela {T} — Model Confidence Set a 90% (p-valores do MCS)")
tmcs = pd.DataFrame({"Modelo": [NOMES[m] for m in mcs_q.index],
                     "QLIKE média": [f(v, 4) for v in mcs_q["perda_media"]],
                     "p MCS (QLIKE)": [f(v, 3) for v in mcs_q["p_MCS"]],
                     "No MCS (QLIKE)": ["sim" if v else "não" for v in mcs_q["no_MCS"]],
                     "p MCS (MSE)": [f(mcs_m.loc[m, "p_MCS"], 3) for m in mcs_q.index],
                     "No MCS (MSE)": ["sim" if mcs_m.loc[m, "no_MCS"] else "não" for m in mcs_q.index]})
tabela(tmcs, [3.6, 2.4, 2.4, 2.2, 2.2, 2.2])
fonte("Nota: estatística de amplitude (método R), bootstrap estacionário com 2.000 réplicas. Fonte: elaboração própria.")

titulo("5.4 Regimes de volatilidade (H3)", 2)
rq = reg[reg["perda"] == "QLIKE"].set_index(["regime", "modelo"])
rm = reg[reg["perda"] == "MSE"].set_index(["regime", "modelo"])
n_alta = int(reg.loc[reg["regime"] == "alta", "dias"].iloc[0])
n_baixa = int(reg.loc[reg["regime"] == "baixa", "dias"].iloc[0])
par(f"A Tabela {(T := next(num_tab))} separa os {f(n_alta, 0)} dias de alta instabilidade, classificados ex ante, dos "
    f"{f(n_baixa, 0)} dias de baixa. A H3 previa que o ML ganharia nos períodos de estresse, e ocorre o "
    f"contrário. Na alta instabilidade, a QLIKE do RF ({f(rq.loc[('alta', 'RF'), 'perda_media'], 2)}) e a da "
    f"LSTM ({f(rq.loc[('alta', 'LSTM'), 'perda_media'], 2)}) são quase o dobro da do GARCH "
    f"({f(rq.loc[('alta', 'GARCH'), 'perda_media'], 2)}), enquanto o HAR, linear, fica perto dele "
    f"({f(rq.loc[('alta', 'HAR'), 'perda_media'], 2)}). Com só {n_alta} dias e perdas muito dispersas, a "
    f"diferença não é significativa depois de Holm (p = {f(rq.loc[('alta', 'LSTM'), 'p_bootstrap_Holm'], 3)}), "
    f"mas a direção é clara. Na baixa instabilidade, as perdas ficam muito próximas, e a LSTM ainda perde de "
    f"forma significativa (p < 0,001 depois de Holm), e o RF fica perto do limite (p = "
    f"{f(rq.loc[('baixa', 'RF'), 'p_bootstrap_Holm'], 3)}). Em nenhum regime um modelo de ML supera o GARCH.")
legenda(f"Tabela {T} — Perda média por regime de volatilidade definido ex ante")
linhas_r = []
for rg, rot in [("alta", f"Alta ({n_alta} dias)"), ("baixa", f"Baixa ({f(n_baixa, 0)} dias)")]:
    for m in ["GARCH", "GJR", "RF", "LSTM"]:
        pq, pm = rq.loc[(rg, m)], rm.loc[(rg, m)]
        linhas_r.append([rot, NOMES[m], f(pm["perda_media"], 1), "—" if pd.isna(pm["p_bootstrap_Holm"]) else p(pm["p_bootstrap_Holm"]),
                         f(pq["perda_media"], 3), "—" if pd.isna(pq["p_bootstrap_Holm"]) else p(pq["p_bootstrap_Holm"])])
tabela(pd.DataFrame(linhas_r, columns=["Regime", "Modelo", "MSE", "p Holm (MSE)", "QLIKE", "p Holm (QLIKE)"]),
       [3.2, 3.6, 2.2, 2.3, 2.2, 2.3])
fonte("Nota: alta instabilidade quando a variância média dos 22 pregões anteriores supera o percentil 80 do "
      "treino (3,72 %²). p-valores do bootstrap em blocos contra o GARCH(1,1), com Holm dentro de cada regime e "
      "perda. Fonte: elaboração própria.")

titulo("5.5 Robustez à janela de estimação", 2)
jq = jan.set_index(["janela", "modelo"])
par(f"A Tabela {(T := next(num_tab))} repete a comparação com três janelas de estimação, aplicadas igualmente a todos "
    f"os modelos: móvel de 1.000 pregões (cerca de quatro anos), móvel de 2.500 (dez anos, a especificação "
    f"principal) e expansiva, que usa toda a história desde 2005. O GARCH e o HAR quase não mudam (QLIKE entre "
    f"{f(jan[jan['modelo'] == 'GARCH']['QLIKE'].min(), 3)} e {f(jan[jan['modelo'] == 'GARCH']['QLIKE'].max(), 3)} no "
    f"GARCH e entre {f(jan[jan['modelo'] == 'HAR']['QLIKE'].min(), 3)} e "
    f"{f(jan[jan['modelo'] == 'HAR']['QLIKE'].max(), 3)} no HAR). "
    f"O ML melhora muito com a janela expansiva: a QLIKE do RF cai de "
    f"{f(jq.loc[('móvel 2.500', 'RF'), 'QLIKE'], 3)} para {f(jq.loc[('expansiva', 'RF'), 'QLIKE'], 3)} e a da "
    f"LSTM de {f(jq.loc[('móvel 2.500', 'LSTM'), 'QLIKE'], 3)} para {f(jq.loc[('expansiva', 'LSTM'), 'QLIKE'], 3)}. "
    f"Ainda assim, nenhum modelo de ML supera o GARCH em nenhuma janela, e com a janela expansiva a desvantagem "
    f"da LSTM na QLIKE passa a ser significativa depois de Holm (p = "
    f"{f(jq.loc[('expansiva', 'LSTM'), 'p_QLIKE_Holm'], 3)}; para o RF, p = "
    f"{f(jq.loc[('expansiva', 'RF'), 'p_QLIKE_Holm'], 3)}), porque as previsões do ML "
    f"ficam mais próximas das do GARCH e o diferencial de perdas fica menos disperso. A conclusão principal não "
    f"depende, portanto, da janela escolhida.")
legenda(f"Tabela {T} — Desempenho por janela de estimação, teste 2020–2025")
tj = pd.DataFrame({"Janela": jan["janela"], "Modelo": [NOMES[m] for m in jan["modelo"]],
                   "MSE": [f(v, 2) for v in jan["MSE"]],
                   "p Holm (MSE)": ["—" if pd.isna(v) else p(v) for v in jan["p_MSE_Holm"]],
                   "QLIKE": [f(v, 4) for v in jan["QLIKE"]],
                   "p Holm (QLIKE)": ["—" if pd.isna(v) else p(v) for v in jan["p_QLIKE_Holm"]]})
tabela(tj, [2.8, 3.6, 2.2, 2.5, 2.2, 2.5])
fonte("Nota: p-valores do bootstrap em blocos contra o GARCH(1,1) da mesma janela, com Holm dentro de cada "
      "janela e perda. Fonte: elaboração própria.")

titulo("5.6 O teto das previsões do aprendizado de máquina", 2)
par(f"A Tabela {(T := next(num_tab))} mostra por que a janela importa para o ML e não para o GARCH. Ela compara a maior "
    f"previsão de cada modelo em março de 2020 com o maior r² que o modelo poderia ter visto no treino. Na "
    f"janela móvel de 2.500 pregões, que começa em 2010, o maior r² é {f(R2_MAX_MOVEL, 1)} %²; na janela "
    f"expansiva, que inclui a crise de 2008, é {f(R2_MAX_EXP, 1)} %². O maior r² realizado em março de 2020 foi "
    f"{f(R2_MAX_MAR20, 1)} %². O GARCH extrapola: sua previsão é uma função crescente do choque mais recente e "
    f"não depende de já ter visto um choque daquele tamanho. O HAR, linear, também extrapola (até {f(TETO['HAR'], 1)} %²). O RF e a LSTM ficam muito abaixo e só sobem quando "
    f"a janela passa a conter a crise de 2008: o RF de {f(TETO['RF'], 1)} para {f(TETO['RF_jexp'], 1)} %² e a "
    f"LSTM de {f(TETO['LSTM'], 1)} para {f(TETO['LSTM_jexp'], 1)} %².")
legenda(f"Tabela {T} — Maior previsão de cada modelo em março de 2020 (%²)")
tt = pd.DataFrame([[NOMES["GARCH"], f(TETO["GARCH"], 1), f(TETO["GARCH_jexp"], 1)],
                   [NOMES["GJR"], f(TETO["GJR"], 1), "—"],
                   [NOMES["HAR"], f(TETO["HAR"], 1), f(TETO["HAR_jexp"], 1)],
                   [NOMES["RF"], f(TETO["RF"], 1), f(TETO["RF_jexp"], 1)],
                   [NOMES["LSTM"], f(TETO["LSTM"], 1), f(TETO["LSTM_jexp"], 1)],
                   ["Maior r² no treino disponível", f(R2_MAX_MOVEL, 1), f(R2_MAX_EXP, 1)]],
                  columns=["Modelo", "Janela móvel 2.500", "Janela expansiva"])
tabela(tt, [5.5, 4, 4])
fonte(f"Nota: maior r²_{{t+1}} realizado em março de 2020: {f(R2_MAX_MAR20, 1)} %². O GJR não foi estimado com "
      f"janela expansiva. Fonte: elaboração própria.")

titulo("5.7 Random forest treinado no log da variância", 2)
_rl, _rn = rflog.loc["RF (log)"], rflog.loc["RF (nível)"]
_rle, _rne = rflog.loc["RF (log), expansiva"], rflog.loc["RF (nível), expansiva"]
par(f"Uma explicação alternativa para o fraco desempenho do RF seria a influência dos dias extremos no "
    f"treino: como o alvo r² tem caudas muito pesadas, poucas observações dominariam as médias das folhas. Se "
    f"fosse isso, treinar no log da variância deveria ajudar. A Tabela {(T := next(num_tab))} mostra o "
    f"contrário. Com os hiperparâmetros escolhidos de novo na validação (profundidade "
    f"{int(hp_rflog['max_depth'])} e folhas de {int(hp_rflog['min_samples_leaf'])} observações), o RF em log "
    f"piora na QLIKE ({f(_rl['QLIKE'], 4)}, contra {f(_rn['QLIKE'], 4)} do RF em nível; p = "
    f"{p(_rl['p_QLIKE_vs_RF'])} pelo bootstrap em blocos) e empata no MSE. A previsão máxima em março de 2020 "
    f"continua em {f(_rl['max_mar2020'], 1)} %², e o coeficiente b de Mincer-Zarnowitz sobe para "
    f"{f(_rl['MZ_b'], 2)}: as previsões ficam ainda mais comprimidas. Isso é esperado, porque a folha passa a "
    f"prever uma média geométrica, que é menor que a aritmética e cresce ainda menos com os extremos. O mesmo "
    f"ocorre com a janela expansiva (QLIKE de {f(_rle['QLIKE'], 4)} em log, contra {f(_rne['QLIKE'], 4)} em "
    f"nível). O resultado descarta a influência dos extremos como causa e reforça a incapacidade de extrapolar.")
legenda(f"Tabela {T} — Random forest treinado em nível e no log da variância, teste 2020–2025")
_ord = ["GARCH", "RF (nível)", "RF (log)", "RF (nível), expansiva", "RF (log), expansiva"]
_rot = ["GARCH(1,1)", "RF em nível", "RF em log", "RF em nível, janela expansiva", "RF em log, janela expansiva"]
tr = pd.DataFrame({"Modelo": _rot,
                   "MSE": [f(rflog.loc[k, "MSE"], 2) for k in _ord],
                   "QLIKE": [f(rflog.loc[k, "QLIKE"], 4) for k in _ord],
                   "MZ b": [f(rflog.loc[k, "MZ_b"], 2) for k in _ord],
                   "Máx. mar/2020": [f(rflog.loc[k, "max_mar2020"], 1) for k in _ord],
                   "p QLIKE vs. nível": ["—" if pd.isna(rflog.loc[k, "p_QLIKE_vs_RF"]) else p(rflog.loc[k, "p_QLIKE_vs_RF"]) for k in _ord]})
tabela(tr, [5.2, 2.0, 2.0, 1.8, 2.4, 2.6])
fonte("Nota: janela móvel de 2.500 pregões, salvo indicação. p-valor do bootstrap em blocos do RF em log contra "
      "o RF em nível da mesma janela. Previsão máxima em %². Fonte: elaboração própria.")

titulo("5.8 Variáveis exógenas (H2)", 2)
hq = h2.set_index(["modelo", "perda"])
par(f"A H2 previa que VIX, câmbio e Selic melhorariam as previsões do ML. A Tabela {(T := next(num_tab))} mostra o "
    f"contrário: as exógenas pioram os dois modelos nos dois critérios. Para o RF a piora é pequena (MSE de "
    f"{f(hq.loc[('RF', 'MSE'), 'sem exógenas'], 2)} para {f(hq.loc[('RF', 'MSE'), 'com exógenas'], 2)}), mas "
    f"significativa no MSE depois de Holm (p = {f(hq.loc[('RF', 'MSE'), 'p_bootstrap_Holm'], 3)}). Para a "
    f"LSTM ela é grande: o MSE sobe {f(100 * (hq.loc[('LSTM', 'MSE'), 'com exógenas'] / hq.loc[('LSTM', 'MSE'), 'sem exógenas'] - 1), 0)}% "
    f"(p = {f(hq.loc[('LSTM', 'MSE'), 'p_bootstrap_Holm'], 3)} depois de Holm), e a regressão de "
    f"Mincer-Zarnowitz fica sem poder explicativo (b = {f(mexog.loc['LSTM-exog', 'MZ_b'], 2)}; R² = "
    f"{f(mexog.loc['LSTM-exog', 'MZ_R2'], 4)}). Na QLIKE, a piora não é significativa depois de Holm "
    f"(p = {f(hq.loc[('RF', 'QLIKE'), 'p_bootstrap_Holm'], 3)} nos dois casos). Os hiperparâmetros foram "
    f"escolhidos de novo na validação: o RF com exógenas usa profundidade {int(hp_rf_ex['max_depth'])} e "
    f"folhas de {int(hp_rf_ex['min_samples_leaf'])} observações; a LSTM, {int(hp_l_ex['oculto'])} unidades e "
    f"taxa {f(hp_l_ex['lr'], 3)}.")
legenda(f"Tabela {T} — Efeito das variáveis exógenas nos modelos de ML, teste 2020–2025")
th = pd.DataFrame({"Modelo": [NOMES[m] for m in h2["modelo"]], "Perda": h2["perda"],
                   "Sem exógenas": [f(v, 2 if pp == "MSE" else 4) for v, pp in zip(h2["sem exógenas"], h2["perda"])],
                   "Com exógenas": [f(v, 2 if pp == "MSE" else 4) for v, pp in zip(h2["com exógenas"], h2["perda"])],
                   "p DM Holm": [p(v) for v in h2["p_DM_Holm"]],
                   "p boot. Holm": [p(v) for v in h2["p_bootstrap_Holm"]]})
tabela(th, [3.2, 1.6, 2.6, 2.6, 2.3, 2.3])
fonte("Nota: testes do modelo com exógenas contra o mesmo modelo sem exógenas; Holm sobre os dois modelos de "
      "cada perda. Fonte: elaboração própria.")
par(f"A importância por permutação do RF com exógenas, medida na validação (Figura {(F := next(num_fig))}), mostra "
    f"que o modelo passa a depender quase só do nível do VIX: permutá-lo aumenta o MSE em "
    f"{f(imp['log_vix_l1'], 3)}, enquanto as demais variáveis têm efeito pequeno ou negativo. O VIX carrega "
    f"informação genuína sobre o risco global, mas, para um modelo que não extrapola, trocar a história recente "
    f"do Ibovespa por um nível de outra série não resolve o problema do teto.")
legenda(f"Figura {F} — Importância por permutação do RF com exógenas (validação, 2017–2019)")
figura("e3_fig_importancia_permutacao.png", 12.5)
fonte("Nota: verde = variáveis exógenas; laranja = variáveis do Ibovespa. Fonte: elaboração própria.")

titulo("5.9 Modelo híbrido GARCH + random forest", 2)
_h, _gm = hib.loc["Hibrido"], hib.loc["GARCH-mensal"]
par(f"A Tabela {(T := next(num_tab))} avalia o híbrido. Ao usar o GARCH como base, o RF deixa de ter teto: a "
    f"previsão máxima em março de 2020 sobe de {f(hib.loc['RF', 'max_mar2020'], 1)} %² no RF sozinho para "
    f"{f(_h['max_mar2020'], 1)} %², e a QLIKE cai de {f(hib.loc['RF', 'QLIKE'], 4)} para {f(_h['QLIKE'], 4)}. "
    f"O híbrido, porém, não supera o GARCH: sua QLIKE fica um pouco acima da do GARCH reestimado a cada pregão "
    f"({f(hib.loc['GARCH', 'QLIKE'], 4)}) e da do GARCH reestimado no início do mês ({f(_gm['QLIKE'], 4)}), sem "
    f"diferença significativa (p = {f(_h['p_QLIKE_vs_GARCH'], 3)} e {f(_h['p_QLIKE_vs_GARCH-mensal'], 3)} pelo "
    f"bootstrap em blocos). Cerca de "
    f"{f(100 * (_gm['QLIKE'] - hib.loc['GARCH', 'QLIKE']) / (_h['QLIKE'] - hib.loc['GARCH', 'QLIKE']), 0)}% da "
    f"distância entre o híbrido e o GARCH diário se deve à reestimação mensal, e a correção do RF não reduz o "
    f"restante. A validação escolheu a correção mais regularizada da grade (folhas de "
    f"{int(hp_hib['min_samples_leaf'])} observações e profundidade {int(hp_hib['max_depth'])}), isto é, uma "
    f"correção quase constante: o RF não encontra, nas mesmas variáveis, informação que o GARCH não tenha usado.")
legenda(f"Tabela {T} — Híbrido GARCH + RF, teste 2020–2025")
_o = ["GARCH", "GARCH-mensal", "Hibrido", "RF"]
th2 = pd.DataFrame({"Modelo": ["GARCH(1,1), reestimação diária", "GARCH(1,1), reestimação mensal",
                               "Híbrido GARCH + RF", "Random forest"],
                    "MSE": [f(hib.loc[k, "MSE"], 2) for k in _o],
                    "QLIKE": [f(hib.loc[k, "QLIKE"], 4) for k in _o],
                    "QLIKE alta": [f(hib.loc[k, "QLIKE_alta"], 3) for k in _o],
                    "QLIKE baixa": [f(hib.loc[k, "QLIKE_baixa"], 4) for k in _o],
                    "MZ R²": [f(hib.loc[k, "MZ_R2"], 3) for k in _o],
                    "Máx. mar/2020": [f(hib.loc[k, "max_mar2020"], 1) for k in _o]})
tabela(th2, [5.0, 1.8, 1.8, 1.9, 1.9, 1.7, 2.1], tam=8)
fonte("Nota: QLIKE alta e baixa = perda média nos regimes de alta e baixa instabilidade definidos ex ante. "
      "Previsão máxima em %². Fonte: elaboração própria.")

titulo("5.10 Valor econômico: backtest do Value-at-Risk", 2)
_v1, _v5 = var.xs(0.01), var.xs(0.05)
par(f"A Tabela {(T := next(num_tab))} traduz as previsões em risco medido. No VaR de 1%, a frequência esperada "
    f"de violações em {f(_v1.loc['GARCH', 'T'], 0)} dias é de cerca de 15. O GARCH, o GJR, o HAR e o híbrido "
    f"ficam perto disso (18 a 19 violações) e passam nos testes de Kupiec e de Christoffersen. O RF tem "
    f"{int(_v1.loc['RF', 'violacoes'])} violações e é rejeitado pela cobertura incondicional (p = "
    f"{f(_v1.loc['RF', 'p_Kupiec'], 3)}) e pela condicional (p = {f(_v1.loc['RF', 'p_cc'], 3)}); a LSTM tem "
    f"{int(_v1.loc['LSTM', 'violacoes'])} violações, mais que o dobro do esperado, e é rejeitada em todos os "
    f"testes (p < 0,01), inclusive no de independência: suas violações vêm agrupadas. A concentração está no "
    f"choque: entre meados de fevereiro e abril de 2020, o RF e a LSTM têm {int(_v1.loc['RF', 'violacoes_crise2020'])} "
    f"e {int(_v1.loc['LSTM', 'violacoes_crise2020'])} violações do VaR de 1%, contra "
    f"{int(_v1.loc['GARCH', 'violacoes_crise2020'])} do GARCH. No VaR de 5%, menos exigente nas caudas, todos "
    f"os modelos passam. A perda quantílica ordena os modelos como a QLIKE, com o GJR à frente e o ML atrás, "
    f"mas as diferenças não são significativas depois de Holm, outra vez pelo peso de poucos dias extremos.")
legenda(f"Tabela {T} — Backtest do VaR de um dia, teste 2020–2025")
_lin = []
for a_, rot in [(0.01, "1%"), (0.05, "5%")]:
    for k in ["GARCH", "GJR", "HAR", "Hibrido", "RF", "LSTM"]:
        v = var.loc[(a_, k)]
        _lin.append([rot, NOMES[k], int(v["violacoes"]), f(100 * v["taxa"], 2), p(v["p_Kupiec"]), p(v["p_ind"]),
                     p(v["p_cc"]), int(v["violacoes_crise2020"]), f(v["perda_quantilica"], 4)])
tabela(pd.DataFrame(_lin, columns=["VaR", "Modelo", "Violações", "Taxa (%)", "p Kupiec", "p indep.", "p cob. cond.",
                                   "Viol. fev–abr/20", "Perda quant."]),
       [1.1, 3.4, 1.6, 1.5, 1.5, 1.5, 1.6, 1.8, 1.7], tam=8)
fonte(f"Nota: VaR normal com média zero, {f(_v1.loc['GARCH', 'T'], 0)} dias de teste. Kupiec: cobertura "
      f"incondicional; Christoffersen: independência e cobertura condicional. Violações entre 15/2 e 30/4/2020. "
      f"Fonte: elaboração própria.")

# --------------------------------------------------------------- 6 discussão
titulo("6 Discussão")
par("Os resultados sustentam a H1 e rejeitam a H2 e a H3. No horizonte de um dia, nenhum modelo de ML supera o "
    "GARCH(1,1), e o melhor modelo é o GJR-GARCH, ainda que sua vantagem sobre o GARCH simétrico não seja "
    "significativa fora da amostra. O resultado converge com a conclusão de Hansen e Lunde (2005) de que o "
    "GARCH(1,1) é difícil de superar, e de que a assimetria ajuda em ações, e com a revisão de Poon e Granger "
    "(2003), em que modelos simples e bem especificados costumam ficar entre os melhores.")
titulo("6.1 O mecanismo de falha: incapacidade de extrapolar", 2)
par("A seção 5.6 identifica o mecanismo. Um _random forest_ prevê a média dos valores do alvo observados no "
    "treino dentro de cada folha; por construção, sua previsão nunca ultrapassa o maior valor que viu "
    "(HASTIE; TIBSHIRANI; FRIEDMAN, 2009, cap. 9 e 15). Na prática o teto é bem menor que esse máximo, porque "
    "cada folha exige um número mínimo de observações e as árvores são promediadas. A LSTM tem uma limitação "
    "parecida, por outro caminho: seus estados internos passam por funções tangente hiperbólica e sigmoide "
    "(HOCHREITER; SCHMIDHUBER, 1997) e ficam presos entre −1 e 1, de modo que uma entrada muito maior que as do "
    "treino satura a rede em vez de produzir uma resposta proporcional. Xu et al. (2021) mostram, de forma geral, "
    "que redes neurais treinadas por gradiente aprendem bem dentro do suporte dos dados de treino e extrapolam "
    "mal fora dele. O GARCH, ao contrário, impõe uma forma funcional, σ²_{t+1} = ω + α·ε²_t + β·σ²_t, que é "
    "linear no choque e vale para qualquer tamanho de choque, já visto ou não.")
par(f"O HAR funciona como um experimento controlado desse mecanismo. Ele recebe três das variáveis do _random "
    f"forest_, segue a mesma janela e a mesma reestimação mensal, e difere apenas por ser linear. Com isso, sua "
    f"previsão em março de 2020 chega a {f(TETO['HAR'], 0)} %², contra {f(TETO['RF'], 1)} %² do RF, e sua QLIKE "
    f"({f(met.loc['HAR', 'QLIKE'], 3)}) fica a menos de 1% da do GARCH, enquanto a do RF fica "
    f"{f(100 * (met.loc['RF', 'QLIKE'] / met.loc['GARCH', 'QLIKE'] - 1), 0)}% acima. Como a informação é a "
    f"mesma, a diferença vem da forma funcional, e não da falta de dados ou de variáveis. Essa linha de "
    f"argumento é coerente com Corsi (2009), cujo HAR linear e parcimonioso se tornou referência difícil de "
    f"superar na previsão de volatilidade realizada.")
par("Esse mecanismo é estrutural, e por isso a evidência publicada de outros mercados ajuda a avaliá-lo. Primeiro, "
    "ele explica por que estudos que encontram ganhos do ML costumam combiná-lo com a estrutura econométrica. Kim "
    "e Won (2018) obtêm ganho para o KOSPI 200 com uma LSTM que recebe como entrada as previsões de modelos do "
    "tipo GARCH, isto é, a rede corrige um modelo que já extrapola. Segundo, os estudos com ganho do ML usam, em "
    "geral, a volatilidade realizada intradiária como alvo e conjuntos ricos de preditores (BUCCI, 2020; "
    "CHRISTENSEN; SIGGAARD; VELIYEV, 2023). Com um alvo muito menos ruidoso que r², o modelo aprende melhor a "
    "relação dentro da amostra, mas a limitação de extrapolação permanece, e ela pesa justamente nos episódios "
    "raros que dominam as perdas. Terceiro, Gu, Kelly e Xiu (2020) mostram que o ganho dos modelos não lineares "
    "na previsão de retornos vem de interações entre muitos preditores, um ambiente diferente da previsão de "
    "volatilidade de uma série com poucas variáveis, em que a dinâmica é dominada pela persistência.")
par("A robustez à janela reforça a interpretação. Se o problema fosse falta de dados ou de ajuste fino, a "
    "janela de 1.000 pregões e a de 2.500 dariam resultados muito diferentes; o que muda o desempenho do ML é a "
    "presença da crise de 2008 no treino, que eleva o teto das previsões. Treinar o RF no log da variância, "
    "que reduziria a influência dos extremos, piora o resultado (seção 5.7). O GARCH não precisa ter visto uma "
    "crise para prevê-la. O backtest do VaR (seção 5.10) mostra a implicação prática: o RF e a LSTM acumulam "
    "violações justamente no choque de 2020 e são rejeitados no VaR de 1%, enquanto os modelos que extrapolam "
    "passam. Um modelo de ML treinado num período calmo subestima o risco exatamente quando a estimativa mais "
    "importa.")
par("O híbrido (seção 5.9) responde à pergunta natural que fica: se o ML não serve como substituto, serve como "
    "complemento? Apoiado no GARCH, o RF perde o teto e passa nos testes de VaR, mas não melhora o GARCH; a "
    "validação escolhe uma correção quase constante. No horizonte de um dia, com a informação da própria série, "
    "o GARCH já extrai o que há de previsível. Isso não contradiz Kim e Won (2018), que combinam vários modelos "
    "GARCH e outras variáveis numa LSTM para o KOSPI 200, mas indica que o ganho do híbrido depende de o ML "
    "receber informação que o modelo econométrico não usa.")
titulo("6.2 Por que as variáveis exógenas pioraram as previsões", 2)
par(f"A rejeição da H2 tem uma explicação ligada ao mesmo mecanismo. Os níveis do VIX e da Selic não são "
    f"estacionários na escala de uma década. A Selic de toda a amostra até 2019 nunca ficou abaixo de "
    f"{f(SELIC_MIN_ATE19, 1)}% ao ano, mas caiu a {f(SELIC_MIN_TESTE, 1)}% em 2020–2021 e depois subiu acima de "
    f"13%. No teste, o modelo recebe combinações de valores que nunca viu, um caso de mudança na distribuição "
    f"das entradas (_covariate shift_; QUIÑONERO-CANDELA et al., 2009). O RF reage pouco, porque suas previsões "
    f"ficam confinadas às médias das folhas. A LSTM reage muito: suas previsões com exógenas chegam a "
    f"{f(MAXIMO['LSTM-exog'], 0)} %² em dias calmos de 2023–2024, sem relação com a volatilidade do Ibovespa, o "
    f"que explica o R² nulo da regressão de Mincer-Zarnowitz. Usar variações em vez de níveis, ou normalizar "
    f"as exógenas por uma janela móvel, são caminhos naturais para uma extensão. O resultado também sugere que, "
    f"no horizonte de um dia, a própria história do Ibovespa já resume a maior parte da informação relevante "
    f"sobre o risco global.")
titulo("6.3 Limitações", 2)
par("O trabalho tem limitações. A proxy r² é ruidosa, o que reduz o poder dos testes; com dados intradiários, "
    "a volatilidade realizada permitiria comparações mais precisas e um HAR estimado sobre ela "
    "(CORSI, 2009). O período de alta instabilidade do teste tem só 82 dias, concentrados em 2020. O RF e a LSTM "
    "são reestimados mensalmente, e não diariamente como o GARCH, por custo computacional; as entradas, porém, "
    "são atualizadas todo dia, e a janela expansiva indica que o resultado não depende desse detalhe. A grade "
    "de hiperparâmetros da LSTM é pequena, e arquiteturas maiores ou híbridas, como a de Kim e Won (2018), "
    "ficaram de fora para manter a comparação nas mesmas condições. Por fim, o horizonte é de um dia; em "
    "horizontes mais longos, a vantagem relativa pode ser diferente.")

# -------------------------------------------------------------- 7 conclusão
titulo("7 Conclusão")
par(f"Este artigo comparou GARCH(1,1), GJR-GARCH(1,1), HAR, _random forest_ e LSTM na previsão da variância diária "
    f"do Ibovespa entre 2020 e 2025, com os cinco modelos nas mesmas condições de informação, janela e "
    f"avaliação. A resposta à pergunta de pesquisa é negativa: os modelos de ML não preveem a volatilidade com "
    f"mais precisão que o GARCH(1,1). O GJR-GARCH tem as menores perdas; a LSTM é excluída do conjunto de "
    f"melhores modelos pela QLIKE; as variáveis exógenas pioram o ML; e a desvantagem do ML é maior nos dias "
    f"de estresse, quando a previsão mais importa. As conclusões resistem à correção de Holm, ao bootstrap em "
    f"blocos e à troca da janela de estimação.")
par("A principal contribuição é identificar o mecanismo: árvores e redes recorrentes não extrapolam para níveis "
    "de volatilidade ausentes do treino, e o GARCH extrapola por construção. O HAR, com a mesma informação do "
    "RF mas forma linear, recupera quase todo o desempenho do GARCH, o que isola a forma funcional como causa. Como o mecanismo decorre da forma "
    "funcional dos modelos, e não de uma particularidade do Ibovespa, ele deve valer em outros mercados. A consequência "
    "econômica é concreta: o VaR de 1% do RF e da LSTM falha no backtest, com violações concentradas na crise. "
    "Para quem usa previsões de volatilidade na gestão de risco, a recomendação é manter um modelo econométrico "
    "como base; o híbrido mostra que o ML apoiado no GARCH elimina o problema do teto, mas, com a mesma "
    "informação, não acrescenta precisão. Extensões naturais são o uso de volatilidade realizada intradiária, de horizontes maiores e "
    "de modelos híbridos avaliados nas mesmas condições.")

# -------------------------------------------------------- declaração de IA
titulo("Declaração de uso de inteligência artificial")
par("Em nome da transparência, declaro o uso de inteligência artificial generativa neste trabalho, nos termos a "
    "seguir.")
par("**Ferramenta.** Claude (Anthropic), modelo de linguagem usado por meio do Claude Code, um ambiente que lê "
    "e escreve arquivos e executa código no computador do autor.")
par("**Usos.** (i) Código: escrita e depuração dos módulos de coleta de dados (Yahoo Finance e API do Banco "
    "Central), dos modelos (GARCH, GJR-GARCH, HAR, _random forest_ e LSTM), das funções de avaliação (perdas, "
    "Diebold-Mariano, Holm, bootstrap em blocos e _Model Confidence Set_) e dos notebooks; conversão do notebook "
    "em um script único para o Google Colab. (ii) Texto: redação das versões preliminares do relatório e deste "
    "artigo a partir dos resultados obtidos, e revisão da linguagem. (iii) Revisões: implementação das "
    "correções pedidas pelo professor no retorno das Etapas 1 e 2, como o alvo único, as mesmas condições para "
    "todos os modelos, os regimes ex ante, a correção de Holm, o bootstrap em blocos, a tabela de janelas, o "
    "GJR-GARCH e as variáveis exógenas.")
par("**Verificação.** Todos os números, tabelas e figuras do artigo são gerados pelo código executado, e não "
    "digitados pela ferramenta: o texto lê os arquivos de resultados (pasta results/) e as figuras são "
    "produzidas pelos notebooks. Os dados foram conferidos (pregões faltantes, duplicados e valores extremos), o "
    "script do Colab foi executado do zero numa pasta vazia, e funções-chave foram checadas contra "
    "implementações de referência, como o pacote _arch_ para o bootstrap e o MCS. Cada referência bibliográfica "
    "foi conferida pelo autor na fonte original.")
par("**Limitações e responsabilidade.** Modelos de linguagem podem produzir afirmações e referências "
    "incorretas com aparência plausível. Por isso a ferramenta não foi usada como fonte de resultados nem de "
    "citações sem conferência, e a escolha da pergunta, das hipóteses e da interpretação final foi do autor, que "
    "assume integral responsabilidade pelo conteúdo. Os códigos, dados públicos e resultados estão disponíveis "
    "no repositório público do trabalho (https://github.com/brunodln/volatilidade-ibovespa-garch-ml), o "
    "que permite reproduzir cada número.")

# ------------------------------------------------------------- referências
titulo("Referências")
REFS = [
    "ANDERSEN, T. G.; BOLLERSLEV, T. Answering the skeptics: yes, standard volatility models do provide accurate "
    "forecasts. **International Economic Review**, v. 39, n. 4, p. 885-905, 1998.",
    "BOLLERSLEV, T. Generalized autoregressive conditional heteroskedasticity. **Journal of Econometrics**, "
    "v. 31, n. 3, p. 307-327, 1986.",
    "BREIMAN, L. Random forests. **Machine Learning**, v. 45, n. 1, p. 5-32, 2001.",
    "BUCCI, A. Realized volatility forecasting with neural networks. **Journal of Financial Econometrics**, "
    "v. 18, n. 3, p. 502-531, 2020.",
    "CHRISTENSEN, K.; SIGGAARD, M.; VELIYEV, B. A machine learning approach to volatility forecasting. "
    "**Journal of Financial Econometrics**, v. 21, n. 5, p. 1680-1727, 2023.",
    "CHRISTOFFERSEN, P. F. Evaluating interval forecasts. **International Economic Review**, v. 39, n. 4, "
    "p. 841-862, 1998.",
    "CONT, R. Empirical properties of asset returns: stylized facts and statistical issues. **Quantitative "
    "Finance**, v. 1, n. 2, p. 223-236, 2001.",
    "CORSI, F. A simple approximate long-memory model of realized volatility. **Journal of Financial "
    "Econometrics**, v. 7, n. 2, p. 174-196, 2009.",
    "DIEBOLD, F. X.; MARIANO, R. S. Comparing predictive accuracy. **Journal of Business & Economic "
    "Statistics**, v. 13, n. 3, p. 253-263, 1995.",
    "DUAN, N. Smearing estimate: a nonparametric retransformation method. **Journal of the American "
    "Statistical Association**, v. 78, n. 383, p. 605-610, 1983.",
    "ENGLE, R. F. Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom "
    "inflation. **Econometrica**, v. 50, n. 4, p. 987-1007, 1982.",
    "GLOSTEN, L. R.; JAGANNATHAN, R.; RUNKLE, D. E. On the relation between the expected value and the "
    "volatility of the nominal excess return on stocks. **The Journal of Finance**, v. 48, n. 5, "
    "p. 1779-1801, 1993.",
    "GU, S.; KELLY, B.; XIU, D. Empirical asset pricing via machine learning. **The Review of Financial "
    "Studies**, v. 33, n. 5, p. 2223-2273, 2020.",
    "HANSEN, P. R.; LUNDE, A. A forecast comparison of volatility models: does anything beat a GARCH(1,1)? "
    "**Journal of Applied Econometrics**, v. 20, n. 7, p. 873-889, 2005.",
    "HANSEN, P. R.; LUNDE, A.; NASON, J. M. The model confidence set. **Econometrica**, v. 79, n. 2, "
    "p. 453-497, 2011.",
    "HARVEY, D.; LEYBOURNE, S.; NEWBOLD, P. Testing the equality of prediction mean squared errors. "
    "**International Journal of Forecasting**, v. 13, n. 2, p. 281-291, 1997.",
    "HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. **The elements of statistical learning**: data mining, inference, "
    "and prediction. 2. ed. New York: Springer, 2009.",
    "HOCHREITER, S.; SCHMIDHUBER, J. Long short-term memory. **Neural Computation**, v. 9, n. 8, "
    "p. 1735-1780, 1997.",
    "HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of Statistics**, "
    "v. 6, n. 2, p. 65-70, 1979.",
    "KIM, H. Y.; WON, C. H. Forecasting the volatility of stock price index: a hybrid model integrating LSTM "
    "with multiple GARCH-type models. **Expert Systems with Applications**, v. 103, p. 25-37, 2018.",
    "KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON "
    "LEARNING REPRESENTATIONS, 3., 2015, San Diego. **Proceedings** [...]. San Diego: ICLR, 2015.",
    "KUPIEC, P. H. Techniques for verifying the accuracy of risk measurement models. **The Journal of "
    "Derivatives**, v. 3, n. 2, p. 73-84, 1995.",
    "MINCER, J.; ZARNOWITZ, V. The evaluation of economic forecasts. In: MINCER, J. (ed.). **Economic "
    "forecasts and expectations**. New York: NBER, 1969. p. 3-46.",
    "MULLAINATHAN, S.; SPIESS, J. Machine learning: an applied econometric approach. **Journal of Economic "
    "Perspectives**, v. 31, n. 2, p. 87-106, 2017.",
    "NEWEY, W. K.; WEST, K. D. A simple, positive semi-definite, heteroskedasticity and autocorrelation "
    "consistent covariance matrix. **Econometrica**, v. 55, n. 3, p. 703-708, 1987.",
    "PATTON, A. J. Volatility forecast comparison using imperfect volatility proxies. **Journal of "
    "Econometrics**, v. 160, n. 1, p. 246-256, 2011.",
    "POLITIS, D. N.; ROMANO, J. P. The stationary bootstrap. **Journal of the American Statistical "
    "Association**, v. 89, n. 428, p. 1303-1313, 1994.",
    "POLITIS, D. N.; WHITE, H. Automatic block-length selection for the dependent bootstrap. **Econometric "
    "Reviews**, v. 23, n. 1, p. 53-70, 2004.",
    "POON, S.-H.; GRANGER, C. W. J. Forecasting volatility in financial markets: a review. **Journal of "
    "Economic Literature**, v. 41, n. 2, p. 478-539, 2003.",
    "QUIÑONERO-CANDELA, J. et al. (ed.). **Dataset shift in machine learning**. Cambridge, MA: MIT Press, 2009.",
    "VARIAN, H. R. Big data: new tricks for econometrics. **Journal of Economic Perspectives**, v. 28, n. 2, "
    "p. 3-28, 2014.",
    "XU, K. et al. How neural networks extrapolate: from feedforward to graph neural networks. In: "
    "INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 9., 2021. **Proceedings** [...]. [S. l.]: ICLR, 2021.",
]
for ref in REFS:
    par(ref, recuo=False, alin=WD_ALIGN_PARAGRAPH.LEFT, espac=1.0, depois=8)
