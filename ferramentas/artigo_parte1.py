# ===================================================================== PARTE 1
# Capa, resumo, introdução, revisão de literatura, dados e metodologia.
# (executado depois dos helpers de formatação e da leitura dos resultados)

for txt in ["UNIVERSIDADE FEDERAL DE JUIZ DE FORA — FACULDADE DE ECONOMIA",
            "Introdução à Modelagem Econômica e Ciência de Dados (2026) — Prof. Paulo C. Coimbra, PhD."]:
    par(txt, recuo=False, alin=WD_ALIGN_PARAGRAPH.CENTER, espac=1.0)
par("PREVISÃO DE VOLATILIDADE DO IBOVESPA: MODELOS GARCH VERSUS REDES LSTM E MACHINE LEARNING",
    recuo=False, alin=WD_ALIGN_PARAGRAPH.CENTER, negrito=True, tam=14, antes=12, espac=1.0)
par("Forecasting Ibovespa volatility: GARCH models versus LSTM networks and machine learning",
    recuo=False, alin=WD_ALIGN_PARAGRAPH.CENTER, italico=True, antes=4, espac=1.0)
par(f"Bruno de Lima Navarro · Matrícula: 202505036 · {ROTULO_VERSAO}", recuo=False,
    alin=WD_ALIGN_PARAGRAPH.CENTER, antes=8, depois=12, espac=1.0)

# ------------------------------------------------------------------- resumo
titulo("Resumo")
par(RESUMO, recuo=False, espac=1.0, tam=11)
par("**Palavras-chave:** volatilidade; GARCH; aprendizado de máquina; LSTM; Ibovespa.",
    recuo=False, espac=1.0, tam=11, antes=6)
titulo("Abstract")
par(ABSTRACT, recuo=False, espac=1.0, tam=11, italico=False)
par("**Keywords:** volatility; GARCH; machine learning; LSTM; Ibovespa.",
    recuo=False, espac=1.0, tam=11, antes=6)

# --------------------------------------------------------------- 1 introdução
titulo("1 Introdução")
par("A volatilidade é o insumo central da gestão de risco. Ela entra no cálculo do _Value-at-Risk_, na "
    "precificação de derivativos, no dimensionamento de posições e na alocação de carteiras. Desde o ARCH de "
    "Engle (1982) e o GARCH de Bollerslev (1986), a econometria financeira dispõe de modelos parcimoniosos para "
    "a variância condicional, e uma parte influente da literatura conclui que o GARCH(1,1) é um _benchmark_ "
    "difícil de superar (HANSEN; LUNDE, 2005). Ao mesmo tempo, o avanço do aprendizado de máquina (ML) e das "
    "redes recorrentes do tipo LSTM (HOCHREITER; SCHMIDHUBER, 1997) levanta uma pergunta natural para "
    "economistas: esses métodos flexíveis trazem ganho real de previsão sobre os modelos econométricos "
    "clássicos (VARIAN, 2014; MULLAINATHAN; SPIESS, 2017)?")
par("Este artigo responde a essa pergunta para o Ibovespa: **modelos de _machine learning_ conseguem prever a "
    "volatilidade diária do Ibovespa com maior precisão do que um GARCH(1,1)?** Comparamos o GARCH(1,1), sua "
    "versão assimétrica GJR-GARCH(1,1), um _random forest_ e uma rede LSTM, com avaliação estritamente fora da "
    "amostra entre 2020 e 2025, um período que inclui o choque da pandemia, e usamos um HAR linear como referência intermediária. Três hipóteses orientam o trabalho. "
    "**H1:** no horizonte de um dia, nenhum modelo de ML supera o GARCH(1,1) de forma estatisticamente "
    "significativa. **H2:** incluir variáveis exógenas (VIX, câmbio e Selic) melhora as previsões dos modelos de "
    "ML. **H3:** o desempenho relativo muda entre regimes, com o ML ganhando nos períodos de estresse.")
par("O desenho empírico procura tornar a comparação justa. Há uma única variável-alvo, a variância condicional "
    "do dia seguinte, avaliada para todos os modelos pela mesma proxy, o retorno ao quadrado. Todos os modelos "
    "usam a mesma janela móvel de estimação, o mesmo período de teste e só informação disponível no fechamento "
    "do pregão anterior. A avaliação usa perdas robustas a proxies ruidosas (PATTON, 2011), o teste de "
    "Diebold e Mariano (1995) com correção de Holm (1979) para comparações múltiplas, um bootstrap estacionário "
    "em blocos para lidar com as caudas pesadas do diferencial de perdas e o _Model Confidence Set_ de Hansen, "
    "Lunde e Nason (2011).")
par("A contribuição é dupla. Primeiro, o artigo traz evidência para um mercado emergente, enquanto a maior parte "
    "da literatura comparativa vem de mercados desenvolvidos. Segundo, além de reportar qual modelo vence, ele "
    "identifica o **mecanismo** pelo qual o ML falha: a incapacidade de extrapolar para níveis de volatilidade "
    "ausentes da janela de treino. Esse mecanismo decorre da própria forma funcional dos modelos e, por isso, "
    "deve valer para além do Ibovespa. O restante do artigo apresenta a revisão de literatura (seção 2), os dados "
    "(seção 3), a metodologia (seção 4), os resultados (seção 5), a discussão (seção 6) e a conclusão (seção 7).")

# --------------------------------------------------------------- 2 literatura
titulo("2 Revisão de literatura")
titulo("2.1 Volatilidade condicional e volatilidade realizada", 2)
par("A **volatilidade condicional**, σ²(t+1|t) = Var(r_{t+1} | informação em t), é a variância do retorno de "
    "amanhã dada a informação de hoje; é o objeto que o GARCH modela e que todo modelo de previsão tenta "
    "estimar, e ela não é observável. A **volatilidade realizada** é uma medida construída depois dos fatos a "
    "partir dos retornos observados. Com dados diários, a medida mais simples é o retorno ao quadrado, r²_{t+1}, "
    "que é uma proxy não viesada, mas muito ruidosa, da variância condicional. Andersen e Bollerslev (1998) "
    "mostram que esse ruído explica por que modelos GARCH parecem explicar pouco da variação de r², com R² "
    "baixo, mesmo quando preveem bem a variância verdadeira: o problema está na proxy, não no modelo. Com dados "
    "intradiários, a soma dos quadrados dos retornos de alta frequência produz uma medida realizada muito mais "
    "precisa, base do modelo HAR de Corsi (2009). Como essa informação não está disponível gratuitamente para o "
    "Ibovespa em todo o período, este trabalho usa r²_{t+1} e escolhe funções de perda que preservam o "
    "ordenamento dos modelos apesar do ruído (PATTON, 2011).")
titulo("2.2 Modelos econométricos de volatilidade", 2)
par("Engle (1982) introduziu o ARCH para capturar a variância que muda no tempo, e Bollerslev (1986) o "
    "generalizou no GARCH. Cont (2001) documenta os fatos estilizados que justificam essa classe: agrupamento de "
    "volatilidade, caudas pesadas e efeito alavancagem. Para o último, Glosten, Jagannathan e Runkle (1993) "
    "propõem o GJR-GARCH, em que choques negativos elevam mais a variância. Em revisão de dezenas de estudos, "
    "Poon e Granger (2003) concluem que não há vencedor universal, e Hansen e Lunde (2005), ao comparar 330 "
    "modelos da família ARCH, não encontram nenhum que supere de forma consistente o GARCH(1,1) em dados de "
    "câmbio, embora modelos com alavancagem se saiam melhor em ações.")
titulo("2.3 Aprendizado de máquina e redes recorrentes", 2)
par("Varian (2014) e Mullainathan e Spiess (2017) apresentam o ML como ferramenta de previsão para economistas, "
    "com ênfase na validação fora da amostra. Gu, Kelly e Xiu (2020) mostram ganhos de modelos não lineares, "
    "árvores e redes neurais, na previsão de retornos de ações. O _random forest_ (BREIMAN, 2001) agrega árvores "
    "de regressão treinadas em subamostras, e cada árvore prevê a média dos valores do alvo observados no treino "
    "dentro de uma região do espaço das variáveis (HASTIE; TIBSHIRANI; FRIEDMAN, 2009). A LSTM "
    "(HOCHREITER; SCHMIDHUBER, 1997) é uma rede recorrente com portas que controlam a memória, adequada a séries "
    "com dependência longa como a volatilidade. Kim e Won (2018) combinam uma LSTM com previsões de modelos do "
    "tipo GARCH para o índice coreano KOSPI 200 e reportam ganho do modelo híbrido, e Bucci (2020) compara redes "
    "neurais com modelos clássicos na previsão de volatilidade realizada.")
titulo("2.4 Avaliação de previsões de volatilidade", 2)
par("Como a variância verdadeira não é observada, a escolha da proxy e da perda importa. Patton (2011) mostra "
    "que só uma classe de perdas, que inclui o MSE e a QLIKE, ordena os modelos corretamente quando a proxy é "
    "ruidosa mas não viesada. Diebold e Mariano (1995) propõem o teste padrão de igual acurácia, e Harvey, "
    "Leybourne e Newbold (1997) corrigem seu tamanho em amostras finitas. Quando vários modelos são comparados, "
    "é preciso controlar a taxa de erro do conjunto de testes, por exemplo pelo procedimento de Holm (1979), ou "
    "usar o _Model Confidence Set_ (HANSEN; LUNDE; NASON, 2011), que identifica o conjunto de modelos "
    "estatisticamente indistinguíveis do melhor. **Lacuna:** a evidência comparativa entre GARCH e ML vem "
    "sobretudo de mercados desenvolvidos e raramente explica por que um modelo perde. Este trabalho contribui com "
    "evidência para o Brasil e com a identificação do mecanismo de falha.")

# ------------------------------------------------------------------ 3 dados
titulo("3 Dados")
par(f"A série principal é o fechamento diário do Ibovespa (^BVSP, Yahoo Finance, biblioteca _yfinance_) de "
    f"4/1/2005 a 30/12/2025, com **5.199 pregões**. O retorno é r_t = 100·ln(P_t/P_{{t−1}}), em pontos "
    f"percentuais. A série foi conferida antes do uso: não há fechamentos faltantes, duplicados ou não positivos; "
    f"cada ano tem entre 244 e 251 pregões; e o maior intervalo entre pregões, de seis dias, é o Carnaval de "
    f"2012. Os maiores retornos absolutos estão em outubro de 2008 e em março de 2020 (máximo de 16,0% em "
    f"12/3/2020, dia de _circuit breaker_). São eventos reais e não foram removidos. As variáveis exógenas são o "
    f"VIX (Yahoo Finance), o dólar comercial PTAX (BCB/SGS, série 1) e a meta da taxa Selic (BCB/SGS, série 432), "
    f"alinhadas ao calendário da B3 por _forward fill_, isto é, sempre com o último valor já conhecido. O "
    f"volume negociado, previsto na proposta, ficou de fora porque a série do Yahoo Finance falta antes de "
    f"agosto de 2006 e em cerca de 60 pregões isolados, o que encurtaria a janela de treino. A "
    f"amostra é dividida em ordem cronológica, nunca embaralhada: treino (2005–2016), validação para escolha de "
    f"hiperparâmetros (2017–2019) e teste fora da amostra (2020–2025). A pesquisa usa apenas séries públicas e "
    f"agregadas, sem dados pessoais (LGPD). Código, dados e resultados estão em "
    f"https://github.com/brunodln/volatilidade-ibovespa-garch-ml.")
legenda("Tabela 1 — Estatísticas descritivas dos retornos diários do Ibovespa (%)")
linhas = ["N", "média", "desvio-padrão", "mín", "máx", "assimetria", "curtose", "Jarque-Bera"]
t1 = desc.loc[linhas].copy()
t1 = t1.apply(lambda c: [f(v, 0) if k in ("N", "Jarque-Bera") else f(v, 3) for k, v in c.items()])
t1.insert(0, "Estatística", linhas)
tabela(t1, [3.2, 3.2, 3.2, 3.2, 3.2])
fonte("Fonte: elaboração própria com dados do Yahoo Finance. Todos os p-valores de Jarque-Bera < 0,001.")
par(f"A Tabela 1 confirma os fatos estilizados. A curtose supera 3 em todos os períodos "
    f"({f(desc.loc['curtose', 'Amostra completa'], 1)} na amostra completa e "
    f"{f(desc.loc['curtose', 'Teste 2020–25'], 1)} no teste), e a assimetria é negativa, sobretudo no teste "
    f"({f(desc.loc['assimetria', 'Teste 2020–25'], 2)}). Os retornos têm autocorrelação pequena, mas os retornos "
    f"ao quadrado têm autocorrelação alta e persistente (Ljung-Box com 10 defasagens: Q = "
    f"{f(lb.loc[10, 'Q (r²)'], 0)}; ARCH-LM com cinco defasagens: LM = 1.521,6, p < 0,001), o que torna a "
    f"variância de amanhã previsível. A correlação entre r_t e r²_{{t+k}} é negativa para k de 1 a 22 "
    f"(entre −0,09 e −0,13 nos cinco primeiros dias): há efeito alavancagem. O teste ADF não rejeita raiz "
    f"unitária no log do índice (p = {f(adf.loc['ln(Ibovespa)', 'p-valor'], 2)}) e a rejeita nos retornos e "
    f"nos retornos ao quadrado (p < 0,001).")
legenda("Figura 1 — Ibovespa e retornos logarítmicos diários, com a divisão da amostra")
figura("fig1_ibov_retornos.png", 15)
fonte()

# ------------------------------------------------------------- 4 metodologia
titulo("4 Metodologia")
titulo("4.1 Variável-alvo", 2)
par("A variável-alvo, única para todos os modelos, é a variância condicional do retorno do dia seguinte. Na "
    "origem t, cada modelo produz uma previsão ĥ(t+1|t), em %², usando só informação disponível no fechamento "
    "de t, e todas as previsões são comparadas com a mesma proxy, r²_{t+1}. A Figura 2 ilustra a diferença "
    "entre o objeto previsto e a proxy: a variância condicional estimada é suave e persistente, enquanto r² "
    "oscila várias ordens de grandeza em torno dela.")
legenda("Figura 2 — Variância condicional do GARCH(1,1) e proxy realizada r², treino (escala log)")
figura("fig5_condicional_vs_realizada.png", 15)
fonte()
titulo("4.2 Modelos", 2)
par("**GARCH(1,1).** O _benchmark_ é r_t = μ + ε_t, ε_t = σ_t·z_t, z_t ~ N(0,1), σ²_t = ω + α·ε²_{t−1} + "
    "β·σ²_{t−1}, estimado por máxima verossimilhança com o pacote _arch_. **GJR-GARCH(1,1).** Acrescenta o termo "
    "γ·1[ε_{t−1} < 0]·ε²_{t−1} à equação da variância, para capturar o efeito alavancagem.")
par(f"**HAR.** O modelo HAR de Corsi (2009) prevê ĥ(t+1|t) = b₀ + b₁·r²_t + b₂·rv5_t + b₃·rv22_t, em que rv5 e "
    "rv22 são as variâncias médias dos últimos 5 e 22 pregões. As três variáveis estão entre as do _random "
    "forest_, e o HAR segue as mesmas condições de janela e reestimação do RF; só a forma funcional muda. Ele "
    "funciona, assim, como um experimento controlado: mesma informação do ML, mas linear e capaz de extrapolar. "
    "Os coeficientes são estimados por quase-máxima verossimilhança gaussiana, minimizando a QLIKE, o mesmo "
    "critério do GARCH e da LSTM, com a restrição de não negatividade usual no GARCH.")
par(f"**Random forest.** Treinado diretamente na proxy r²_{{t+1}}, recebe na origem t apenas a história do "
    f"Ibovespa: r²_t a r²_{{t−4}}, as variâncias médias dos últimos 5 e 22 pregões (componentes semanal e "
    f"mensal, como no HAR de Corsi, 2009), r_t e |r_t|. Os hiperparâmetros (40 combinações de profundidade, "
    f"tamanho mínimo da folha e fração de variáveis por divisão) foram escolhidos pela menor QLIKE na validação: "
    f"profundidade {RF_PROF} e mínimo de {RF_FOLHA} observações por folha. Como teste de robustez, uma segunda "
    f"versão é treinada no log da variância, ln(r²_{{t+1}} + 0,01), que reduz o peso dos dias extremos no "
    f"ajuste; a previsão volta ao nível com a correção de viés de Duan (1983), calculada com os resíduos fora "
    f"da sacola (_out-of-bag_).")
par(f"**LSTM.** Uma camada LSTM seguida de uma saída linear. Na origem t, a entrada é a sequência dos últimos 22 "
    f"pregões de r_t e ln(r²_t + 0,01), padronizados com a média e o desvio da janela de treino. A saída é "
    f"ln ĥ(t+1|t), o que garante previsão positiva, e a rede é treinada minimizando a própria QLIKE, que é a "
    f"log-verossimilhança gaussiana a menos de constantes. A parada antecipada usa os últimos 10% da janela, em "
    f"ordem cronológica. O tamanho da camada oculta e a taxa de aprendizado do otimizador Adam foram escolhidos "
    f"pela QLIKE na validação, entre seis combinações: {LSTM_OCULTO} unidades e taxa {LSTM_LR}.")
par("**Híbrido GARCH + random forest.** Para testar se o ML agrega valor quando usado sobre a estrutura "
    "econométrica, e não no lugar dela, como em Kim e Won (2018), um _random forest_ prevê a razão "
    "u = r²_{t+1}/h^GARCH(t+1|t), o erro proporcional do GARCH, e a previsão final é h^GARCH·û. O GARCH dá o "
    "nível e a capacidade de extrapolar; o RF só corrige. O RF do híbrido recebe as mesmas variáveis do RF "
    "original mais ln h^GARCH, usa a mesma grade de hiperparâmetros, a mesma janela e a reestimação mensal. Como "
    "os parâmetros do GARCH do híbrido também são reestimados mensalmente, ele é comparado ainda com um GARCH "
    "reestimado no início de cada mês, para separar o efeito da correção do efeito da frequência de reestimação.")
titulo("4.3 Mesmas condições de comparação", 2)
legenda("Quadro 1 — Condições de estimação e teste dos modelos")
q2 = pd.DataFrame([
    ["Informação", "Ibovespa até t", "Ibovespa até t", "Ibovespa até t", "Ibovespa até t (22 pregões)"],
    ["Alvo", "variância de t+1", "variância de t+1", "variância de t+1", "variância de t+1"],
    ["Janela de estimação", "móvel, 2.500", "móvel, 2.500", "móvel, 2.500", "móvel, 2.500"],
    ["Reestimação no teste", "a cada pregão", "início do mês", "início do mês", "início do mês"],
    ["Especificação", "fixa", "fixa", "validação 2017–2019", "validação 2017–2019"],
    ["Teste e perdas", "2020–2025; MSE, QLIKE", "2020–2025; MSE, QLIKE", "2020–2025; MSE, QLIKE",
     "2020–2025; MSE, QLIKE"],
], columns=["", "GARCH e GJR", "HAR", "Random forest", "LSTM"])
tabela(q2, [3.0, 3.2, 3.0, 3.3, 3.5], tam=8)
fonte("Nota: janelas em pregões. A reestimação mensal do RF e da LSTM se deve ao custo computacional, e o HAR a segue para isolar o efeito da forma funcional; as variáveis de entrada são "
      "atualizadas todo dia. A LSTM parte dos pesos do mês anterior. Fonte: elaboração própria.")
titulo("4.4 Avaliação", 2)
par("As perdas são o **MSE**, (r² − ĥ)², e a **QLIKE**, ln ĥ + r²/ĥ, que penaliza mais a subestimação e é menos "
    "dominada pelos dias extremos. A regressão de Mincer-Zarnowitz, r²_{t+1} = a + b·ĥ, mede a calibração "
    "(ideal: b = 1) e o poder explicativo (R²). Cada modelo é comparado com o GARCH(1,1) de três formas. (i) Teste "
    "de Diebold e Mariano (1995), com variância de Newey-West e correção de Harvey, Leybourne e Newbold (1997). "
    "(ii) Bootstrap estacionário em blocos (POLITIS; ROMANO, 1994) do diferencial médio de perdas, com 2.000 "
    "réplicas e tamanho médio de bloco escolhido pelo método de Politis e White (2004). O bootstrap preserva a "
    "dependência temporal e não supõe normalidade, o que importa porque o diferencial de perdas tem caudas muito "
    "pesadas. (iii) Correção de Holm (1979) sobre a família de comparações de cada perda. Por fim, o _Model "
    "Confidence Set_ (MCS) a 90% identifica os modelos indistinguíveis do melhor sem fixar um _benchmark_.")
par("Para medir o valor econômico das previsões, cada modelo gera um _Value-at-Risk_ (VaR) de um dia, "
    "VaR_t = −Φ⁻¹(α)·√ĥ(t+1|t), com média zero e quantil normal, nos níveis α = 1% e 5%. A regra é a mesma "
    "para todos os modelos, de modo que só a previsão da variância muda. Há violação quando r_{t+1} < −VaR_t. O "
    "teste de Kupiec (1995) verifica se a taxa de violações é igual a α, e o de Christoffersen (1998) verifica se "
    "as violações são independentes no tempo e, em conjunto, a cobertura condicional. A perda quantílica "
    "(_tick loss_) ordena os modelos pela qualidade do quantil previsto.")
par("Para a H3, cada dia do teste é classificado **ex ante**: alta instabilidade quando a variância média dos "
    "últimos 22 pregões, conhecida em t, supera o percentil 80 dessa medida no treino (3,72 %², cerca de 31% ao "
    "ano); baixa, caso contrário. Para a H2, o RF e a LSTM são reestimados com VIX defasado em um dia (o pregão "
    "americano fecha depois do brasileiro), retorno cambial e seu valor absoluto, Selic e sua variação em 22 "
    "dias, nas mesmas condições do Quadro 1 e com hiperparâmetros escolhidos novamente na validação.")
