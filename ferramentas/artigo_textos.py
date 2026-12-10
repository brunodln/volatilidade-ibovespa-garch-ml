# Resumo e abstract (números lidos dos resultados quando possível).
_q = met["QLIKE"]
RESUMO = (
    "Este artigo compara a capacidade de modelos econométricos e de aprendizado de máquina de prever a "
    "volatilidade diária do Ibovespa. Com dados de 2005 a 2025, GARCH(1,1), GJR-GARCH(1,1), HAR, _random forest_ "
    "e uma rede LSTM preveem a variância condicional do dia seguinte sob as mesmas condições: mesma informação, "
    "mesma janela móvel de 2.500 pregões e o mesmo período de teste fora da amostra, 2020–2025. A avaliação usa "
    "as perdas MSE e QLIKE, o teste de Diebold-Mariano com correção de Holm, bootstrap estacionário em blocos e o "
    f"_Model Confidence Set_. O GJR-GARCH tem a menor perda (QLIKE de {f(_q['GJR'], 3)}, contra "
    f"{f(_q['GARCH'], 3)} do GARCH, {f(_q['RF'], 3)} do _random forest_ e {f(_q['LSTM'], 3)} da LSTM), e nenhum "
    "modelo de aprendizado de máquina supera o GARCH(1,1); a LSTM fica fora do conjunto de melhores modelos pela "
    "QLIKE. A inclusão de VIX, câmbio e Selic piora as previsões, e a desvantagem do aprendizado de máquina é "
    "maior nos dias de alta instabilidade. O mecanismo é a incapacidade de extrapolar: em março de 2020 as "
    "previsões do _random forest_ e da LSTM não passaram de 10 %², enquanto as do GARCH chegaram a 70 %². Um HAR linear com a mesma informação do _random forest_ fica perto do GARCH, o que isola a forma funcional como causa. No backtest do _Value-at-Risk_ de 1%, o _random forest_ e a LSTM são rejeitados, com violações concentradas na crise, e um modelo híbrido em que o _random forest_ corrige o GARCH não supera o GARCH. Com "
    "janela expansiva, que inclui a crise de 2008, a distância diminui, mas o GARCH continua à frente."
)
ABSTRACT = (
    "This paper compares econometric and machine learning models in forecasting the daily volatility of the "
    "Brazilian Ibovespa index. Using data from 2005 to 2025, GARCH(1,1), GJR-GARCH(1,1), HAR, a random forest "
    "and an LSTM network forecast the next-day conditional variance under identical conditions: the same information "
    "set, the same 2,500-day rolling window and the same 2020–2025 out-of-sample period. Forecasts are evaluated "
    "with MSE and QLIKE losses, Diebold-Mariano tests with Holm correction, a stationary block bootstrap and the "
    "Model Confidence Set. GJR-GARCH attains the lowest loss, and no machine learning model outperforms "
    "GARCH(1,1); the LSTM is excluded from the QLIKE model confidence set. Adding VIX, exchange rate and Selic "
    "makes forecasts worse, and the machine learning disadvantage is largest on high-volatility days. The "
    "mechanism is the inability to extrapolate: in March 2020 the random forest and LSTM forecasts stayed below "
    "10 %², while GARCH reached 70 %². A linear HAR using the same information as the random forest performs close to GARCH, which isolates functional form as the cause. In a 1% Value-at-Risk backtest the random forest and LSTM are rejected, with violations clustered in the crisis, and a hybrid in which the random forest corrects GARCH does not beat GARCH. An expanding window that includes the 2008 crisis narrows the gap, but "
    "GARCH remains ahead."
)
