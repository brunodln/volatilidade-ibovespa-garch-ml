"""Features, variável-alvo e modelos de previsão de volatilidade (Etapa 2).

Variável-alvo (única, para todos os modelos): a variância condicional do retorno
do dia seguinte, avaliada pela proxy r²_{t+1}.

Convenção de tempo: cada linha t contém só informação conhecida no fechamento do
pregão t; a previsão feita em t refere-se a t+1.

Mesmas condições para todos os modelos: GARCH e random forest usam a mesma janela
móvel de estimação (JANELA pregões), o mesmo período de teste e o mesmo alvo.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.ensemble import RandomForestRegressor

# Divisão cronológica do plano de dados (nunca embaralhada)
FIM_TREINO = "2016-12-31"
INICIO_VALID, FIM_VALID = "2017-01-01", "2019-12-31"
INICIO_TESTE, FIM_TESTE = "2020-01-01", "2025-12-31"

JANELA = 2500  # janela móvel de estimação (~10 anos), igual para GARCH e RF

# Etapa 2: só informação do próprio Ibovespa (modelos univariados)
FEATURES_UNIVARIADAS = ["ret2_l0", "ret2_l1", "ret2_l2", "ret2_l3", "ret2_l4",
                        "rv5", "rv22", "ret", "abs_ret"]
# Etapa posterior: variáveis exógenas (só depois de avaliados os univariados).
# O VIX fecha depois do pregão da B3, por isso entra defasado em um dia.
FEATURES_EXOG = ["log_vix_l1", "dlog_vix_l1", "ret_dolar", "abs_ret_dolar",
                 "selic", "dselic_22"]


# ------------------------------------------------------------ features e alvo
def montar_features(base: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=base.index)
    for k in range(5):
        X[f"ret2_l{k}"] = base["ret2"].shift(k)          # r²_t, r²_{t-1}, ...
    X["rv5"] = base["ret2"].rolling(5).mean()             # componente semanal (HAR)
    X["rv22"] = base["ret2"].rolling(22).mean()           # componente mensal (HAR)
    X["ret"] = base["ret"]                                # sinal: efeito alavancagem
    X["abs_ret"] = base["ret"].abs()

    # exógenas (não usadas na Etapa 2)
    X["log_vix_l1"] = base["log_vix"].shift(1)
    X["dlog_vix_l1"] = base["log_vix"].diff().shift(1)
    X["ret_dolar"] = base["ret_dolar"]
    X["abs_ret_dolar"] = base["ret_dolar"].abs()
    X["selic"] = base["selic"]
    X["dselic_22"] = base["selic"].diff(22)
    return X


def montar_alvo(base: pd.DataFrame) -> pd.Series:
    """Proxy da variância de t+1: o retorno ao quadrado do dia seguinte."""
    return base["ret2"].shift(-1).rename("r2")


def regime_ex_ante(base: pd.DataFrame, quantil: float = 0.8) -> pd.Series:
    """Classifica cada origem t como 'alta' ou 'baixa' instabilidade sem olhar o futuro.

    Regra: variância média dos últimos 22 pregões (conhecida em t) acima do
    percentil `quantil` dessa mesma medida no período de treino (2005–2016).
    """
    rv22 = base["ret2"].rolling(22).mean()
    limiar = rv22.loc[:FIM_TREINO].quantile(quantil)
    reg = pd.Series(np.where(rv22 > limiar, "alta", "baixa"), index=base.index, name="regime")
    reg.attrs["limiar"] = limiar
    return reg


# ---------------------------------------------------------------------- GARCH
def prever_garch_rolling(ret: pd.Series, inicio: str, fim: str, janela: int | None = JANELA,
                         dist: str = "normal", assimetrico: bool = False,
                         progresso: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """GARCH(1,1) (ou GJR-GARCH(1,1), se assimetrico=True) reestimado a cada pregão.

    Para cada origem t em [inicio, fim], estima com r_{t-janela+1..t} (ou com
    todos os retornos desde 2005, se janela=None) e prevê a variância de t+1.
    Retorna (previsões, parâmetros estimados em cada origem).
    """
    origens = ret.loc[inicio:fim].index
    pos = {d: i for i, d in enumerate(ret.index)}
    prevs, params = [], []
    for n, t in enumerate(origens):
        i = pos[t]
        ini = 0 if janela is None else i - janela + 1
        am = arch_model(ret.iloc[ini:i + 1], mean="Constant", vol="GARCH",
                        p=1, o=1 if assimetrico else 0, q=1, dist=dist)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)
        prevs.append(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        params.append(res.params.values)
        if progresso and (n + 1) % 250 == 0:
            print(f"  {'GJR' if assimetrico else 'GARCH'}: {n + 1}/{len(origens)} origens", flush=True)
    return (pd.Series(prevs, index=origens, name="GARCH"),
            pd.DataFrame(params, index=origens, columns=res.params.index))


# -------------------------------------------------------------- random forest
GRADE_RF = {
    "max_depth": [3, 5, 8, None],
    "min_samples_leaf": [10, 50, 150, 300, 600],
    "max_features": [0.33, 1.0],
}


def _rf(params: dict, semente: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=semente, **params)


EPS_LOG = 0.01  # %²; evita ln(0) nos dias de retorno nulo (mesma constante da entrada da LSTM)


class RFLog:
    """Random forest treinado em z = ln(r² + EPS_LOG), com previsão reconvertida a nível.

    A média de uma folha passa a ser uma média geométrica, menos dominada pelos dias
    extremos. Na volta, exp(ẑ) estima a mediana, e não a média, de r² + EPS_LOG; o
    viés é corrigido pelo fator de smearing de Duan (1983), a média de exp(resíduo),
    calculado com as previsões fora da sacola (OOB) para não usar resíduos sobreajustados.
    """

    def __init__(self, params: dict, semente: int = 42):
        self.rf = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=semente,
                                        oob_score=True, **params)

    def fit(self, X, y):
        z = np.log(np.asarray(y, dtype=float) + EPS_LOG)
        self.rf.fit(X, z)
        self.smearing = float(np.mean(np.exp(z - self.rf.oob_prediction_)))
        return self

    def predict(self, X):
        return np.maximum(np.exp(self.rf.predict(X)) * self.smearing - EPS_LOG, 1e-4)


def _modelo_rf(params: dict, log: bool = False):
    return RFLog(params) if log else _rf(params)


def _janela_treino(X: pd.DataFrame, y: pd.Series, ultima_origem: pd.Timestamp,
                   janela: int | None = JANELA):
    """As `janela` últimas linhas com origem <= ultima_origem e alvo já observado.

    O alvo da linha t é r²_{t+1}; para treinar em t0 só se pode usar linhas t < t0,
    cujo alvo (t+1 <= t0) já é conhecido. Por isso a última origem é excluída.
    """
    Xc = X.loc[:ultima_origem].iloc[:-1]
    yc = y.loc[Xc.index]
    ok = Xc.notna().all(axis=1) & yc.notna()
    if janela is None:  # janela expansiva: tudo desde o início
        return Xc[ok], yc[ok]
    return Xc[ok].iloc[-janela:], yc[ok].iloc[-janela:]


def ajustar_rf_validacao(X: pd.DataFrame, y: pd.Series, features: list[str],
                         perda, janela: int | None = JANELA, log: bool = False) -> tuple[dict, pd.DataFrame]:
    """Escolhe hiperparâmetros: treina na janela que termina em 2016 e avalia em 2017–2019."""
    Xtr, ytr = _janela_treino(X[features], y, pd.Timestamp(FIM_TREINO) + pd.Timedelta(days=1), janela)
    Xva = X.loc[INICIO_VALID:FIM_VALID, features]
    yva = y.loc[INICIO_VALID:FIM_VALID]
    linhas = []
    for md, msl, mf in itertools.product(*GRADE_RF.values()):
        p = {"max_depth": md, "min_samples_leaf": msl, "max_features": mf}
        m = _modelo_rf(p, log).fit(Xtr, ytr)
        linhas.append({**p, "perda_valid": perda(yva, pd.Series(m.predict(Xva), index=Xva.index))})
    tab = pd.DataFrame(linhas).sort_values("perda_valid").reset_index(drop=True)
    melhor = tab.iloc[0][list(GRADE_RF)].to_dict()
    melhor["max_depth"] = None if pd.isna(melhor["max_depth"]) else int(melhor["max_depth"])
    melhor["min_samples_leaf"] = int(melhor["min_samples_leaf"])
    return melhor, tab


def prever_rf_teste(X: pd.DataFrame, y: pd.Series, features: list[str],
                    params: dict, janela: int | None = JANELA, log: bool = False
                    ) -> tuple[pd.Series, RandomForestRegressor]:
    """Teste 2020–2025: reestima no início de cada mês (janela móvel ou expansiva)."""
    Xte_total = X.loc[INICIO_TESTE:FIM_TESTE, features]
    prevs, modelo = [], None
    for _, Xmes in Xte_total.groupby(Xte_total.index.to_period("M")):
        Xtr, ytr = _janela_treino(X[features], y, Xmes.index[0], janela)
        modelo = _modelo_rf(params, log).fit(Xtr, ytr)
        prevs.append(pd.Series(modelo.predict(Xmes), index=Xmes.index))
    return pd.concat(prevs).rename("RF-log" if log else "RF"), modelo


# ---------------------------------------------------------------- Etapa 3: HAR
FEATURES_HAR = ["ret2_l0", "rv5", "rv22"]  # componentes diário, semanal e mensal (Corsi, 2009)


def _ajustar_har(Xtr: pd.DataFrame, ytr: pd.Series, metodo: str = "qml", inicio=None) -> np.ndarray:
    """Coeficientes (b0, b1, b2, b3) do HAR.

    "qml": minimiza a QLIKE, isto é, quase-máxima verossimilhança gaussiana, o mesmo
    critério do GARCH e da LSTM, com coeficientes não negativos (como no GARCH).
    "mqo": mínimos quadrados ordinários em níveis, a forma mais simples.
    """
    from scipy.optimize import minimize

    A = np.column_stack([np.ones(len(Xtr)), Xtr.values])
    yv = ytr.values
    if metodo == "mqo":
        return np.linalg.lstsq(A, yv, rcond=None)[0]

    def perda(theta):
        h = A @ np.exp(theta)
        return np.mean(np.log(h) + yv / h)

    x0 = np.log([0.2, 0.1, 0.3, 0.5]) if inicio is None else np.log(np.maximum(inicio, 1e-8))
    return np.exp(minimize(perda, x0, method="L-BFGS-B").x)


def prever_har_teste(X: pd.DataFrame, y: pd.Series, janela: int | None = JANELA,
                     metodo: str = "qml") -> tuple[pd.Series, pd.DataFrame]:
    """HAR linear: h(t+1) = b0 + b1·r²_t + b2·rv5_t + b3·rv22_t.

    Mesmas condições do random forest: mesma janela, reestimação no início de cada
    mês e as mesmas informações (as três variáveis estão entre as do RF). Só a
    forma funcional muda: linear, e portanto capaz de extrapolar.
    """
    Xte_total = X.loc[INICIO_TESTE:FIM_TESTE, FEATURES_HAR]
    prevs, coefs, b = [], [], None
    for mes, Xmes in Xte_total.groupby(Xte_total.index.to_period("M")):
        Xtr, ytr = _janela_treino(X[FEATURES_HAR], y, Xmes.index[0], janela)
        b = _ajustar_har(Xtr, ytr, metodo, inicio=b if metodo == "qml" else None)
        coefs.append(pd.Series(b, index=["b0"] + FEATURES_HAR, name=str(mes)))
        prevs.append(pd.Series(b[0] + Xmes.values @ b[1:], index=Xmes.index).clip(lower=0.01))
    return pd.concat(prevs).rename("HAR"), pd.DataFrame(coefs)


# ------------------------------------------------------- Etapa 3: híbrido GARCH + RF
def _garch_filtrado(ret: pd.Series, i_fim_estim: int, i_fim_filtro: int,
                    janela: int = JANELA) -> tuple[pd.Series, np.ndarray]:
    """Estima o GARCH(1,1) com r até a posição i_fim_estim (janela móvel) e, com esses
    parâmetros fixos, filtra a variância prevista h(t+1|t) da origem da janela até
    i_fim_filtro. As previsões depois de i_fim_estim usam só retornos já observados em
    cada origem e parâmetros estimados antes delas, portanto são fora da amostra."""
    ini = max(0, i_fim_estim - janela + 1)
    am = arch_model(ret.iloc[ini:i_fim_estim + 1], mean="Constant", vol="GARCH", p=1, q=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = am.fit(disp="off", show_warning=False).params
        am2 = arch_model(ret.iloc[ini:i_fim_filtro + 1], mean="Constant", vol="GARCH", p=1, q=1)
        fc = am2.fix(params).forecast(horizon=1, start=0, reindex=False)
    return fc.variance.iloc[:, 0], params.values


FEATURES_HIBRIDO = FEATURES_UNIVARIADAS + ["ln_h_garch"]


def _base_hibrido(X: pd.DataFrame, y: pd.Series, h: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    Xh = X.loc[h.index, FEATURES_UNIVARIADAS].copy()
    Xh["ln_h_garch"] = np.log(h)
    return Xh, (y.loc[h.index] / h).rename("u")


def _prever_hibrido(params_rf: dict, Xh: pd.DataFrame, u: pd.Series, origens_treino, origens_prev,
                    h: pd.Series) -> pd.Series:
    Xtr = Xh.loc[origens_treino]
    utr = u.loc[origens_treino]
    ok = Xtr.notna().all(axis=1) & utr.notna()
    rf = _rf(params_rf).fit(Xtr[ok], utr[ok])
    u_hat = np.clip(rf.predict(Xh.loc[origens_prev]), 0.05, None)
    return pd.Series(h.loc[origens_prev].values * u_hat, index=origens_prev)


def ajustar_hibrido_validacao(ret: pd.Series, X: pd.DataFrame, y: pd.Series, perda,
                              janela: int = JANELA) -> tuple[dict, pd.DataFrame]:
    """Híbrido: o RF prevê a razão u = r²_{t+1}/h_GARCH(t+1|t) e a previsão é h_GARCH·û.

    Assim o GARCH dá o nível (e a capacidade de extrapolar) e o RF só corrige o erro
    proporcional, usando as mesmas variáveis do RF mais ln h_GARCH. Os hiperparâmetros
    saem da mesma grade do RF, pela perda na validação 2017–2019.
    """
    pos = {d: i for i, d in enumerate(ret.index)}
    i_tr = pos[ret.loc[:FIM_TREINO].index[-1]]
    i_va = pos[ret.loc[:FIM_VALID].index[-1]]
    h, _ = _garch_filtrado(ret, i_tr, i_va, janela)
    Xh, u = _base_hibrido(X, y, h)
    tr = Xh.loc[:FIM_TREINO].index[:-1][-janela:]
    va = Xh.loc[INICIO_VALID:FIM_VALID].index
    yva = y.loc[va]
    linhas = []
    for md, msl, mf in itertools.product(*GRADE_RF.values()):
        p = {"max_depth": md, "min_samples_leaf": msl, "max_features": mf}
        linhas.append({**p, "perda_valid": perda(yva, _prever_hibrido(p, Xh, u, tr, va, h))})
    tab = pd.DataFrame(linhas).sort_values("perda_valid").reset_index(drop=True)
    melhor = tab.iloc[0][list(GRADE_RF)].to_dict()
    melhor["max_depth"] = None if pd.isna(melhor["max_depth"]) else int(melhor["max_depth"])
    melhor["min_samples_leaf"] = int(melhor["min_samples_leaf"])
    return melhor, tab


def prever_hibrido_teste(ret: pd.Series, X: pd.DataFrame, y: pd.Series, params_rf: dict,
                         janela: int = JANELA) -> tuple[pd.Series, pd.Series]:
    """Teste 2020–2025 com reestimação no início de cada mês (GARCH e RF).

    Retorna (previsões do híbrido, previsões do GARCH reestimado mensalmente), esta
    última para separar o efeito da correção do RF do efeito da frequência de reestimação.
    """
    pos = {d: i for i, d in enumerate(ret.index)}
    teste = ret.loc[INICIO_TESTE:FIM_TESTE].index
    hib, gm = [], []
    for _, dias in pd.Series(teste, index=teste).groupby(teste.to_period("M")):
        t0, t1 = dias.index[0], dias.index[-1]
        h, _ = _garch_filtrado(ret, pos[t0], pos[t1], janela)
        Xh, u = _base_hibrido(X, y, h)
        tr = Xh.loc[:t0].index[:-1][-janela:]
        mes = dias.index
        hib.append(_prever_hibrido(params_rf, Xh, u, tr, mes, h))
        gm.append(h.loc[mes])
    return pd.concat(hib).rename("Híbrido"), pd.concat(gm).rename("GARCH mensal")
