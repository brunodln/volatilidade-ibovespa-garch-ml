# =============================================================================
# PREVISÃO DE VOLATILIDADE DO IBOVESPA: GARCH, RANDOM FOREST E LSTM
# Introdução à Modelagem Econômica e Ciência de Dados (2026) — FE/UFJF
# Prof. Paulo C. Coimbra, PhD · Autor: Bruno de Lima Navarro (202505036)
#
# COMO USAR NO GOOGLE COLAB:
#   1. Cole TODO este código em UMA célula de código.
#   2. Execute a célula (Ctrl+Enter ou o botão ▶).
#   3. Aguarde de 30 a 50 minutos. O progresso aparece abaixo da célula;
#      as tabelas e os gráficos aparecem na ordem da análise.
#   Se o Colab desconectar no meio, execute de novo: as previsões já
#   calculadas ficam salvas em results/ e não são refeitas.
# =============================================================================

import subprocess, sys
print("Instalando bibliotecas...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "arch", "yfinance", "torch"], check=True)

import argparse, copy, itertools, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import statsmodels.api as sm
import yfinance as yf
from arch import arch_model
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, acf
import torch
from torch import nn

try:
    from IPython.display import display as _display
except ImportError:
    _display = None


def mostrar(obj):
    """Mostra tabelas formatadas no Colab/Jupyter (ou como texto fora dele)."""
    if _display is not None:
        _display(obj)
    else:
        print(obj)


def etapa(texto):
    print(f"\n>>> {texto}", flush=True)


# ============================================================================
# MÓDULO 1 — COLETA E TRATAMENTO DOS DADOS
# ============================================================================

# Coleta e tratamento dos dados do projeto (Etapa 2).
#
# Baixa as séries brutas, salva em data/raw/ (versão congelada, para reprodutibilidade)
# e monta a base tratada em data/processed/base.csv.
#
#
# Fontes:
#     - Yahoo Finance (yfinance): ^BVSP (fechamento e volume) e ^VIX
#     - BCB/SGS: série 1 (dólar comercial, venda, PTAX) e série 432 (meta Selic, % a.a.)
RAIZ = Path.cwd()
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"

INICIO = "2005-01-01"
FIM = "2025-12-31"

SERIES_SGS = {"dolar": 1, "selic": 432}


# ---------------------------------------------------------------- coleta
def baixar_yahoo(ticker: str, inicio: str = INICIO, fim: str = FIM) -> pd.DataFrame:
    import yfinance as yf

    # `end` do yfinance é exclusivo: soma um dia para incluir o último pregão
    fim_excl = (pd.Timestamp(fim) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    import time

    for k in range(1, 5):  # o Yahoo às vezes devolve vazio; tenta de novo
        df = yf.download(ticker, start=inicio, end=fim_excl, auto_adjust=False,
                         progress=False, multi_level_index=False)
        if not df.empty:
            break
        print(f"    Yahoo não respondeu para {ticker} (tentativa {k}/4)...", flush=True)
        time.sleep(5 * k)
    if df.empty:
        raise RuntimeError(f"Yahoo Finance não retornou dados para {ticker}. "
                           "Verifique a conexão e execute de novo.")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "data"
    return df[["Close", "Volume"]].rename(columns={"Close": "fechamento", "Volume": "volume"})


def _get_json_com_tentativas(url: str, params: dict, tentativas: int = 4):
    """GET com novas tentativas: a API do BCB às vezes falha ou demora."""
    import time
    import requests

    for k in range(1, tentativas + 1):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as erro:
            if k == tentativas:
                raise
            print(f"    BCB falhou (tentativa {k}/{tentativas}: {type(erro).__name__}); "
                  f"tentando de novo em {5 * k}s...", flush=True)
            time.sleep(5 * k)


def baixar_sgs(codigo: int, inicio: str = INICIO, fim: str = FIM) -> pd.Series:
    """Baixa uma série diária do SGS em blocos (a API limita a 10 anos por consulta)."""
    url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{c}/dados"
    partes = []
    ini, fim_ts = pd.Timestamp(inicio), pd.Timestamp(fim)
    while ini <= fim_ts:
        fim_bloco = min(ini + pd.DateOffset(years=9), fim_ts)
        params = {"formato": "json",
                  "dataInicial": ini.strftime("%d/%m/%Y"),
                  "dataFinal": fim_bloco.strftime("%d/%m/%Y")}
        partes.append(pd.DataFrame(_get_json_com_tentativas(url.format(c=codigo), params)))
        ini = fim_bloco + pd.Timedelta(days=1)
    df = pd.concat(partes, ignore_index=True)
    s = pd.Series(pd.to_numeric(df["valor"]).values,
                  index=pd.to_datetime(df["data"], format="%d/%m/%Y"), name=str(codigo))
    s.index.name = "data"
    return s[~s.index.duplicated()].sort_index()


def coletar(forcar: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    alvos = {
        "ibov.csv": lambda: baixar_yahoo("^BVSP"),
        "vix.csv": lambda: baixar_yahoo("^VIX")[["fechamento"]],
        **{f"{nome}.csv": (lambda c=cod: baixar_sgs(c).to_frame("valor"))
           for nome, cod in SERIES_SGS.items()},
    }
    for arquivo, funcao in alvos.items():
        caminho = RAW / arquivo
        if caminho.exists() and not forcar:
            print(f"  já existe: {caminho.relative_to(RAIZ)}")
            continue
        try:
            df = funcao()
        except Exception as erro:
            if arquivo == "ibov.csv":
                raise  # sem o Ibovespa não há análise
            # VIX, dólar e Selic não entram nos modelos desta etapa: segue sem eles
            print(f"  AVISO: não foi possível baixar {arquivo} ({type(erro).__name__}). "
                  "A análise continua; essa série só é usada em etapas posteriores.", flush=True)
            continue
        df.to_csv(caminho)
        print(f"  salvo: {caminho.relative_to(RAIZ)} ({len(df)} linhas, "
              f"{df.index.min():%Y-%m-%d} a {df.index.max():%Y-%m-%d})")


# ------------------------------------------------------------ tratamento
def ler_raw(arquivo: str) -> pd.DataFrame:
    return pd.read_csv(RAW / arquivo, index_col="data", parse_dates=True)


def _ler_opcional(arquivo: str, coluna: str, nome: str) -> pd.Series:
    """Série externa opcional: se não foi baixada, devolve série vazia (vira NaN)."""
    if not (RAW / arquivo).exists():
        return pd.Series(dtype=float, name=nome, index=pd.DatetimeIndex([], name="data"))
    return ler_raw(arquivo)[coluna].rename(nome)


def montar_base() -> pd.DataFrame:
    """Alinha tudo ao calendário de pregões da B3 e cria as variáveis do projeto.

    Convenções:
      - retorno r_t = 100 * ln(P_t / P_{t-1})  (em %)
      - séries externas são alinhadas por forward fill (só valores passados)
      - nenhuma variável aqui é defasada; as defasagens são criadas na etapa de
        features, para que a previsão de t+1 use só informação disponível em t.
    """
    ibov = ler_raw("ibov.csv")
    ibov = ibov[ibov["fechamento"].notna()]
    cal = ibov.index  # calendário de pregões da B3

    vix = _ler_opcional("vix.csv", "fechamento", "vix")
    dolar = _ler_opcional("dolar.csv", "valor", "dolar")
    selic = _ler_opcional("selic.csv", "valor", "selic")

    base = pd.DataFrame(index=cal)
    base["ibov"] = ibov["fechamento"]
    # volume zero no Yahoo é dado faltante (dias sem registro), não volume nulo
    base["volume"] = ibov["volume"].replace(0, np.nan)

    # forward fill: valor mais recente conhecido até a data (nunca valores futuros)
    for s in (vix, dolar, selic):
        base[s.name] = s.reindex(cal.union(s.index)).ffill().reindex(cal)

    base["ret"] = 100 * np.log(base["ibov"]).diff()
    base["ret2"] = base["ret"] ** 2
    base["ret_dolar"] = 100 * np.log(base["dolar"]).diff()
    base["log_vix"] = np.log(base["vix"])
    base["log_volume"] = np.log(base["volume"])

    base = base.iloc[1:]  # primeira linha sem retorno
    return base


def relatorio_faltantes(base: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "faltantes": base.isna().sum(),
        "pct": (100 * base.isna().mean()).round(2),
        "primeira_data": base.apply(lambda c: c.first_valid_index()),
    })


# ============================================================================
# MÓDULO 2 — PERDAS, DIEBOLD-MARIANO, HOLM, BOOTSTRAP E MCS
# ============================================================================

# Funções de perda e teste de Diebold-Mariano (Etapa 2).
def _alinhar(y: pd.Series, h: pd.Series):
    df = pd.concat([y.rename("y"), h.rename("h")], axis=1).dropna()
    return df["y"], df["h"]


def perdas_mse(y: pd.Series, h: pd.Series) -> pd.Series:
    y, h = _alinhar(y, h)
    return (y - h) ** 2


def perdas_qlike(y: pd.Series, h: pd.Series) -> pd.Series:
    """QLIKE na forma log(h) + y/h (Patton, 2011).

    Difere de y/h - log(y/h) - 1 só por um termo que não depende da previsão,
    então gera o mesmo ranking e o mesmo teste DM, e aceita y = 0.
    """
    y, h = _alinhar(y, h)
    h = h.clip(lower=1e-8)
    return np.log(h) + y / h


def mse(y, h) -> float:
    return float(perdas_mse(y, h).mean())


def qlike(y, h) -> float:
    return float(perdas_qlike(y, h).mean())


def mincer_zarnowitz(y: pd.Series, h: pd.Series) -> dict:
    """Regressão y = a + b*h: previsão não viesada tem a=0, b=1. Retorna a, b e R²."""
    y, h = _alinhar(y, h)
    res = sm.OLS(y, sm.add_constant(h)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {"a": res.params.iloc[0], "b": res.params.iloc[1], "R2": res.rsquared}


def diebold_mariano(perda_a: pd.Series, perda_b: pd.Series, h: int = 1,
                    lags: int | None = None) -> dict:
    """Teste DM de igual acurácia (H0: E[perda_a - perda_b] = 0).

    Estatística negativa => modelo A tem perda menor que B. Variância de longo
    prazo por Newey-West (núcleo de Bartlett) e correção de Harvey, Leybourne e
    Newbold (1997) para amostras finitas; p-valor bilateral pela t de Student.
    """
    d = (perda_a - perda_b).dropna()
    T = len(d)
    if lags is None:
        lags = max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))
    dc = d - d.mean()
    gamma0 = (dc @ dc) / T
    lrv = gamma0
    for k in range(1, lags + 1):
        gk = (dc.values[k:] @ dc.values[:-k]) / T
        lrv += 2 * (1 - k / (lags + 1)) * gk
    dm = d.mean() / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    est = dm * hln
    p = 2 * stats.t.sf(abs(est), df=T - 1)
    return {"dif_media": d.mean(), "DM": est, "p_valor": p, "T": T}


def tabela_metricas(y: pd.Series, previsoes: dict[str, pd.Series]) -> pd.DataFrame:
    linhas = []
    for nome, h in previsoes.items():
        mz = mincer_zarnowitz(y, h)
        linhas.append({"modelo": nome, "MSE": mse(y, h), "QLIKE": qlike(y, h),
                       "MZ_a": mz["a"], "MZ_b": mz["b"], "MZ_R2": mz["R2"]})
    return pd.DataFrame(linhas).set_index("modelo")


def tabela_dm(y: pd.Series, previsoes: dict[str, pd.Series], referencia: str,
              h: int = 1) -> pd.DataFrame:
    """DM de cada modelo contra a referência, em MSE e QLIKE."""
    linhas = []
    ref = previsoes[referencia]
    for nome, prev in previsoes.items():
        if nome == referencia:
            continue
        for nome_perda, f in [("MSE", perdas_mse), ("QLIKE", perdas_qlike)]:
            r = diebold_mariano(f(y, prev), f(y, ref), h=h)
            linhas.append({"modelo": nome, "perda": nome_perda,
                           "DM": r["DM"], "p_valor": r["p_valor"]})
    return pd.DataFrame(linhas).pivot(index="modelo", columns="perda", values=["DM", "p_valor"])


# ------------------------------------------------- Etapa 3: múltiplas comparações
def holm(pvalores: pd.Series) -> pd.Series:
    """Correção de Holm (1979) para comparações múltiplas (controla o FWER)."""
    from statsmodels.stats.multitest import multipletests

    p = pvalores.dropna()
    ajust = multipletests(p.values, method="holm")[1]
    return pd.Series(ajust, index=p.index).reindex(pvalores.index)


def bootstrap_dm(perda_a: pd.Series, perda_b: pd.Series, reps: int = 2000,
                 semente: int = 42) -> dict:
    """Teste de igual acurácia por bootstrap estacionário em blocos (Politis e Romano, 1994).

    Reamostra o diferencial de perdas d = perda_a - perda_b em blocos de tamanho
    aleatório, preservando a dependência temporal e sem supor normalidade, o que
    importa porque d tem caudas muito pesadas. O tamanho médio do bloco segue
    Politis e White (2004). p-valor bilateral de H0: E[d] = 0.
    """
    from arch.bootstrap import StationaryBootstrap, optimal_block_length

    d = (perda_a - perda_b).dropna()
    bloco = float(optimal_block_length(d.values)["stationary"].iloc[0])
    bloco = max(bloco, 1.0)
    bs = StationaryBootstrap(bloco, d.values, seed=semente)
    medias = np.array([dados[0][0].mean() for dados in bs.bootstrap(reps)])
    dbar = d.mean()
    p = np.mean(np.abs(medias - dbar) >= abs(dbar))
    return {"dif_media": dbar, "bloco_medio": bloco, "p_valor": p,
            # intervalo bootstrap básico: 2*dbar - quantis da distribuição bootstrap
            "IC95_inf": 2 * dbar - np.quantile(medias, 0.975),
            "IC95_sup": 2 * dbar - np.quantile(medias, 0.025)}


def tabela_comparacoes(y: pd.Series, previsoes: dict[str, pd.Series], referencia: str,
                       reps: int = 2000) -> pd.DataFrame:
    """DM (HLN) e bootstrap em blocos de cada modelo contra a referência, com Holm.

    A família de Holm é formada por todos os testes de uma mesma perda (um por
    modelo comparado com a referência).
    """
    linhas = []
    ref = previsoes[referencia]
    for nome, prev in previsoes.items():
        if nome == referencia:
            continue
        for nome_perda, f in [("MSE", perdas_mse), ("QLIKE", perdas_qlike)]:
            la, lb = f(y, prev), f(y, ref)
            dm = diebold_mariano(la, lb, h=1)
            bs = bootstrap_dm(la, lb, reps=reps)
            linhas.append({"modelo": nome, "perda": nome_perda, "dif_media": dm["dif_media"],
                           "DM": dm["DM"], "p_DM": dm["p_valor"], "p_bootstrap": bs["p_valor"],
                           "bloco_medio": bs["bloco_medio"]})
    tab = pd.DataFrame(linhas)
    for col in ["p_DM", "p_bootstrap"]:
        tab[col + "_Holm"] = tab.groupby("perda")[col].transform(holm)
    return tab.set_index(["perda", "modelo"]).sort_index()


def model_confidence_set(y: pd.Series, previsoes: dict[str, pd.Series], perda: str = "QLIKE",
                         nivel: float = 0.10, reps: int = 2000, semente: int = 42) -> pd.DataFrame:
    """Model Confidence Set de Hansen, Lunde e Nason (2011), com bootstrap estacionário.

    Retorna o p-valor do MCS de cada modelo; os modelos com p-valor >= `nivel`
    formam o conjunto de melhores modelos ao nível de confiança 1 - nivel.
    """
    from arch.bootstrap import MCS, optimal_block_length

    f = perdas_qlike if perda == "QLIKE" else perdas_mse
    L = pd.DataFrame({k: f(y, v) for k, v in previsoes.items()}).dropna()
    bloco = int(np.ceil(optimal_block_length(L.mean(axis=1).values)["stationary"].iloc[0]))
    mcs = MCS(L, size=nivel, reps=reps, block_size=max(bloco, 1), method="R",
              bootstrap="stationary", seed=semente)
    mcs.compute()
    out = mcs.pvalues.rename(columns={"Pvalue": "p_MCS"})
    out["no_MCS"] = out["p_MCS"] >= nivel
    out["perda_media"] = L.mean()
    return out.sort_values("perda_media")


# ------------------------------------------------ Etapa 3: backtest de Value-at-Risk
def backtest_var(ret_seguinte: pd.Series, h: pd.Series, alfa: float = 0.01) -> dict:
    """Backtest do VaR de um dia ao nível alfa, com VaR_t = −Φ⁻¹(alfa)·√h(t+1|t).

    A mesma regra (média zero, quantil normal) vale para todos os modelos, de modo
    que só a previsão da variância muda. ret_seguinte é r_{t+1}, indexado pela origem t.
    Retorna a taxa de violações, os testes de Kupiec (1995; cobertura incondicional),
    de Christoffersen (1998; independência e cobertura condicional) e a perda
    quantílica média (tick loss), que ordena os modelos por qualidade do quantil.
    """
    df = pd.concat([ret_seguinte.rename("r"), h.rename("h")], axis=1).dropna()
    q = stats.norm.ppf(alfa) * np.sqrt(df["h"])          # quantil previsto (negativo)
    I = (df["r"] < q).astype(int).values
    T, x = len(I), int(I.sum())
    pi = x / T

    def _ll(p, k, n):  # log-verossimilhança de Bernoulli, com 0·log 0 = 0
        out = 0.0
        if k > 0:
            out += k * np.log(p)
        if n - k > 0:
            out += (n - k) * np.log(1 - p)
        return out

    lr_uc = -2 * (_ll(alfa, x, T) - _ll(pi, x, T))
    # Christoffersen: transições da cadeia de Markov de primeira ordem
    a, b = I[:-1], I[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p1 = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (_ll(p1, n01 + n11, n00 + n01 + n10 + n11)
                   - _ll(p01, n01, n00 + n01) - _ll(p11, n11, n10 + n11))
    lr_cc = lr_uc + lr_ind
    tick = np.mean((alfa - (df["r"].values < q.values)) * (df["r"].values - q.values))
    return {"violacoes": x, "taxa": pi, "LR_uc": lr_uc, "p_Kupiec": stats.chi2.sf(lr_uc, 1),
            "LR_ind": lr_ind, "p_ind": stats.chi2.sf(lr_ind, 1), "LR_cc": lr_cc,
            "p_cc": stats.chi2.sf(lr_cc, 2), "perda_quantilica": tick, "T": T}


def tabela_var(ret_seguinte: pd.Series, previsoes: dict[str, pd.Series],
               alfas=(0.01, 0.05)) -> pd.DataFrame:
    linhas = []
    for alfa in alfas:
        for nome, h in previsoes.items():
            linhas.append({"alfa": alfa, "modelo": nome, **backtest_var(ret_seguinte, h, alfa)})
    return pd.DataFrame(linhas).set_index(["alfa", "modelo"])


def perdas_quantilicas(ret_seguinte: pd.Series, h: pd.Series, alfa: float) -> pd.Series:
    """Perda quantílica (tick loss) diária do VaR normal: (alfa − 1[r < q])·(r − q)."""
    df = pd.concat([ret_seguinte.rename("r"), h.rename("h")], axis=1).dropna()
    q = stats.norm.ppf(alfa) * np.sqrt(df["h"])
    return (alfa - (df["r"] < q).astype(float)) * (df["r"] - q)


# ============================================================================
# MÓDULO 3 — FEATURES, ALVO, GARCH E RANDOM FOREST
# ============================================================================

# Features, variável-alvo e modelos de previsão de volatilidade (Etapa 2).
#
# Variável-alvo (única, para todos os modelos): a variância condicional do retorno
# do dia seguinte, avaliada pela proxy r²_{t+1}.
#
# Convenção de tempo: cada linha t contém só informação conhecida no fechamento do
# pregão t; a previsão feita em t refere-se a t+1.
#
# Mesmas condições para todos os modelos: GARCH e random forest usam a mesma janela
# móvel de estimação (JANELA pregões), o mesmo período de teste e o mesmo alvo.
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


# ============================================================================
# MÓDULO 4 — REDE LSTM
# ============================================================================

# Rede LSTM para prever a variância do retorno do dia seguinte (Etapa 3).
#
# Mesmas condições do Quadro 2: mesma variável-alvo (variância de t+1, avaliada por
# r²(t+1)), mesma janela móvel de estimação (JANELA pregões), reestimação no início
# de cada mês, hiperparâmetros escolhidos pela QLIKE na validação 2017–2019, teste
# 2020–2025.
#
# Desenho:
#   - entrada: sequência dos últimos SEQ = 22 pregões (t-21..t) de cada feature;
#   - saída: ln h(t+1|t); a previsão h = exp(saída) é sempre positiva;
#   - perda de treino: QLIKE, ln h + r²/h. É a log-verossimilhança gaussiana a
#     menos de constantes, a mesma perda usada na avaliação, e é robusta a
#     proxies ruidosas (Patton, 2011);
#   - features padronizadas com média e desvio da janela de treino (sem olhar o
#     futuro);
#   - parada antecipada usando os últimos 10% da janela (em ordem cronológica)
#     como validação interna;
#   - a cada mês a rede é reestimada na janela atualizada partindo dos pesos do mês
#     anterior (warm start), só para reduzir o custo computacional.
SEQ = 22
GRADE_LSTM = {"oculto": [8, 16, 32], "lr": [1e-3, 3e-3]}


def features_lstm(base: pd.DataFrame, exogenas: bool = False) -> pd.DataFrame:
    """Features por pregão; a sequência de t-21..t forma a entrada da origem t."""
    F = pd.DataFrame(index=base.index)
    F["ret"] = base["ret"]
    F["log_r2"] = np.log(base["ret2"] + 0.01)
    if exogenas:
        F["log_vix_l1"] = base["log_vix"].shift(1)   # VIX fecha depois da B3
        F["dlog_vix_l1"] = base["log_vix"].diff().shift(1)
        F["ret_dolar"] = base["ret_dolar"]
        F["abs_ret_dolar"] = base["ret_dolar"].abs()
        F["selic"] = base["selic"]
        F["dselic_22"] = base["selic"].diff(22)
    return F


class _Rede(nn.Module):
    def __init__(self, n_entrada: int, oculto: int):
        super().__init__()
        self.lstm = nn.LSTM(n_entrada, oculto, batch_first=True)
        self.saida = nn.Linear(oculto, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.saida(o[:, -1, :]).squeeze(-1)  # ln h, antes do deslocamento


def _qlike_torch(log_h, y):
    return (log_h + y * torch.exp(-log_h)).mean()


class PrevisorLSTM:
    def __init__(self, oculto: int = 16, lr: float = 1e-3, semente: int = 42,
                 max_epocas: int = 150, paciencia: int = 15, lote: int = 128):
        self.oculto, self.lr, self.semente = oculto, lr, semente
        self.max_epocas, self.paciencia, self.lote = max_epocas, paciencia, lote
        self.rede = None

    # ------------------------------------------------------------- dados
    def _sequencias(self, F: np.ndarray, idx_origens: np.ndarray) -> np.ndarray:
        return np.stack([F[i - SEQ + 1:i + 1] for i in idx_origens])

    def _preparar(self, F_df: pd.DataFrame, y: pd.Series, origens: pd.DatetimeIndex):
        pos = F_df.index.get_indexer(origens)
        Z = ((F_df.values - self.mu) / self.sd).astype(np.float32)
        X = self._sequencias(Z, pos)
        yy = y.loc[origens].values.astype(np.float32)
        return torch.from_numpy(X), torch.from_numpy(yy)

    # ------------------------------------------------------------ treino
    def ajustar(self, F_df: pd.DataFrame, y: pd.Series, origens_treino: pd.DatetimeIndex,
                continuar: bool = False, max_epocas: int | None = None):
        """Treina com as origens dadas (todas com alvo já observado)."""
        torch.manual_seed(self.semente)
        np.random.seed(self.semente)
        bloco = F_df.loc[origens_treino[0] - pd.Timedelta(days=60):origens_treino[-1]]
        self.mu = bloco.mean().values
        self.sd = bloco.std().replace(0, 1).values
        self.desloc = float(np.log(y.loc[origens_treino].mean()))

        X, Y = self._preparar(F_df, y, origens_treino)
        n_val = max(50, int(0.1 * len(Y)))
        Xtr, Ytr, Xva, Yva = X[:-n_val], Y[:-n_val], X[-n_val:], Y[-n_val:]

        if self.rede is None or not continuar:
            self.rede = _Rede(X.shape[-1], self.oculto)
        opt = torch.optim.Adam(self.rede.parameters(), lr=self.lr, weight_decay=1e-4)
        melhor, melhor_estado, sem_melhora = np.inf, None, 0
        gerador = torch.Generator().manual_seed(self.semente)
        for _ in range(max_epocas or self.max_epocas):
            self.rede.train()
            ordem = torch.randperm(len(Ytr), generator=gerador)
            for k in range(0, len(Ytr), self.lote):
                b = ordem[k:k + self.lote]
                opt.zero_grad()
                perda = _qlike_torch(self.rede(Xtr[b]) + self.desloc, Ytr[b])
                perda.backward()
                nn.utils.clip_grad_norm_(self.rede.parameters(), 1.0)
                opt.step()
            self.rede.eval()
            with torch.no_grad():
                pv = _qlike_torch(self.rede(Xva) + self.desloc, Yva).item()
            if pv < melhor - 1e-5:
                melhor, melhor_estado, sem_melhora = pv, copy.deepcopy(self.rede.state_dict()), 0
            else:
                sem_melhora += 1
                if sem_melhora >= self.paciencia:
                    break
        self.rede.load_state_dict(melhor_estado)
        return self

    def prever(self, F_df: pd.DataFrame, origens: pd.DatetimeIndex) -> pd.Series:
        pos = F_df.index.get_indexer(origens)
        Z = ((F_df.values - self.mu) / self.sd).astype(np.float32)
        X = torch.from_numpy(self._sequencias(Z, pos))
        self.rede.eval()
        with torch.no_grad():
            log_h = self.rede(X).numpy() + self.desloc
        return pd.Series(np.exp(log_h), index=origens)


# ------------------------------------------------------------------ janelas
def _origens_treino(F_df: pd.DataFrame, y: pd.Series, inicio_previsao: pd.Timestamp,
                    janela: int | None) -> pd.DatetimeIndex:
    """Origens t < inicio_previsao com sequência completa e alvo observado.

    janela=None usa todas as origens desde o início (janela expansiva).
    """
    validas = F_df.notna().all(axis=1) & y.notna()
    completas = validas.rolling(SEQ).sum() == SEQ        # 22 dias de features sem NaN
    orig = F_df.index[(completas & y.notna()).values & (F_df.index < inicio_previsao)]
    return orig if janela is None else orig[-janela:]


def ajustar_lstm_validacao(F_df, y, perda, fim_treino, inicio_valid, fim_valid,
                           janela, progresso=True):
    orig_tr = _origens_treino(F_df, y, pd.Timestamp(fim_treino) + pd.Timedelta(days=1), janela)
    orig_va = F_df.loc[inicio_valid:fim_valid].index
    linhas = []
    for oculto, lr in itertools.product(*GRADE_LSTM.values()):
        m = PrevisorLSTM(oculto=oculto, lr=lr).ajustar(F_df, y, orig_tr)
        p = m.prever(F_df, orig_va)
        linhas.append({"oculto": oculto, "lr": lr, "perda_valid": perda(y.loc[orig_va], p)})
        if progresso:
            print(f"  LSTM validação: oculto={oculto}, lr={lr} -> QLIKE {linhas[-1]['perda_valid']:.4f}",
                  flush=True)
    tab = pd.DataFrame(linhas).sort_values("perda_valid").reset_index(drop=True)
    return {"oculto": int(tab.loc[0, "oculto"]), "lr": float(tab.loc[0, "lr"])}, tab


def prever_lstm_teste(F_df, y, params, inicio_teste, fim_teste, janela,
                      epocas_mensais: int = 40, progresso=True) -> pd.Series:
    """Reestima no início de cada mês na janela (móvel ou expansiva) e prevê o mês."""
    orig_te = F_df.loc[inicio_teste:fim_teste].index
    modelo, prevs = PrevisorLSTM(**params), []
    meses = list(pd.Series(orig_te, index=orig_te).groupby(orig_te.to_period("M")))
    for n, (_, datas) in enumerate(meses):
        origens_mes = pd.DatetimeIndex(datas.values)
        orig_tr = _origens_treino(F_df, y, origens_mes[0], janela)
        primeira = n == 0
        modelo.ajustar(F_df, y, orig_tr, continuar=not primeira,
                       max_epocas=None if primeira else epocas_mensais)
        prevs.append(modelo.prever(F_df, origens_mes))
        if progresso and (n + 1) % 12 == 0:
            print(f"  LSTM: {n + 1}/{len(meses)} meses", flush=True)
    return pd.concat(prevs).rename("LSTM")


# ============================================================================
# ANÁLISE — executada na ordem abaixo
# ============================================================================


RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
torch.set_num_threads(max(1, torch.get_num_threads()))

FIG = RAIZ / "figures"; FIG.mkdir(exist_ok=True)
RES = RAIZ / "results"; RES.mkdir(exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
COR = {"GARCH": "#1f4e79", "RF": "#c55a11", "proxy": "#a6a6a6"}

def salvar(fig, nome):
    fig.savefig(FIG / f"{nome}.png")
    plt.show()


# ## 1. Volatilidade condicional, volatilidade realizada e a variável-alvo
#
#  A volatilidade condicional \sigma^2_{t+1|t} = \mathrm{Var}(r_{t+1}\mid \mathcal{F}_t) é a variância do retorno de amanhã dada a informação disponível hoje. É ela que o GARCH modela e que todos os modelos deste projeto vão prever. Ela não é observável.
#  A volatilidade realizada é uma medida construída depois dos fatos, a partir dos retornos observados. Com dados diários, a medida mais simples para um dia é o retorno ao quadrado r^2_{t+1}. Como E[r^2_{t+1}\mid\mathcal{F}_t] \approx \sigma^2_{t+1|t} (com média diária desprezível), r^2_{t+1} é uma proxy não viesada, mas muito ruidosa, da variância condicional (Andersen e Bollerslev, 1998).
#
# Variável-alvo (única): a variância condicional de t+1. Cada modelo produz uma previsão \hat h_{t+1|t} na origem t, em %², e todas são avaliadas contra a mesma proxy, r^2_{t+1}.
#
# O ruído da proxy não favorece nenhum modelo quando a função de perda é robusta no sentido de Patton (2011). Esse é o caso do MSE e da QLIKE, que ordenam os modelos como se a variância verdadeira fosse observada. O desvio-padrão em janela de 5 dias da proposta original foi abandonado: ele mede outro horizonte e não é comparável a uma previsão de um dia.
etapa("1. Volatilidade condicional, volatilidade realizada e a variável-alvo")

# ## 2. Coleta e tratamento dos dados
#
# | Variável | Fonte | Código | Uso |
# |---|---|---|---|
# | Fechamento do Ibovespa | Yahoo Finance (yfinance) | ^BVSP | Retornos, variável-alvo e features dos modelos desta etapa |
# | VIX | Yahoo Finance (yfinance) | ^VIX | Exógena; etapa posterior |
# | Dólar comercial (PTAX venda) | BCB/SGS | série 1 | Exógena; etapa posterior |
# | Meta Selic (% a.a.) | BCB/SGS | série 432 | Exógena; etapa posterior |
#
# Tratamento (src/coleta.py): o calendário de referência são os pregões da B3. As séries externas são alinhadas por forward fill (só valores passados). O retorno é r_t = 100\,\ln(P_t/P_{t-1}), em %.
#
# LGPD: só são usadas séries públicas e agregadas de preços e indicadores. Nenhum dado pessoal, registro de corretora ou histórico individual de operações é acessado.
etapa("2. Coleta e tratamento dos dados")

coletar()                 # usa os CSV de data/raw/ se já existirem
base = montar_base()
(RAIZ / "data" / "processed").mkdir(parents=True, exist_ok=True)
base.to_csv(RAIZ / "data" / "processed" / "base.csv")
print(f"{len(base)} pregões, de {base.index.min():%d/%m/%Y} a {base.index.max():%d/%m/%Y}")
mostrar(base[["ibov", "ret", "ret2"]].head())


# ### 2.1 Cobertura e consistência da série do Ibovespa
# Antes de usar a série do Yahoo Finance, conferimos lacunas de calendário, valores faltantes, preços não positivos e retornos extremos.
etapa("2.1 Cobertura e consistência da série do Ibovespa")

gaps = base.index.to_series().diff().dt.days
checagem = pd.Series({
    "pregões": len(base),
    "fechamentos faltantes": int(base["ibov"].isna().sum()),
    "fechamentos não positivos": int((base["ibov"] <= 0).sum()),
    "datas duplicadas": int(base.index.duplicated().sum()),
    "pregões por ano (mín)": int(base.groupby(base.index.year).size().min()),
    "pregões por ano (máx)": int(base.groupby(base.index.year).size().max()),
    "maior intervalo entre pregões (dias)": int(gaps.max()),
})
print(checagem.to_string())
print(f"\nMaior intervalo em {gaps.idxmax().date()} (Carnaval).")
print("\n10 maiores retornos absolutos (%):")
mostrar(base["ret"].abs().nlargest(10).round(2).to_frame("|r| (%)").T)


# A série está completa no calendário da B3, sem fechamentos faltantes, duplicados ou não positivos. Os dez maiores movimentos se concentram em outubro de 2008 e em março de 2020 (circuit breakers). São eventos reais e informativos para a volatilidade, por isso não são removidos nem winsorizados.

# ## 3. Análise exploratória
#
# ### 3.1 Preço, retornos e divisão da amostra
# Divisão cronológica, nunca embaralhada: treino 2005–2016, validação 2017–2019 (hiperparâmetros) e teste 2020–2025 (avaliação fora da amostra).
etapa("3. Análise exploratória")

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(base["ibov"] / 1000, color="#1f4e79", lw=0.9)
ax[0].set_ylabel("Ibovespa (mil pontos)")
ax[1].plot(base["ret"], color="#1f4e79", lw=0.5)
ax[1].set_ylabel("Retorno diário (%)")
for a in ax:
    a.axvspan(pd.Timestamp(INICIO_VALID), pd.Timestamp(FIM_VALID), color="#ffd966", alpha=0.25, lw=0)
    a.axvspan(pd.Timestamp(INICIO_TESTE), pd.Timestamp(FIM_TESTE), color="#c55a11", alpha=0.12, lw=0)
for x, txt in [("2010-06-01", "treino"), ("2018-07-01", "validação"), ("2023-01-01", "teste")]:
    ax[0].text(pd.Timestamp(x), ax[0].get_ylim()[1] * 0.9, txt, ha="center")
salvar(fig, "fig1_ibov_retornos")


# ### 3.2 Estatísticas descritivas
etapa("3.2 Estatísticas descritivas")

def descritivas(s):
    s = s.dropna()
    jb = stats.jarque_bera(s)
    return pd.Series({"N": len(s), "média": s.mean(), "desvio-padrão": s.std(),
                      "mín": s.min(), "máx": s.max(), "assimetria": stats.skew(s),
                      "curtose": stats.kurtosis(s, fisher=False),
                      "Jarque-Bera": jb.statistic, "p-valor JB": jb.pvalue})

periodos = {"Amostra completa": base["ret"],
            "Treino 2005–16": base["ret"][:FIM_TREINO],
            "Validação 2017–19": base["ret"][INICIO_VALID:FIM_VALID],
            "Teste 2020–25": base["ret"][INICIO_TESTE:]}
tab_desc = pd.DataFrame({k: descritivas(v) for k, v in periodos.items()})
tab_desc.to_csv(RES / "tab1_descritivas.csv")
mostrar(tab_desc)


r = base["ret"]
z = (r - r.mean()) / r.std()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(z, bins=120, density=True, color="#4a90c2", alpha=0.8, label="retornos padronizados")
x = np.linspace(-8, 8, 400)
ax[0].plot(x, stats.norm.pdf(x), color="k", lw=1.2, label="normal padrão")
ax[0].set_xlim(-8, 8); ax[0].set_yscale("log"); ax[0].set_ylim(1e-4, 1)
ax[0].set_title("Densidade (escala log)", loc="left"); ax[0].legend(fontsize=8)
stats.probplot(z, dist="norm", plot=ax[1])
ax[1].get_lines()[0].set(markersize=2, color="#4a90c2"); ax[1].get_lines()[1].set(color="k")
ax[1].set_title("QQ-plot contra a normal", loc="left")
salvar(fig, "fig2_distribuicao")


# ### 3.3 Agrupamento de volatilidade
# Os retornos quase não têm autocorrelação, mas os retornos ao quadrado têm autocorrelação forte e persistente. É essa dependência que torna a variância de amanhã previsível e que os dois modelos tentam explorar.
etapa("3.3 Agrupamento de volatilidade")

nl = 40
banda = 1.96 / np.sqrt(len(r))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a, serie, titulo in [(ax[0], r, "Retornos $r_t$"), (ax[1], r**2, "Retornos ao quadrado $r_t^2$")]:
    a.bar(range(1, nl + 1), acf(serie, nlags=nl, fft=True)[1:], color="#1f4e79", width=0.6)
    a.axhspan(-banda, banda, color="#c55a11", alpha=0.15, lw=0)
    a.set_title(titulo, loc="left"); a.set_xlabel("defasagem (pregões)")
ax[0].set_ylabel("autocorrelação")
salvar(fig, "fig3_acf")

lb_r, lb_r2 = acorr_ljungbox(r, lags=[5, 10, 22]), acorr_ljungbox(r**2, lags=[5, 10, 22])
lm = het_arch(r - r.mean(), nlags=5)
tab_dep = pd.DataFrame({"Q (r)": lb_r["lb_stat"], "p (r)": lb_r["lb_pvalue"],
                        "Q (r²)": lb_r2["lb_stat"], "p (r²)": lb_r2["lb_pvalue"]})
tab_dep.index.name = "Ljung-Box, defasagens"
tab_dep.to_csv(RES / "tab2_ljungbox.csv")
print(f"Teste ARCH-LM de Engle (5 defasagens): LM = {lm[0]:.1f}, p-valor = {lm[1]:.2e}")
mostrar(tab_dep)


# ### 3.4 Efeito alavancagem
# Correlação entre o retorno de hoje e o retorno ao quadrado de k dias à frente. Valores negativos indicam que quedas aumentam mais a volatilidade futura do que altas de mesmo tamanho (Cont, 2001).
etapa("3.4 Efeito alavancagem")

ks = range(1, 23)
corr_alav = pd.Series([r.corr((r**2).shift(-k)) for k in ks], index=ks)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(corr_alav.index, corr_alav.values, color="#c55a11", width=0.6)
ax.axhspan(-banda, banda, color="#7f7f7f", alpha=0.2, lw=0)
ax.set_xlabel("k (pregões à frente)"); ax.set_ylabel(r"corr($r_t$, $r^2_{t+k}$)")
salvar(fig, "fig4_alavancagem")
mostrar(corr_alav.head(5).round(3).to_frame("corr").T)


# ### 3.5 Estacionariedade (teste ADF)
etapa("3.5 Estacionariedade (teste ADF)")

series_adf = {"ln(Ibovespa)": np.log(base["ibov"]), "retorno": base["ret"], "retorno²": base["ret2"]}
linhas = []
for nome, s in series_adf.items():
    est, p, lags, *_ = adfuller(s.dropna(), autolag="AIC", regression="c")
    linhas.append({"série": nome, "estatística ADF": est, "p-valor": p, "defasagens": lags,
                   "conclusão (5%)": "estacionária" if p < 0.05 else "raiz unitária"})
tab_adf = pd.DataFrame(linhas).set_index("série")
tab_adf.to_csv(RES / "tab3_adf.csv")
mostrar(tab_adf)


# O nível do índice tem raiz unitária; os retornos e os retornos ao quadrado são estacionários. Por isso os dois modelos trabalham com retornos.

# ### 3.6 A variável-alvo e as features do random forest
# O random forest recebe, na origem t, apenas a história do próprio Ibovespa: r^2_t, \dots, r^2_{t-4}, a variância média dos últimos 5 e 22 pregões (componentes semanal e mensal, como no modelo HAR de Corsi, 2009), o retorno r_t (sinal, por causa do efeito alavancagem) e |r_t|. É o mesmo conjunto de informação do GARCH, apresentado de forma não paramétrica.
etapa("3.6 A variável-alvo e as features do random forest")

X = montar_features(base)
y = montar_alvo(base)
cor = (X.loc[:FIM_TREINO, FEATURES_UNIVARIADAS]
       .corrwith(y.loc[:FIM_TREINO], method="spearman").sort_values(ascending=False)
       .to_frame("Spearman com r²(t+1), treino"))
mostrar(cor)


# ## 4. Modelagem
#
# ### 4.1 GARCH(1,1) na amostra de treino
# r_t = \mu + \varepsilon_t,\quad \varepsilon_t = \sigma_t z_t,\quad z_t\sim N(0,1),\quad \sigma^2_t = \omega + \alpha\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}
# A persistência é \alpha+\beta, e a meia-vida de um choque é \ln(0{,}5)/\ln(\alpha+\beta) pregões.
etapa("4. Modelagem")

res_tr = arch_model(base["ret"][:FIM_TREINO], mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
p_, t_ = res_tr.params, res_tr.tvalues
pers = p_["alpha[1]"] + p_["beta[1]"]
z_tr = res_tr.std_resid.dropna()
tab_garch = pd.Series({
    **{k: f"{p_[k]:.4f} ({t_[k]:.2f})" for k in p_.index},
    "α+β": f"{pers:.4f}",
    "meia-vida (pregões)": f"{np.log(0.5) / np.log(pers):.1f}",
    "vol. incondicional anual (%)": f"{np.sqrt(252 * p_['omega'] / (1 - pers)):.1f}",
    "log-verossimilhança": f"{res_tr.loglikelihood:.1f}",
    "Ljung-Box z² (10) p-valor": f"{acorr_ljungbox(z_tr**2, lags=[10])['lb_pvalue'].iloc[0]:.3f}",
    "ARCH-LM z (5) p-valor": f"{het_arch(z_tr, nlags=5)[1]:.3f}",
}).to_frame("GARCH(1,1)")
tab_garch.to_csv(RES / "tab4_garch_treino.csv")
print("Coeficientes com estatística t robusta entre parênteses")
mostrar(tab_garch)


# Volatilidade condicional (GARCH) contra a proxy realizada r², no treino
cond = res_tr.conditional_volatility ** 2
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(base["ret2"][:FIM_TREINO], color=COR["proxy"], lw=0.5, label=r"proxy realizada $r^2_t$")
ax.plot(cond, color=COR["GARCH"], lw=1, label=r"variância condicional do GARCH $\sigma^2_{t|t-1}$")
ax.set_yscale("log"); ax.set_ylim(1e-3, 300); ax.set_ylabel("%² (escala log)")
ax.legend(loc="upper right", fontsize=8)
salvar(fig, "fig5_condicional_vs_realizada")


# A Figura 5 ilustra a distinção da seção 1: a variância condicional (linha azul) é suave e persistente, enquanto a proxy realizada r^2_t oscila várias ordens de grandeza em torno dela. É por isso que o erro de previsão medido com r^2_{t+1} é sempre grande em nível, para qualquer modelo, e que o que importa é a comparação relativa entre modelos com perdas robustas.

# ### 4.2 Mesmas condições para os dois modelos
#
# | | GARCH(1,1) | Random forest |
# |---|---|---|
# | Informação | só a série do Ibovespa até t | só a série do Ibovespa até t |
# | Alvo | variância de t+1 | variância de t+1 (treinado em r^2_{t+1}) |
# | Janela de estimação | móvel, 2.500 pregões | móvel, 2.500 pregões |
# | Reestimação no teste | a cada pregão | no início de cada mês |
# | Escolha de especificação | fixa: GARCH(1,1) normal | hiperparâmetros pela QLIKE na validação 2017–2019 |
# | Teste | 2020–2025 | 2020–2025 |
#
# O random forest é reestimado mensalmente, e não diariamente, por custo computacional. Entre reestimações, as previsões continuam usando as features atualizadas de cada dia; só os parâmetros ficam fixos durante o mês.
etapa("4.2 Mesmas condições para os dois modelos")

arq = RES / "prev_GARCH.csv"
if arq.exists():
    prev_garch = pd.read_csv(arq, index_col=0, parse_dates=True).iloc[:, 0].rename("GARCH")
    par_garch = pd.read_csv(RES / "params_GARCH.csv", index_col=0, parse_dates=True)
else:
    prev_garch, par_garch = prever_garch_rolling(base["ret"], INICIO_TESTE, FIM_TESTE)
    prev_garch.to_csv(arq); par_garch.to_csv(RES / "params_GARCH.csv")
print(f"{len(prev_garch)} previsões do GARCH")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(par_garch["alpha[1]"], color="#c55a11"); ax[0].set_title("α", loc="left")
ax[1].plot(par_garch["alpha[1]"] + par_garch["beta[1]"], color="#1f4e79"); ax[1].set_title("persistência α+β", loc="left")
salvar(fig, "fig6_params_garch")


melhor_rf, grade_rf = ajustar_rf_validacao(X, y, FEATURES_UNIVARIADAS, qlike)
grade_rf.to_csv(RES / "tab5_grade_rf.csv", index=False)
print("Hiperparâmetros escolhidos (menor QLIKE na validação 2017–2019):", melhor_rf)
mostrar(grade_rf.head(8))


prev_rf, modelo_rf = prever_rf_teste(X, y, FEATURES_UNIVARIADAS, melhor_rf)
prev_rf.to_csv(RES / "prev_RF.csv")
print(f"{len(prev_rf)} previsões do RF; mínimo = {prev_rf.min():.3f} (todas positivas: {(prev_rf > 0).all()})")

imp = pd.Series(modelo_rf.feature_importances_, index=modelo_rf.feature_names_in_).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(imp.index, imp.values, color="#c55a11")
ax.set_xlabel("importância (redução média de impureza), último modelo estimado (dez/2025)")
salvar(fig, "fig7_importancia_rf")


# ## 5. Novos modelos da Etapa 3
#
# ### 5.1 Função auxiliar de cache
# Cada previsão fora da amostra é salva em results/prev_<nome>.csv. Se o arquivo existe, é lido em vez de recalculado.
etapa("5. Novos modelos da Etapa 3")

def em_cache(nome, funcao):
    arq = RES / f"prev_{nome}.csv"
    if arq.exists():
        return pd.read_csv(arq, index_col=0, parse_dates=True).iloc[:, 0].rename(nome)
    print(f"Calculando {nome}...", flush=True)
    s = funcao().rename(nome)
    s.to_csv(arq)
    return s

prev = {"GARCH": prev_garch.rename("GARCH"), "RF": prev_rf.rename("RF")}


# ### 5.2 GJR-GARCH(1,1)
# \sigma^2_t = \omega + (\alpha + \gamma\,\mathbb{1}[\varepsilon_{t-1}<0])\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}
# O termo \gamma deixa um choque negativo aumentar a variância mais que um positivo de mesmo tamanho (Glosten, Jagannathan e Runkle, 1993), o efeito alavancagem documentado na seção 3.4. Primeiro, a estimação no treino, comparada com o GARCH simétrico.
etapa("5.2 GJR-GARCH(1,1)")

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
mostrar(tab_gjr)


prev["GJR"] = em_cache("GJR", lambda: prever_garch_rolling(
    base["ret"], INICIO_TESTE, FIM_TESTE, assimetrico=True)[0])
print(f"{len(prev['GJR'])} previsões do GJR-GARCH")


# ### HAR linear: mesma informação do RF, forma funcional linear
# Prometido no relatório da Etapa 2 como referência intermediária entre o GARCH e o ML. O HAR (Corsi, 2009) prevê h_{t+1} = b_0 + b_1 r^2_t + b_2\,rv5_t + b_3\,rv22_t. As três variáveis estão entre as do random forest, e o HAR segue as mesmas condições do RF (janela de 2.500 pregões, reestimação no início de cada mês). Só a forma funcional muda: linear, e portanto capaz de extrapolar. Os coeficientes são estimados por quase-máxima verossimilhança gaussiana (minimizando a QLIKE, o mesmo critério do GARCH e da LSTM) e restritos a valores não negativos, como no GARCH. A versão por MQO em níveis é instável: a reestimação de abril de 2020 produz previsões perto de zero logo depois do choque.
etapa("HAR linear: mesma informação do RF, forma funcional linear")

prev["HAR"] = em_cache("HAR", lambda: prever_har_teste(X, y)[0])
_, coef_har = prever_har_teste(X, y)
coef_har.to_csv(RES / "e3_har_coeficientes.csv")
har_mqo, _ = prever_har_teste(X, y, metodo="mqo")
y_tmp = y.loc[prev["HAR"].index]
print(f"HAR (QML): {len(prev['HAR'])} previsões; QLIKE {qlike(y_tmp, prev['HAR']):.4f}; "
      f"máximo em mar/2020 {prev['HAR'].loc['2020-03'].max():.1f} %²")
print(f"HAR (MQO, só para comparação): QLIKE {qlike(y_tmp, har_mqo):.4f}; MSE {mse(y_tmp, har_mqo):.2f}")
mostrar(coef_har.describe().round(3))


# ### 5.3 LSTM
# Rede recorrente com uma camada LSTM e uma saída linear (src/lstm.py). Na origem t, a entrada é a sequência dos últimos 22 pregões de r_t e \ln(r^2_t + 0{,}01), padronizados com a média e o desvio da janela de treino: a mesma informação do GARCH e do RF. A saída é \ln \hat h_{t+1|t}, de modo que a previsão é sempre positiva, e a rede é treinada minimizando a QLIKE, a mesma perda da avaliação. A parada antecipada usa os últimos 10% da janela, em ordem cronológica.
#
# Mesmas condições do Quadro 2: janela móvel de 2.500 pregões, reestimação no início de cada mês (partindo dos pesos do mês anterior, só para reduzir o custo), hiperparâmetros (tamanho da camada oculta e taxa de aprendizado) escolhidos pela QLIKE na validação 2017–2019 e teste 2020–2025.
etapa("5.3 LSTM")

F_uni = features_lstm(base, exogenas=False)
arq_hp = RES / "e3_lstm_hiperparametros.csv"
if arq_hp.exists():
    grade_lstm = pd.read_csv(arq_hp)
else:
    _, grade_lstm = ajustar_lstm_validacao(F_uni, y, qlike, FIM_TREINO,
                                                INICIO_VALID, FIM_VALID, JANELA)
    grade_lstm.to_csv(arq_hp, index=False)
hp_lstm = {"oculto": int(grade_lstm.loc[0, "oculto"]), "lr": float(grade_lstm.loc[0, "lr"])}
print("Hiperparâmetros escolhidos:", hp_lstm)
mostrar(grade_lstm)


prev["LSTM"] = em_cache("LSTM", lambda: prever_lstm_teste(
    F_uni, y, hp_lstm, INICIO_TESTE, FIM_TESTE, JANELA))
print(f"{len(prev['LSTM'])} previsões da LSTM; mínimo {prev['LSTM'].min():.3f}, máximo {prev['LSTM'].max():.2f}")


# ## 6. Avaliação fora da amostra (2020–2025)
#
# Comparações múltiplas. Cada modelo é comparado com o GARCH(1,1), o benchmark. Para cada perda há quatro comparações (GJR, HAR, RF e LSTM contra GARCH), e a correção de Holm (1979) ajusta os p-valores dessa família para controlar a probabilidade de qualquer falso positivo.
#
# Caudas pesadas. O diferencial de perdas tem caudas muito pesadas (dias como março de 2020 dominam o MSE). Por isso, além do DM com variância HAC, cada comparação é testada por bootstrap estacionário em blocos (Politis e Romano, 1994), com tamanho médio de bloco escolhido pelo método de Politis e White (2004). O bootstrap preserva a dependência temporal e não supõe normalidade.
#
# Model Confidence Set. Como verificação conjunta, o MCS de Hansen, Lunde e Nason (2011) identifica o conjunto de modelos que não pode ser distinguido do melhor a 90% de confiança, sem escolher um benchmark.
etapa("6. Avaliação fora da amostra (2020–2025)")

y_te = y.loc[INICIO_TESTE:FIM_TESTE].dropna()
principais = {k: prev[k] for k in ["GARCH", "GJR", "HAR", "RF", "LSTM"]}
met3 = tabela_metricas(y_te, principais)
met3.to_csv(RES / "e3_tab_metricas.csv")
comp3 = tabela_comparacoes(y_te, principais, "GARCH")
comp3.to_csv(RES / "e3_tab_comparacoes.csv")
mostrar(met3)
mostrar(comp3.round(4))


mcs = {p: model_confidence_set(y_te, principais, perda=p) for p in ["QLIKE", "MSE"]}
for p, t in mcs.items():
    t.to_csv(RES / f"e3_tab_mcs_{p}.csv")
    print(f"\nMCS (90%) com perda {p}:")
    mostrar(t)


# ### 6.1 Regimes de instabilidade definidos ex ante
# Mesma regra da Etapa 2: alta instabilidade quando a variância média dos últimos 22 pregões, conhecida em t, supera o percentil 80 dessa medida no treino.
etapa("6.1 Regimes de instabilidade definidos ex ante")

regime = regime_ex_ante(base)
reg_te = regime.loc[y_te.index]
linhas = []
for nome_reg in ["alta", "baixa"]:
    idx = reg_te.index[reg_te == nome_reg]
    yy = y_te.loc[idx]
    sub = {k: v.loc[idx] for k, v in principais.items()}
    comp = tabela_comparacoes(yy, sub, "GARCH", reps=1000)
    for p in ["MSE", "QLIKE"]:
        f = mse if p == "MSE" else qlike
        for k in principais:
            linha = {"regime": nome_reg, "dias": len(idx), "perda": p, "modelo": k, "perda_media": f(yy, sub[k])}
            if k != "GARCH":
                linha.update(comp.loc[(p, k), ["p_bootstrap", "p_bootstrap_Holm"]].to_dict())
            linhas.append(linha)
tab_reg3 = pd.DataFrame(linhas)
tab_reg3.to_csv(RES / "e3_tab_regimes.csv", index=False)
mostrar(tab_reg3.pivot_table(index=["regime", "perda"], columns="modelo", values="perda_media")[["GARCH", "GJR", "HAR", "RF", "LSTM"]])


mostrar(tab_reg3.dropna().set_index(["regime", "perda", "modelo"])[["p_bootstrap", "p_bootstrap_Holm"]].round(3))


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


# ## 7. Robustez à janela de estimação
#
# A comparação principal usa a janela móvel de 2.500 pregões para todos os modelos (Quadro 2). Aqui, GARCH, HAR, RF e LSTM são reestimados também com janela móvel de 1.000 pregões (~4 anos) e com janela expansiva (todos os dados desde 2005, que incluem a crise de 2008), mantendo os hiperparâmetros escolhidos na validação e a mesma frequência de reestimação de cada modelo.
etapa("7. Robustez à janela de estimação")

janelas = {"móvel 1.000": 1000, "móvel 2.500": JANELA, "expansiva": None}
sufixo = {1000: "_j1000", JANELA: "", None: "_jexp"}
for rot, jan in janelas.items():
    s = sufixo[jan]
    if s:
        prev["GARCH" + s] = em_cache("GARCH" + s, lambda jan=jan: prever_garch_rolling(
            base["ret"], INICIO_TESTE, FIM_TESTE, janela=jan)[0])
        prev["HAR" + s] = em_cache("HAR" + s, lambda jan=jan: prever_har_teste(X, y, janela=jan)[0])
        prev["RF" + s] = em_cache("RF" + s, lambda jan=jan: prever_rf_teste(
            X, y, FEATURES_UNIVARIADAS, melhor_rf, janela=jan)[0])
        prev["LSTM" + s] = em_cache("LSTM" + s, lambda jan=jan: prever_lstm_teste(
            F_uni, y, hp_lstm, INICIO_TESTE, FIM_TESTE, jan))

linhas = []
for rot, jan in janelas.items():
    s = sufixo[jan]
    for m in ["GARCH", "HAR", "RF", "LSTM"]:
        p = prev[m + s]
        linhas.append({"janela": rot, "modelo": m, "MSE": mse(y_te, p), "QLIKE": qlike(y_te, p)})
tab_jan = pd.DataFrame(linhas)
# p-valores (bootstrap, Holm) de RF e LSTM contra o GARCH da mesma janela
for rot, jan in janelas.items():
    s = sufixo[jan]
    comp = tabela_comparacoes(y_te, {"GARCH": prev["GARCH" + s], "HAR": prev["HAR" + s],
                                                "RF": prev["RF" + s], "LSTM": prev["LSTM" + s]}, "GARCH", reps=1000)
    for m in ["HAR", "RF", "LSTM"]:
        for p in ["MSE", "QLIKE"]:
            tab_jan.loc[(tab_jan.janela == rot) & (tab_jan.modelo == m), f"p_{p}_Holm"] = comp.loc[(p, m), "p_bootstrap_Holm"]
tab_jan.to_csv(RES / "e3_tab_janelas.csv", index=False)
mostrar(tab_jan.pivot(index="modelo", columns="janela", values="QLIKE")[list(janelas)])


mostrar(tab_jan.pivot(index="modelo", columns="janela", values="MSE")[list(janelas)])
mostrar(tab_jan.round(4))


# ### 7.1 O teto das previsões do ML
# Uma árvore prevê médias de valores do alvo vistos no treino, e a saída da LSTM depende de estados internos limitados (as ativações da LSTM ficam entre −1 e 1). Por isso, quanto mais extremo o choque em relação à janela de treino, mais o ML subestima. A tabela compara a maior previsão de cada modelo em março de 2020 com o maior r² observado na janela de treino disponível no início do mês.
etapa("7.1 O teto das previsões do ML")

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
mostrar(tab_teto)


# ### 7.2 Random forest treinado no log da variância
# Prometido no relatório da Etapa 2. O RF passa a ser treinado em z = \ln(r^2_{t+1} + 0{,}01), o que reduz o peso dos dias extremos no ajuste, e a previsão volta ao nível com a correção de viés de Duan (1983): \hat h = e^{\hat z}\cdot\overline{e^{\hat u}} - 0{,}01, com resíduos fora da sacola (OOB). Mesmas variáveis, janela, reestimação mensal e grade de hiperparâmetros do RF, escolhidos pela QLIKE na validação. Se o problema do RF fosse só a influência dos extremos no treino, o log deveria ajudar; se for a incapacidade de extrapolar, não deve.
etapa("7.2 Random forest treinado no log da variância")

arq_hp_rflog = RES / "e3_rflog_hiperparametros.csv"
if arq_hp_rflog.exists():
    grade_rflog = pd.read_csv(arq_hp_rflog)
else:
    _, grade_rflog = ajustar_rf_validacao(X, y, FEATURES_UNIVARIADAS, qlike, log=True)
    grade_rflog.to_csv(arq_hp_rflog, index=False)
hp_rflog = grade_rflog.iloc[0][list(GRADE_RF)].to_dict()
hp_rflog["max_depth"] = None if pd.isna(hp_rflog["max_depth"]) else int(hp_rflog["max_depth"])
hp_rflog["min_samples_leaf"] = int(hp_rflog["min_samples_leaf"])
print("RF-log:", hp_rflog)
prev["RF-log"] = em_cache("RF-log", lambda: prever_rf_teste(X, y, FEATURES_UNIVARIADAS, hp_rflog, log=True)[0])
prev["RF-log_jexp"] = em_cache("RF-log_jexp", lambda: prever_rf_teste(
    X, y, FEATURES_UNIVARIADAS, hp_rflog, janela=None, log=True)[0])

linhas = []
for nome, chave in [("GARCH", "GARCH"), ("RF (nível)", "RF"), ("RF (log)", "RF-log"),
                    ("RF (nível), expansiva", "RF_jexp"), ("RF (log), expansiva", "RF-log_jexp")]:
    p_ = prev[chave]
    mz = mincer_zarnowitz(y_te, p_)
    linhas.append({"modelo": nome, "MSE": mse(y_te, p_), "QLIKE": qlike(y_te, p_),
                   "MZ_b": mz["b"], "MZ_R2": mz["R2"], "max_mar2020": p_.loc["2020-03"].max()})
tab_rflog = pd.DataFrame(linhas).set_index("modelo")
# RF (log) contra RF (nível), mesma janela: bootstrap em blocos
for jan_s, nome in [("", "RF (log)"), ("_jexp", "RF (log), expansiva")]:
    for p, fp in [("MSE", perdas_mse), ("QLIKE", perdas_qlike)]:
        bs = bootstrap_dm(fp(y_te, prev["RF-log" + jan_s]), fp(y_te, prev["RF" + jan_s]))
        tab_rflog.loc[nome, f"p_{p}_vs_RF"] = bs["p_valor"]
tab_rflog.to_csv(RES / "e3_tab_rflog.csv")
mostrar(tab_rflog.round(4))


# ## 8. Variáveis exógenas (H2)
#
# Só agora, depois de avaliados os modelos univariados, entram VIX, câmbio e Selic. O VIX é defasado em um dia (\ln VIX_{t-1} e sua variação), porque o pregão americano fecha depois do brasileiro; câmbio (PTAX) e Selic são conhecidos no fechamento de t. A H2 compara cada modelo de ML com e sem exógenas, nas mesmas condições (janela de 2.500 pregões, reestimação mensal, hiperparâmetros na validação). O GARCH fica de fora desta comparação porque a H2, como formulada na Etapa 1, é sobre os modelos de ML.
etapa("8. Variáveis exógenas (H2)")

feats_exog = FEATURES_UNIVARIADAS + FEATURES_EXOG
arq_hp_rf = RES / "e3_rf_exog_hiperparametros.csv"
if arq_hp_rf.exists():
    grade_rf_exog = pd.read_csv(arq_hp_rf)
else:
    _, grade_rf_exog = ajustar_rf_validacao(X, y, feats_exog, qlike)
    grade_rf_exog.to_csv(arq_hp_rf, index=False)
hp_rf_exog = grade_rf_exog.iloc[0][list(GRADE_RF)].to_dict()
hp_rf_exog["max_depth"] = None if pd.isna(hp_rf_exog["max_depth"]) else int(hp_rf_exog["max_depth"])
hp_rf_exog["min_samples_leaf"] = int(hp_rf_exog["min_samples_leaf"])
print("RF-exog:", hp_rf_exog)
prev["RF-exog"] = em_cache("RF-exog", lambda: prever_rf_teste(X, y, feats_exog, hp_rf_exog)[0])

F_exog = features_lstm(base, exogenas=True)
arq_hp_l = RES / "e3_lstm_exog_hiperparametros.csv"
if arq_hp_l.exists():
    grade_lstm_exog = pd.read_csv(arq_hp_l)
else:
    _, grade_lstm_exog = ajustar_lstm_validacao(F_exog, y, qlike, FIM_TREINO,
                                                     INICIO_VALID, FIM_VALID, JANELA)
    grade_lstm_exog.to_csv(arq_hp_l, index=False)
hp_lstm_exog = {"oculto": int(grade_lstm_exog.loc[0, "oculto"]), "lr": float(grade_lstm_exog.loc[0, "lr"])}
print("LSTM-exog:", hp_lstm_exog)
prev["LSTM-exog"] = em_cache("LSTM-exog", lambda: prever_lstm_teste(
    F_exog, y, hp_lstm_exog, INICIO_TESTE, FIM_TESTE, JANELA))


linhas = []
pares = [("RF", "RF-exog"), ("LSTM", "LSTM-exog")]
for uni, exo in pares:
    for p in ["MSE", "QLIKE"]:
        f, fp = (mse, perdas_mse) if p == "MSE" else (qlike, perdas_qlike)
        dm = diebold_mariano(fp(y_te, prev[exo]), fp(y_te, prev[uni]))
        bs = bootstrap_dm(fp(y_te, prev[exo]), fp(y_te, prev[uni]))
        linhas.append({"modelo": uni, "perda": p, "sem exógenas": f(y_te, prev[uni]),
                       "com exógenas": f(y_te, prev[exo]), "diferença": f(y_te, prev[exo]) - f(y_te, prev[uni]),
                       "p_DM": dm["p_valor"], "p_bootstrap": bs["p_valor"]})
tab_h2 = pd.DataFrame(linhas)
for col in ["p_DM", "p_bootstrap"]:
    tab_h2[col + "_Holm"] = tab_h2.groupby("perda")[col].transform(holm)
tab_h2.to_csv(RES / "e3_tab_h2.csv", index=False)
mz_exog = tabela_metricas(y_te, {k: prev[k] for k in ["RF", "RF-exog", "LSTM", "LSTM-exog", "GARCH"]})
mz_exog.to_csv(RES / "e3_tab_metricas_exog.csv")
mostrar(tab_h2.round(4))
mostrar(mz_exog)


# Importância por permutação na validação (2017–2019), RF-exog treinado até 2016
from sklearn.inspection import permutation_importance
Xtr_e, ytr_e = _janela_treino(X[feats_exog], y, pd.Timestamp(FIM_TREINO) + pd.Timedelta(days=1))
rf_e = _rf(hp_rf_exog).fit(Xtr_e, ytr_e)
Xva_e, yva_e = X.loc[INICIO_VALID:FIM_VALID, feats_exog], y.loc[INICIO_VALID:FIM_VALID]
pi = permutation_importance(rf_e, Xva_e, yva_e, n_repeats=20, random_state=42, scoring="neg_mean_squared_error")
imp_perm = pd.Series(pi.importances_mean, index=feats_exog).sort_values()
imp_perm.to_csv(RES / "e3_importancia_permutacao.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(imp_perm.index, imp_perm.values,
        color=["#548235" if c in FEATURES_EXOG else "#c55a11" for c in imp_perm.index])
ax.set_xlabel("aumento do MSE na validação ao permutar a variável")
salvar(fig, "e3_fig_importancia_permutacao")


# ## 9. Modelo híbrido GARCH + random forest
#
# A Discussão recomenda usar o ML sobre a estrutura econométrica, e não no lugar dela, como em Kim e Won (2018). O híbrido testa essa recomendação: o RF prevê a razão u = r^2_{t+1}/h^{GARCH}_{t+1|t}, isto é, o erro proporcional do GARCH, e a previsão final é \hat h = h^{GARCH}\cdot\hat u. O GARCH dá o nível e a capacidade de extrapolar; o RF só corrige. O RF usa as mesmas variáveis do RF original mais \ln h^{GARCH}, a mesma grade de hiperparâmetros (escolhidos pela QLIKE na validação), a janela de 2.500 pregões e a reestimação mensal. Para o GARCH do híbrido, os parâmetros também são reestimados no início do mês e mantidos fixos durante o mês; por isso o híbrido é comparado também com esse GARCH mensal, para separar o efeito da correção do efeito da frequência de reestimação.
etapa("9. Modelo híbrido GARCH + random forest")

arq_hp_hib = RES / "e3_hibrido_hiperparametros.csv"
if arq_hp_hib.exists():
    grade_hib = pd.read_csv(arq_hp_hib)
else:
    _, grade_hib = ajustar_hibrido_validacao(base["ret"], X, y, qlike)
    grade_hib.to_csv(arq_hp_hib, index=False)
hp_hib = grade_hib.iloc[0][list(GRADE_RF)].to_dict()
hp_hib["max_depth"] = None if pd.isna(hp_hib["max_depth"]) else int(hp_hib["max_depth"])
hp_hib["min_samples_leaf"] = int(hp_hib["min_samples_leaf"])
print("Híbrido:", hp_hib)
if (RES / "prev_Hibrido.csv").exists() and (RES / "prev_GARCH-mensal.csv").exists():
    prev["Hibrido"] = em_cache("Hibrido", None)
    prev["GARCH-mensal"] = em_cache("GARCH-mensal", None)
else:
    _hib, _gm = prever_hibrido_teste(base["ret"], X, y, hp_hib)
    prev["Hibrido"] = em_cache("Hibrido", lambda: _hib)
    prev["GARCH-mensal"] = em_cache("GARCH-mensal", lambda: _gm)

comparados = {"GARCH": prev["GARCH"], "GARCH-mensal": prev["GARCH-mensal"], "Hibrido": prev["Hibrido"],
              "RF": prev["RF"]}
tab_hib = tabela_metricas(y_te, comparados)
tab_hib["max_mar2020"] = [v.loc["2020-03"].max() for v in comparados.values()]
for ref in ["GARCH", "GARCH-mensal"]:
    for p, fp in [("MSE", perdas_mse), ("QLIKE", perdas_qlike)]:
        bs = bootstrap_dm(fp(y_te, prev["Hibrido"]), fp(y_te, prev[ref]))
        tab_hib.loc["Hibrido", f"p_{p}_vs_{ref}"] = bs["p_valor"]
# por regime (QLIKE)
for nome_reg in ["alta", "baixa"]:
    idx = reg_te.index[reg_te == nome_reg]
    for k, v in comparados.items():
        tab_hib.loc[k, f"QLIKE_{nome_reg}"] = qlike(y_te.loc[idx], v.loc[idx])
tab_hib.to_csv(RES / "e3_tab_hibrido.csv")
mostrar(tab_hib.round(4))


# ## 10. Valor econômico: backtest do Value-at-Risk
#
# As perdas MSE e QLIKE medem a qualidade estatística da previsão; o VaR mede a consequência para a gestão de risco. Para cada modelo, o VaR de um dia ao nível \alpha é VaR_t = -\Phi^{-1}(\alpha)\sqrt{\hat h_{t+1|t}}, com média zero e quantil normal: a mesma regra para todos, de modo que só a previsão da variância muda. Há violação quando r_{t+1} < -VaR_t. Testes: Kupiec (1995), se a taxa de violações é igual a \alpha; Christoffersen (1998), se as violações são independentes no tempo e, conjuntamente, a cobertura condicional. A perda quantílica (tick loss) ordena os modelos pela qualidade do quantil, e cada modelo é comparado com o GARCH por bootstrap em blocos, com Holm.
etapa("10. Valor econômico: backtest do Value-at-Risk")

ret_seg = base["ret"].shift(-1).loc[y_te.index]
modelos_var = {k: prev[k] for k in ["GARCH", "GJR", "HAR", "RF", "LSTM", "Hibrido"]}
tab_var = tabela_var(ret_seg, modelos_var)
for alfa in [0.01, 0.05]:
    pv = {}
    for k in modelos_var:
        if k == "GARCH":
            continue
        pv[k] = bootstrap_dm(perdas_quantilicas(ret_seg, modelos_var[k], alfa),
                                       perdas_quantilicas(ret_seg, modelos_var["GARCH"], alfa))["p_valor"]
    pv = pd.Series(pv)
    ph = holm(pv)
    for k in pv.index:
        tab_var.loc[(alfa, k), "p_tick_vs_GARCH_Holm"] = ph[k]
    # violações no choque de fevereiro a abril de 2020
    for k, h in modelos_var.items():
        q = stats.norm.ppf(alfa) * np.sqrt(h.loc["2020-02-15":"2020-04-30"])
        tab_var.loc[(alfa, k), "violacoes_crise2020"] = int((ret_seg.loc[q.index] < q).sum())
tab_var.to_csv(RES / "e3_tab_var.csv")
mostrar(tab_var[["violacoes", "taxa", "p_Kupiec", "p_ind", "p_cc", "perda_quantilica",
         "p_tick_vs_GARCH_Holm", "violacoes_crise2020"]].round(4))


# ## 9. Síntese
#
# A interpretação completa está no artigo (relatorio/). As tabelas results/e3_.csv alimentam o texto.
etapa("9. Síntese")

print("\n>>> FIM. Tabelas salvas em results/ e figuras em figures/.", flush=True)
