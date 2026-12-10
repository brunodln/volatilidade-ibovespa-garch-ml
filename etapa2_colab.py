# =============================================================================
# PREVISÃO DE VOLATILIDADE DO IBOVESPA: GARCH(1,1) versus RANDOM FOREST
# Etapa 2 — Análise exploratória e modelagem
# Introdução à Modelagem Econômica e Ciência de Dados (2026) — FE/UFJF
# Prof. Paulo C. Coimbra, PhD · Autor: Bruno de Lima Navarro (202505036)
#
# COMO USAR NO GOOGLE COLAB:
#   1. Cole TODO este código em UMA célula de código.
#   2. Execute a célula (Ctrl+Enter ou o botão ▶).
#   3. Aguarde de 5 a 10 minutos. O progresso aparece abaixo da célula;
#      as tabelas e os gráficos aparecem na ordem da análise.
#
# Variável-alvo única: variância condicional do retorno do dia seguinte,
# avaliada pela proxy r²(t+1). Modelos univariados: GARCH(1,1) e random forest,
# nas mesmas condições (janela móvel de 2.500 pregões, teste 2020–2025).
# =============================================================================

# --- instala as bibliotecas que não vêm no Colab -----------------------------
import subprocess, sys
print("Instalando bibliotecas (arch, yfinance)...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "arch", "yfinance"], check=True)

import argparse, itertools, warnings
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
# MÓDULO 2 — FUNÇÕES DE PERDA E TESTE DE DIEBOLD-MARIANO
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


# ============================================================================
# MÓDULO 3 — FEATURES, ALVO E MODELOS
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
def prever_garch_rolling(ret: pd.Series, inicio: str, fim: str, janela: int = JANELA,
                         dist: str = "normal", progresso: bool = True
                         ) -> tuple[pd.Series, pd.DataFrame]:
    """GARCH(1,1) reestimado a cada pregão em janela móvel de `janela` observações.

    Para cada origem t em [inicio, fim], estima com r_{t-janela+1..t} e prevê a
    variância de t+1. Retorna (previsões, parâmetros estimados em cada origem).
    """
    origens = ret.loc[inicio:fim].index
    pos = {d: i for i, d in enumerate(ret.index)}
    prevs, params = [], []
    for n, t in enumerate(origens):
        i = pos[t]
        am = arch_model(ret.iloc[i - janela + 1:i + 1], mean="Constant",
                        vol="GARCH", p=1, q=1, dist=dist)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)
        prevs.append(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        params.append(res.params.values)
        if progresso and (n + 1) % 250 == 0:
            print(f"  GARCH: {n + 1}/{len(origens)} origens")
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


def _janela_treino(X: pd.DataFrame, y: pd.Series, ultima_origem: pd.Timestamp,
                   janela: int = JANELA):
    """As `janela` últimas linhas com origem <= ultima_origem e alvo já observado.

    O alvo da linha t é r²_{t+1}; para treinar em t0 só se pode usar linhas t < t0,
    cujo alvo (t+1 <= t0) já é conhecido. Por isso a última origem é excluída.
    """
    Xc = X.loc[:ultima_origem].iloc[:-1]
    yc = y.loc[Xc.index]
    ok = Xc.notna().all(axis=1) & yc.notna()
    return Xc[ok].iloc[-janela:], yc[ok].iloc[-janela:]


def ajustar_rf_validacao(X: pd.DataFrame, y: pd.Series, features: list[str],
                         perda) -> tuple[dict, pd.DataFrame]:
    """Escolhe hiperparâmetros: treina na janela que termina em 2016 e avalia em 2017–2019."""
    Xtr, ytr = _janela_treino(X[features], y, pd.Timestamp(FIM_TREINO) + pd.Timedelta(days=1))
    Xva = X.loc[INICIO_VALID:FIM_VALID, features]
    yva = y.loc[INICIO_VALID:FIM_VALID]
    linhas = []
    for md, msl, mf in itertools.product(*GRADE_RF.values()):
        p = {"max_depth": md, "min_samples_leaf": msl, "max_features": mf}
        m = _rf(p).fit(Xtr, ytr)
        linhas.append({**p, "perda_valid": perda(yva, pd.Series(m.predict(Xva), index=Xva.index))})
    tab = pd.DataFrame(linhas).sort_values("perda_valid").reset_index(drop=True)
    melhor = tab.iloc[0][list(GRADE_RF)].to_dict()
    melhor["max_depth"] = None if pd.isna(melhor["max_depth"]) else int(melhor["max_depth"])
    melhor["min_samples_leaf"] = int(melhor["min_samples_leaf"])
    return melhor, tab


def prever_rf_teste(X: pd.DataFrame, y: pd.Series, features: list[str],
                    params: dict) -> tuple[pd.Series, RandomForestRegressor]:
    """Teste 2020–2025: reestima no início de cada mês na janela móvel de JANELA pregões."""
    Xte_total = X.loc[INICIO_TESTE:FIM_TESTE, features]
    prevs, modelo = [], None
    for _, Xmes in Xte_total.groupby(Xte_total.index.to_period("M")):
        Xtr, ytr = _janela_treino(X[features], y, Xmes.index[0])
        modelo = _rf(params).fit(Xtr, ytr)
        prevs.append(pd.Series(modelo.predict(Xmes), index=Xmes.index))
    return pd.concat(prevs).rename("RF"), modelo


# ============================================================================
# ANÁLISE — executada na ordem abaixo
# ============================================================================


RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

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


# ## 5. Avaliação fora da amostra (2020–2025)
#
#  MSE: (r^2_{t+1} - \hat h_{t+1|t})^2;
#  QLIKE: \ln \hat h_{t+1|t} + r^2_{t+1}/\hat h_{t+1|t}, que exige previsões estritamente positivas (as dos dois modelos são), penaliza mais a subestimação e é menos dominada pelos dias extremos;
#  Mincer-Zarnowitz: r^2_{t+1} = a + b\,\hat h_{t+1|t} + u; uma previsão bem calibrada tem a=0, b=1;
#  Diebold-Mariano (correção de Harvey, Leybourne e Newbold; variância HAC): H_0 de igual acurácia. DM negativo indica que o RF tem perda menor que o GARCH.
etapa("5. Avaliação fora da amostra (2020–2025)")

y_te = y.loc[INICIO_TESTE:FIM_TESTE].dropna()
prevs = {"GARCH": prev_garch, "RF": prev_rf}
met = tabela_metricas(y_te, prevs)
dm = tabela_dm(y_te, prevs, "GARCH", h=1)
met.to_csv(RES / "tab6_metricas.csv"); dm.to_csv(RES / "tab7_dm.csv")
print(f"{len(y_te)} previsões avaliadas")
mostrar(met)
mostrar(dm.round(3))


# ### 5.1 Alta e baixa instabilidade, definidas ex ante
# Cada origem t é classificada com informação disponível em t: alta instabilidade quando a variância média dos últimos 22 pregões supera o percentil 80 dessa medida no treino (2005–2016); baixa, caso contrário. O limiar é fixado antes do teste, e a classificação não usa nenhum dado posterior a t.
etapa("5.1 Alta e baixa instabilidade, definidas ex ante")

regime = regime_ex_ante(base)
print(f"Limiar (percentil 80 da variância de 22 dias no treino): {regime.attrs['limiar']:.2f} %²"
      f"  (≈ {np.sqrt(252 * regime.attrs['limiar']):.0f}% a.a.)")
reg_te = regime.loc[y_te.index]
linhas = []
for nome_reg in ["alta", "baixa"]:
    idx = reg_te.index[reg_te == nome_reg]
    yy = y_te.loc[idx]
    pg, pr = prev_garch.loc[idx], prev_rf.loc[idx]
    for nome_p, fp in [("MSE", perdas_mse), ("QLIKE", perdas_qlike)]:
        lg, lr = fp(yy, pg), fp(yy, pr)
        d = diebold_mariano(lr, lg, h=1)
        linhas.append({"regime": nome_reg, "dias": len(idx), "perda": nome_p,
                       "GARCH": lg.mean(), "RF": lr.mean(), "RF − GARCH": lr.mean() - lg.mean(),
                       "DM": d["DM"], "p-valor": d["p_valor"]})
tab_reg = pd.DataFrame(linhas).set_index(["regime", "perda"])
tab_reg.to_csv(RES / "tab8_regimes.csv")
print("\nDias de alta instabilidade por ano no teste:")
print((reg_te == "alta").groupby(reg_te.index.year).sum().to_string())
mostrar(tab_reg)


fig, ax = plt.subplots(2, 1, figsize=(11, 6.5))
for a, (ini, fim, tit, logy) in zip(ax, [("2020-01-01", "2020-12-31", "2020", False),
                                         ("2021-01-01", "2025-12-31", "2021–2025 (escala log)", True)]):
    yy = y.loc[ini:fim]
    alta = (regime.loc[ini:fim] == "alta")
    a.fill_between(alta.index, 0, 1, where=alta.values, transform=a.get_xaxis_transform(),
                   color="#c55a11", alpha=0.10, lw=0, label="alta instabilidade (ex ante)")
    a.scatter(yy.index, yy.clip(lower=1e-3), s=3, color=COR["proxy"], label=r"proxy $r^2_{t+1}$")
    a.plot(prev_garch.loc[ini:fim], color=COR["GARCH"], lw=1, label="GARCH(1,1)")
    a.plot(prev_rf.loc[ini:fim], color=COR["RF"], lw=1, label="Random forest")
    if logy:
        a.set_yscale("log"); a.set_ylim(1e-3, 100)
    a.set_title(tit, loc="left"); a.set_ylabel("variância diária (%²)")
ax[0].legend(fontsize=8, ncol=4, loc="upper right")
salvar(fig, "fig8_previsoes_teste")


# ## 6. Diagnóstico inicial e próximos passos
#
# Os números estão interpretados no relatório técnico (relatorio/etapa2_relatorio_tecnico.docx). Em resumo:
#
#  com o alvo único r^2_{t+1} e nas mesmas condições, o GARCH(1,1) não é superado pelo random forest univariado (ver Tabela 6 e o teste DM);
#  o RF não extrapola além dos níveis vistos na janela de treino: a janela móvel que termina em 2019 não contém a crise de 2008, e em março de 2020 ele fica preso entre 4 e 10 %², enquanto o GARCH sobe até ~70 %²;
#  em baixa instabilidade (95% dos dias de teste), as previsões dos dois modelos quase coincidem, mas o GARCH ainda tem QLIKE ligeiramente menor (p ≈ 0,03);
#  os resíduos do GARCH ainda têm efeito ARCH, e o efeito alavancagem é forte, o que sugere a versão assimétrica (GJR-GARCH) como teste de robustez.
#
# Próximos passos, na ordem recomendada: (1) LSTM com o mesmo alvo, a mesma janela e o mesmo teste; (2) só então as variáveis exógenas (VIX defasado em um dia, pois fecha depois da B3; câmbio; Selic), comparando cada modelo com e sem elas.
etapa("6. Diagnóstico inicial e próximos passos")

print("\n>>> FIM. Tabelas salvas em results/ e figuras em figures/.", flush=True)
