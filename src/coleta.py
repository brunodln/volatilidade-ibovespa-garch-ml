"""Coleta e tratamento dos dados do projeto (Etapa 2).

Baixa as séries brutas, salva em data/raw/ (versão congelada, para reprodutibilidade)
e monta a base tratada em data/processed/base.csv.

Uso:
    python src/coleta.py            # baixa só o que ainda não existe em data/raw/
    python src/coleta.py --forcar   # baixa tudo de novo

Fontes:
    - Yahoo Finance (yfinance): ^BVSP (fechamento e volume) e ^VIX
    - BCB/SGS: série 1 (dólar comercial, venda, PTAX) e série 432 (meta Selic, % a.a.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--forcar", action="store_true", help="baixa os dados de novo")
    args = p.parse_args()
    print("Coletando dados brutos...")
    coletar(forcar=args.forcar)
    print("Montando base tratada...")
    PROC.mkdir(parents=True, exist_ok=True)
    base = montar_base()
    base.to_csv(PROC / "base.csv")
    print(f"  salvo: data/processed/base.csv ({len(base)} pregões, "
          f"{base.index.min():%Y-%m-%d} a {base.index.max():%Y-%m-%d})")
    print(relatorio_faltantes(base))
