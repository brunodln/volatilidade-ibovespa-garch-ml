"""Funções de perda e teste de Diebold-Mariano (Etapa 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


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
