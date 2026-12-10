"""Rede LSTM para prever a variância do retorno do dia seguinte (Etapa 3).

Mesmas condições do Quadro 2: mesma variável-alvo (variância de t+1, avaliada por
r²(t+1)), mesma janela móvel de estimação (JANELA pregões), reestimação no início
de cada mês, hiperparâmetros escolhidos pela QLIKE na validação 2017–2019, teste
2020–2025.

Desenho:
  - entrada: sequência dos últimos SEQ = 22 pregões (t-21..t) de cada feature;
  - saída: ln h(t+1|t); a previsão h = exp(saída) é sempre positiva;
  - perda de treino: QLIKE, ln h + r²/h. É a log-verossimilhança gaussiana a
    menos de constantes, a mesma perda usada na avaliação, e é robusta a
    proxies ruidosas (Patton, 2011);
  - features padronizadas com média e desvio da janela de treino (sem olhar o
    futuro);
  - parada antecipada usando os últimos 10% da janela (em ordem cronológica)
    como validação interna;
  - a cada mês a rede é reestimada na janela atualizada partindo dos pesos do mês
    anterior (warm start), só para reduzir o custo computacional.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd
import torch
from torch import nn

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
