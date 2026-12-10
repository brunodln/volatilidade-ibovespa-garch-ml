"""Monta um único script Python para colar numa célula do Google Colab.

Uso: python ferramentas/gerar_script_colab.py <notebook sem .ipynb> <arquivo de saída>
Ex.: python ferramentas/gerar_script_colab.py etapa3_resultados etapa3_colab.py
"""
import ast
import re
import sys
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
NB = sys.argv[1] if len(sys.argv) > 1 else "etapa3_resultados"
saida = RAIZ / (sys.argv[2] if len(sys.argv) > 2 else "etapa3_colab.py")
COM_LSTM = "etapa3" in NB


def limpar_modulo(txt: str) -> str:
    txt = txt.replace("from __future__ import annotations\n", "")
    txt = txt.split('\nif __name__ == "__main__":')[0]
    txt = txt.replace('RAIZ = Path(__file__).resolve().parents[1]', 'RAIZ = Path.cwd()')
    m = re.match(r'\s*"""(.*?)"""\n', txt, re.S)
    doc = ""
    if m:
        doc = "\n".join("# " + l if l.strip() else "#" for l in m.group(1).strip().splitlines())
        txt = txt[m.end():]
    doc = "\n".join(l for l in doc.splitlines()
                    if "src/coleta.py" not in l and not l.strip().startswith("# Uso:"))
    txt = "\n".join(l for l in txt.splitlines() if not re.match(r"^(import |from \S+ import )", l))
    return doc + "\n" + txt.strip() + "\n"


def secao(titulo: str) -> str:
    return f"\n\n# {'=' * 76}\n# {titulo}\n# {'=' * 76}\n"


def md_para_comentario(src: str) -> str:
    return "\n".join(("# " + re.sub(r"\$+", "", l).replace("*", "").replace("`", "")).rstrip()
                     for l in src.strip().splitlines())


def exibir_ultima_expr(src: str) -> str:
    arvore = ast.parse(src)
    if not arvore.body:
        return src
    ult = arvore.body[-1]
    if isinstance(ult, ast.Expr):
        if isinstance(ult.value, ast.Call) and getattr(ult.value.func, "id", "") in (
                "salvar", "print", "display", "mostrar"):
            return src
        linhas = src.splitlines()
        ini, fim = ult.lineno - 1, ult.end_lineno
        linhas[ini:fim] = [f"mostrar({chr(10).join(linhas[ini:fim])})"]
        return "\n".join(linhas)
    return src


pacotes = '"arch", "yfinance"' + (', "torch"' if COM_LSTM else "")
tempo = "30 a 50 minutos" if COM_LSTM else "5 a 10 minutos"
cabecalho = f'''# =============================================================================
# PREVISÃO DE VOLATILIDADE DO IBOVESPA: GARCH, RANDOM FOREST{" E LSTM" if COM_LSTM else ""}
# Introdução à Modelagem Econômica e Ciência de Dados (2026) — FE/UFJF
# Prof. Paulo C. Coimbra, PhD · Autor: Bruno de Lima Navarro (202505036)
#
# COMO USAR NO GOOGLE COLAB:
#   1. Cole TODO este código em UMA célula de código.
#   2. Execute a célula (Ctrl+Enter ou o botão ▶).
#   3. Aguarde de {tempo}. O progresso aparece abaixo da célula;
#      as tabelas e os gráficos aparecem na ordem da análise.
#   Se o Colab desconectar no meio, execute de novo: as previsões já
#   calculadas ficam salvas em results/ e não são refeitas.
# =============================================================================

import subprocess, sys
print("Instalando bibliotecas...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pacotes}], check=True)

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
''' + ('''import torch
from torch import nn
''' if COM_LSTM else "") + '''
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
    print(f"\\n>>> {texto}", flush=True)
'''

partes = [cabecalho]
modulos = [("coleta", "MÓDULO 1 — COLETA E TRATAMENTO DOS DADOS"),
           ("avaliacao", "MÓDULO 2 — PERDAS, DIEBOLD-MARIANO, HOLM, BOOTSTRAP E MCS"),
           ("modelos", "MÓDULO 3 — FEATURES, ALVO, GARCH E RANDOM FOREST")]
if COM_LSTM:
    modulos.append(("lstm", "MÓDULO 4 — REDE LSTM"))
for nome, titulo in modulos:
    partes.append(secao(titulo))
    partes.append(limpar_modulo((RAIZ / "src" / f"{nome}.py").read_text(encoding="utf-8")))

partes.append(secao("ANÁLISE — executada na ordem abaixo"))
nb = nbf.read(RAIZ / "notebooks" / f"{NB}.ipynb", 4)
for i, c in enumerate(nb.cells):
    if i == 0:
        continue
    if c.cell_type == "markdown":
        partes.append("\n" + md_para_comentario(c.source))
        if c.source.lstrip().startswith("#"):
            primeira = c.source.strip().splitlines()[0].lstrip("#").strip().replace("*", "")
            partes.append(f'etapa("{primeira}")')
        continue
    src = c.source
    if "import coleta, modelos, avaliacao" in src:
        src = re.sub(r"from modelos import \([^)]*\)\n", "", src)
        src = "\n".join(l for l in src.splitlines()
                        if not re.match(r"^(import |from \S+ import )", l)
                        and "sys.path.insert" not in l and "Colab" not in l and "!pip" not in l)
    src = re.sub(r"\b(coleta|modelos|avaliacao|lstm)\.", "", src)
    src = src.replace("display(", "mostrar(")
    src = exibir_ultima_expr(src)
    partes.append("\n" + src.strip() + "\n")

partes.append('\nprint("\\n>>> FIM. Tabelas salvas em results/ e figuras em figures/.", flush=True)\n')
texto = re.sub(r"\n{4,}", "\n\n\n", "\n".join(partes))
ast.parse(texto)
saida.write_text(texto, encoding="utf-8")
print("ok", saida.name, len(texto.splitlines()), "linhas")
