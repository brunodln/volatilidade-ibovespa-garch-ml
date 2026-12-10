"""Gera o artigo (IMRaD, ABNT) em relatorio/<saida>.docx a partir de results/ e figures/.

Uso: python ferramentas/gerar_artigo.py [etapa3|final]
O texto fica em artigo_parte1.py (introdução a metodologia) e artigo_parte2.py
(resultados, discussão, conclusão, declaração de IA e referências).
"""
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

RAIZ = Path(__file__).resolve().parents[1]
FERR = Path(__file__).resolve().parent
RES, FIG = RAIZ / "results", RAIZ / "figures"
VERSAO = sys.argv[1] if len(sys.argv) > 1 else "etapa3"
ROTULO_VERSAO = {"etapa3": "Etapa 3 — Draft do artigo · Semana 13",
                 "final": "Artigo final · Semana 15"}[VERSAO]
SAIDA = RAIZ / "relatorio" / {"etapa3": "etapa3_draft_artigo.docx", "final": "artigo_final.docx"}[VERSAO]
SAIDA.parent.mkdir(exist_ok=True)


def f(x, d=3, sinal=False):
    s = f"{x:+,.{d}f}" if sinal else f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def p(x):
    return "< 0,001" if x < 0.001 else f(x, 3)


doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.top_margin, sec.left_margin = Cm(3), Cm(3)
sec.bottom_margin, sec.right_margin = Cm(2), Cm(2)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.space_before = Pt(0)

hp = sec.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = hp.add_run()
for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
    if tag:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
    r._r.append(el)
r.font.size = Pt(10)

_PADRAO = re.compile(r"(\*\*[^*]+\*\*|(?<![\w²\)])_[A-Za-zÀ-ú][^_]*?_(?![\w{]))")


def par(texto="", recuo=True, alin=WD_ALIGN_PARAGRAPH.JUSTIFY, negrito=False, tam=None,
        italico=False, depois=0, antes=0, espac=None, destaque=False):
    pg = doc.add_paragraph()
    pg.alignment = alin
    if recuo:
        pg.paragraph_format.first_line_indent = Cm(1.25)
    pg.paragraph_format.space_after = Pt(depois)
    pg.paragraph_format.space_before = Pt(antes)
    if espac:
        pg.paragraph_format.line_spacing = espac
    for parte in _PADRAO.split(texto):
        if not parte:
            continue
        if parte.startswith("**"):
            run = pg.add_run(parte[2:-2]); run.bold = True
        elif parte.startswith("_") and parte.endswith("_") and len(parte) > 2:
            run = pg.add_run(parte[1:-1]); run.italic = True
        else:
            run = pg.add_run(parte)
        run.bold = run.bold or negrito
        run.italic = run.italic or italico
        if tam:
            run.font.size = Pt(tam)
    return pg


def titulo(texto, nivel=1):
    return par(texto.upper() if nivel == 1 else texto, recuo=False, alin=WD_ALIGN_PARAGRAPH.LEFT,
               negrito=True, antes=12, depois=6)


def legenda(texto):
    par(texto, recuo=False, alin=WD_ALIGN_PARAGRAPH.CENTER, tam=10, antes=6, espac=1.0)


def fonte(texto="Fonte: elaboração própria."):
    par(texto, recuo=False, alin=WD_ALIGN_PARAGRAPH.CENTER, tam=10, depois=8, espac=1.0)


def figura(arq, larg=15.5):
    pg = doc.add_paragraph(); pg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pg.paragraph_format.line_spacing = 1.0
    pg.add_run().add_picture(str(FIG / arq), width=Cm(larg))


def tabela(df, larguras=None, tam=9):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for i, c in enumerate(df.columns):
        cel = t.rows[0].cells[i]; cel.text = ""
        run = cel.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(tam)
    for _, linha in df.iterrows():
        cels = t.add_row().cells
        for i, v in enumerate(linha):
            cels[i].text = ""
            run = cels[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(tam)
    for row in t.rows:
        for i, cel in enumerate(row.cells):
            pgc = cel.paragraphs[0]
            pgc.paragraph_format.line_spacing = 1.0
            pgc.paragraph_format.first_line_indent = Cm(0)
            pgc.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            if larguras:
                cel.width = Cm(larguras[i])
    return t


def quebra_pagina():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ resultados
desc = pd.read_csv(RES / "tab1_descritivas.csv", index_col=0)
lb = pd.read_csv(RES / "tab2_ljungbox.csv", index_col=0)
adf = pd.read_csv(RES / "tab3_adf.csv", index_col=0)
grade_rf = pd.read_csv(RES / "tab5_grade_rf.csv")
RF_PROF = "sem limite" if pd.isna(grade_rf.loc[0, "max_depth"]) else str(int(grade_rf.loc[0, "max_depth"]))
RF_FOLHA = int(grade_rf.loc[0, "min_samples_leaf"])
gl = pd.read_csv(RES / "e3_lstm_hiperparametros.csv")
LSTM_OCULTO, LSTM_LR = int(gl.loc[0, "oculto"]), f(gl.loc[0, "lr"], 3)
met = pd.read_csv(RES / "e3_tab_metricas.csv", index_col=0)
comp = pd.read_csv(RES / "e3_tab_comparacoes.csv", index_col=[0, 1])
mcs_q = pd.read_csv(RES / "e3_tab_mcs_QLIKE.csv", index_col=0)
mcs_m = pd.read_csv(RES / "e3_tab_mcs_MSE.csv", index_col=0)
reg = pd.read_csv(RES / "e3_tab_regimes.csv")
jan = pd.read_csv(RES / "e3_tab_janelas.csv")
h2 = pd.read_csv(RES / "e3_tab_h2.csv")
mexog = pd.read_csv(RES / "e3_tab_metricas_exog.csv", index_col=0)
gjr = pd.read_csv(RES / "e3_tab_gjr_treino.csv", index_col=0)
imp = pd.read_csv(RES / "e3_importancia_permutacao.csv", index_col=0).iloc[:, 0]

exec((FERR / "artigo_textos.py").read_text(encoding="utf-8"))   # RESUMO, ABSTRACT
exec((FERR / "artigo_parte1.py").read_text(encoding="utf-8"))
exec((FERR / "artigo_parte2.py").read_text(encoding="utf-8"))

doc.save(SAIDA)
print("salvo", SAIDA.name)
