#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera los entregables finales organizados para distribuir los 100 Google Forms
(F001..F100, 50 preguntas cada uno = 5,000 reseñas ciegas) a los anotadores humanos:
  1) CSV limpio UTF-8 BOM (lista_100_formularios_para_anotadores.csv)
  2) Excel formateado con hipervínculos y columnas de control (control_asignacion_100_formularios.xlsx)
  3) Guía Markdown lista para copiar/pegar por bloque (LISTA_100_FORMULARIOS_PARA_ENVIAR.md)
"""

import shutil
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

RAIZ = Path(__file__).resolve().parents[2]
DIR_ORO = RAIZ / "datos" / "vegetales" / "estandar_oro"
DIR_REU = RAIZ / "documentos" / "reuniones" / "reunion_2026-12-09" / "04_replica_vegetales_125k" / "formularios_oro_5000"
RUTA_CSV = DIR_ORO / "lista_100_formularios_para_anotadores.csv"


def generar_excel(df: pd.DataFrame, ruta_xlsx: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "100_Formularios"

    cols = [
        ("formulario_id", "Formulario", 13),
        ("bloque", "Bloque", 15),
        ("n_preguntas", "Preguntas", 12),
        ("url_responder_corta", "Enlace para Anotadores (Enviar)", 36),
        ("anotador_1", "Anotador 1", 16),
        ("anotador_2", "Anotador 2", 16),
        ("anotador_3", "Anotador 3", 16),
        ("estado", "Estado", 18),
        ("url_hoja_respuestas", "Hoja de Respuestas", 32),
        ("url_editar", "Enlace Edición (Admin)", 32),
    ]

    fill_hdr = PatternFill("solid", fgColor="1E3A5F")
    font_hdr = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_link = Font(name="Calibri", size=10, color="0563C1", underline="single")
    font_norm = Font(name="Calibri", size=10)
    fill_alt = PatternFill("solid", fgColor="F3F6FA")

    for c_idx, (_, titulo, ancho) in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=titulo)
        cell.fill = fill_hdr
        cell.font = font_hdr
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[cell.column_letter].width = ancho
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 24

    for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, (col_name, _, _) in enumerate(cols, start=1):
            val = row.get(col_name, "")
            if pd.isna(val):
                val = ""
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if r_idx % 2 == 1:
                cell.fill = fill_alt
            if col_name.startswith("url_") and str(val).startswith("http"):
                cell.hyperlink = str(val)
                cell.font = font_link
            else:
                cell.font = font_norm
                if col_name in ("formulario_id", "bloque", "n_preguntas"):
                    cell.alignment = Alignment(horizontal="center")

    # Pestaña 2: Resumen por bloque de 10 formularios
    ws2 = wb.create_sheet("Resumen_por_Bloque")
    hdr2 = ["Bloque", "Formularios", "Total reseñas", "Enlace Hoja de Respuestas"]
    for c_idx, h in enumerate(hdr2, start=1):
        cell = ws2.cell(row=1, column=c_idx, value=h)
        cell.fill = fill_hdr
        cell.font = font_hdr
    ws2.column_dimensions["A"].width = 18
    ws2.column_dimensions["B"].width = 14
    ws2.column_dimensions["C"].width = 16
    ws2.column_dimensions["D"].width = 58
    ws2.freeze_panes = "A2"

    for r_i, (bloque, sub) in enumerate(df.groupby("bloque", sort=True), start=2):
        ws2.cell(row=r_i, column=1, value=bloque).font = font_norm
        ws2.cell(row=r_i, column=2, value=int(len(sub))).font = font_norm
        ws2.cell(row=r_i, column=3, value=int(sub["n_preguntas"].sum())).font = font_norm
        url_r = str(sub["url_hoja_respuestas"].iloc[0])
        c_u = ws2.cell(row=r_i, column=4, value=url_r)
        if url_r.startswith("http"):
            c_u.hyperlink = url_r
            c_u.font = font_link

    wb.save(ruta_xlsx)


def generar_markdown(df: pd.DataFrame, ruta_md: Path) -> None:
    lineas = [
        "# Lista Organizada de Formularios para Anotadores — Semillas de Vegetales",
        "",
        f"- **Total de formularios listos:** `{len(df)}` (`{int(df['n_preguntas'].sum()):,}` reseñas ciegas, `50` por formulario)",
        "- **Diseño por formulario:** `15` (1–2★) + `20` (3★) + `15` (4–5★) mezcladas, sin estrellas ni votos LLM.",
        "- **Meta por reseña:** 3 anotaciones humanas independientes (`Positivo`, `Neutral`, `Negativo`).",
        "",
        "---",
        "",
    ]

    for bloque, sub in df.groupby("bloque", sort=True):
        url_resp = str(sub["url_hoja_respuestas"].iloc[0])
        lineas.append(f"## Bloque `{bloque}` ({len(sub)} formularios · {int(sub['n_preguntas'].sum())} reseñas)")
        lineas.append(f"- **Hoja de respuestas del bloque:** {url_resp}")
        lineas.append("")
        lineas.append("| Formulario | Preguntas | Enlace corto para enviar a anotadores | Anotador 1 | Anotador 2 | Anotador 3 |")
        lineas.append("| :---: | :---: | :--- | :---: | :---: | :---: |")
        for _, r in sub.iterrows():
            lineas.append(
                f"| `{r['formulario_id']}` | {int(r['n_preguntas'])} | {r['url_responder_corta']} | [ ] | [ ] | [ ] |"
            )
        lineas.append("")

    ruta_md.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    assert RUTA_CSV.exists(), f"No existe {RUTA_CSV}"
    df = pd.read_csv(RUTA_CSV)
    df = df.drop_duplicates(subset=["formulario_id"], keep="first").sort_values("formulario_id").reset_index(drop=True)
    df.to_csv(RUTA_CSV, index=False, encoding="utf-8-sig")

    ruta_xlsx = DIR_ORO / "control_asignacion_100_formularios.xlsx"
    ruta_md = DIR_ORO / "LISTA_100_FORMULARIOS_PARA_ENVIAR.md"
    generar_excel(df, ruta_xlsx)
    generar_markdown(df, ruta_md)

    if DIR_REU.exists():
        for src in (RUTA_CSV, ruta_xlsx, ruta_md):
            shutil.copy2(src, DIR_REU / src.name)

    print(f"✓ Organizados {len(df)} formularios ({int(df['n_preguntas'].sum()):,} reseñas)")
    print(f"  - {RUTA_CSV}")
    print(f"  - {ruta_xlsx}")
    print(f"  - {ruta_md}")


if __name__ == "__main__":
    main()
