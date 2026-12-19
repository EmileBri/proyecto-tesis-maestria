#!/usr/bin/env python3
"""Valida la consolidacion n=927 y genera la exploracion adicional.

Salidas:
  - resultados/consolidacion/manifiesto_consolidacion.json
  - resultados/exploracion/*.csv
  - resultados/exploracion/resumen_exploracion.json
  - resultados/figuras/exploracion/*.png

La seleccion oficial exige voto humano final, voto local y texto utilizable. El
archivo comparacion_estandar_oro.csv conserva 999 filas por trazabilidad.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


RAIZ = Path(__file__).resolve().parents[2]
DIR_RESULTADOS = RAIZ / "resultados" / "estandar_oro"
DIR_CONSOLIDACION = RAIZ / "resultados" / "consolidacion"
DIR_EXPLORACION = RAIZ / "resultados" / "exploracion"
DIR_FIGURAS = RAIZ / "resultados" / "figuras" / "exploracion"

SEMILLA = 42
N_BOOTSTRAP = 5_000
CLASES = ["Negativo", "Neutral", "Positivo"]
MODELOS = {
    "qwen": "Qwen2.5-1.5b",
    "gemma": "Gemma2-2b",
    "phi4": "Phi4-mini",
    "voto_ensamble": "Ensamble local",
    "Claude": "Claude",
    "GPT-5.6 Sol (Medium)": "GPT-5.6 Sol (Medium)",
}


def guardar_csv(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")


def guardar_json(objeto: dict, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(objeto, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def git_salida(*args: str) -> str | None:
    try:
        proceso = subprocess.run(
            ["git", *args],
            cwd=RAIZ,
            check=True,
            capture_output=True,
            text=True,
        )
        return proceso.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def metricas(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "acuerdo": float(accuracy_score(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred, labels=CLASES)),
        "f1_macro": float(
            f1_score(y, pred, labels=CLASES, average="macro", zero_division=0)
        ),
    }


def indices_bootstrap(
    y: np.ndarray, n_iteraciones: int, estratificado: bool, rng: np.random.Generator
):
    n = len(y)
    if not estratificado:
        for _ in range(n_iteraciones):
            yield rng.integers(0, n, n)
        return

    grupos = [np.flatnonzero(y == clase) for clase in CLASES]
    for _ in range(n_iteraciones):
        partes = [rng.choice(grupo, len(grupo), replace=True) for grupo in grupos]
        yield np.concatenate(partes)


def intervalos_modelos(
    df: pd.DataFrame, muestra: str, estratificado: bool
) -> pd.DataFrame:
    y = df["voto_humano_final"].to_numpy()
    columnas = [col for col in MODELOS if col in df and df[col].notna().all()]
    predicciones = {col: df[col].to_numpy() for col in columnas}
    valores = {col: {m: [] for m in ("acuerdo", "kappa", "f1_macro")} for col in columnas}
    rng = np.random.default_rng(SEMILLA)

    for indices in indices_bootstrap(y, N_BOOTSTRAP, estratificado, rng):
        y_b = y[indices]
        for col, pred in predicciones.items():
            met = metricas(y_b, pred[indices])
            for nombre, valor in met.items():
                valores[col][nombre].append(valor)

    filas = []
    for col, pred in predicciones.items():
        puntuales = metricas(y, pred)
        for nombre, puntual in puntuales.items():
            bajo, alto = np.quantile(valores[col][nombre], [0.025, 0.975])
            filas.append(
                {
                    "muestra": muestra,
                    "n": len(df),
                    "modelo": MODELOS[col],
                    "metrica": nombre,
                    "estimacion": puntual,
                    "ic95_inferior": bajo,
                    "ic95_superior": alto,
                    "bootstrap": N_BOOTSTRAP,
                    "estratificado": estratificado,
                }
            )
    return pd.DataFrame(filas)


def comparacion_pareada(
    df: pd.DataFrame, col_a: str, col_b: str, estratificado: bool = True
) -> dict:
    y = df["voto_humano_final"].to_numpy()
    a = df[col_a].to_numpy()
    b = df[col_b].to_numpy()
    correcto_a = a == y
    correcto_b = b == y
    a_si_b_no = int(np.sum(correcto_a & ~correcto_b))
    a_no_b_si = int(np.sum(~correcto_a & correcto_b))
    discordantes = a_si_b_no + a_no_b_si
    p_mcnemar = (
        float(binomtest(min(a_si_b_no, a_no_b_si), discordantes, 0.5).pvalue)
        if discordantes
        else 1.0
    )

    kappa_a = cohen_kappa_score(y, a, labels=CLASES)
    kappa_b = cohen_kappa_score(y, b, labels=CLASES)
    deltas = []
    rng = np.random.default_rng(SEMILLA)
    for indices in indices_bootstrap(y, N_BOOTSTRAP, estratificado, rng):
        y_b = y[indices]
        deltas.append(
            cohen_kappa_score(y_b, a[indices], labels=CLASES)
            - cohen_kappa_score(y_b, b[indices], labels=CLASES)
        )
    bajo, alto = np.quantile(deltas, [0.025, 0.975])
    return {
        "modelo_a": MODELOS[col_a],
        "modelo_b": MODELOS[col_b],
        "n": len(df),
        "a_correcto_b_incorrecto": a_si_b_no,
        "a_incorrecto_b_correcto": a_no_b_si,
        "discordantes": discordantes,
        "p_mcnemar_exacto": p_mcnemar,
        "kappa_a": kappa_a,
        "kappa_b": kappa_b,
        "delta_kappa_a_menos_b": kappa_a - kappa_b,
        "delta_kappa_ic95_inferior": bajo,
        "delta_kappa_ic95_superior": alto,
        "bootstrap": N_BOOTSTRAP,
    }


def leer_condiciones_formularios() -> pd.DataFrame:
    patron = re.compile(
        r"\{idx: '((?:\\.|[^'])*)', textES: '((?:\\.|[^'])*)', "
        r"textEN: '((?:\\.|[^'])*)'\},?"
    )
    filas = []
    posicion = 0
    for ruta in sorted((RAIZ / "codigo/etiquetado/formularios").glob("*.gs")):
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            coincidencia = patron.search(linea)
            if not coincidencia:
                continue
            posicion += 1

            def desescapar(valor: str) -> str:
                try:
                    return ast.literal_eval("'" + valor + "'")
                except (SyntaxError, ValueError):
                    return valor

            idx, texto_es, texto_en = coincidencia.groups()
            texto_es = desescapar(texto_es)
            texto_en = desescapar(texto_en)
            filas.append(
                {
                    "pos": posicion - 1,
                    "idx": int(idx),
                    "espanol_disponible_formulario": bool(texto_es.strip()),
                    "ingles_disponible_formulario": bool(
                        texto_en.strip() and texto_en != "[texto original no disponible]"
                    ),
                }
            )
    resultado = pd.DataFrame(filas)
    if len(resultado) != 999 or resultado["idx"].nunique() != 999:
        raise ValueError("No se pudieron reconstruir las 999 condiciones de los formularios")
    return resultado


def metricas_subgrupos(df: pd.DataFrame) -> pd.DataFrame:
    definiciones = {
        "adjudicadas": df["adjudicado"].eq(True),
        "mayoria_sin_adjudicar": df["adjudicado"].eq(False),
        "acuerdo_humano_unanime": df["acuerdo_humano"].eq(1),
        "acuerdo_humano_no_unanime": df["acuerdo_humano"].lt(1),
        "ingles_visible_a_humanos": df["ingles_disponible_formulario"].eq(True),
        "ingles_no_visible_a_humanos": df["ingles_disponible_formulario"].eq(False),
        "espanol_visible_a_humanos": df["espanol_disponible_formulario"].eq(True),
        "espanol_no_visible_a_humanos": df["espanol_disponible_formulario"].eq(False),
    }
    filas = []
    for nombre, mascara in definiciones.items():
        sub = df.loc[mascara]
        if sub.empty:
            continue
        y = sub["voto_humano_final"].to_numpy()
        for col in ("gemma", "phi4", "qwen", "voto_ensamble"):
            met = metricas(y, sub[col].to_numpy())
            filas.append(
                {
                    "subgrupo": nombre,
                    "n": len(sub),
                    "modelo": MODELOS[col],
                    **met,
                }
            )
    return pd.DataFrame(filas)


def auditar_seleccion(comparacion: pd.DataFrame, condiciones: pd.DataFrame) -> pd.DataFrame:
    auditoria = comparacion.merge(
        condiciones, on=["pos", "idx"], how="left", validate="one_to_one"
    )
    auditoria["tiene_voto_humano_final"] = auditoria["voto_humano_final"].notna()
    auditoria["tiene_voto_llm_local"] = auditoria["voto_ensamble"].notna()
    auditoria["texto_utilizable"] = auditoria["texto_utilizable"].fillna(False).astype(bool)
    auditoria["incluida_base_927"] = (
        auditoria["tiene_voto_humano_final"] & auditoria["tiene_voto_llm_local"]
        & auditoria["texto_utilizable"]
    )
    auditoria["motivo"] = np.select(
        [
            auditoria["incluida_base_927"],
            auditoria["tiene_voto_humano_final"]
            & auditoria["tiene_voto_llm_local"]
            & ~auditoria["texto_utilizable"],
            ~auditoria["tiene_voto_llm_local"] & auditoria["tiene_voto_humano_final"],
            ~auditoria["tiene_voto_llm_local"] & ~auditoria["tiene_voto_humano_final"],
            auditoria["tiene_voto_llm_local"] & ~auditoria["tiene_voto_humano_final"],
        ],
        [
            "incluida_base_927",
            "excluida_sin_texto_utilizable",
            "excluida_sin_voto_llm_local_con_voto_humano_final",
            "excluida_sin_voto_llm_local_sin_voto_humano_final",
            "excluida_sin_voto_humano_final",
        ],
        default="revisar",
    )
    columnas = [
        "pos",
        "idx",
        "n_anotadores",
        "tiene_voto_humano_final",
        "tiene_voto_llm_local",
        "texto_utilizable",
        "incluida_base_927",
        "espanol_disponible_formulario",
        "ingles_disponible_formulario",
        "motivo",
    ]
    return auditoria[columnas]


def solapamiento_errores(df: pd.DataFrame) -> pd.DataFrame:
    y = df["voto_humano_final"].to_numpy()
    columnas = [
        "Claude",
        "gemma",
        "voto_ensamble",
        "phi4",
        "GPT-5.6 Sol (Medium)",
        "qwen",
    ]
    filas = []
    for i, col_a in enumerate(columnas):
        for col_b in columnas[i + 1 :]:
            a = df[col_a].to_numpy() == y
            b = df[col_b].to_numpy() == y
            filas.append(
                {
                    "modelo_a": MODELOS[col_a],
                    "modelo_b": MODELOS[col_b],
                    "ambos_correctos": int(np.sum(a & b)),
                    "solo_a_correcto": int(np.sum(a & ~b)),
                    "solo_b_correcto": int(np.sum(~a & b)),
                    "ambos_incorrectos": int(np.sum(~a & ~b)),
                }
            )
    return pd.DataFrame(filas)


def crear_figura_intervalos(intervalos: pd.DataFrame) -> None:
    datos = intervalos[
        (intervalos["muestra"] == "balanceada") & (intervalos["metrica"] == "kappa")
    ].copy()
    orden = datos.sort_values("estimacion")["modelo"].tolist()
    datos["modelo"] = pd.Categorical(datos["modelo"], categories=orden, ordered=True)
    datos = datos.sort_values("modelo")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    xerr = np.vstack(
        [
            datos["estimacion"] - datos["ic95_inferior"],
            datos["ic95_superior"] - datos["estimacion"],
        ]
    )
    ax.errorbar(
        datos["estimacion"],
        datos["modelo"].astype(str),
        xerr=xerr,
        fmt="o",
        color="#24527a",
        ecolor="#7aa6c2",
        capsize=4,
    )
    ax.set_xlabel("Kappa de Cohen (IC 95% bootstrap estratificado)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIR_FIGURAS / "kappa_modelos_balanceada_ic95.png", dpi=180)

    # Variante para presentacion: explicita qué entidades se comparan. La figura
    # original se conserva para trazabilidad del cierre del 3 de agosto.
    ax.set_title("Acuerdo entre modelos y estándar de oro: kappa de Cohen con IC 95%")
    ax.set_xlabel("Kappa de Cohen")
    fig.tight_layout()
    fig.savefig(
        DIR_FIGURAS / "acuerdo_modelos_estandar_oro_kappa_ic95.png",
        dpi=180,
    )
    plt.close(fig)


def crear_manifiesto(base: pd.DataFrame, balanceada: pd.DataFrame) -> dict:
    rutas = [
        "datos/estandar_oro/fuentes/muestra_humana_999.csv",
        "datos/estandar_oro/fuentes/muestra_llm_local_931.csv",
        "datos/estandar_oro/fuentes/adjudicacion.csv",
        "datos/estandar_oro/fuentes/adjudicacion_complementaria_3_anotadores.csv",
        "datos/estandar_oro/vanguardia/claude_999.csv",
        "datos/estandar_oro/vanguardia/chatgpt_999.csv",
        "resultados/estandar_oro/comparacion_estandar_oro.csv",
        "resultados/estandar_oro/estandar_oro_927.csv",
        "resultados/estandar_oro/muestra_balanceada.csv",
        "resultados/estandar_oro/auditoria_seleccion_anotadores.csv",
        "resultados/estandar_oro/manifiesto_seleccion_anotadores.json",
        "resultados/estandar_oro/reporte_estandar_oro.json",
        "resultados/estandar_oro/reporte_balanceado.json",
        "resultados/estandar_oro/reporte_vanguardia.json",
        "notebooks/02_evaluacion/evaluar_llms_locales.ipynb",
        "notebooks/02_evaluacion/evaluar_balanceado.ipynb",
        "notebooks/02_evaluacion/comparar_llms_vanguardia.ipynb",
        "notebooks/02_evaluacion/linea_base_tfidf.ipynb",
        "notebooks/02_evaluacion/linea_base_bow_embeddings.ipynb",
        "resultados/clasificadores/comparacion_clasificadores_representaciones.csv",
        "resultados/clasificadores/predicciones_clasificadores_927.csv",
        "resultados/clasificadores/reporte_clasificadores_representaciones.json",
        "codigo/analisis/cerrar_consolidacion.py",
    ]
    archivos = []
    for relativa in rutas:
        ruta = RAIZ / relativa
        archivos.append(
            {
                "ruta": relativa,
                "bytes": ruta.stat().st_size,
                "sha256": sha256(ruta),
            }
        )

    estado_git = git_salida("status", "--porcelain")
    return {
        "generado": datetime.now().astimezone().isoformat(timespec="seconds"),
        "criterio": "n=927: voto humano final, voto local y texto utilizable",
        "conteos_validados": {
            "muestra_trazabilidad": 999,
            "anotadas_humanos": int(base["n_anotadores"].gt(0).sum()),
            "csv_llm_intermedio": int(base["voto_ensamble"].notna().sum()),
            "base_oficial": int(base["incluida_base_927"].sum()),
            "balanceada": len(balanceada),
            "n_por_clase_balanceada": int(balanceada["voto_humano_final"].value_counts().min()),
            "adjudicadas_base_oficial": int(base.loc[base["incluida_base_927"], "adjudicado"].sum()),
        },
        "entorno": {
            "python": sys.version.split()[0],
            "plataforma": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "modelos": {
            "locales_experimento": ["qwen2.5:1.5b", "gemma2:2b", "phi4-mini"],
            "digest_local_experimento": "no registrado en los artefactos originales",
            "claude_version": (
                "Claude Sonnet 5; esfuerzo Medium; pensamiento para tareas "
                "complejas activo; corrida 2026-07-15"
            ),
            "chatgpt_version": "GPT-5.6 Sol; razonamiento Medium; corrida 2026-08-03",
        },
        "git": {
            "commit": git_salida("rev-parse", "HEAD"),
            "arbol_limpio": estado_git == "",
            "nota": "La reorganizacion y los resultados deben respaldarse en Git por separado.",
        },
        "archivos": archivos,
    }


def main() -> None:
    comparacion = pd.read_csv(DIR_RESULTADOS / "comparacion_estandar_oro.csv")
    balanceada = pd.read_csv(DIR_RESULTADOS / "muestra_balanceada.csv")
    vanguardia = pd.read_csv(DIR_RESULTADOS / "comparacion_vanguardia.csv")

    if len(comparacion) != 999:
        raise ValueError(f"Se esperaban 999 filas de trazabilidad, hay {len(comparacion)}")
    mascara_oficial = comparacion["incluida_base_927"].fillna(False).astype(bool)
    oficial = comparacion.loc[mascara_oficial].copy()
    if len(oficial) != 927:
        raise ValueError(f"La base oficial debe tener 927 filas, tiene {len(oficial)}")
    if oficial.loc[oficial["es_empate"], "voto_humano_final"].isna().any():
        raise ValueError("La base oficial contiene empates sin adjudicar")
    n_por_clase = int(oficial["voto_humano_final"].value_counts().min())
    if len(balanceada) != 3 * n_por_clase or set(balanceada["voto_humano_final"].value_counts()) != {n_por_clase}:
        raise ValueError(
            f"La muestra balanceada debe tener {3 * n_por_clase} filas y "
            f"{n_por_clase} por clase"
        )
    if not balanceada["idx"].isin(oficial["idx"]).all():
        raise ValueError("La muestra balanceada contiene filas fuera de la base oficial")
    if len(vanguardia) != len(balanceada) or set(vanguardia["idx"]) != set(balanceada["idx"]):
        raise ValueError("La comparacion de vanguardia no coincide con la muestra balanceada")

    condiciones = leer_condiciones_formularios()
    auditoria = auditar_seleccion(comparacion, condiciones)
    oficial = oficial.merge(condiciones, on=["pos", "idx"], how="left", validate="one_to_one")
    if oficial[["espanol_disponible_formulario", "ingles_disponible_formulario"]].isna().any().any():
        raise ValueError("Faltan condiciones de formulario para la base oficial")

    intervalos = pd.concat(
        [
            intervalos_modelos(oficial, "cruda", estratificado=False),
            intervalos_modelos(vanguardia, "balanceada", estratificado=True),
        ],
        ignore_index=True,
    )
    comparaciones = pd.DataFrame(
        [
            comparacion_pareada(vanguardia, "Claude", "gemma"),
            comparacion_pareada(vanguardia, "gemma", "voto_ensamble"),
            comparacion_pareada(vanguardia, "voto_ensamble", "phi4"),
            comparacion_pareada(
                vanguardia, "voto_ensamble", "GPT-5.6 Sol (Medium)"
            ),
            comparacion_pareada(vanguardia, "phi4", "GPT-5.6 Sol (Medium)"),
            comparacion_pareada(vanguardia, "voto_ensamble", "qwen"),
            comparacion_pareada(vanguardia, "Claude", "GPT-5.6 Sol (Medium)"),
        ]
    )
    subgrupos = metricas_subgrupos(oficial)
    solapamiento = solapamiento_errores(vanguardia)

    guardar_csv(intervalos, DIR_EXPLORACION / "metricas_intervalos_ic95.csv")
    guardar_csv(comparaciones, DIR_EXPLORACION / "comparaciones_pareadas.csv")
    guardar_csv(subgrupos, DIR_EXPLORACION / "desempeno_subgrupos.csv")
    guardar_csv(solapamiento, DIR_EXPLORACION / "solapamiento_errores.csv")
    guardar_csv(auditoria, DIR_EXPLORACION / "auditoria_seleccion_999.csv")
    crear_figura_intervalos(intervalos)

    gemma_vs_ensamble = comparaciones[
        (comparaciones["modelo_a"] == "Gemma2-2b")
        & (comparaciones["modelo_b"] == "Ensamble local")
    ].iloc[0]
    claude_vs_gemma = comparaciones[
        (comparaciones["modelo_a"] == "Claude")
        & (comparaciones["modelo_b"] == "Gemma2-2b")
    ].iloc[0]
    claude_vs_gpt = comparaciones[
        (comparaciones["modelo_a"] == "Claude")
        & (comparaciones["modelo_b"] == "GPT-5.6 Sol (Medium)")
    ].iloc[0]
    resumen = {
        "generado": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metodo": {
            "bootstrap_iteraciones": N_BOOTSTRAP,
            "semilla": SEMILLA,
            "cruda": "bootstrap no parametrico",
            "balanceada": "bootstrap estratificado por clase humana",
            "comparacion_acierto": "McNemar exacto bilateral",
            "comparacion_kappa": "delta pareada con IC 95% bootstrap",
        },
        "conteos_condicion_anotacion_base_927": {
            "sin_ingles_visible_a_humanos": int((~oficial["ingles_disponible_formulario"]).sum()),
            "sin_espanol_visible_a_humanos": int((~oficial["espanol_disponible_formulario"]).sum()),
            "adjudicadas": int(oficial["adjudicado"].sum()),
            "acuerdo_humano_no_unanime": int(oficial["acuerdo_humano"].lt(1).sum()),
        },
        "auditoria_seleccion_999": {
            "sin_ingles_visible_en_formulario": int(
                (~auditoria["ingles_disponible_formulario"]).sum()
            ),
            "sin_voto_llm_local": int((~auditoria["tiene_voto_llm_local"]).sum()),
            "sin_voto_llm_local_y_sin_ingles_en_formulario": int(
                (
                    ~auditoria["tiene_voto_llm_local"]
                    & ~auditoria["ingles_disponible_formulario"]
                ).sum()
            ),
            "sin_ingles_en_formulario_incluidas_base_927": int(
                (
                    ~auditoria["ingles_disponible_formulario"]
                    & auditoria["incluida_base_927"]
                ).sum()
            ),
            "motivos": {
                str(k): int(v) for k, v in auditoria["motivo"].value_counts().items()
            },
        },
        "comparaciones_clave": {
            "claude_menos_gemma_delta_kappa": float(claude_vs_gemma["delta_kappa_a_menos_b"]),
            "claude_menos_gemma_ic95": [
                float(claude_vs_gemma["delta_kappa_ic95_inferior"]),
                float(claude_vs_gemma["delta_kappa_ic95_superior"]),
            ],
            "claude_vs_gemma_p_mcnemar": float(claude_vs_gemma["p_mcnemar_exacto"]),
            "gemma_menos_ensamble_delta_kappa": float(gemma_vs_ensamble["delta_kappa_a_menos_b"]),
            "gemma_menos_ensamble_ic95": [
                float(gemma_vs_ensamble["delta_kappa_ic95_inferior"]),
                float(gemma_vs_ensamble["delta_kappa_ic95_superior"]),
            ],
            "gemma_vs_ensamble_p_mcnemar": float(gemma_vs_ensamble["p_mcnemar_exacto"]),
            "claude_menos_gpt_5_6_delta_kappa": float(
                claude_vs_gpt["delta_kappa_a_menos_b"]
            ),
            "claude_menos_gpt_5_6_ic95": [
                float(claude_vs_gpt["delta_kappa_ic95_inferior"]),
                float(claude_vs_gpt["delta_kappa_ic95_superior"]),
            ],
            "claude_vs_gpt_5_6_p_mcnemar": float(
                claude_vs_gpt["p_mcnemar_exacto"]
            ),
        },
        "advertencias": [
            "Las comparaciones adicionales son exploratorias y no cambian las metricas oficiales.",
            "Los subgrupos no fueron preespecificados y no deben interpretarse como pruebas confirmatorias.",
            "Las 68 filas sin voto LLM local coinciden con formularios sin ingles visible; la exclusion no es aleatoria respecto a esa condicion.",
            "Faltan los digests originales de los modelos locales.",
        ],
    }
    guardar_json(resumen, DIR_EXPLORACION / "resumen_exploracion.json")
    guardar_json(crear_manifiesto(comparacion, balanceada), DIR_CONSOLIDACION / "manifiesto_consolidacion.json")

    print(
        f"Consolidacion validada: 999 trazables, 927 oficiales, "
        f"{len(balanceada)} balanceadas."
    )
    print(f"Exploracion generada con {N_BOOTSTRAP:,} remuestreos.")


if __name__ == "__main__":
    main()
