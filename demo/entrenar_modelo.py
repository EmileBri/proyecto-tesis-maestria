"""Entrena y guarda el modelo de respaldo clásico histórico v4.0 (TF-IDF + regresión logística).

Usa las 57,181 pseudoetiquetas del ensamble local 1.5B-4B (`resenas_llm_local_3clases.json`)
excluyendo siempre el estándar de oro oficial (927). No reemplaza los modelos v5.0 en `modelo_v5/`.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import Pipeline


BASE = Path(__file__).resolve().parent
PROYECTO_PREDETERMINADO = BASE.parent
MODELO = BASE / "modelo" / "tfidf_regresion_logistica.joblib"
CLASES = ["Negativo", "Neutral", "Positivo"]
VERSION_MODELO = "4.0"


def normalizar(serie):
    return serie.str.strip().str.capitalize()


def cargar_datos(proyecto):
    dataset = proyecto / "datos/04_pseudoetiquetas_llm/resenas_llm_local_3clases.json"
    gold_path = proyecto / "resultados/01_estandar_oro/estandar_oro_927.csv"

    reseñas = pd.DataFrame(json.loads(dataset.read_text(encoding="utf-8")))
    gold = pd.read_csv(gold_path)
    reseñas["voto_ensamble"] = normalizar(reseñas["voto_ensamble"])
    gold["voto_humano_final"] = normalizar(gold["voto_humano_final"])

    entrenamiento = reseñas[
        ~reseñas["idx"].isin(gold["idx"]) & reseñas["text"].notna()
    ].copy()

    if len(reseñas) != 58_108:
        raise ValueError(f"Se esperaban 58,108 reseñas; hay {len(reseñas):,}.")
    if len(gold) != 927:
        raise ValueError(f"Se esperaban 927 casos oficiales; hay {len(gold):,}.")
    if len(entrenamiento) != 57_181:
        raise ValueError(
            f"Se esperaban 57,181 reseñas de entrenamiento; hay {len(entrenamiento):,}."
        )
    return entrenamiento, gold


def entrenar(proyecto, salida):
    entrenamiento, gold = cargar_datos(proyecto)
    modelo = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True),
            ),
            (
                "clasificador",
                LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    modelo.fit(entrenamiento["text"], entrenamiento["voto_ensamble"])

    predicciones = modelo.predict(gold["text"])
    metricas_base = {
        "exactitud": accuracy_score(gold["voto_humano_final"], predicciones),
        "f1_macro": f1_score(
            gold["voto_humano_final"],
            predicciones,
            labels=CLASES,
            average="macro",
            zero_division=0,
        ),
        "kappa": cohen_kappa_score(
            gold["voto_humano_final"], predicciones, labels=CLASES
        ),
    }
    ruta_comparacion = (
        proyecto
        / "resultados/02_clasicos/comparacion_clasificadores_representaciones.csv"
    )
    comparacion = pd.read_csv(ruta_comparacion)
    mejores = (
        comparacion.sort_values(
            ["Clasificador", "F1 macro", "Kappa"],
            ascending=[True, False, False],
        )
        .groupby("Clasificador", sort=False)
        .first()
        .reset_index()
    )
    mejores = mejores.sort_values(["F1 macro", "Kappa"], ascending=False)
    mejores_clasificadores = mejores[
        ["Clasificador", "Representación", "Exactitud", "F1 macro", "Kappa"]
    ].to_dict("records")
    huella_comparacion = hashlib.sha256(ruta_comparacion.read_bytes()).hexdigest()
    ruta_protocolo = (
        proyecto / "resultados/02_clasicos/protocolo_80_20_resumen.csv"
    )
    protocolo = pd.read_csv(ruta_protocolo)
    fila_lr = protocolo.query("Modelo == 'Regresión logística'").iloc[0]

    artefacto = {
        "modelo": modelo,
        "metadatos": {
            "version": VERSION_MODELO,
            "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "semilla": 42,
            "representacion": "TF-IDF con unigramas y bigramas",
            "clasificador": "Regresión logística",
            "entrenamiento": len(entrenamiento),
            "evaluacion": len(gold),
            "etiquetas_humanas_entrenamiento": 0,
            "clases": CLASES,
            "metricas": metricas_base,
            "fuente_etiquetas_entrenamiento": "Ensamble local de tres LLM",
            "seleccion_modelo": {
                "criterio": (
                    "Regresión logística predefinida para la demo por su salida "
                    "probabilística y su desempeño interno competitivo"
                ),
                "combinaciones_evaluadas": len(comparacion),
                "mejores_por_clasificador": mejores_clasificadores,
                "fuente": str(ruta_comparacion.relative_to(proyecto)),
                "sha256": huella_comparacion,
            },
            "protocolo_80_20": {
                "desarrollo": 45_744,
                "prueba_pseudoetiquetada": 11_437,
                "folds": 10,
                "parametros": fila_lr["Parámetros elegidos"],
                "f1_macro_cv_media": float(fila_lr["F1 macro CV media"]),
                "f1_macro_cv_de": float(fila_lr["F1 macro CV DE"]),
                "f1_macro_prueba": float(fila_lr["F1 macro prueba ajustado"]),
                "fuente": str(ruta_protocolo.relative_to(proyecto)),
                "sha256": hashlib.sha256(ruta_protocolo.read_bytes()).hexdigest(),
            },
        },
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefacto, salida, compress=3)

    print(f"Modelo guardado en: {salida}")
    print(f"Entrenamiento: {len(entrenamiento):,} reseñas")
    print(
        "Prueba externa humana: "
        f"exactitud={metricas_base['exactitud']:.3f}, "
        f"F1 macro={metricas_base['f1_macro']:.3f}, "
        f"kappa={metricas_base['kappa']:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Entrena el modelo de la demo.")
    parser.add_argument("--proyecto", type=Path, default=PROYECTO_PREDETERMINADO)
    parser.add_argument("--salida", type=Path, default=MODELO)
    argumentos = parser.parse_args()
    entrenar(argumentos.proyecto.resolve(), argumentos.salida.resolve())


if __name__ == "__main__":
    main()
