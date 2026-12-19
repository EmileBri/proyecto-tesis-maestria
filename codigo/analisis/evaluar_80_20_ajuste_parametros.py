"""Ajusta modelos con pseudoetiquetas y reserva el estándar de oro para prueba."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


SEMILLA = 42
FOLDS = 10
CLASES = ["Negativo", "Neutral", "Positivo"]


def normalizar(serie):
    return serie.str.strip().str.capitalize()


def cargar_datos(raiz):
    corpus = pd.DataFrame(
        json.loads(
            (raiz / "datos/etiquetados/resenas_llm_local_3clases.json").read_text(
                encoding="utf-8"
            )
        )
    )
    gold = pd.read_csv(raiz / "resultados/estandar_oro/estandar_oro_927.csv")
    corpus["voto_ensamble"] = normalizar(corpus["voto_ensamble"])
    gold["voto_humano_final"] = normalizar(gold["voto_humano_final"])
    entrenamiento = corpus.loc[
        ~corpus["idx"].isin(gold["idx"]) & corpus["text"].notna(),
        ["idx", "text", "voto_ensamble"],
    ].copy()

    assert len(entrenamiento) == 57_181
    assert len(gold) == 927
    assert set(entrenamiento["idx"]).isdisjoint(gold["idx"])
    return entrenamiento, gold


def medir(y_real, y_predicha):
    return {
        "Exactitud": accuracy_score(y_real, y_predicha),
        "Precisión macro": precision_score(
            y_real, y_predicha, labels=CLASES, average="macro", zero_division=0
        ),
        "Recall macro": recall_score(
            y_real, y_predicha, labels=CLASES, average="macro", zero_division=0
        ),
        "F1 macro": f1_score(
            y_real, y_predicha, labels=CLASES, average="macro", zero_division=0
        ),
        "Kappa": cohen_kappa_score(y_real, y_predicha, labels=CLASES),
    }


def modelos():
    return {
        "Naive Bayes": (
            MultinomialNB(alpha=1.0),
            {"clasificador__alpha": [0.1, 0.25, 0.5, 1.0, 2.0]},
        ),
        "SVM lineal": (
            LinearSVC(C=1.0, class_weight="balanced", random_state=SEMILLA),
            {"clasificador__C": [0.25, 0.5, 1.0, 2.0, 4.0]},
        ),
        "Regresión logística": (
            LogisticRegression(
                C=1.0,
                max_iter=1_000,
                class_weight="balanced",
                random_state=SEMILLA,
            ),
            {"clasificador__C": [0.25, 0.5, 1.0, 2.0, 4.0]},
        ),
        "MLP": (
            MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=100,
                early_stopping=True,
                batch_size=256,
                random_state=SEMILLA,
            ),
            {
                "clasificador__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "clasificador__alpha": [0.0001, 0.001],
            },
        ),
    }


def crear_pipeline(clasificador):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    min_df=5,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("clasificador", clasificador),
        ]
    )


def guardar_parcial(salida, filas, seleccion, predicciones):
    salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(
        salida / "protocolo_80_20_metricas.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(seleccion).to_csv(
        salida / "protocolo_80_20_resumen.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(predicciones).to_csv(
        salida / "protocolo_80_20_predicciones.csv",
        index=False,
        encoding="utf-8-sig",
    )


def evaluar(raiz, solo=None):
    datos, gold = cargar_datos(raiz)
    desarrollo, prueba = train_test_split(
        datos,
        test_size=0.20,
        stratify=datos["voto_ensamble"],
        random_state=SEMILLA,
    )
    assert len(desarrollo) == 45_744
    assert len(prueba) == 11_437
    assert set(desarrollo["idx"]).isdisjoint(prueba["idx"])

    divisor = StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=SEMILLA,
    )
    salida = raiz / "resultados/clasificadores"
    rutas_previas = {
        "filas": salida / "protocolo_80_20_metricas.csv",
        "predicciones": salida / "protocolo_80_20_predicciones.csv",
        "seleccion": salida / "protocolo_80_20_resumen.csv",
    }
    filas = pd.read_csv(rutas_previas["filas"]).to_dict("records") if solo and rutas_previas["filas"].exists() else []
    predicciones = pd.read_csv(rutas_previas["predicciones"]).to_dict("records") if solo and rutas_previas["predicciones"].exists() else []
    seleccion = pd.read_csv(rutas_previas["seleccion"]).to_dict("records") if solo and rutas_previas["seleccion"].exists() else []
    if solo:
        filas = [fila for fila in filas if fila["Modelo"] != solo]
        predicciones = [fila for fila in predicciones if fila["Modelo"] != solo]
        seleccion = [fila for fila in seleccion if fila["Modelo"] != solo]
    inicio = time.perf_counter()

    for nombre, (clasificador, parametros) in modelos().items():
        if solo and nombre != solo:
            continue
        print(f"\n{nombre}")
        objetivo_desarrollo = desarrollo["voto_ensamble"]
        objetivo_prueba = prueba["voto_ensamble"]
        if nombre == "MLP":
            clase_a_id = {clase: i for i, clase in enumerate(CLASES)}
            id_a_clase = {i: clase for clase, i in clase_a_id.items()}
            objetivo_desarrollo = objetivo_desarrollo.map(clase_a_id)
            objetivo_prueba = objetivo_prueba.map(clase_a_id)
        base = crear_pipeline(clasificador)
        base.fit(desarrollo["text"], objetivo_desarrollo)
        f1_base = f1_score(
            objetivo_prueba,
            base.predict(prueba["text"]),
            labels=list(range(len(CLASES))) if nombre == "MLP" else CLASES,
            average="macro",
            zero_division=0,
        )

        busqueda = GridSearchCV(
            crear_pipeline(clasificador),
            parametros,
            scoring="f1_macro",
            cv=divisor,
            n_jobs=2,
            refit=True,
            return_train_score=True,
        )
        busqueda.fit(desarrollo["text"], objetivo_desarrollo)
        mejor = busqueda.best_estimator_
        parametros_limpios = {
            clave.replace("clasificador__", ""): valor
            for clave, valor in busqueda.best_params_.items()
        }

        conjuntos = {
            "Entrenamiento 80 %": (
                desarrollo,
                "voto_ensamble",
            ),
            "Prueba pseudoetiquetada 20 %": (
                prueba,
                "voto_ensamble",
            ),
            "Estándar de oro": (
                gold,
                "voto_humano_final",
            ),
        }
        metricas_conjunto = {}
        for conjunto, (tabla, objetivo) in conjuntos.items():
            predicha = mejor.predict(tabla["text"])
            if nombre == "MLP":
                predicha = np.array([id_a_clase[int(valor)] for valor in predicha])
            metricas = medir(tabla[objetivo], predicha)
            metricas_conjunto[conjunto] = metricas
            filas.append(
                {
                    "Modelo": nombre,
                    "Conjunto": conjunto,
                    "n": len(tabla),
                    **metricas,
                }
            )
            predicciones.extend(
                {
                    "Modelo": nombre,
                    "Conjunto": conjunto,
                    "idx": idx,
                    "Etiqueta real": real,
                    "Predicción": pred,
                }
                for idx, real, pred in zip(tabla["idx"], tabla[objetivo], predicha)
                if conjunto != "Entrenamiento 80 %"
            )

        seleccion.append(
            {
                "Modelo": nombre,
                "Representación": "TF-IDF",
                "Parámetros elegidos": json.dumps(
                    parametros_limpios, ensure_ascii=False
                ),
                "F1 macro CV media": busqueda.best_score_,
                "F1 macro CV DE": busqueda.cv_results_["std_test_score"][
                    busqueda.best_index_
                ],
                "F1 macro prueba base": f1_base,
                "F1 macro prueba ajustado": metricas_conjunto[
                    "Prueba pseudoetiquetada 20 %"
                ]["F1 macro"],
                "Mejora prueba": metricas_conjunto[
                    "Prueba pseudoetiquetada 20 %"
                ]["F1 macro"]
                - f1_base,
            }
        )
        print(seleccion[-1])
        guardar_parcial(salida, filas, seleccion, predicciones)

    metricas = pd.DataFrame(filas)
    resumen = pd.DataFrame(seleccion).sort_values(
        ["F1 macro prueba ajustado", "F1 macro CV media"], ascending=False
    )
    predicciones = pd.DataFrame(predicciones)
    guardar_parcial(salida, filas, resumen.to_dict("records"), predicciones.to_dict("records"))
    reporte = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "semilla": SEMILLA,
        "desarrollo": len(desarrollo),
        "prueba_pseudoetiquetada": len(prueba),
        "estandar_oro": len(gold),
        "folds": FOLDS,
        "estratificacion": "por reseña y voto del ensamble",
        "estandar_oro_usado_en_entrenamiento": False,
        "estandar_oro_usado_en_seleccion": False,
        "criterio_seleccion": "Parámetros: F1 macro de validación cruzada dentro del desarrollo",
        "comparacion_modelos": "F1 macro de prueba interna, con F1 macro CV como segundo criterio de orden",
        "uso_prueba_interna": "Evaluación de la configuración base antes de la búsqueda y de la ajustada después, sin intervenir en GridSearchCV",
        "tiempo_segundos": time.perf_counter() - inicio,
        "mejor_modelo_pseudoetiquetas": resumen.iloc[0].to_dict(),
    }
    (salida / "reporte_protocolo_80_20.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print("\nResumen")
    print(resumen.to_string(index=False))
    return metricas, resumen, predicciones


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).parents[2])
    parser.add_argument("--solo", choices=list(modelos()))
    args = parser.parse_args()
    evaluar(args.proyecto.resolve(), args.solo)


if __name__ == "__main__":
    main()
