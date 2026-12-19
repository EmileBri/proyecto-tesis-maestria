"""Compara cuatro clasificadores y cuatro representaciones de texto."""

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight


CLASES = ["Negativo", "Neutral", "Positivo"]
REPRESENTACIONES = ["BoW", "TF-IDF", "CBOW", "Skip-gram"]
CLASIFICADORES = ["Naive Bayes", "SVM lineal", "Regresión logística", "MLP"]
METRICAS = ["Precisión macro", "Recall macro", "F1 macro", "Exactitud", "Kappa"]
SEMILLA = 42
N_GOLD = 927
N_ENTRENAMIENTO = 57_181


def encontrar_raiz(inicio=None):
    inicio = Path(inicio or Path.cwd()).resolve()
    for ruta in (inicio, *inicio.parents):
        if (ruta / "ESTRUCTURA_PROYECTO.md").exists():
            return ruta
    raise FileNotFoundError("Ejecuta el análisis desde el proyecto o una subcarpeta.")


def normalizar(serie):
    return serie.str.strip().str.capitalize()


def medir(y_real, y_predicha):
    return {
        "Exactitud": accuracy_score(y_real, y_predicha),
        "Precisión macro": precision_score(
            y_real,
            y_predicha,
            labels=CLASES,
            average="macro",
            zero_division=0,
        ),
        "Recall macro": recall_score(
            y_real,
            y_predicha,
            labels=CLASES,
            average="macro",
            zero_division=0,
        ),
        "F1 macro": f1_score(
            y_real,
            y_predicha,
            labels=CLASES,
            average="macro",
            zero_division=0,
        ),
        "Kappa": cohen_kappa_score(y_real, y_predicha, labels=CLASES),
    }


def promediar_embeddings(documentos, modelo):
    vectores = []
    for tokens in documentos:
        conocidos = [token for token in tokens if token in modelo.wv]
        if conocidos:
            vector = modelo.wv[conocidos].mean(axis=0)
        else:
            vector = np.zeros(modelo.vector_size)
        vectores.append(vector)
    return np.asarray(vectores)


def cargar_datos(raiz):
    dataset = raiz / "datos/etiquetados/resenas_llm_local_3clases.json"
    gold_path = raiz / "resultados/estandar_oro/estandar_oro_927.csv"

    with open(dataset, encoding="utf-8") as archivo:
        corpus = pd.DataFrame(json.load(archivo))
    gold = pd.read_csv(gold_path)

    corpus["voto_ensamble"] = normalizar(corpus["voto_ensamble"])
    gold["voto_humano_final"] = normalizar(gold["voto_humano_final"])
    entrenamiento = corpus.loc[
        ~corpus["idx"].isin(gold["idx"]) & corpus["text"].notna(),
        ["idx", "text", "voto_ensamble"],
    ].copy()
    prueba = gold[["idx", "text", "voto_humano_final"]].copy()

    assert len(corpus) == 58_108
    assert len(gold) == N_GOLD
    assert len(entrenamiento) == N_ENTRENAMIENTO
    assert prueba["text"].notna().all()
    assert set(entrenamiento["idx"]).isdisjoint(prueba["idx"])
    return corpus, entrenamiento, prueba


def construir_representaciones(entrenamiento, prueba):
    matrices = {}
    detalles = {}

    for nombre, vectorizador in [
        ("BoW", CountVectorizer(min_df=5, ngram_range=(1, 2))),
        (
            "TF-IDF",
            TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True),
        ),
    ]:
        inicio = time.perf_counter()
        X_entrenamiento = vectorizador.fit_transform(entrenamiento["text"])
        X_prueba = vectorizador.transform(prueba["text"])
        segundos = time.perf_counter() - inicio
        matrices[nombre] = (X_entrenamiento, X_prueba, "dispersa")
        detalles[nombre] = {
            "vocabulario": len(vectorizador.vocabulary_),
            "segundos": segundos,
        }
        print(f"{nombre}: {len(vectorizador.vocabulary_):,} rasgos, {segundos:.1f} s")

    tokens_entrenamiento = [
        simple_preprocess(texto, deacc=True) for texto in entrenamiento["text"]
    ]
    tokens_prueba = [simple_preprocess(texto, deacc=True) for texto in prueba["text"]]
    parametros = {
        "vector_size": 100,
        "window": 5,
        "min_count": 5,
        "epochs": 15,
        "workers": 1,
        "seed": SEMILLA,
    }

    for nombre, sg in [("CBOW", 0), ("Skip-gram", 1)]:
        inicio = time.perf_counter()
        modelo = Word2Vec(sentences=tokens_entrenamiento, sg=sg, **parametros)
        X_entrenamiento = promediar_embeddings(tokens_entrenamiento, modelo)
        X_prueba = promediar_embeddings(tokens_prueba, modelo)
        segundos = time.perf_counter() - inicio
        matrices[nombre] = (X_entrenamiento, X_prueba, "densa")
        detalles[nombre] = {
            "vocabulario": len(modelo.wv),
            "segundos": segundos,
            "parametros": parametros,
        }
        print(f"{nombre}: {len(modelo.wv):,} palabras, {segundos:.1f} s")

    return matrices, detalles


def crear_clasificador(nombre, tipo_matriz):
    if nombre == "Naive Bayes":
        if tipo_matriz == "dispersa":
            return MultinomialNB(alpha=1.0), True
        return GaussianNB(), True

    if nombre == "SVM lineal":
        modelo = LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=SEMILLA,
        )
    elif nombre == "Regresión logística":
        modelo = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEMILLA,
        )
    elif nombre == "MLP":
        modelo = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=4,
            random_state=SEMILLA,
        )
    else:
        raise ValueError(f"Clasificador desconocido: {nombre}")

    if tipo_matriz == "densa":
        modelo = Pipeline([("escala", StandardScaler()), ("modelo", modelo)])
    return modelo, nombre == "MLP"


def ajustar(modelo, X, y, usar_pesos, pesos):
    if not usar_pesos:
        modelo.fit(X, y)
    elif isinstance(modelo, Pipeline):
        modelo.fit(X, y, modelo__sample_weight=pesos)
    else:
        modelo.fit(X, y, sample_weight=pesos)


def evaluar_combinaciones(
    matrices,
    entrenamiento,
    prueba,
    columna_entrenamiento="voto_ensamble",
    columna_prueba="voto_humano_final",
    clasificadores=None,
    representaciones=None,
):
    y_entrenamiento = entrenamiento[columna_entrenamiento]
    y_prueba = prueba[columna_prueba]
    pesos = compute_sample_weight("balanced", y_entrenamiento)
    predicciones = prueba[["idx", "text", columna_prueba]].copy()
    filas = []
    diagnostico = []

    for clasificador in clasificadores or CLASIFICADORES:
        for representacion in representaciones or REPRESENTACIONES:
            X_entrenamiento, X_prueba, tipo_matriz = matrices[representacion]
            modelo, usar_pesos = crear_clasificador(clasificador, tipo_matriz)
            inicio = time.perf_counter()

            if clasificador == "MLP":
                a_numero = {clase: numero for numero, clase in enumerate(CLASES)}
                y_ajuste = y_entrenamiento.map(a_numero)
            else:
                y_ajuste = y_entrenamiento

            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always", ConvergenceWarning)
                ajustar(modelo, X_entrenamiento, y_ajuste, usar_pesos, pesos)
            prediccion = modelo.predict(X_prueba)
            if clasificador == "MLP":
                prediccion = np.asarray(CLASES)[prediccion.astype(int)]
            segundos = time.perf_counter() - inicio
            resultado = {
                "Clasificador": clasificador,
                "Representación": representacion,
                "n": len(prueba),
                **medir(y_prueba, prediccion),
            }
            filas.append(resultado)
            predicciones[f"{clasificador} | {representacion}"] = prediccion
            diagnostico.append(
                {
                    "clasificador": clasificador,
                    "representacion": representacion,
                    "segundos": segundos,
                    "advertencia_convergencia": any(
                        issubclass(aviso.category, ConvergenceWarning)
                        for aviso in avisos
                    ),
                }
            )
            print(
                f"{clasificador:20s} | {representacion:9s} | "
                f"F1={resultado['F1 macro']:.3f} | "
                f"kappa={resultado['Kappa']:.3f} | {segundos:.1f} s"
            )

    return pd.DataFrame(filas), predicciones, diagnostico


def tabla_para_articulo(comparacion):
    indice = pd.MultiIndex.from_product(
        [CLASIFICADORES, METRICAS], names=["Clasificador", "Métrica"]
    )
    return (
        comparacion.melt(
            id_vars=["Clasificador", "Representación"],
            value_vars=METRICAS,
            var_name="Métrica",
            value_name="Valor",
        )
        .pivot(
            index=["Clasificador", "Métrica"],
            columns="Representación",
            values="Valor",
        )
        .reindex(indice)
        .reindex(columns=REPRESENTACIONES)
    )


def comprobar_resultados(comparacion, predicciones):
    assert len(comparacion) == 16
    assert comparacion["n"].eq(N_GOLD).all()
    assert comparacion[METRICAS].notna().all().all()
    assert len(predicciones) == N_GOLD

    esperadas = {
        "TF-IDF": (0.61596548004315, 0.6138444890822489, 0.4172930538560554),
        "BoW": (0.5889967637540453, 0.5773993030394619, 0.3708772417331082),
        "CBOW": (0.552319309600863, 0.5535799624180626, 0.33077091683366733),
        "Skip-gram": (0.5458468176914779, 0.5467572882543666, 0.3215166766631027),
    }
    for representacion, valores in esperadas.items():
        fila = comparacion.query(
            "Clasificador == 'Regresión logística' "
            "and Representación == @representacion"
        ).iloc[0]
        np.testing.assert_allclose(
            [fila["Exactitud"], fila["F1 macro"], fila["Kappa"]],
            valores,
            atol=1e-12,
        )


def guardar_resultados(
    raiz, corpus, entrenamiento, prueba, comparacion, predicciones, detalles, diagnostico
):
    salida = raiz / "resultados/clasificadores"
    salida.mkdir(parents=True, exist_ok=True)
    comparacion.to_csv(
        salida / "comparacion_clasificadores_representaciones.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predicciones.to_csv(
        salida / "predicciones_clasificadores_927.csv",
        index=False,
        encoding="utf-8-sig",
    )

    orden_lr = ["TF-IDF", "BoW", "CBOW", "Skip-gram"]
    comparacion_lr = (
        comparacion[comparacion["Clasificador"] == "Regresión logística"]
        .set_index("Representación")
        .loc[orden_lr]
        .reset_index()
    )
    comparacion_lr.insert(
        0,
        "Modelo",
        comparacion_lr["Representación"] + " + regresión logística",
    )
    comparacion_lr = comparacion_lr.drop(columns=["Clasificador", "Representación"])
    comparacion_lr.to_csv(
        salida / "comparacion_representaciones.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparacion_lr.iloc[[1]].to_csv(
        salida / "metricas_bow.csv", index=False, encoding="utf-8-sig"
    )
    comparacion_lr.iloc[[2]].to_csv(
        salida / "metricas_word2vec_cbow.csv", index=False, encoding="utf-8-sig"
    )
    comparacion_lr.iloc[[3]].to_csv(
        salida / "metricas_word2vec_skipgram.csv", index=False, encoding="utf-8-sig"
    )

    reporte = {
        "criterio_consolidacion": "n927",
        "corpus": len(corpus),
        "entrenamiento": len(entrenamiento),
        "evaluacion": len(prueba),
        "semilla": SEMILLA,
        "representaciones": detalles,
        "clasificadores": {
            "Naive Bayes": {
                "dispersas": "MultinomialNB(alpha=1.0)",
                "densas": "GaussianNB",
                "balanceo": "sample_weight",
            },
            "SVM lineal": {
                "C": 1.0,
                "class_weight": "balanced",
                "max_iter": 5000,
            },
            "Regresión logística": {
                "max_iter": 1000,
                "class_weight": "balanced",
            },
            "MLP": {
                "hidden_layer_sizes": [64],
                "max_iter": 40,
                "early_stopping": True,
                "validation_fraction": 0.1,
                "n_iter_no_change": 4,
                "balanceo": "sample_weight",
            },
        },
        "diagnostico": diagnostico,
        "metricas": comparacion.to_dict("records"),
    }
    with open(
        salida / "reporte_clasificadores_representaciones.json",
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(reporte, archivo, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comparacion_lr))
    ancho = 0.36
    barras_f1 = ax.bar(
        x - ancho / 2, comparacion_lr["F1 macro"], ancho, label="F1 macro"
    )
    barras_kappa = ax.bar(
        x + ancho / 2, comparacion_lr["Kappa"], ancho, label="Kappa"
    )
    ax.bar_label(barras_f1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(barras_kappa, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, orden_lr)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Puntuación frente al estándar de oro")
    ax.set_title("Regresión logística por representación (n = 927)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        salida / "comparacion_representaciones.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)


def ejecutar(raiz=None):
    raiz = Path(raiz).resolve() if raiz else encontrar_raiz()
    corpus, entrenamiento, prueba = cargar_datos(raiz)
    print(f"Corpus: {len(corpus):,}")
    print(f"Entrenamiento: {len(entrenamiento):,}")
    print(f"Prueba humana: {len(prueba):,}")

    matrices, detalles = construir_representaciones(entrenamiento, prueba)
    comparacion, predicciones, diagnostico = evaluar_combinaciones(
        matrices, entrenamiento, prueba
    )
    comprobar_resultados(comparacion, predicciones)
    guardar_resultados(
        raiz,
        corpus,
        entrenamiento,
        prueba,
        comparacion,
        predicciones,
        detalles,
        diagnostico,
    )
    return comparacion, tabla_para_articulo(comparacion)


if __name__ == "__main__":
    comparacion, tabla = ejecutar()
    print("\nTabla para el artículo:")
    print(tabla.round(3).to_string())
