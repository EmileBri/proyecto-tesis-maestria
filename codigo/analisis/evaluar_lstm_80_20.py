"""Evalúa una LSTM sin usar el estándar de oro durante el entrenamiento."""

import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset


SEMILLA = 42
CLASES = ["Negativo", "Neutral", "Positivo"]
ETIQUETA_A_ID = {clase: i for i, clase in enumerate(CLASES)}
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def normalizar(serie):
    return serie.str.strip().str.capitalize()


def tokenizar(texto):
    return TOKEN.findall(str(texto).lower())


def crear_vocabulario(textos, max_vocabulario):
    frecuencias = Counter(token for texto in textos for token in tokenizar(texto))
    vocabulario = {"<PAD>": 0, "<UNK>": 1}
    for token, _ in frecuencias.most_common(max_vocabulario - 2):
        vocabulario[token] = len(vocabulario)
    return vocabulario


def codificar(textos, vocabulario, longitud_maxima):
    matriz = np.zeros((len(textos), longitud_maxima), dtype=np.int64)
    longitudes = np.ones(len(textos), dtype=np.int64)
    for i, texto in enumerate(textos):
        ids = [vocabulario.get(token, 1) for token in tokenizar(texto)][
            :longitud_maxima
        ]
        if ids:
            matriz[i, : len(ids)] = ids
            longitudes[i] = len(ids)
    return torch.from_numpy(matriz), torch.from_numpy(longitudes)


def codificar_etiquetas(etiquetas):
    return torch.tensor([ETIQUETA_A_ID[x] for x in etiquetas], dtype=torch.long)


class LSTMClasificador(nn.Module):
    def __init__(self, vocabulario, embedding, ocultas):
        super().__init__()
        self.embedding = nn.Embedding(vocabulario, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding, ocultas, batch_first=True)
        self.salida = nn.Linear(ocultas, len(CLASES))

    def forward(self, entradas, longitudes):
        vectores = self.embedding(entradas)
        empaquetado = pack_padded_sequence(
            vectores,
            longitudes.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (estado, _) = self.lstm(empaquetado)
        return self.salida(estado[-1])


def crear_cargador(textos, etiquetas, vocabulario, args, barajar):
    entradas, longitudes = codificar(textos, vocabulario, args.longitud_maxima)
    objetivos = codificar_etiquetas(etiquetas)
    generador = torch.Generator().manual_seed(SEMILLA)
    return DataLoader(
        TensorDataset(entradas, longitudes, objetivos),
        batch_size=args.lote,
        shuffle=barajar,
        generator=generador,
    )


def pesos_clases(etiquetas, dispositivo):
    conteos = pd.Series(etiquetas).value_counts()
    pesos = [len(etiquetas) / (len(CLASES) * conteos[clase]) for clase in CLASES]
    return torch.tensor(pesos, dtype=torch.float32, device=dispositivo)


def entrenar_modelo(textos, etiquetas, vocabulario, args, dispositivo, semilla):
    fijar_semilla(semilla)
    modelo = LSTMClasificador(
        len(vocabulario), args.embedding, args.ocultas
    ).to(dispositivo)
    cargador = crear_cargador(
        textos, etiquetas, vocabulario, args, barajar=True
    )
    perdida = nn.CrossEntropyLoss(weight=pesos_clases(etiquetas, dispositivo))
    optimizador = torch.optim.Adam(modelo.parameters(), lr=args.aprendizaje)

    modelo.train()
    for epoca in range(1, args.epocas + 1):
        acumulada = 0.0
        for entradas, longitudes, objetivos in cargador:
            entradas = entradas.to(dispositivo)
            longitudes = longitudes.to(dispositivo)
            objetivos = objetivos.to(dispositivo)
            optimizador.zero_grad()
            salida = modelo(entradas, longitudes)
            valor = perdida(salida, objetivos)
            valor.backward()
            optimizador.step()
            acumulada += valor.item() * len(objetivos)
        print(f"  época {epoca}/{args.epocas}, pérdida={acumulada / len(textos):.4f}")
    return modelo


def predecir(modelo, textos, vocabulario, args, dispositivo):
    entradas, longitudes = codificar(textos, vocabulario, args.longitud_maxima)
    cargador = DataLoader(
        TensorDataset(entradas, longitudes),
        batch_size=args.lote,
        shuffle=False,
    )
    salida = []
    modelo.eval()
    with torch.no_grad():
        for lote, largos in cargador:
            logits = modelo(lote.to(dispositivo), largos.to(dispositivo))
            salida.extend(logits.argmax(dim=1).cpu().tolist())
    return np.array([CLASES[i] for i in salida])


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
    datos = corpus.loc[
        ~corpus["idx"].isin(gold["idx"]) & corpus["text"].notna(),
        ["idx", "text", "voto_ensamble"],
    ].copy()
    assert len(datos) == 57_181 and len(gold) == 927
    assert set(datos["idx"]).isdisjoint(gold["idx"])
    return datos, gold


def ejecutar(raiz, args):
    datos, gold = cargar_datos(raiz)
    desarrollo, prueba = train_test_split(
        datos,
        test_size=0.20,
        stratify=datos["voto_ensamble"],
        random_state=SEMILLA,
    )
    dispositivo = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Dispositivo: {dispositivo}")
    divisor = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=SEMILLA,
    )
    detalle = []
    inicio = time.perf_counter()
    salida = raiz / "resultados/clasificadores"
    salida.mkdir(parents=True, exist_ok=True)

    for fold, (indices_entrenamiento, indices_validacion) in enumerate(
        divisor.split(desarrollo, desarrollo["voto_ensamble"]), start=1
    ):
        entrenamiento_fold = desarrollo.iloc[indices_entrenamiento]
        validacion_fold = desarrollo.iloc[indices_validacion]
        vocabulario = crear_vocabulario(
            entrenamiento_fold["text"], args.max_vocabulario
        )
        print(f"\nFold {fold}/{args.folds}, vocabulario={len(vocabulario):,}")
        modelo = entrenar_modelo(
            entrenamiento_fold["text"].tolist(),
            entrenamiento_fold["voto_ensamble"].tolist(),
            vocabulario,
            args,
            dispositivo,
            SEMILLA + fold,
        )
        predicha = predecir(
            modelo,
            validacion_fold["text"].tolist(),
            vocabulario,
            args,
            dispositivo,
        )
        detalle.append(
            {
                "Fold": fold,
                "n entrenamiento": len(entrenamiento_fold),
                "n validación": len(validacion_fold),
                **medir(validacion_fold["voto_ensamble"], predicha),
            }
        )
        pd.DataFrame(detalle).to_csv(
            salida / "lstm_10_folds_detalle.csv",
            index=False,
            encoding="utf-8-sig",
        )
        del modelo

    detalle = pd.DataFrame(detalle)
    columnas_metricas = [
        "Exactitud",
        "Precisión macro",
        "Recall macro",
        "F1 macro",
        "Kappa",
    ]
    resumen_cv = {
        f"{columna} media": detalle[columna].mean()
        for columna in columnas_metricas
    }
    resumen_cv.update(
        {f"{columna} DE": detalle[columna].std() for columna in columnas_metricas}
    )

    print("\nEntrenamiento final sobre el 80 %")
    vocabulario = crear_vocabulario(desarrollo["text"], args.max_vocabulario)
    modelo = entrenar_modelo(
        desarrollo["text"].tolist(),
        desarrollo["voto_ensamble"].tolist(),
        vocabulario,
        args,
        dispositivo,
        SEMILLA,
    )
    conjuntos = {
        "Entrenamiento 80 %": (desarrollo, "voto_ensamble"),
        "Prueba pseudoetiquetada 20 %": (prueba, "voto_ensamble"),
        "Estándar de oro": (gold, "voto_humano_final"),
    }
    metricas = []
    predicciones = []
    for conjunto, (tabla, objetivo) in conjuntos.items():
        predicha = predecir(
            modelo, tabla["text"].tolist(), vocabulario, args, dispositivo
        )
        metricas.append(
            {"Modelo": "LSTM", "Conjunto": conjunto, "n": len(tabla), **medir(tabla[objetivo], predicha)}
        )
        if conjunto != "Entrenamiento 80 %":
            predicciones.extend(
                {
                    "Conjunto": conjunto,
                    "idx": idx,
                    "Etiqueta real": real,
                    "Predicción": pred,
                }
                for idx, real, pred in zip(tabla["idx"], tabla[objetivo], predicha)
            )

    detalle.to_csv(salida / "lstm_10_folds_detalle.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([resumen_cv]).to_csv(
        salida / "lstm_10_folds_resumen.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(metricas).to_csv(
        salida / "lstm_80_20_metricas.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(predicciones).to_csv(
        salida / "lstm_80_20_predicciones.csv", index=False, encoding="utf-8-sig"
    )
    artefacto = {
        "estado_modelo": modelo.state_dict(),
        "vocabulario": vocabulario,
        "clases": CLASES,
        "parametros": vars(args),
    }
    torch.save(artefacto, salida / "lstm_pseudoetiquetas.pt")
    reporte = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dispositivo": str(dispositivo),
        "desarrollo": len(desarrollo),
        "prueba_pseudoetiquetada": len(prueba),
        "estandar_oro": len(gold),
        "estandar_oro_usado_en_entrenamiento": False,
        "estandar_oro_usado_en_seleccion": False,
        "validacion_cruzada": resumen_cv,
        "parametros": vars(args),
        "tiempo_segundos": time.perf_counter() - inicio,
    }
    (salida / "reporte_lstm_80_20.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(metricas).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).parents[2])
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epocas", type=int, default=3)
    parser.add_argument("--max-vocabulario", type=int, default=20_000)
    parser.add_argument("--longitud-maxima", type=int, default=120)
    parser.add_argument("--embedding", type=int, default=100)
    parser.add_argument("--ocultas", type=int, default=64)
    parser.add_argument("--lote", type=int, default=256)
    parser.add_argument("--aprendizaje", type=float, default=0.001)
    args = parser.parse_args()
    ejecutar(args.proyecto.resolve(), args)


if __name__ == "__main__":
    main()
