#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motor de inferencia multimodelo v5.0 para la demo local de sentimientos agrícolas.

Soporta hasta 3 modelos del barrido Sweet Spot (ensamble docente 7B-9B, 57,181 reseñas):
  1. Fourier FNet 1D (Kc=64, p=0.15)  [por defecto cuando el checkpoint .pt está disponible]
  2. Transformer MiniLM-L12 (p=0.25)
  3. TF-IDF + LinearSVC (10k, C=0.1)  [incluido en el repositorio para ejecución inmediata]

Los modelos PyTorch se habilitan automáticamente si existen sus pesos `.pt` y están
instalados `torch` y `transformers`. En caso contrario, el motor opera de forma
transparente con el clasificador lineal incluido sin requerir GPU ni descargas previas.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

try:
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    TORCH_DISPONIBLE = True
except (ImportError, OSError, RuntimeError):
    torch = None
    nn = None
    AutoConfig = None
    AutoModel = None
    AutoTokenizer = None
    TORCH_DISPONIBLE = False


def _cargar_hf(cls, hf_tag: str):
    """Intenta leer primero de la caché local para evitar consultas innecesarias."""
    try:
        return cls.from_pretrained(hf_tag, local_files_only=True)
    except OSError:
        return cls.from_pretrained(hf_tag)


BASE = Path(__file__).resolve().parent
DIR_V5 = BASE / "modelo_v5"
RUTA_META_V5 = DIR_V5 / "metadatos_v5.json"
RUTA_LEGACY = BASE / "modelo" / "tfidf_regresion_logistica.joblib"

ETIQUETAS = ["Negativo", "Neutral", "Positivo"]
MARGEN_REVISION = 0.15
ORDEN_CLAVES = ["h2_fourier_kc64", "minilm_l12", "tfidf_linearsvc"]


if TORCH_DISPONIBLE:

    class TransformerControlado(nn.Module):
        def __init__(self, hf_tag: str, dropout_p: float = 0.25, num_clases: int = 3):
            super().__init__()
            cfg = _cargar_hf(AutoConfig, hf_tag)
            for attr in (
                "hidden_dropout_prob",
                "attention_probs_dropout_prob",
                "dropout",
                "attention_dropout",
            ):
                if hasattr(cfg, attr):
                    setattr(cfg, attr, dropout_p)
            self.encoder = AutoModel.from_config(cfg)
            self.head_drop = nn.Dropout(dropout_p)
            self.classifier = nn.Linear(cfg.hidden_size, num_clases)

        def forward(self, in_ids, att_mask):
            hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
            mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            return self.classifier(self.head_drop(pooled))


    class FourierFNet1DControlado(nn.Module):
        """Codificador MiniLM-L6 con mezcla espectral FFT 1D y filtro pasa-bajas."""

        def __init__(
            self,
            hf_tag: str,
            dropout_p: float = 0.15,
            spectral_dropout_p: float = 0.0,
            cutoff_kc: int = 64,
            max_len: int = 128,
            num_clases: int = 3,
        ):
            super().__init__()
            cfg = _cargar_hf(AutoConfig, hf_tag)
            cfg.hidden_dropout_prob = dropout_p
            cfg.attention_probs_dropout_prob = dropout_p
            self.encoder = AutoModel.from_config(cfg)
            h_dim = cfg.hidden_size
            self.cutoff_kc = cutoff_kc
            self.spec_drop = (
                nn.Dropout(spectral_dropout_p) if spectral_dropout_p > 0 else nn.Identity()
            )

            freq_mask = torch.ones((1, max_len, 1), dtype=torch.float32)
            if cutoff_kc < max_len:
                freq_mask[:, cutoff_kc:, :] = 0.0
            self.register_buffer("freq_mask", freq_mask)

            self.norm1 = nn.LayerNorm(h_dim)
            self.ffn = nn.Sequential(
                nn.Linear(h_dim, h_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(h_dim * 2, h_dim),
                nn.Dropout(dropout_p),
            )
            self.norm2 = nn.LayerNorm(h_dim)
            self.head_drop = nn.Dropout(dropout_p)
            self.classifier = nn.Linear(h_dim, num_clases)

        def forward(self, in_ids, att_mask):
            hidden = self.encoder(input_ids=in_ids, attention_mask=att_mask).last_hidden_state
            mask = att_mask.unsqueeze(-1).expand(hidden.size()).float()
            fft_c = torch.fft.fft((hidden * mask).float(), dim=1)
            seq_len = hidden.size(1)
            if seq_len <= self.freq_mask.size(1):
                fft_c = fft_c * self.freq_mask[:, :seq_len, :]
            else:
                # Si la secuencia supera max_len, conserva solo los primeros cutoff_kc índices.
                fft_c[:, self.cutoff_kc :, :] = 0.0
            fft_real = self.spec_drop(fft_c.real).to(hidden.dtype)
            h_res = self.norm1(hidden + fft_real)
            h_out = self.norm2(h_res + self.ffn(h_res))
            pooled = torch.sum(h_out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            return self.classifier(self.head_drop(pooled))


class MotorSentimientosV5:
    def __init__(self, dir_v5: Path | None = None, ruta_legacy: Path | None = None):
        self.dir_v5 = Path(dir_v5) if dir_v5 is not None else DIR_V5
        self.ruta_meta_v5 = self.dir_v5 / "metadatos_v5.json"
        self.ruta_legacy = Path(ruta_legacy) if ruta_legacy is not None else RUTA_LEGACY
        self._cache: dict = {}
        self._tokenizadores: dict = {}

        claves_disponibles: list[str] = []
        if self.ruta_meta_v5.exists():
            with open(self.ruta_meta_v5, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
            modelos_meta = self.meta.get("modelos", {})
            for clave in ORDEN_CLAVES:
                if clave not in modelos_meta:
                    continue
                info = modelos_meta[clave]
                ruta_artefacto = self.dir_v5 / info["archivo"]
                if not ruta_artefacto.exists():
                    continue
                if info.get("tipo") != "sklearn_linearsvc" and not TORCH_DISPONIBLE:
                    continue
                claves_disponibles.append(clave)

        if claves_disponibles:
            self.es_v5 = True
            self.claves = claves_disponibles
            self.modelo_defecto = self.claves[0]
        else:
            if not self.ruta_legacy.exists():
                raise FileNotFoundError(
                    f"No hay modelos disponibles en {self.dir_v5} ni respaldo clásico en {self.ruta_legacy}."
                )
            self.es_v5 = False
            art = joblib.load(self.ruta_legacy)
            self._cache["legacy_v4"] = ("legacy", art["modelo"])
            self.meta = {
                "version": art["metadatos"].get("version", "4.0"),
                "semilla": art["metadatos"].get("semilla", 42),
                "entrenamiento_n": art["metadatos"].get("entrenamiento", 57181),
                "oro_927_n": art["metadatos"].get("evaluacion", 927),
                "ensamble_docente": "Ensamble local 1.5B-4B (v4.0)",
                "modelos": {
                    "legacy_v4": {
                        "nombre": "TF-IDF + Regresión Logística (v4.0 clásico)",
                        "oro_927_reajuste": art["metadatos"]["metricas"],
                        "cv10_sweetspot": {
                            "val_f1": art["metadatos"]
                            .get("protocolo_80_20", {})
                            .get("f1_macro_cv_media", 0.0),
                            "test_f1": art["metadatos"]
                            .get("protocolo_80_20", {})
                            .get("f1_macro_prueba", 0.0),
                            "oro927_f1": art["metadatos"]["metricas"]["f1_macro"],
                            "brecha_tr_te": None,
                        },
                    }
                },
            }
            self.claves = ["legacy_v4"]
            self.modelo_defecto = "legacy_v4"

    def opciones_dropdown(self) -> list[tuple[str, str]]:
        return [(self.meta["modelos"][k]["nombre"], k) for k in self.claves]

    def info_modelo(self, clave: str | None = None) -> tuple[str, dict]:
        if clave is not None and clave not in self.claves:
            raise ValueError(f"Modelo no disponible: {clave}. Disponibles: {self.claves}")
        clave_final = self.modelo_defecto if clave is None else clave
        return clave_final, self.meta["modelos"][clave_final]

    def _cargar(self, clave: str):
        if clave in self._cache:
            return self._cache[clave]
        info = self.meta["modelos"][clave]
        ruta = self.dir_v5 / info["archivo"]
        tipo = info["tipo"]
        if tipo == "sklearn_linearsvc":
            paq = joblib.load(ruta)
            self._cache[clave] = ("linearsvc", paq)
        else:
            if not TORCH_DISPONIBLE:
                raise RuntimeError(
                    "Se requieren PyTorch y Transformers para cargar checkpoints neuronales (.pt)."
                )
            ckpt = torch.load(ruta, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            hf_tag = cfg["hf_tag"]
            if tipo == "h2_fourier":
                mod = FourierFNet1DControlado(
                    hf_tag,
                    dropout_p=cfg["dropout_p"],
                    spectral_dropout_p=cfg.get("spectral_dropout_p", 0.0),
                    cutoff_kc=cfg["cutoff_kc"],
                    max_len=cfg.get("max_len", 128),
                )
            elif tipo == "transformer":
                mod = TransformerControlado(hf_tag, dropout_p=cfg["dropout_p"])
            else:
                raise ValueError(f"Tipo de modelo no soportado: {tipo}")
            state_fp32 = {
                k: v.float() if v.is_floating_point() else v
                for k, v in ckpt["state_dict"].items()
            }
            mod.load_state_dict(state_fp32)
            mod.eval()
            if hf_tag not in self._tokenizadores:
                self._tokenizadores[hf_tag] = _cargar_hf(AutoTokenizer, hf_tag)
            self._cache[clave] = (
                "torch",
                (mod, self._tokenizadores[hf_tag], cfg.get("max_len", 128)),
            )
        return self._cache[clave]

    def predecir(self, textos: list[str], clave: str | None = None) -> list[dict]:
        if not textos:
            return []
        clave_final, _ = self.info_modelo(clave)
        modo, obj = self._cargar(clave_final)
        if modo == "legacy":
            probs = obj.predict_proba(textos)
            clases = list(obj.classes_)
        elif modo == "linearsvc":
            X = obj["vectorizer"].transform(textos)
            scores = obj["classifier"].decision_function(X)
            if scores.ndim == 1:
                scores = np.vstack([-scores, scores]).T
            ex = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs = ex / ex.sum(axis=1, keepdims=True)
            clases = list(obj["etiquetas"])
        else:
            mod, tok, max_len = obj
            all_p = []
            with torch.no_grad():
                for i in range(0, len(textos), 64):
                    lote = textos[i : i + 64]
                    enc = tok(
                        list(lote),
                        padding="max_length",
                        truncation=True,
                        max_length=max_len,
                        return_tensors="pt",
                    )
                    logits = mod(enc["input_ids"], enc["attention_mask"])
                    all_p.append(torch.softmax(logits, dim=-1).cpu().numpy())
            probs = np.concatenate(all_p, axis=0).astype(np.float64)
            probs = probs / probs.sum(axis=1, keepdims=True)
            clases = ETIQUETAS

        filas = []
        for texto, valores in zip(textos, probs):
            idx = int(np.argmax(valores))
            orden = sorted(map(float, valores), reverse=True)
            margen = orden[0] - orden[1]
            filas.append(
                {
                    "texto": texto,
                    "prediccion": clases[idx],
                    "confianza": float(valores[idx]),
                    "margen": margen,
                    "requiere_revision": margen < MARGEN_REVISION,
                    "probabilidades": dict(zip(clases, map(float, valores))),
                }
            )
        return filas
