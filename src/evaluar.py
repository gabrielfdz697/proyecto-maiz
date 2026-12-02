"""evaluar.py: métricas, tiempos de inferencia, tamaño, evaluación de TFLite y curva del umbral."""
from __future__ import annotations

import os
import time

import numpy as np

from .datos import CLASES


# --------------------------------------------------------------------------- métricas
def metricas(y_true, y_pred, clases: list[str] = CLASES) -> dict:
    """Exactitud, F1-macro, reporte por clase y matriz de confusión."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    return {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "reporte": classification_report(y_true, y_pred, target_names=clases, digits=4, zero_division=0),
        "matriz": confusion_matrix(y_true, y_pred, labels=range(len(clases))),
    }


def tamano_mb(ruta) -> float:
    """Tamaño del archivo (o de la carpeta) en MB."""
    ruta = str(ruta)
    if os.path.isdir(ruta):
        total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ruta) for f in fs)
    else:
        total = os.path.getsize(ruta)
    return total / 1e6


def contar_parametros_keras(modelo) -> int:
    return int(modelo.count_params())


# --------------------------------------------------------------------------- tiempos
def tiempo_inferencia(predecir, x_uno, repeticiones: int = 50, calentamiento: int = 5) -> dict:
    """Mide `predecir(x_uno)` (una imagen). Devuelve la primera llamada y la mediana de las siguientes, en ms.

    La primera llamada incluye la inicialización (carga de kernels, XLA, cuDNN...). Si el tiempo depende de la
    GPU, `predecir` debe incluir la sincronización (por ejemplo, convertir la salida a NumPy).
    """
    t0 = time.perf_counter()
    predecir(x_uno)
    primera = (time.perf_counter() - t0) * 1000
    for _ in range(calentamiento):
        predecir(x_uno)
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        predecir(x_uno)
        tiempos.append((time.perf_counter() - t0) * 1000)
    return {"primera_ms": primera, "mediana_ms": float(np.median(tiempos)), "p95_ms": float(np.percentile(tiempos, 95))}


# --------------------------------------------------------------------------- TFLite
def cargar_interprete(ruta, sin_xnnpack: bool = False):
    """Intérprete de LiteRT (ai_edge_litert) o, si no está instalado, el de TensorFlow.

    sin_xnnpack=True usa solo los operadores nativos, sin el delegado XNNPACK. Es la solución al error
    "failed to create XNNPACK runtime / failed to prepare" que aparece con algunos modelos cuantizados.
    """
    try:
        from ai_edge_litert import interpreter as itp
        clase, tipos = itp.Interpreter, itp.OpResolverType
    except ImportError:
        import tensorflow as tf
        clase, tipos = tf.lite.Interpreter, tf.lite.experimental.OpResolverType
    kw = {"experimental_op_resolver_type": tipos.BUILTIN_WITHOUT_DEFAULT_DELEGATES} if sin_xnnpack else {}
    it = clase(model_path=str(ruta), **kw)
    it.allocate_tensors()
    return it


def predecir_tflite(it, x_float255: np.ndarray) -> np.ndarray:
    """Una imagen float32 [H, W, 3] en 0-255 -> vector de probabilidades.

    Si el modelo tiene entrada cuantizada (uint8/int8) convierte la imagen con la escala del propio modelo, y
    si la salida es cuantizada la devuelve a probabilidades reales.
    """
    entrada, salida = it.get_input_details()[0], it.get_output_details()[0]
    x = x_float255[None]
    dt = entrada["dtype"]
    if dt in (np.uint8, np.int8):
        esc, cero = entrada["quantization"]
        # la entrada cuantizada del notebook original usa escala 1 y cero 0 (uint8 = píxel); se respeta lo que traiga
        if esc and esc > 0:
            x = np.round(x / esc + cero)
        info = np.iinfo(dt)
        x = np.clip(np.round(x), info.min, info.max)
    it.set_tensor(entrada["index"], x.astype(dt))
    it.invoke()
    y = it.get_tensor(salida["index"])[0].astype(np.float32)
    if salida["dtype"] in (np.uint8, np.int8):
        esc, cero = salida["quantization"]
        y = (y - cero) * esc
    return y


def evaluar_tflite(ruta, X_float255: np.ndarray, y_true=None, sin_xnnpack: bool | None = None) -> dict:
    """Predice todo X con un .tflite. Reintenta sin XNNPACK si el intérprete no se puede crear."""
    try:
        it = cargar_interprete(ruta, bool(sin_xnnpack))
    except Exception:
        if sin_xnnpack:
            raise
        it = cargar_interprete(ruta, True)
    probs = np.stack([predecir_tflite(it, x) for x in X_float255])
    res = {"probs": probs, "pred": probs.argmax(1), "tamano_mb": tamano_mb(ruta)}
    if y_true is not None:
        m = metricas(y_true, res["pred"])
        res.update(exactitud=m["exactitud"], f1_macro=m["f1_macro"])
    return res


def comparar_con_original(probs_original: np.ndarray, resultados_tflite: dict[str, dict], y_true) -> list[dict]:
    """Tabla: para cada .tflite, exactitud, F1, % de imágenes con la MISMA clase que el modelo original y
    diferencia máxima de probabilidad."""
    base = probs_original.argmax(1)
    filas = []
    for nombre, r in resultados_tflite.items():
        filas.append({
            "modelo": nombre,
            "tamano_mb": r["tamano_mb"],
            "exactitud": r.get("exactitud"),
            "f1_macro": r.get("f1_macro"),
            "misma_clase_%": float((r["pred"] == base).mean() * 100),
            "dif_max_prob": float(np.abs(r["probs"] - probs_original).max()),
        })
    return filas


# --------------------------------------------------------------------------- umbral de confianza
def curva_umbral(probs: np.ndarray, y_true, umbrales=None) -> list[dict]:
    """Para cada umbral: % de imágenes respondidas y exactitud sobre las respondidas.

    Si la probabilidad máxima es menor al umbral, el sistema responde "no concluyente" (Fase 2).
    """
    umbrales = np.linspace(0.3, 0.99, 24) if umbrales is None else umbrales
    maxp, pred = probs.max(1), probs.argmax(1)
    filas = []
    for u in umbrales:
        resp = maxp >= u
        filas.append({
            "umbral": float(u),
            "respondidas_%": float(resp.mean() * 100),
            "exactitud_respondidas": float((pred[resp] == np.asarray(y_true)[resp]).mean()) if resp.any() else float("nan"),
        })
    return filas
