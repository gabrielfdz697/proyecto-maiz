"""exportar.py: exportación a TensorFlow Lite (sin cuantizar y cuantizado) y config.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .datos import CLASES


def exportar_tflite(modelo, destino: str | Path, calibracion=None, extras: bool = True) -> dict[str, Path]:
    """Exporta el modelo Keras.

    Siempre genera lo que pide el proyecto:
      modelo.tflite    sin cuantizar (float32)
      modelo_q.tflite  cuantizado con tf.lite.Optimize.DEFAULT (pesos en 8 bits, entrada y salida float32)
    Con extras=True agrega dos variantes para el análisis de la Fase 4:
      modelo_fp16.tflite   float16 (mitad de tamaño, casi sin pérdida)
      modelo_int8.tflite   cuantización completa a enteros con `calibracion` (arreglo float32 [N, H, W, 3] en
                           0-255, unas 300 imágenes de entrenamiento); entrada y salida uint8.
    """
    import tensorflow as tf

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    salidas = {}

    def convertir():
        return tf.lite.TFLiteConverter.from_keras_model(modelo)

    c = convertir()
    salidas["modelo.tflite"] = destino / "modelo.tflite"
    salidas["modelo.tflite"].write_bytes(c.convert())

    c = convertir()
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    salidas["modelo_q.tflite"] = destino / "modelo_q.tflite"
    salidas["modelo_q.tflite"].write_bytes(c.convert())

    if extras:
        c = convertir()
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.target_spec.supported_types = [tf.float16]
        salidas["modelo_fp16.tflite"] = destino / "modelo_fp16.tflite"
        salidas["modelo_fp16.tflite"].write_bytes(c.convert())
        if calibracion is not None:
            def datos_representativos():
                for x in calibracion:
                    yield [x[None].astype(np.float32)]
            c = convertir()
            c.optimizations = [tf.lite.Optimize.DEFAULT]
            c.representative_dataset = datos_representativos
            c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            c.inference_input_type = tf.uint8
            c.inference_output_type = tf.uint8
            salidas["modelo_int8.tflite"] = destino / "modelo_int8.tflite"
            salidas["modelo_int8.tflite"].write_bytes(c.convert())
    return salidas


def escribir_config(destino: str | Path, umbral: float, tam: int = 224, clases: list[str] = CLASES,
                    nombre: str = "clasificador-maiz", version: str = "1.0", extra: dict | None = None) -> Path:
    """config.json con lo que necesitan la API y la app móvil (clases, tamaño, normalización y umbral)."""
    destino = Path(destino)
    cfg = {
        "conjunto": "corn-or-maize-leaf-disease",
        "nombre": nombre,
        "version": version,
        "clases": list(clases),
        "tam_imagen": [tam, tam],
        "canales": 3,
        "orden_canales": "RGB",
        "tipo_entrada": "float32",
        "rango_entrada": "0-255",
        "normalizacion": "ninguna: el modelo normaliza por dentro (los píxeles entran en 0-255)",
        "redimensionado": "recorte central cuadrado y luego tf.image.resize bilineal sin antialias",
        "salida": "probabilidades softmax por clase",
        "umbral": float(umbral),
    }
    if extra:
        cfg.update(extra)
    destino.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return destino


def escribir_etiquetas(destino: str | Path, clases: list[str] = CLASES) -> Path:
    destino = Path(destino)
    destino.write_text("\n".join(clases), encoding="utf-8")
    return destino


def guardar_keras(modelo, ruta: str | Path) -> Path:
    """Guarda un modelo Keras (.keras) SIN el estado del optimizador.

    Keras 3 ignora `include_optimizer=False`: un modelo compilado y entrenado se guarda con los momentos de Adam,
    que triplican el tamaño. Se guarda una copia sin compilar con los mismos pesos, así el tamaño del archivo es
    el de la red y es comparable con el .pt de PyTorch.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    copia = type(modelo).from_config(modelo.get_config())   # clone_model conservaría la configuración de compilación
    copia.set_weights(modelo.get_weights())
    copia.save(ruta)
    return ruta
