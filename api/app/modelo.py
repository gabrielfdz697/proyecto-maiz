"""Carga del modelo TFLite y predicción. Usa LiteRT (ai-edge-litert); si no está, el intérprete de TensorFlow."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from .preproceso import preparar


class Clasificador:
    def __init__(self, carpeta: str | Path, archivo: str = "modelo_q.tflite"):
        carpeta = Path(carpeta)
        self.config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
        self.archivo = archivo
        self.clases: list[str] = self.config["clases"]
        self.tam: int = int(self.config["tam_imagen"][0])
        self.umbral: float = float(self.config["umbral"])
        self._candado = threading.Lock()          # un intérprete TFLite no admite invocaciones en paralelo
        t0 = time.perf_counter()
        self._it = self._crear(carpeta / archivo)
        self.carga_ms = (time.perf_counter() - t0) * 1000
        self._entrada = self._it.get_input_details()[0]
        self._salida = self._it.get_output_details()[0]
        self.primera_inferencia_hecha = False

    @staticmethod
    def _crear(ruta: Path):
        try:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType
            sin_delegado = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        except ImportError:                        # pragma: no cover
            import tensorflow as tf
            Interpreter, sin_delegado = tf.lite.Interpreter, tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        try:
            it = Interpreter(model_path=str(ruta))
            it.allocate_tensors()
        except Exception:                          # error de XNNPACK con algunos modelos cuantizados
            it = Interpreter(model_path=str(ruta), experimental_op_resolver_type=sin_delegado)
            it.allocate_tensors()
        return it

    def _probabilidades(self, x: np.ndarray) -> np.ndarray:
        e, s = self._entrada, self._salida
        x = x[None]
        if e["dtype"] in (np.uint8, np.int8):
            esc, cero = e["quantization"]
            if esc and esc > 0:
                x = np.round(x / esc + cero)
            info = np.iinfo(e["dtype"])
            x = np.clip(np.round(x), info.min, info.max)
        with self._candado:
            self._it.set_tensor(e["index"], x.astype(e["dtype"]))
            self._it.invoke()
            y = self._it.get_tensor(s["index"])[0].astype(np.float32)
        if s["dtype"] in (np.uint8, np.int8):
            esc, cero = s["quantization"]
            y = (y - cero) * esc
        return y

    def predecir(self, contenido: bytes) -> dict:
        """Bytes de imagen -> clase, probabilidad, 'no concluyente' y tiempos (ms)."""
        t0 = time.perf_counter()
        x = preparar(contenido, self.tam)
        t1 = time.perf_counter()
        p = self._probabilidades(x)
        t2 = time.perf_counter()
        i = int(p.argmax())
        concluyente = bool(p[i] >= self.umbral)
        primera = not self.primera_inferencia_hecha
        self.primera_inferencia_hecha = True
        return {
            "clase": self.clases[i] if concluyente else "no concluyente",
            "clase_mas_probable": self.clases[i],
            "probabilidad": round(float(p[i]), 4),
            "concluyente": concluyente,
            "umbral": self.umbral,
            "probabilidades": {c: round(float(v), 4) for c, v in zip(self.clases, p)},
            "modelo": self.archivo,
            "tiempos_ms": {"preproceso": round((t1 - t0) * 1000, 2), "inferencia": round((t2 - t1) * 1000, 2),
                           "total": round((t2 - t0) * 1000, 2), "primera_inferencia": primera},
        }
