"""Preprocesamiento de la API: copia en NumPy/PIL de src/datos.py (sin TensorFlow, para una imagen Docker ligera).

tests/test_api.py comprueba que da el mismo resultado que src.datos.preparar_imagen.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps


def leer_rgb(contenido: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(contenido)) as im:
        im = ImageOps.exif_transpose(im)      # las fotos del teléfono traen la orientación en EXIF
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def recortar_cuadrado(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def _ejes(n_in: int, n_out: int):
    esc = np.float32(n_in) / np.float32(n_out)
    pos = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * esc - np.float32(0.5), np.float32(0))
    bajo = np.floor(pos).astype(np.int64)
    return bajo, np.minimum(bajo + 1, n_in - 1), (pos - bajo).astype(np.float32)


def redimensionar_bilineal(img: np.ndarray, tam: int) -> np.ndarray:
    x = img.astype(np.float32)
    h, w = x.shape[:2]
    y0, y1, fy = _ejes(h, tam)
    x0, x1, fx = _ejes(w, tam)
    fy, fx = fy[:, None, None], fx[None, :, None]
    arriba = x[y0][:, x0] + (x[y0][:, x1] - x[y0][:, x0]) * fx
    abajo = x[y1][:, x0] + (x[y1][:, x1] - x[y1][:, x0]) * fx
    return (arriba + (abajo - arriba) * fy).astype(np.float32)


def preparar(contenido: bytes, tam: int) -> np.ndarray:
    """Bytes de imagen -> float32 [tam, tam, 3] en 0-255."""
    return redimensionar_bilineal(recortar_cuadrado(leer_rgb(contenido)), tam)
