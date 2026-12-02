"""datos.py: carga, limpieza, partición y preprocesamiento del conjunto de datos de maíz.

Conjunto: "Corn or Maize Leaf Disease Dataset" (Kaggle, smaranjitghose/corn-or-maize-leaf-disease-dataset).
Clases: Blight, Common_Rust, Gray_Leaf_Spot y Healthy.

Contrato de preprocesamiento (el mismo en entrenamiento, API y app móvil):
    1. Decodificar a RGB, 8 bits.
    2. Recorte central cuadrado.
    3. Redimensionar a tam x tam con interpolación bilineal SIN antialias y centros de píxel a la mitad
       (igual que tf.image.resize con los valores por omisión).
    4. Valores en el rango 0-255 (float32). La normalización, si existe, va dentro del modelo.

`redimensionar_bilineal` está escrito con NumPy para no depender de TensorFlow en la API. Se comprueba
contra tf.image.resize en tests/test_preproceso.py.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASES = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}
SEMILLA = 42
DATASET_KAGGLE = "smaranjitghose/corn-or-maize-leaf-disease-dataset"


# --------------------------------------------------------------------------- descarga y limpieza
def descargar_dataset() -> Path:
    """Descarga el conjunto con kagglehub (necesita credenciales de Kaggle fuera de Colab) y devuelve la raíz de clases."""
    import kagglehub

    return encontrar_raiz(kagglehub.dataset_download(DATASET_KAGGLE))


def encontrar_raiz(ruta: str | os.PathLike) -> Path:
    """Busca, dentro de `ruta`, la carpeta que contiene una subcarpeta por clase."""
    esperadas = set(CLASES)
    for r, d, _ in os.walk(ruta):
        if esperadas.issubset(d):
            return Path(r)
    raise FileNotFoundError(f"No se encontraron las carpetas {sorted(esperadas)} dentro de {ruta}")


def listar_imagenes(raiz: str | os.PathLike, clases: list[str] = CLASES):
    """Devuelve (rutas, etiquetas, info). Descarta imágenes corruptas y duplicados exactos (md5).

    Los duplicados se eliminan antes de dividir para que una misma imagen no caiga en entrenamiento y en
    prueba (fuga de datos).
    """
    raiz = Path(raiz)
    rutas, etiquetas, vistos = [], [], set()
    corruptas = duplicadas = 0
    for i, c in enumerate(clases):
        for p in sorted((raiz / c).rglob("*")):
            if p.suffix.lower() not in EXTENSIONES:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                corruptas += 1
                continue
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in vistos:
                duplicadas += 1
                continue
            vistos.add(h)
            rutas.append(str(p))
            etiquetas.append(i)
    rutas, etiquetas = np.array(rutas), np.array(etiquetas)
    info = {
        "corruptas": corruptas,
        "duplicadas": duplicadas,
        "utiles": int(len(rutas)),
        "por_clase": {c: int(np.sum(etiquetas == i)) for i, c in enumerate(clases)},
    }
    return rutas, etiquetas, info


def dividir(rutas, etiquetas, semilla: int = SEMILLA) -> dict:
    """Partición estratificada 70/15/15 (entrenamiento, validación, prueba) con semilla fija."""
    from sklearn.model_selection import train_test_split

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        rutas, etiquetas, test_size=0.30, stratify=etiquetas, random_state=semilla)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=semilla)
    return {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}


def pesos_de_clase(etiquetas, n_clases: int = len(CLASES)) -> dict[int, float]:
    """Pesos inversamente proporcionales a la frecuencia (mismo cálculo que el notebook de la transferencia)."""
    cuentas = np.bincount(etiquetas, minlength=n_clases)
    return {i: float(len(etiquetas) / (n_clases * n)) for i, n in enumerate(cuentas)}


# --------------------------------------------------------------------------- preprocesamiento
def leer_rgb(origen, corregir_exif: bool = False) -> np.ndarray:
    """Lee una imagen (ruta, archivo o bytes) y la devuelve como uint8 [alto, ancho, 3] en RGB.

    corregir_exif=True aplica la orientación EXIF; se usa en la API porque las fotos del teléfono la
    traen. Las imágenes del conjunto público no tienen EXIF, así que el entrenamiento no cambia.
    """
    import io

    if isinstance(origen, (bytes, bytearray)):
        origen = io.BytesIO(origen)
    with Image.open(origen) as im:
        if corregir_exif:
            im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def recortar_cuadrado(img: np.ndarray) -> np.ndarray:
    """Recorte central cuadrado (lado = el menor de alto y ancho)."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def _ejes(n_entrada: int, n_salida: int):
    """Índices y fracciones de muestreo de tf.image.resize bilineal (centros de píxel a la mitad), en float32."""
    escala = np.float32(n_entrada) / np.float32(n_salida)
    pos = np.maximum((np.arange(n_salida, dtype=np.float32) + np.float32(0.5)) * escala - np.float32(0.5),
                     np.float32(0.0))
    bajo = np.floor(pos).astype(np.int64)
    alto = np.minimum(bajo + 1, n_entrada - 1)
    frac = (pos - bajo).astype(np.float32)
    return bajo, alto, frac


def redimensionar_bilineal(img: np.ndarray, tam: int) -> np.ndarray:
    """Equivalente a tf.image.resize(img, (tam, tam)) con los valores por omisión (bilineal, sin antialias)."""
    x = img.astype(np.float32)
    h, w = x.shape[:2]
    y0, y1, fy = _ejes(h, tam)
    x0, x1, fx = _ejes(w, tam)
    fy = fy[:, None, None]
    fx = fx[None, :, None]
    arriba = x[y0][:, x0] + (x[y0][:, x1] - x[y0][:, x0]) * fx
    abajo = x[y1][:, x0] + (x[y1][:, x1] - x[y1][:, x0]) * fx
    return (arriba + (abajo - arriba) * fy).astype(np.float32)


def preparar_imagen(origen, tam: int, corregir_exif: bool = False) -> np.ndarray:
    """Ruta, archivo, bytes o arreglo -> float32 [tam, tam, 3] en 0-255 (contrato del modelo)."""
    img = origen if isinstance(origen, np.ndarray) else leer_rgb(origen, corregir_exif)
    return redimensionar_bilineal(recortar_cuadrado(img), tam)


def cargar_arreglo(rutas, tam: int, redondear: bool = True) -> np.ndarray:
    """Carga muchas imágenes en un solo arreglo [N, tam, tam, 3].

    Con redondear=True devuelve uint8 (4 veces menos memoria; es lo que usan la CNN base y scikit-learn en
    ambos frameworks, así que las dos redes ven exactamente los mismos datos).
    """
    salida = np.empty((len(rutas), tam, tam, 3), dtype=np.uint8 if redondear else np.float32)
    for i, p in enumerate(rutas):
        a = preparar_imagen(p, tam)
        salida[i] = np.clip(np.rint(a), 0, 255).astype(np.uint8) if redondear else a
    return salida


# --------------------------------------------------------------------------- lotes idénticos para Keras y PyTorch
def lotes_aumentados(X: np.ndarray, y: np.ndarray, epoca: int, semilla: int = SEMILLA, aumentar: bool = True):
    """Orden aleatorio y volteos aleatorios de una época, deterministas dados (semilla, época).

    Keras y PyTorch llaman a esta misma función, de modo que ven los mismos ejemplos en el mismo orden con el
    mismo aumento: la comparación entre frameworks es en igualdad de condiciones.
    """
    rng = np.random.default_rng(semilla + epoca)
    orden = rng.permutation(len(X))
    Xe, ye = X[orden], y[orden]
    if aumentar:
        h = rng.random(len(Xe)) < 0.5
        v = rng.random(len(Xe)) < 0.5
        Xe = Xe.copy()
        Xe[h] = Xe[h][:, :, ::-1]
        Xe[v] = Xe[v][:, ::-1]
    return Xe, ye


# --------------------------------------------------------------------------- datos sintéticos (pruebas)
def crear_dataset_sintetico(destino: str | os.PathLike, por_clase: int = 24, semilla: int = SEMILLA) -> Path:
    """Crea imágenes de colores y manchas por clase. Sirve para probar el código sin descargar nada."""
    destino = Path(destino)
    rng = np.random.default_rng(semilla)
    colores = [(60, 140, 50), (150, 90, 40), (130, 130, 120), (40, 170, 60)]
    for i, c in enumerate(CLASES):
        (destino / c).mkdir(parents=True, exist_ok=True)
        for k in range(por_clase):
            h, w = int(rng.integers(160, 260)), int(rng.integers(160, 260))
            base = np.full((h, w, 3), colores[i], dtype=np.float32) + rng.normal(0, 12, (h, w, 3))
            for _ in range(3 + 3 * i):
                cy, cx, r = int(rng.integers(0, h)), int(rng.integers(0, w)), int(rng.integers(6, 18))
                yy, xx = np.ogrid[:h, :w]
                base[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = (200 - 40 * i, 60 + 30 * i, 30)
            Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(destino / c / f"{c}_{k:03d}.jpg", quality=92)
    return destino
