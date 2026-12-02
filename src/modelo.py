"""modelo.py: las tres familias de modelos del proyecto.

1. CNN base (Conv2D + ReLU + MaxPooling, GlobalAveragePooling, Dropout y softmax) con la MISMA arquitectura
   en TensorFlow/Keras y en PyTorch.
2. Clasificador base con scikit-learn dentro de un Pipeline.
3. Transferencia de aprendizaje con MobileNetV3-Large (o EfficientNetB0).

Los imports de TensorFlow y PyTorch están dentro de las funciones: se puede usar un framework sin tener el otro.
"""
from __future__ import annotations

import numpy as np

from .datos import CLASES, SEMILLA, redimensionar_bilineal

TAM_CNN = 128          # la CNN base trabaja a 128 x 128 (máximo permitido por el proyecto)
TAM_TRANSFER = 224     # la transferencia de aprendizaje admite 224 x 224
FILTROS = (16, 32, 64, 128)
DROPOUT = 0.3


# --------------------------------------------------------------------------- CNN base: Keras
def cnn_base_keras(tam: int = TAM_CNN, n_clases: int = len(CLASES), filtros=FILTROS, dropout: float = DROPOUT,
                   semilla: int = SEMILLA):
    """CNN base en Keras. Entrada: píxeles 0-255 (la capa Rescaling divide entre 255). Salida: softmax."""
    import keras
    from keras import layers

    keras.utils.set_random_seed(semilla)
    capas = [keras.Input((tam, tam, 3)), layers.Rescaling(1.0 / 255)]
    for f in filtros:
        capas += [layers.Conv2D(f, 3, activation="relu"), layers.MaxPooling2D(2)]
    capas += [layers.GlobalAveragePooling2D(), layers.Dropout(dropout), layers.Dense(n_clases, activation="softmax")]
    return keras.Sequential(capas, name="cnn_base_keras")


# --------------------------------------------------------------------------- CNN base: PyTorch
def cnn_base_torch(n_clases: int = len(CLASES), filtros=FILTROS, dropout: float = DROPOUT, semilla: int = SEMILLA):
    """CNN base en PyTorch, capa por capa igual a la de Keras.

    Recibe tensores NHWC (como los arreglos de datos.py) con valores 0-255 y devuelve logits; el softmax se
    aplica al predecir (CrossEntropyLoss ya lo incluye). Los pesos se inicializan con Glorot uniforme y sesgos en
    cero, que es lo que hace Keras por omisión, para que las dos redes partan en igualdad de condiciones.
    """
    import torch
    from torch import nn

    class CNNBase(nn.Module):
        def __init__(self):
            super().__init__()
            capas, c_in = [], 3
            for f in filtros:
                capas += [nn.Conv2d(c_in, f, 3), nn.ReLU(), nn.MaxPool2d(2)]
                c_in = f
            self.bloques = nn.Sequential(*capas)
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(c_in, n_clases)

        def forward(self, x):                      # x: [N, H, W, 3], 0-255
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = self.gap(self.bloques(x)).flatten(1)
            return self.fc(self.dropout(x))

    torch.manual_seed(semilla)
    red = CNNBase()
    for m in red.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return red


def contar_parametros_torch(red) -> int:
    return int(sum(p.numel() for p in red.parameters()))


# --------------------------------------------------------------------------- scikit-learn
def caracteristicas_histograma(X: np.ndarray, bins: int = 16) -> np.ndarray:
    """Histograma de color por canal (normalizado) + media y desviación por canal. X: [N, H, W, 3], 0-255."""
    X = np.asarray(X)
    salida = []
    for img in X:
        partes = []
        for c in range(3):
            h, _ = np.histogram(img[..., c], bins=bins, range=(0, 256))
            partes.append(h / h.sum())
            partes.append([img[..., c].mean() / 255.0, img[..., c].std() / 255.0])
        salida.append(np.concatenate(partes))
    return np.asarray(salida, dtype=np.float32)


def caracteristicas_pixeles(X: np.ndarray, lado: int = 32) -> np.ndarray:
    """Imagen reducida a lado x lado y aplanada, con valores en 0-1."""
    X = np.asarray(X)
    return np.stack([redimensionar_bilineal(img, lado).ravel() / 255.0 for img in X]).astype(np.float32)


def pipeline_sklearn(caracteristicas: str = "histograma", clasificador: str = "rf", semilla: int = SEMILLA):
    """Pipeline de scikit-learn: extractor de características -> escalado -> clasificador.

    caracteristicas: "histograma" (histogramas de color) o "pixeles" (32 x 32 aplanada).
    clasificador:    "rf" (bosque aleatorio), "svm" (SVC con kernel RBF) o "mlp" (MLPClassifier).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.svm import SVC

    extractor = {"histograma": caracteristicas_histograma, "pixeles": caracteristicas_pixeles}[caracteristicas]
    modelos = {
        "rf": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=semilla),
        "svm": SVC(C=10, kernel="rbf", class_weight="balanced", probability=True, random_state=semilla),
        "mlp": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=semilla),
    }
    return Pipeline([
        ("caracteristicas", FunctionTransformer(extractor)),
        ("escala", StandardScaler()),
        ("clasificador", modelos[clasificador]),
    ])


# --------------------------------------------------------------------------- transferencia de aprendizaje
def transferencia_keras(backbone: str = "mobilenetv3", tam: int = TAM_TRANSFER, n_clases: int = len(CLASES),
                        pesos: str | None = "imagenet", dropout: float = 0.3, semilla: int = SEMILLA):
    """Backbone preentrenado + cabeza (GAP, Dropout, softmax). Devuelve (modelo, base, cabeza).

    La entrada son siempre píxeles 0-255; la normalización de cada backbone va dentro del modelo. Es la misma construcción
    del notebook de entrenamiento original (backbones: mobilenetv2, mobilenetv3, efficientnetb0). Con pesos=None no descarga nada (se usa en las pruebas).
    """
    import keras
    from keras import layers

    keras.utils.set_random_seed(semilla)
    kw = dict(input_shape=(tam, tam, 3), include_top=False, weights=pesos)
    escala = None
    if backbone == "mobilenetv3":
        base = keras.applications.MobileNetV3Large(include_preprocessing=True, **kw)
    elif backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(**kw)
        escala = layers.Rescaling(1 / 127.5, offset=-1, name="escala_mobilenetv2")   # MobileNetV2 espera [-1, 1]
    elif backbone == "efficientnetb0":
        base = keras.applications.EfficientNetB0(**kw)                               # ya normaliza por dentro
    else:
        raise ValueError(f"backbone desconocido: {backbone}")
    base.trainable = False
    cabeza = keras.Sequential([
        layers.GlobalAveragePooling2D(),
        layers.Dropout(dropout),
        layers.Dense(n_clases, activation="softmax", dtype="float32"),
    ], name="head")
    entrada = keras.Input((tam, tam, 3), name="image")
    x = escala(entrada) if escala is not None else entrada
    salida = cabeza(base(x, training=False))         # BatchNorm del backbone siempre en modo inferencia
    return keras.Model(entrada, salida, name=f"maize_{backbone}"), base, cabeza
