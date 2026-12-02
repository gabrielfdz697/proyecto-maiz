"""entrenar.py: entrenamiento de la CNN base (Keras y PyTorch), del clasificador de scikit-learn y de la
transferencia de aprendizaje.

Keras y PyTorch usan las mismas condiciones: mismos datos, orden y volteos por época (datos.lotes_aumentados),
mismos pesos de clase, optimizador Adam con la misma tasa de aprendizaje y epsilon, tamaño de lote, épocas y semilla.
"""
from __future__ import annotations

import time

import numpy as np

from .datos import CLASES, SEMILLA, lotes_aumentados, pesos_de_clase


# --------------------------------------------------------------------------- Keras (CNN base)
def entrenar_keras(modelo, X_tr, y_tr, X_va, y_va, epocas: int = 15, batch: int = 32, lr: float = 1e-3,
                   semilla: int = SEMILLA, aumentar: bool = True, verbose: bool = True) -> dict:
    """Entrena la CNN base de Keras. Devuelve un historial con el tiempo de entrenamiento de cada época."""
    import keras
    from sklearn.metrics import f1_score

    pesos = pesos_de_clase(y_tr)
    modelo.compile(optimizer=keras.optimizers.Adam(lr),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "val_f1": [], "t_epoca": []}
    for ep in range(epocas):
        Xe, ye = lotes_aumentados(X_tr, y_tr, ep, semilla, aumentar)
        t0 = time.perf_counter()
        h = modelo.fit(Xe, ye, batch_size=batch, epochs=1, shuffle=False, class_weight=pesos, verbose=0)
        t = time.perf_counter() - t0
        vl, va = modelo.evaluate(X_va, y_va, batch_size=128, verbose=0)
        vf = f1_score(y_va, modelo.predict(X_va, batch_size=128, verbose=0).argmax(1), average="macro")
        for k, v in zip(hist, (h.history["loss"][0], h.history["accuracy"][0], vl, va, vf, t)):
            hist[k].append(float(v))
        if verbose:
            print(f"[Keras] época {ep + 1:2d}/{epocas}  loss {hist['loss'][-1]:.4f}  acc {hist['accuracy'][-1]:.4f}  "
                  f"val_acc {va:.4f}  val_f1 {vf:.4f}  {t:.1f} s")
    return hist


def predecir_keras(modelo, X, batch: int = 128) -> np.ndarray:
    return modelo.predict(X, batch_size=batch, verbose=0)


# --------------------------------------------------------------------------- PyTorch (CNN base)
def dispositivo_torch(preferido: str | None = None):
    import torch

    if preferido:
        return torch.device(preferido)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def entrenar_torch(red, X_tr, y_tr, X_va, y_va, epocas: int = 15, batch: int = 32, lr: float = 1e-3,
                   semilla: int = SEMILLA, aumentar: bool = True, dispositivo: str | None = None,
                   verbose: bool = True) -> dict:
    """Entrena la CNN base de PyTorch con el mismo procedimiento que entrenar_keras."""
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score

    dev = dispositivo_torch(dispositivo)
    red.to(dev)
    pesos = pesos_de_clase(y_tr)
    w = torch.tensor([pesos[i] for i in range(len(CLASES))], dtype=torch.float32, device=dev)
    # eps=1e-7 es el valor de Keras (PyTorch usa 1e-8 por omisión)
    opt = torch.optim.Adam(red.parameters(), lr=lr, eps=1e-7)
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "val_f1": [], "t_epoca": []}
    for ep in range(epocas):
        Xe, ye = lotes_aumentados(X_tr, y_tr, ep, semilla, aumentar)
        red.train()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        suma, ok, n = 0.0, 0, 0
        for i in range(0, len(Xe), batch):
            xb = torch.from_numpy(Xe[i:i + batch]).to(dev)
            yb = torch.from_numpy(ye[i:i + batch]).long().to(dev)
            opt.zero_grad()
            logits = red(xb)
            # media de la pérdida ponderada dividida entre el tamaño del lote: es lo que hace class_weight en Keras
            perdida = (F.cross_entropy(logits, yb, reduction="none") * w[yb]).mean()
            perdida.backward()
            opt.step()
            suma += float(perdida) * len(xb)
            ok += int((logits.argmax(1) == yb).sum())
            n += len(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter() - t0
        probs = predecir_torch(red, X_va, dispositivo=dispositivo)
        vl = float(-np.log(np.clip(probs[np.arange(len(y_va)), y_va], 1e-7, 1)).mean())
        va = float((probs.argmax(1) == y_va).mean())
        vf = f1_score(y_va, probs.argmax(1), average="macro")
        for k, v in zip(hist, (suma / n, ok / n, vl, va, vf, t)):
            hist[k].append(float(v))
        if verbose:
            print(f"[PyTorch] época {ep + 1:2d}/{epocas}  loss {hist['loss'][-1]:.4f}  acc {hist['accuracy'][-1]:.4f}  "
                  f"val_acc {va:.4f}  val_f1 {vf:.4f}  {t:.1f} s")
    return hist


def predecir_torch(red, X, batch: int = 128, dispositivo: str | None = None) -> np.ndarray:
    """Probabilidades softmax [N, n_clases]."""
    import torch

    dev = dispositivo_torch(dispositivo)
    red.to(dev).eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(dev)
            salida.append(torch.softmax(red(xb), dim=1).cpu().numpy())
    return np.concatenate(salida)


# --------------------------------------------------------------------------- scikit-learn
def entrenar_sklearn(pipe, X_tr, y_tr):
    """Ajusta el Pipeline y devuelve (pipeline, segundos de entrenamiento)."""
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    return pipe, time.perf_counter() - t0


def guardar_sklearn(pipe, ruta) -> None:
    import joblib

    joblib.dump(pipe, ruta)


# --------------------------------------------------------------------------- transferencia de aprendizaje
def dataset_tf(rutas, etiquetas, tam: int = 224, batch: int = 32, entrenamiento: bool = False,
               semilla: int = SEMILLA, n_clases: int = len(CLASES)):
    """tf.data con recorte central cuadrado + tf.image.resize (igual a datos.preparar_imagen).

    El aumento de datos se aplica aquí y no dentro del modelo, así el modelo exportado queda limpio.
    """
    import keras
    import tensorflow as tf
    from keras import layers

    def cargar(ruta, etiqueta):
        img = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
        h, w = tf.shape(img)[0], tf.shape(img)[1]
        s = tf.minimum(h, w)
        img = tf.image.crop_to_bounding_box(img, (h - s) // 2, (w - s) // 2, s, s)
        return tf.image.resize(img, (tam, tam)), tf.one_hot(etiqueta, n_clases)

    aumento = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.06),
        layers.RandomZoom((-0.2, 0.0)),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="aumento")
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(rutas), np.asarray(etiquetas)))
    if entrenamiento:
        ds = ds.shuffle(len(rutas), seed=semilla, reshuffle_each_iteration=True)
    ds = ds.map(cargar, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if entrenamiento:
        ds = ds.map(lambda x, t: (tf.clip_by_value(aumento(x, training=True), 0, 255), t),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def entrenar_transferencia(modelo, base, ds_tr, ds_va, y_va, pesos_clase, epocas_cabeza: int = 8,
                           epocas_ajuste: int = 25, lr_cabeza: float = 1e-3, lr_ajuste: float = 1e-5,
                           descongelar: int = 60, suavizado: float = 0.1, paciencia: int = 6,
                           ruta_mejor: str = "maize_best.keras", verbose: int = 1) -> dict:
    """Entrenamiento en dos fases: (1) solo la cabeza; (2) ajuste fino de las últimas capas del backbone.

    Misma receta del notebook original: F1-macro en validación como criterio de parada, pesos de clase,
    suavizado de etiquetas y BatchNorm congelada durante el ajuste fino.
    """
    import keras
    from keras import layers
    from sklearn.metrics import f1_score

    class MacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p = self.model.predict(ds_va, verbose=0).argmax(1)
            logs["val_f1"] = f1_score(y_va, p, average="macro")

    def callbacks():
        return [MacroF1(),
                keras.callbacks.ModelCheckpoint(ruta_mejor, monitor="val_f1", mode="max", save_best_only=True),
                keras.callbacks.EarlyStopping(monitor="val_f1", mode="max", patience=paciencia,
                                              restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7)]

    def compilar(lr):
        modelo.compile(optimizer=keras.optimizers.Adam(lr),
                       loss=keras.losses.CategoricalCrossentropy(label_smoothing=suavizado),
                       metrics=["accuracy"])

    t0 = time.perf_counter()
    compilar(lr_cabeza)
    h1 = modelo.fit(ds_tr, validation_data=ds_va, epochs=epocas_cabeza, class_weight=pesos_clase,
                    callbacks=callbacks(), verbose=verbose)
    base.trainable = True
    for capa in base.layers[:-descongelar]:
        capa.trainable = False
    for capa in base.layers:
        if isinstance(capa, layers.BatchNormalization):
            capa.trainable = False
    compilar(lr_ajuste)
    h2 = modelo.fit(ds_tr, validation_data=ds_va, epochs=epocas_cabeza + epocas_ajuste,
                    initial_epoch=len(h1.history["loss"]), class_weight=pesos_clase,
                    callbacks=callbacks(), verbose=verbose)
    claves = ["loss", "val_loss", "accuracy", "val_accuracy", "val_f1"]
    hist = {k: h1.history[k] + h2.history[k] for k in claves}
    hist["fase1_epocas"] = len(h1.history["loss"])
    hist["segundos"] = time.perf_counter() - t0
    return hist
