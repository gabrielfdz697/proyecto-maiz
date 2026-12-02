"""Pruebas de humo de src/ con datos sintéticos (no necesitan Kaggle ni GPU)."""
import numpy as np
import pytest

from src import datos, modelo, entrenar, evaluar


@pytest.fixture(scope="module")
def conjunto(tmp_path_factory):
    raiz = datos.crear_dataset_sintetico(tmp_path_factory.mktemp("sint"), por_clase=20)
    rutas, y, info = datos.listar_imagenes(raiz)
    return rutas, y, info


def test_listar_y_dividir(conjunto):
    rutas, y, info = conjunto
    assert info["utiles"] == 80 and info["corruptas"] == 0
    p = datos.dividir(rutas, y)
    assert sum(len(v[0]) for v in p.values()) == 80
    assert not set(p["train"][0]) & set(p["test"][0])


def test_preproceso_igual_a_tensorflow(conjunto):
    """El recorte y el redimensionado de NumPy son idénticos a TensorFlow. El decodificador JPEG de PIL difiere
    del de TensorFlow en unos pocos niveles de 255 (propiedad de la librería); se acota."""
    import tensorflow as tf
    rutas, _, _ = conjunto
    for r in rutas[:6]:
        tfi = tf.io.decode_image(tf.io.read_file(r), channels=3, expand_animations=False).numpy()
        h, w = tfi.shape[:2]
        s = min(h, w)
        cuadro = tf.image.crop_to_bounding_box(tfi, (h - s) // 2, (w - s) // 2, s, s).numpy()
        assert np.array_equal(datos.recortar_cuadrado(tfi), cuadro)
        for t in (128, 224):
            ref = tf.image.resize(cuadro, (t, t)).numpy()
            assert np.abs(datos.redimensionar_bilineal(cuadro, t) - ref).max() < 1e-3
        assert np.abs(datos.leer_rgb(r).astype(int) - tfi.astype(int)).max() <= 8


def test_cnn_mismos_parametros():
    k = modelo.cnn_base_keras()
    t = modelo.cnn_base_torch()
    assert k.count_params() == modelo.contar_parametros_torch(t)


def test_entrena_keras_torch_sklearn(conjunto):
    rutas, y, _ = conjunto
    p = datos.dividir(rutas, y)
    X = {k: datos.cargar_arreglo(v[0], 128) for k, v in p.items()}
    Y = {k: v[1] for k, v in p.items()}
    hk = entrenar.entrenar_keras(modelo.cnn_base_keras(), X["train"], Y["train"], X["val"], Y["val"], epocas=2, verbose=False)
    ht = entrenar.entrenar_torch(modelo.cnn_base_torch(), X["train"], Y["train"], X["val"], Y["val"], epocas=2, dispositivo="cpu", verbose=False)
    assert len(hk["t_epoca"]) == 2 and len(ht["t_epoca"]) == 2
    pipe, _ = entrenar.entrenar_sklearn(modelo.pipeline_sklearn("histograma", "rf"), X["train"], Y["train"])
    m = evaluar.metricas(Y["test"], pipe.predict(X["test"]))
    assert m["exactitud"] > 0.5


def test_exporta_y_tflite_coincide(conjunto, tmp_path):
    from src import exportar
    rutas, y, _ = conjunto
    X = datos.cargar_arreglo(rutas[:16], 128).astype(np.float32)
    m = modelo.cnn_base_keras()
    salidas = exportar.exportar_tflite(m, tmp_path, calibracion=X[:8])
    ref = m.predict(X, verbose=0)
    for nombre in ("modelo.tflite", "modelo_q.tflite", "modelo_fp16.tflite"):
        r = evaluar.evaluar_tflite(salidas[nombre], X)
        assert np.abs(r["probs"] - ref).max() < 0.05, nombre
    assert salidas["modelo_q.tflite"].stat().st_size < salidas["modelo.tflite"].stat().st_size
    r8 = evaluar.evaluar_tflite(salidas["modelo_int8.tflite"], X)   # no debe fallar por XNNPACK
    assert r8["probs"].shape == ref.shape


@pytest.mark.parametrize("backbone", ["mobilenetv2", "mobilenetv3", "efficientnetb0"])
def test_transferencia_construye_y_exporta(backbone, tmp_path):
    """Los tres backbones aceptan 0-255, dan 4 probabilidades y se exportan a TFLite sin cambiar el contrato."""
    from src import exportar
    m, base, cabeza = modelo.transferencia_keras(backbone, pesos=None)
    x = np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype(np.float32)
    y = m.predict(x, verbose=0)
    assert y.shape == (2, 4) and np.allclose(y.sum(1), 1, atol=1e-4)
    s = exportar.exportar_tflite(m, tmp_path, extras=False)
    r = evaluar.evaluar_tflite(s["modelo.tflite"], x)
    assert np.abs(r["probs"] - y).max() < 1e-3


def test_guardar_keras_sin_optimizador(tmp_path):
    import keras
    from src import exportar
    m = modelo.cnn_base_keras()
    X = np.random.default_rng(0).integers(0, 255, (16, 128, 128, 3), dtype=np.uint8)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    m.fit(X, np.zeros(16, dtype=int), epochs=1, verbose=0)
    con = tmp_path / "con.keras"; m.save(con)
    sin = exportar.guardar_keras(m, tmp_path / "sin.keras")
    assert sin.stat().st_size < 0.6 * con.stat().st_size
    m2 = keras.models.load_model(sin)
    assert np.allclose(m.predict(X, verbose=0), m2.predict(X, verbose=0), atol=1e-5)


def test_guardar_keras_modelo_funcional(tmp_path):
    """La transferencia es un modelo funcional con submodelos anidados: debe guardarse y recargarse igual."""
    import keras
    from src import exportar
    m, _, _ = modelo.transferencia_keras("mobilenetv2", pesos=None)
    m.compile(optimizer="adam", loss="categorical_crossentropy")
    x = np.random.default_rng(1).uniform(0, 255, (2, 224, 224, 3)).astype(np.float32)
    m.fit(x, np.eye(4)[[0, 1]], epochs=1, verbose=0)
    ruta = exportar.guardar_keras(m, tmp_path / "t.keras")
    assert np.allclose(m.predict(x, verbose=0), keras.models.load_model(ruta).predict(x, verbose=0), atol=1e-5)
