"""Pruebas de la API con los .tflite reales y una fotografía sintética. Variables: MODELOS_PRUEBA (carpeta con
config.json y los .tflite)."""
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "api"))
from app.main import crear_app          # noqa: E402

MODELOS = Path(os.getenv("MODELOS_PRUEBA", RAIZ / "modelos"))
pytestmark = pytest.mark.skipif(not (MODELOS / "config.json").exists(), reason="faltan modelos/config.json")


def jpg(tam=(300, 220), color=(60, 140, 50), exif_giro=False) -> bytes:
    im = Image.fromarray(np.full((tam[1], tam[0], 3), color, dtype=np.uint8))
    b = io.BytesIO()
    if exif_giro:
        ex = Image.Exif(); ex[0x0112] = 6
        im.save(b, "JPEG", exif=ex)
    else:
        im.save(b, "JPEG")
    return b.getvalue()


@pytest.fixture(scope="module", params=["modelo.tflite", "modelo_q.tflite"])
def cliente(request, tmp_path_factory):
    if not (MODELOS / request.param).exists():
        pytest.skip(f"falta {request.param}")
    bd = tmp_path_factory.mktemp("bd") / "r.db"
    with TestClient(crear_app(str(MODELOS), request.param, str(bd))) as c:
        yield c


def test_salud(cliente):
    r = cliente.get("/salud").json()
    assert r["estado"] == "ok" and len(r["clases"]) == 4 and 0 < r["umbral"] < 1


def test_predecir(cliente):
    r = cliente.post("/predecir", files={"imagen": ("h.jpg", jpg(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert abs(sum(d["probabilidades"].values()) - 1) < 0.02
    assert d["concluyente"] == (d["probabilidad"] >= d["umbral"])
    assert d["clase"] == (d["clase_mas_probable"] if d["concluyente"] else "no concluyente")


def test_predecir_con_exif_y_png(cliente):
    assert cliente.post("/predecir", files={"imagen": ("h.jpg", jpg(exif_giro=True), "image/jpeg")}).status_code == 200
    b = io.BytesIO(); Image.new("RGBA", (50, 80), (10, 200, 10, 255)).save(b, "PNG")
    assert cliente.post("/predecir", files={"imagen": ("h.png", b.getvalue(), "image/png")}).status_code == 200


def test_predecir_rechaza_archivos_malos(cliente):
    assert cliente.post("/predecir", files={"imagen": ("a.txt", b"hola", "text/plain")}).status_code == 422
    assert cliente.post("/predecir", files={"imagen": ("a.jpg", b"", "image/jpeg")}).status_code == 400
    assert cliente.post("/predecir").status_code == 422


def test_umbral_no_concluyente(tmp_path):
    """Con umbral 1.0 ninguna predicción alcanza el umbral: siempre 'no concluyente'."""
    carpeta = tmp_path / "m"; carpeta.mkdir()
    for f in MODELOS.glob("*.tflite"):
        shutil.copy(f, carpeta)
    cfg = json.loads((MODELOS / "config.json").read_text(encoding="utf-8")); cfg["umbral"] = 1.0
    (carpeta / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    archivo = "modelo_q.tflite" if (carpeta / "modelo_q.tflite").exists() else "modelo.tflite"
    with TestClient(crear_app(str(carpeta), archivo, str(tmp_path / "r.db"))) as c:
        d = c.post("/predecir", files={"imagen": ("h.jpg", jpg(), "image/jpeg")}).json()
    assert d["clase"] == "no concluyente" and d["concluyente"] is False


def test_resultados_guardar_y_listar(cliente):
    base = {"fecha": "2026-12-01T10:30:00", "clase": "Healthy", "probabilidad": 0.97, "parcela": "Norte", "dispositivo": "Pixel 7"}
    assert cliente.post("/resultados", json=base).status_code == 201
    cliente.post("/resultados", json={**base, "fecha": "2026-12-02T09:00:00", "parcela": "Sur", "clase": "Blight", "concluyente": False})
    todos = cliente.get("/resultados").json()
    assert {"Norte", "Sur"} <= set(todos["parcelas"])
    assert todos["resultados"][0]["fecha"] >= todos["resultados"][-1]["fecha"]          # más reciente primero
    assert all(x["parcela"] == "Sur" for x in cliente.get("/resultados?parcela=Sur").json()["resultados"])
    assert all(x["fecha"].startswith("2026-12-02") for x in cliente.get("/resultados?desde=2026-12-02&hasta=2026-12-02").json()["resultados"])


@pytest.mark.parametrize("malo", [{"fecha": "ayer", "clase": "Healthy", "probabilidad": 0.9},
                                  {"fecha": "2026-12-01T10:00:00", "clase": "Healthy", "probabilidad": 1.7},
                                  {"fecha": "2026-12-01T10:00:00", "probabilidad": 0.9}])
def test_resultados_valida(cliente, malo):
    assert cliente.post("/resultados", json=malo).status_code == 422


def test_pagina_web(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "Diagnóstico" in r.text and "Historial" in r.text
    assert cliente.get("/static/app.js").status_code == 200


def test_preproceso_igual_que_src():
    from app.preproceso import preparar
    from src.datos import preparar_imagen
    c = jpg((310, 200), (100, 90, 40))
    assert np.array_equal(preparar(c, 224), preparar_imagen(c, 224, corregir_exif=True))
