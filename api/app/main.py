"""API de diagnóstico de enfermedades de la hoja de maíz (nodo de niebla).

  POST /predecir    imagen -> clase, probabilidad y "no concluyente" si no supera el umbral de config.json
  POST /resultados  recibe un diagnóstico enviado por la app móvil
  GET  /resultados  lista el historial (filtros: parcela, desde, hasta)
  GET  /salud       estado del servicio
  GET  /            app web (Diagnóstico e Historial)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .almacen import Almacen
from .modelo import Clasificador

VERSION = "1.0.0"
MAX_BYTES = 10 * 1024 * 1024
RAIZ = Path(__file__).resolve().parent
ESTATICOS = RAIZ / "static"
ORIGENES_DEFECTO = [
    "https://proyecto-maiz-static.onrender.com",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _obtener_origenes_cors() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return ORIGENES_DEFECTO
    if raw == "*":
        return ["*"]
    return [origen.strip() for origen in raw.split(",") if origen.strip()]


class Resultado(BaseModel):
    """Diagnóstico que envía la app móvil. `fecha` es la hora a la que se tomó la foto (ISO 8601)."""
    fecha: str = Field(examples=["2026-12-01T10:30:00"])
    clase: str = Field(min_length=1, max_length=40)
    probabilidad: float = Field(ge=0, le=1)
    concluyente: bool = True
    parcela: str = Field(default="", max_length=60)
    dispositivo: str = Field(default="", max_length=60)
    modelo: str = Field(default="", max_length=60)

    @field_validator("fecha")
    @classmethod
    def _fecha(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as e:
            raise ValueError("la fecha debe estar en formato ISO 8601, por ejemplo 2026-12-01T10:30:00") from e
        return v


def crear_app(carpeta_modelos: str | None = None, archivo_modelo: str | None = None,
              ruta_bd: str | None = None) -> FastAPI:
    carpeta_modelos = carpeta_modelos or os.getenv("MODELOS_DIR", str(RAIZ.parent.parent / "modelos"))
    archivo_modelo = archivo_modelo or os.getenv("MODELO", "modelo_q.tflite")
    ruta_bd = ruta_bd or os.getenv("BD_RUTA", str(RAIZ.parent / "datos" / "resultados.db"))
    Path(ruta_bd).parent.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def vida(app: FastAPI):
        app.state.clasificador = Clasificador(carpeta_modelos, archivo_modelo)
        app.state.almacen = Almacen(ruta_bd)
        yield

    app = FastAPI(title="Diagnóstico de hojas de maíz", version=VERSION, lifespan=vida)

    origenes = _obtener_origenes_cors()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origenes,
        allow_credentials=origenes != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/salud")
    def salud():
        c: Clasificador = app.state.clasificador
        return {"estado": "ok", "version": VERSION, "modelo": c.archivo, "clases": c.clases,
                "umbral": c.umbral, "tam_imagen": c.tam, "resultados_guardados": app.state.almacen.total()}

    @app.post("/predecir")
    async def predecir(imagen: UploadFile = File(...)):
        contenido = await imagen.read()
        if not contenido:
            raise HTTPException(400, "El archivo está vacío.")
        if len(contenido) > MAX_BYTES:
            raise HTTPException(413, "La imagen pesa más de 10 MB.")
        try:
            return app.state.clasificador.predecir(contenido)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(422, "No se pudo leer el archivo como imagen (use JPG, PNG o BMP).") from e

    @app.post("/resultados", status_code=201)
    def guardar(r: Resultado):
        return app.state.almacen.agregar(r.model_dump())

    @app.get("/resultados")
    def listar(parcela: str | None = None, desde: str | None = Query(None, description="AAAA-MM-DD"),
               hasta: str | None = Query(None, description="AAAA-MM-DD"), limite: int = Query(500, ge=1, le=5000)):
        return {"parcelas": app.state.almacen.parcelas(),
                "resultados": app.state.almacen.listar(parcela, desde, hasta, limite)}

    @app.get("/", include_in_schema=False)
    def inicio():
        return FileResponse(ESTATICOS / "index.html")

    app.mount("/static", StaticFiles(directory=ESTATICOS), name="static")
    return app


app = crear_app()   # el modelo se carga al arrancar (lifespan); si falta, el error lo dice claramente