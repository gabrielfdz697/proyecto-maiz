# Imagen de la API y la app web de diagnóstico de hojas de maíz.
# Se construye desde la RAÍZ del repositorio:   docker build -t maiz-api .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELOS_DIR=/srv/modelos \
    MODELO=modelo_q.tflite \
    BD_RUTA=/srv/datos/resultados.db

WORKDIR /srv

COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# usuario sin privilegios; /srv/datos es el volumen donde se guarda el historial
RUN useradd --create-home --uid 10001 app && mkdir -p /srv/datos && chown app /srv/datos
COPY --chown=app api/app ./app
COPY --chown=app modelos/config.json modelos/modelo.tflite modelos/modelo_q.tflite ./modelos/
USER app

VOLUME /srv/datos
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/salud').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
