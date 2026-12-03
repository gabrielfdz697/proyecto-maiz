# Diagnóstico de enfermedades de la hoja de maíz

Proyecto Integrador · Programación para Inteligencia Artificial (Unidad 5) · TecNM – Instituto Tecnológico de Ciudad Valles · agosto–diciembre 2026

**Integrantes:** Sandra Guadalupe Hernández Nieto · Gabriel Fernandez Mar
**Notebook en Colab:** https://colab.research.google.com/drive/1lZRYpgwb3uXZrw52qgLrZWBG31RsR4zY?usp=sharing


Clasifica fotografías de hojas de maíz en cuatro clases (`Blight`, `Common_Rust`, `Gray_Leaf_Spot`, `Healthy`) y responde **"no concluyente"** cuando la confianza no alcanza el umbral. El mismo modelo (TensorFlow Lite) corre en el teléfono y en una API con app web dentro de un contenedor Docker.

| Resultado (conjunto de prueba) | Valor |
|---|---|
| Modelo final | [COMPLETAR: p. ej. MobileNetV2, 224 × 224] |
| Exactitud / F1-macro | [COMPLETAR: de `mediciones/tabla_modelos.csv`] |
| Tamaño `modelo.tflite` / `modelo_q.tflite` | [COMPLETAR] MB / [COMPLETAR] MB |
| Umbral de "no concluyente" | [COMPLETAR: de `modelos/config.json`] |

## Estructura del repositorio

```
notebook/    proyecto_integrador_maiz.ipynb   notebook ejecutado (datos, Fase 3 y Fase 4)
tutoriales/  TensorFlow 2 quickstart y PyTorch "Learn the Basics" 1-8, ejecutados
src/         datos.py  modelo.py  entrenar.py  evaluar.py  exportar.py
modelos/     .keras  .pt  modelo.tflite  modelo_q.tflite  config.json  labels.txt
api/         app/ (FastAPI + app web)  tests/  requirements.txt
Dockerfile   imagen de la API y la app web (se construye desde la raíz)
mediciones/  tablas y resultados del notebook (CSV y JSON)
campo/  movil/  docs/   [fotografías de campo; app Android y .apk; informe y guías]
```

| Módulo | Qué contiene |
|---|---|
| `src/datos.py` | descarga, limpieza (md5), partición 70/15/15 sin fuga, preprocesamiento (recorte central + redimensionado) |
| `src/modelo.py` | CNN base idéntica en Keras y PyTorch, `Pipeline` de scikit-learn, transferencia (MobileNetV2/V3, EfficientNetB0) |
| `src/entrenar.py` | entrenamiento en igualdad de condiciones (tiempo por época), scikit-learn, transferencia en dos fases |
| `src/evaluar.py` | métricas, tamaño, latencia, evaluación de `.tflite`, comparación con el original, curva del umbral |
| `src/exportar.py` | `modelo.tflite`, `modelo_q.tflite` (`Optimize.DEFAULT`), `fp16`, `int8` y `config.json` |

## 1. Reproducir el entrenamiento (Google Colab)

1. Abrir `notebook/proyecto_integrador_maiz.ipynb` en Colab y activar **GPU (T4)**.
2. *Entorno de ejecución → Ejecutar todo*. Descarga el conjunto de Kaggle, entrena, mide y escribe `modelos/` y `mediciones/`.
3. Descargar `resultados_colab.zip` (modelos) y copiar su contenido a `modelos/` de este repositorio.

Prueba rápida del código sin datos reales ni GPU: `SMOKE=1` ejecuta todo con imágenes sintéticas y pocas épocas (las métricas de esa corrida no significan nada).

## 2. API y app web con Docker

La API **empaqueta** los archivos de `modelos/` (`config.json`, `modelo.tflite`, `modelo_q.tflite`), así que deben existir antes de construir la imagen.

```bash
# 1. Construir (desde la raíz del repositorio)
docker build -t maiz-api .

# 2. Ejecutar. El volumen "maiz-datos" conserva el historial al reiniciar el contenedor
docker run -d --name maiz -p 8000:8000 -v maiz-datos:/srv/datos maiz-api

# 3. Comprobar
curl http://localhost:8000/salud
```

Abrir **http://localhost:8000** (vistas *Diagnóstico* e *Historial*) y **http://localhost:8000/docs** (documentación interactiva de la API).

Opciones: `-e MODELO=modelo.tflite` usa el modelo sin cuantizar (por omisión `modelo_q.tflite`). Detener y borrar: `docker stop maiz && docker rm maiz`. Registros: `docker logs maiz`.

### Usarla desde los teléfonos (nodo de niebla)

1. Computadora y teléfonos en la misma red Wi-Fi.
2. Obtener la IP de la computadora: `ipconfig` (Windows, "Dirección IPv4") o `ip addr` (Linux).
3. En Windows, permitir el puerto en el firewall (PowerShell como administrador):
   `New-NetFirewallRule -DisplayName "Maiz API" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow`
4. La app móvil envía a `http://IP_DE_LA_COMPUTADORA:8000/resultados`; el historial se ve en `http://IP_DE_LA_COMPUTADORA:8000` → *Historial*.

> La API no tiene autenticación: está pensada para una red local de confianza. No la exponga a Internet sin añadirla.

### Endpoints

| Método y ruta | Qué hace |
|---|---|
| `GET /salud` | estado, modelo cargado, clases, umbral y diagnósticos guardados |
| `POST /predecir` | imagen (`multipart`, campo `imagen`) → clase, probabilidad, probabilidades por clase, tiempos y **"no concluyente"** si la probabilidad máxima es menor al umbral |
| `POST /resultados` | guarda un diagnóstico del teléfono: `{"fecha","clase","probabilidad","concluyente","parcela","dispositivo","modelo"}` |
| `GET /resultados` | lista el historial; filtros `?parcela=`, `?desde=AAAA-MM-DD`, `?hasta=AAAA-MM-DD` |

```bash
curl -F "imagen=@hoja.jpg" http://localhost:8000/predecir
curl -X POST http://localhost:8000/resultados -H "Content-Type: application/json" \
     -d '{"fecha":"2026-12-01T10:30:00","clase":"Healthy","probabilidad":0.97,"parcela":"Norte","dispositivo":"Pixel 7"}'
```

## 3. Pruebas

```bash
pip install -r api/requirements.txt pytest httpx
pip install tensorflow torch scikit-learn pandas joblib      # solo para probar src/
pytest tests api/tests -q
```

`api/tests` necesita `modelos/config.json` y los `.tflite`; con `MODELOS_PRUEBA=ruta/a/modelos` se puede apuntar a otra carpeta.

## 4. Decisiones de diseño

- **Contrato de preprocesamiento único** (`config.json`): recorte central cuadrado → redimensionado bilineal → píxeles 0–255; la normalización va **dentro** del modelo. La API lo repite con NumPy/PIL (sin TensorFlow) y una prueba comprueba que coincide con el del entrenamiento.
- **Sin fuga de datos:** se eliminan duplicados (md5) y corruptas *antes* de dividir; partición estratificada con semilla 42.
- **Keras contra PyTorch en igualdad de condiciones:** misma arquitectura (mismo número de parámetros, comprobado), mismos lotes y orden por época, mismos pesos de clase, Adam con la misma tasa y `eps`, misma inicialización.
- **Umbral elegido con validación**, no con prueba.
- **Aumento de datos fuera del modelo** (`tf.data`) para que el `.tflite` quede limpio.
- **Cuantización:** `modelo_q.tflite` usa `tf.lite.Optimize.DEFAULT`; se verifica contra el modelo original en todo el conjunto de prueba.
- **Imagen Docker** con versiones fijas (`api/requirements.txt`), usuario sin privilegios, `HEALTHCHECK` y volumen para el historial.

## 5. Declaración de uso de herramientas de IA

| # | Herramienta, modelo, versión y fecha | Sección | Tipo de uso | Qué se pidió y para qué | % aprox. | Cómo se verificó y qué se cambió |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | Claude, Claude Sonnet 5.5, 24/11/2026 | Creación de la página Web | Diseño y funciones | Se pidió ayuda para realizar un diseño o interfaz para la página web así como para implementar los botones con las funciones necesarias | ≈ 10% | Se revisó el diseño y que los botones funcionaran correctamente |
| 2 | Claude, Claude Sonnet 5.5, 26/11/2026 | API y APK | Ayuda para levantar el servidor en docker | Se solicitó ayuda para generar el apk de la aplicación así como para hacer la conexión con el API | ≈ 8% | Se validó que todo funcionara correctamente y no suplantara el funcionamiento esperado |
| 3 | Gemini 3.5 Flash (El incluido en Google Colab), 26/11/2026 | Datos | Extraer datos de prueba | Se pidió ayuda para generar un bloque de código en el notebook para descargar los modelos y los archivos json | ≈ 7% | Se revisó que se hayan extraído de manera correcta los archivos solicitados al agente |

## 6. Contribuciones

| Integrante | Partes | Commits |
|---|---|---|
| Sandra Guadalupe Hernández Nieto | [COMPLETAR] | [COMPLETAR] |
| Gabriel Fernandez Mar | [COMPLETAR] | [COMPLETAR] |

Datos: *Corn or Maize Leaf Disease Dataset* (Kaggle, `smaranjitghose`). Licencia: [COMPLETAR según la página del conjunto].
