# App móvil (Android, Kotlin): diagnóstico de hojas de maíz en el dispositivo

Adaptada de la Práctica 4 (app de frijol). Clasifica **sin Internet** con TensorFlow Lite (LiteRT 1.4.0) y guarda un historial; al tener red, lo envía a `POST /resultados` de la API del proyecto.

> **Estado.** El código se adaptó y se revisó, **pero no se compiló ni se probó en un teléfono**, porque el entorno donde se escribió no tiene Android SDK. Compílalo en Android Studio, pruébalo y guarda aquí `app-debug.apk` y las capturas.

## Qué cambió respecto a la Práctica 4
| Tema | Práctica 4 (frijol) | Esta app (maíz) |
|---|---|---|
| Preprocesamiento | redimensiona toda la imagen y divide entre 255 | **recorte cuadrado central**, bilineal sin antialias, valores **0 a 255** (el modelo normaliza por dentro), igual que `src/datos.py` |
| Envío | `{origen, clase, confianza}` | `{fecha, clase, probabilidad, concluyente, parcela, dispositivo, modelo}` (esquema de `api/app/main.py`) |
| Historial | clase y confianza | además **parcela**, hora ISO de la foto y banderas de pendiente/enviado |
| Clases | angular_leaf_spot, bean_rust, healthy | Blight, Common_Rust, Gray_Leaf_Spot, Healthy |

## Pasos
1. Entrena y exporta en el notebook (secciones 4 y 5) y copia a `app/src/main/assets/`: `modelo.tflite`, `modelo_q.tflite` y `config.json` (están en `modelos/`).
2. Abre `movil/` en Android Studio (versión reciente; JDK 17), espera la sincronización de Gradle y ejecuta en el teléfono o genera el APK: *Build > Build APK(s)*. Copia el resultado a `movil/app-debug.apk`.
3. En el teléfono: escribe la **URL de la API** (por ejemplo `http://192.168.1.20:8000`, la IP de la computadora que corre `uvicorn` o Docker; ambos en la misma red) y, opcionalmente, la **parcela**.
4. **Tomar foto** o **Elegir de galería**: la clasificación es local y se guarda en el historial como pendiente.
5. **Envío diferido (prueba para la rúbrica).** Activa el **modo avión**, clasifica 3 o más fotos y pulsa *Sincronizar*: debe indicar que no hay conexión y dejarlas pendientes. Desactiva el modo avión, vuelve a pulsar *Sincronizar* y comprueba en la API (`GET /resultados` o la app web) que llegaron con la **hora original de la foto**. Toma capturas de ambos pasos.
6. **Medir tiempos** reporta primera inferencia y promedio de las 20 siguientes para `modelo.tflite` y `modelo_q.tflite`; pásalos a `mediciones/plantilla_rendimiento.csv`.

## Evidencia que debe guardar el equipo
- `evidencias/`: capturas de la app (resultado con confianza, «no concluyente», historial, modo avión, sincronización), **al menos 5 fotos de campo** tomadas con la app.
- `app-debug.apk` y las mediciones.

## Notas de diseño
- El permiso solo es `INTERNET`; la cámara se abre con la app de cámara del sistema.
- `usesCleartextTraffic="true"` permite `http://` en la red local de pruebas. Para producción usa HTTPS.
- La lógica de recorte y de remuestreo es la misma que `src/datos.py`; el modelo `tflite` incluye la normalización, por eso la entrada va de 0 a 255.
- Si el modelo fue entrenado a 224 px, `config.json` trae `tam_imagen: [224, 224]`; la app lo lee de ahí.
