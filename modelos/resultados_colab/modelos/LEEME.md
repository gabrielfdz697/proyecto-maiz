# modelos/

Esta carpeta se llena con la salida de Colab (`resultados_colab.zip`, que genera la última celda del notebook):

| Archivo | Qué es | Lo usa |
|---|---|---|
| `modelo.tflite` | modelo final sin cuantizar (float32) | API, app móvil |
| `modelo_q.tflite` | modelo final cuantizado con `tf.lite.Optimize.DEFAULT` | API, app móvil |
| `modelo_fp16.tflite`, `modelo_int8.tflite` | variantes para el análisis de la Fase 4 | solo el informe |
| `modelo_final.keras` | modelo final en formato Keras | notebook |
| `cnn_base.keras`, `cnn_base.pt` | CNN base en Keras y en PyTorch (`state_dict`) | Fase 3 |
| `sklearn_rf.joblib` | `Pipeline` de scikit-learn | Fase 3 |
| `config.json`, `labels.txt` | clases, tamaño de imagen, normalización y umbral | API, app móvil |

**La imagen Docker necesita `config.json`, `modelo.tflite` y `modelo_q.tflite` aquí antes de `docker build`.**
