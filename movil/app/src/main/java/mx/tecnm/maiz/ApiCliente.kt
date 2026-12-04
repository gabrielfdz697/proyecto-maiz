package mx.tecnm.maiz

import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/** Cliente mínimo de la API del proyecto (api/app/main.py). Debe llamarse fuera del hilo de la interfaz (Dispatchers.IO). */
object ApiCliente {

    /**
     * Envía un diagnóstico a POST /resultados y devuelve el código HTTP (201 si se guardó).
     * Lanza IOException si no hay conexión con el servidor. `fechaIso` es la hora a la que se tomó la foto.
     */
    fun enviar(urlBase: String, d: Diagnostico, dispositivo: String, modelo: String): Int {
        val url = URL(urlBase.trim().trimEnd('/') + "/resultados")
        val conexion = url.openConnection() as HttpURLConnection
        try {
            conexion.requestMethod = "POST"
            conexion.connectTimeout = 30000
            conexion.readTimeout = 30000
            conexion.doOutput = true
            conexion.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            val prob = Math.round(d.confianza.coerceIn(0f, 1f) * 10000) / 10000.0
            val cuerpo = JSONObject()
                .put("fecha", d.fechaIso)
                .put("clase", d.claseProbable)           // la clase más probable; "concluyente" dice si pasó el umbral
                .put("probabilidad", prob)
                .put("concluyente", d.clase != "no concluyente")
                .put("parcela", d.parcela)
                .put("dispositivo", dispositivo)
                .put("modelo", modelo)
                .toString()
            conexion.outputStream.use { it.write(cuerpo.toByteArray(Charsets.UTF_8)) }
            val codigo = conexion.responseCode
            val flujo = if (codigo in 200..299) conexion.inputStream else conexion.errorStream
            flujo?.close()
            return codigo
        } finally {
            conexion.disconnect()
        }
    }
}
