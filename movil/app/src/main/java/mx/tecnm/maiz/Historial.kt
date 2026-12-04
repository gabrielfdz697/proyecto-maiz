package mx.tecnm.maiz

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

data class Diagnostico(
    val id: Long,
    val fecha: String,
    /** Hora de la foto en ISO 8601 (la que se envía a la API, aunque se sincronice horas o días después). */
    val fechaIso: String,
    val archivo: String,
    val clase: String,
    val claseProbable: String,
    val confianza: Float,
    /** Comparación con las predicciones del notebook (vacío si no hay referencia). */
    val verificacion: String,
    val parcela: String,
    val enviado: Boolean
)

/** Historial guardado en SharedPreferences como un arreglo JSON: se conserva al cerrar la app. */
class Historial(context: Context) {
    private val prefs = context.getSharedPreferences("historial", Context.MODE_PRIVATE)

    @Synchronized
    fun todos(): List<Diagnostico> {
        val arreglo = JSONArray(prefs.getString(CLAVE, null) ?: "[]")
        val lista = ArrayList<Diagnostico>(arreglo.length())
        for (i in 0 until arreglo.length()) {
            val o = arreglo.getJSONObject(i)
            lista.add(
                Diagnostico(
                    id = o.getLong("id"),
                    fecha = o.getString("fecha"),
                    fechaIso = o.optString("fechaIso", o.getString("fecha").replace(' ', 'T')),
                    archivo = o.getString("archivo"),
                    clase = o.getString("clase"),
                    claseProbable = o.getString("claseProbable"),
                    confianza = o.getDouble("confianza").toFloat(),
                    verificacion = o.optString("verificacion", ""),
                    parcela = o.optString("parcela", ""),
                    enviado = o.getBoolean("enviado")
                )
            )
        }
        return lista.sortedByDescending { it.id }   // el más reciente primero
    }

    fun pendientes(): List<Diagnostico> = todos().filter { !it.enviado }.sortedBy { it.id }

    @Synchronized
    fun siguienteId(): Long = (todos().maxOfOrNull { it.id } ?: 0L) + 1

    @Synchronized
    fun agregar(d: Diagnostico) = guardar(todos() + d)

    @Synchronized
    fun marcarEnviado(id: Long) {
        guardar(todos().map {
            if (it.id == id) it.copy(enviado = true) else it
        })
    }

    private fun guardar(lista: List<Diagnostico>) {
        val arreglo = JSONArray()
        for (d in lista.sortedBy { it.id }) {
            arreglo.put(
                JSONObject()
                    .put("id", d.id)
                    .put("fecha", d.fecha)
                    .put("fechaIso", d.fechaIso)
                    .put("archivo", d.archivo)
                    .put("clase", d.clase)
                    .put("claseProbable", d.claseProbable)
                    .put("confianza", d.confianza.toDouble())
                    .put("verificacion", d.verificacion)
                    .put("parcela", d.parcela)
                    .put("enviado", d.enviado)
            )
        }
        prefs.edit().putString(CLAVE, arreglo.toString()).apply()
    }

    private companion object {
        const val CLAVE = "diagnosticos"
    }
}
