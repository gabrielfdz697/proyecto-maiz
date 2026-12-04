package mx.tecnm.maiz

import android.content.ActivityNotFoundException
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
private const val API_BASE = "https://proyecto-maiz-api.onrender.com"
class MainActivity : AppCompatActivity() {

    private lateinit var historial: Historial
    private lateinit var ivFoto: ImageView
    private lateinit var tvModelo: TextView
    private lateinit var tvResultado: TextView
    private lateinit var tvDetalle: TextView
    private lateinit var tvEstado: TextView
    private lateinit var tvMedicion: TextView
    private lateinit var tvHistorial: TextView
    private lateinit var llHistorial: LinearLayout
    private lateinit var etUrl: EditText
    private lateinit var tvAviso: TextView
    private lateinit var llBarras: LinearLayout
    private lateinit var etParcela: EditText

    private var clasificador: Clasificador? = null
    private var ultimaEntrada: Array<Array<Array<FloatArray>>>? = null
    private var uriFoto: Uri? = null

    /** Predicciones del notebook (de assets/esperadas.json) por nombre de archivo: clase y confianza. */
    private var esperadas: Map<String, Pair<String, Float>> = emptyMap()

    private val tomarFoto = registerForActivityResult(ActivityResultContracts.TakePicture()) { tomada ->
        val uri = uriFoto
        if (tomada && uri != null) procesar(uri, "camara_" + SimpleDateFormat("HHmmss", Locale.US).format(Date()) + ".jpg")
    }

    private val elegirImagen = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) procesar(uri, nombreDe(uri))
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        historial = Historial(this)
        savedInstanceState?.getString("uriFoto")?.let { uriFoto = Uri.parse(it) }
        ivFoto = findViewById(R.id.ivFoto)
        tvModelo = findViewById(R.id.tvModelo)
        tvResultado = findViewById(R.id.tvResultado)
        tvDetalle = findViewById(R.id.tvDetalle)
        tvEstado = findViewById(R.id.tvEstado)
        tvMedicion = findViewById(R.id.tvMedicion)
        tvHistorial = findViewById(R.id.tvHistorial)
        llHistorial = findViewById(R.id.llHistorial)
        etUrl = findViewById(R.id.etUrl)
        tvAviso = findViewById(R.id.tvAviso)
        llBarras = findViewById(R.id.llBarras)
        etParcela = findViewById(R.id.etParcela)

        etUrl.setText(API_BASE)
        etParcela.setText(getSharedPreferences("ajustes", MODE_PRIVATE).getString("parcela", ""))

        findViewById<Button>(R.id.btnCamara).setOnClickListener { abrirCamara() }
        findViewById<Button>(R.id.btnGaleria).setOnClickListener { elegirImagen.launch("image/*") }
        findViewById<Button>(R.id.btnSincronizar).setOnClickListener { sincronizar() }
        findViewById<Button>(R.id.btnMedir).setOnClickListener { medir() }

        try {
            val c = Clasificador.leerConfig(this)
            tvModelo.text = "Clases: ${c.clases.joinToString(", ")} · imagen ${c.tam}×${c.tam} · umbral ${c.umbral}"
        } catch (e: Exception) {
            tvModelo.text = "Falta assets/config.json (ver README): ${e.message}"
        }
        esperadas = leerEsperadas()
        actualizarHistorial()
        despertarServidor()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        uriFoto?.let { outState.putString("uriFoto", it.toString()) }
    }

    override fun onStop() {
        super.onStop()
        guardarUrl()
    }

    override fun onDestroy() {
        super.onDestroy()
        clasificador?.close()
        clasificador = null
    }

    // ---------- Foto y clasificación ----------

    private fun abrirCamara() {
        try {
            val carpeta = File(cacheDir, "fotos").apply { mkdirs() }
            carpeta.listFiles()?.forEach { it.delete() }   // borra fotos anteriores
            val archivo = File.createTempFile("foto_", ".jpg", carpeta)
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", archivo)
            uriFoto = uri
            tomarFoto.launch(uri)
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(this, "No hay app de cámara en este dispositivo: usa la galería.", Toast.LENGTH_LONG).show()
        } catch (e: Exception) {
            Toast.makeText(this, "No se pudo abrir la cámara: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    @Synchronized
    private fun obtenerClasificador(): Clasificador {
        check(!isDestroyed) { "La pantalla ya se cerró" }
        return clasificador ?: Clasificador(this, "modelo.tflite").also { clasificador = it }
    }

    private fun procesar(uri: Uri, archivo: String) {
        tvEstado.text = "Clasificando…"
        lifecycleScope.launch {
            try {
                val (foto, entrada, resultado) = withContext(Dispatchers.Default) {
                    val bmp = Clasificador.decodificar(this@MainActivity, uri)
                    val c = obtenerClasificador()
                    val tensor = c.preprocesar(bmp)
                    Triple(bmp, tensor, c.ejecutar(tensor))
                }
                ultimaEntrada = entrada
                ivFoto.setImageBitmap(foto)
                mostrar(resultado, archivo)
            } catch (e: Exception) {
                tvEstado.text = "Error al clasificar: ${e.message}"
                Toast.makeText(this@MainActivity, "Error al clasificar: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun mostrar(r: Resultado, archivo: String) {
        val config = obtenerClasificador().config
        val verificacion = verificar(archivo, r)

        tvResultado.text = if (r.concluyente) bonita(r.clase) else "NO CONCLUYENTE"
        tvResultado.setTextColor(colorDe(r.clase))
        if (r.concluyente) {
            tvAviso.visibility = View.GONE
        } else {
            tvAviso.visibility = View.VISIBLE
            tvAviso.text = "No alcanza el umbral de ${config.umbral}. Más probable: ${bonita(r.claseProbable)}. " +
                    "Toma otra foto con más luz y de frente a la hoja."
        }
        dibujarBarras(config.clases, r)

        val lineas = StringBuilder()
        lineas.append(String.format(Locale.US, "Confianza: %.2f %%  ·  Inferencia: %.2f ms", r.confianza * 100, r.msInferencia))
        if (verificacion.isNotEmpty()) lineas.append("\n").append(verificacion)
        tvDetalle.text = lineas.toString()

        historial.agregar(
            Diagnostico(
                id = historial.siguienteId(),
                fecha = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date()),
                fechaIso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss", Locale.US).format(Date()),
                archivo = archivo,
                clase = r.clase,
                claseProbable = r.claseProbable,
                confianza = r.confianza,
                verificacion = verificacion,
                parcela = etParcela.text.toString().trim(),
                enviado = false
            )
        )
        tvEstado.text = "Diagnóstico guardado en el historial (pendiente de enviar)."
        actualizarHistorial()
    }

    private fun dp(valor: Int) = (valor * resources.displayMetrics.density).toInt()

    /** Color de una clase: verde si está sana, rojo ladrillo si es enfermedad, gris si no es concluyente. */
    private fun colorDe(clase: String): Int = ContextCompat.getColor(
        this,
        when (clase) {
            "Healthy" -> R.color.sana
            "no concluyente" -> R.color.dudoso
            else -> R.color.enfermedad
        }
    )

    /** Una barra de progreso por clase; la clase más probable va en negritas. */
    private fun dibujarBarras(clases: List<String>, r: Resultado) {
        llBarras.removeAllViews()
        for (i in clases.indices) {
            val esMejor = clases[i] == r.claseProbable
            val color = colorDe(if (clases[i] == "Healthy") "Healthy" else "enfermedad")
            val fila = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                    .apply { topMargin = dp(6) }
            }
            val nombre = TextView(this).apply {
                text = bonita(clases[i])
                textSize = 13f
                if (esMejor) typeface = Typeface.DEFAULT_BOLD
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.9f)
            }
            val barra = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
                max = 1000
                progress = (r.probabilidades[i] * 1000).toInt()
                progressTintList = ColorStateList.valueOf(color)
                progressBackgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this@MainActivity, R.color.borde))
                layoutParams = LinearLayout.LayoutParams(0, dp(10), 1f).apply { marginStart = dp(8); marginEnd = dp(8) }
            }
            val pct = TextView(this).apply {
                text = String.format(Locale.US, "%.1f %%", r.probabilidades[i] * 100)
                textSize = 13f
                gravity = Gravity.END
                if (esMejor) typeface = Typeface.DEFAULT_BOLD
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.45f)
            }
            fila.addView(nombre); fila.addView(barra); fila.addView(pct)
            llBarras.addView(fila)
        }
    }

    /** Compara con la predicción del notebook para esa imagen (si hay referencia). */
    private fun verificar(archivo: String, r: Resultado): String {
        val esperada = esperadas[archivo] ?: return if (esperadas.isEmpty()) "" else "Sin referencia del notebook para «$archivo»"
        val (claseNotebook, confianzaNotebook) = esperada
        val diferencia = abs(r.confianza - confianzaNotebook)
        val notebook = String.format(Locale.US, "notebook: %s %.4f", claseNotebook, confianzaNotebook)
        return when {
            claseNotebook == r.claseProbable && diferencia <= 0.001f ->
                String.format(Locale.US, "Verificación: COINCIDE con el %s (diferencia %.4f)", notebook, diferencia)
            claseNotebook == r.claseProbable ->
                String.format(Locale.US, "Verificación: misma clase, confianza distinta (%s, diferencia %.4f)", notebook, diferencia)
            else -> "Verificación: NO COINCIDE ($notebook)"
        }
    }

    private fun leerEsperadas(): Map<String, Pair<String, Float>> = try {
        val texto = assets.open("esperadas.json").bufferedReader().use { it.readText() }
        val arreglo = JSONArray(texto)
        val mapa = HashMap<String, Pair<String, Float>>()
        for (i in 0 until arreglo.length()) {
            val o = arreglo.getJSONObject(i)
            mapa[o.getString("archivo")] = Pair(o.getString("clase_notebook"), o.getDouble("confianza_notebook").toFloat())
        }
        mapa
    } catch (e: Exception) {
        emptyMap()   // esperadas.json es opcional
    }

    private fun nombreDe(uri: Uri): String {
        try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val nombre = cursor.getString(0)
                    if (!nombre.isNullOrBlank()) return nombre
                }
            }
        } catch (e: Exception) {
            // se usa el respaldo de abajo
        }
        return uri.lastPathSegment ?: "imagen"
    }

    private fun bonita(clase: String) = when (clase) {
        "Blight" -> "Tizón foliar"
        "Common_Rust" -> "Roya común"
        "Gray_Leaf_Spot" -> "Mancha gris de la hoja"
        "Healthy" -> "Sana"
        else -> clase.replace('_', ' ')
    }

    // ---------- Historial y sincronización ----------

    private fun actualizarHistorial() {
        val todos = historial.todos()
        val pendientes = todos.count { !it.enviado }
        tvHistorial.text = "Historial: ${todos.size} diagnósticos, $pendientes pendientes de enviar"
        llHistorial.removeAllViews()
        for (d in todos.take(50)) {
            val noConcluyente = d.clase == "no concluyente"
            val tarjeta = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundResource(R.drawable.bg_tarjeta)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                    .apply { topMargin = dp(8) }
            }
            val titulo = TextView(this).apply {
                text = if (noConcluyente) "No concluyente (${bonita(d.claseProbable)})" else bonita(d.clase)
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(colorDe(d.clase))
            }
            val parcela = if (d.parcela.isNotEmpty()) " · ${d.parcela}" else ""
            val detalle = TextView(this).apply {
                text = String.format(Locale.US, "%.1f %% · %s%s\n%s", d.confianza * 100, d.archivo, parcela, d.fecha)
                textSize = 12f
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.gris))
            }
            val estado = TextView(this).apply {
                text = if (d.enviado) "ENVIADO" else "PENDIENTE"
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@MainActivity, if (d.enviado) R.color.sana else R.color.acento))
                setPadding(0, dp(4), 0, 0)
            }
            tarjeta.addView(titulo); tarjeta.addView(detalle); tarjeta.addView(estado)
            if (d.verificacion.isNotEmpty()) {
                tarjeta.addView(TextView(this).apply {
                    text = d.verificacion
                    textSize = 11f
                    setTextColor(ContextCompat.getColor(this@MainActivity, R.color.gris))
                })
            }
            llHistorial.addView(tarjeta)
        }
    }

    private fun guardarUrl() {
        getSharedPreferences("ajustes", MODE_PRIVATE).edit()
            .putString("url", etUrl.text.toString().trim())
            .putString("parcela", etParcela.text.toString().trim()).apply()
    }

    private fun sincronizar() {
        guardarUrl()
        val url = etUrl.text.toString().trim()
        val pendientes = historial.pendientes()
        if (pendientes.isEmpty()) {
            tvEstado.text = "No hay diagnósticos pendientes de enviar."
            return
        }
        if (url.isEmpty()) {
            tvEstado.text = "Escribe la URL de la API (por ejemplo http://192.168.1.20:8000)."
            return
        }
        tvEstado.text = "Enviando ${pendientes.size} diagnósticos a $url …"
        lifecycleScope.launch {
            var enviados = 0
            var problema: String? = null
            withContext(Dispatchers.IO) {
                for (d in pendientes) {
                    try {
                        val codigo = ApiCliente.enviar(url, d, "${Build.MANUFACTURER} ${Build.MODEL}", obtenerClasificador().nombreModelo)
                        if (codigo in 200..299) {
                            historial.marcarEnviado(d.id)
                            enviados++
                        } else {
                            problema = "La API respondió con el código $codigo."
                            break
                        }
                    } catch (e: Exception) {
                        problema = "Sin conexión con la API ($url). Revisa la red y la dirección."
                        break
                    }
                }
            }
            val resto = pendientes.size - enviados
            val mensaje = if (problema == null) "Sincronizado: $enviados diagnósticos enviados."
            else "$problema Enviados: $enviados. Quedan $resto pendientes."
            tvEstado.text = mensaje
            Toast.makeText(this@MainActivity, mensaje, Toast.LENGTH_LONG).show()
            actualizarHistorial()
        }
    }

    /** Hace una petición a /salud en segundo plano para despertar el servidor de Render (plan gratis). */
    private fun despertarServidor() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val conexion = URL("$API_BASE/salud").openConnection() as HttpURLConnection
                conexion.connectTimeout = 30000
                conexion.readTimeout = 30000
                conexion.responseCode
                conexion.disconnect()
            } catch (e: Exception) {
                // Si falla no pasa nada: solo era para despertar el servidor.
            }
        }
    }

    // ---------- Medición ----------

    private fun medir() {
        val entrada = ultimaEntrada
        if (entrada == null) {
            Toast.makeText(this, "Primero clasifica una imagen.", Toast.LENGTH_SHORT).show()
            return
        }
        tvMedicion.text = "Midiendo (21 inferencias por modelo)…"
        lifecycleScope.launch {
            val texto = withContext(Dispatchers.Default) {
                val sb = StringBuilder()
                sb.append("Dispositivo: ${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE})\n")
                val apkMb = File(applicationInfo.sourceDir).length() / (1024.0 * 1024.0)
                sb.append(String.format(Locale.US, "Tamaño del .apk instalado: %.2f MB\n", apkMb))
                for (nombre in listOf("modelo.tflite", "modelo_q.tflite")) {
                    try {
                        val (primera, promedio) = Clasificador.medir(this@MainActivity, nombre, entrada)
                        sb.append(String.format(Locale.US, "%s: primera inferencia %.2f ms · promedio de las 20 siguientes %.2f ms\n", nombre, primera, promedio))
                    } catch (e: Exception) {
                        sb.append("$nombre: no se pudo medir (${e.message})\n")
                    }
                }
                sb.toString().trimEnd()
            }
            tvMedicion.text = texto
        }
    }
}