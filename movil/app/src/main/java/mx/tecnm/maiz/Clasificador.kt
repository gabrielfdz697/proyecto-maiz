package mx.tecnm.maiz

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Datos leídos de assets/config.json (el que genera la sección de exportación del notebook: clases, tamaño y umbral). */
class Config(val clases: List<String>, val tam: Int, val umbral: Float)

class Resultado(
    val claseProbable: String,
    /** Igual a claseProbable, o "no concluyente" si la confianza no alcanza el umbral. */
    val clase: String,
    val confianza: Float,
    val probabilidades: FloatArray,
    val concluyente: Boolean,
    val msInferencia: Double
)

/**
 * Carga un modelo .tflite de assets/ y clasifica imágenes con el MISMO preprocesamiento que el
 * entrenamiento (src/datos.py): RGB, recorte cuadrado central, tf.image.resize bilineal sin antialias a tam x tam, y
 * valores de 0 a 255 SIN dividir (el modelo normaliza por dentro).
 */
class Clasificador(context: Context, val nombreModelo: String = "modelo.tflite") : Closeable {

    val config: Config = leerConfig(context)
    private val interprete: Interpreter = Interpreter(cargarModelo(context, nombreModelo))

    /** Imagen -> tensor de entrada [1][tam][tam][3] con valores de 0 a 255 (recorte cuadrado central y remuestreo bilineal). */
    fun preprocesar(foto: Bitmap): Array<Array<Array<FloatArray>>> {
        val tam = config.tam
        // Recorte cuadrado central: lado = lado menor, centrado (igual que datos.recortar_cuadrado de Python)
        val lado = min(foto.width, foto.height)
        val izq = (foto.width - lado) / 2
        val arr = (foto.height - lado) / 2
        val ancho = lado
        val alto = lado
        val px = IntArray(ancho * alto)
        foto.getPixels(px, 0, ancho, izq, arr, ancho, alto)

        val (y0, y1, fy) = ejes(alto, tam)
        val (x0, x1, fx) = ejes(ancho, tam)
        val entrada = Array(1) { Array(tam) { Array(tam) { FloatArray(3) } } }
        for (y in 0 until tam) {
            val fila0 = y0[y] * ancho
            val fila1 = y1[y] * ancho
            for (x in 0 until tam) {
                val p00 = px[fila0 + x0[x]]
                val p01 = px[fila0 + x1[x]]
                val p10 = px[fila1 + x0[x]]
                val p11 = px[fila1 + x1[x]]
                for (c in 0 until 3) {
                    val desplazamiento = 16 - 8 * c            // c=0 -> R, c=1 -> G, c=2 -> B (orden RGB)
                    val tl = ((p00 shr desplazamiento) and 0xFF).toFloat()
                    val tr = ((p01 shr desplazamiento) and 0xFF).toFloat()
                    val bl = ((p10 shr desplazamiento) and 0xFF).toFloat()
                    val br = ((p11 shr desplazamiento) and 0xFF).toFloat()
                    val arriba = tl + (tr - tl) * fx[x]
                    val abajo = bl + (br - bl) * fx[x]
                    entrada[0][y][x][c] = arriba + (abajo - arriba) * fy[y]   // 0..255, sin dividir
                }
            }
        }
        return entrada
    }

    /** Corre el intérprete sobre un tensor ya preprocesado. */
    @Synchronized
    fun ejecutar(entrada: Array<Array<Array<FloatArray>>>): Resultado {
        val salida = Array(1) { FloatArray(config.clases.size) }
        val t0 = System.nanoTime()
        interprete.run(entrada, salida)
        val ms = (System.nanoTime() - t0) / 1_000_000.0
        val prob = salida[0]
        var mejor = 0
        for (i in prob.indices) if (prob[i] > prob[mejor]) mejor = i
        val concluyente = prob[mejor] >= config.umbral
        val clase = config.clases[mejor]
        return Resultado(clase, if (concluyente) clase else "no concluyente", prob[mejor], prob, concluyente, ms)
    }

    fun clasificar(foto: Bitmap): Resultado = ejecutar(preprocesar(foto))

    /** Espera a que termine una inferencia en curso antes de liberar el intérprete. */
    @Synchronized
    override fun close() = interprete.close()

    companion object {
        /** Lado máximo al decodificar: evita agotar memoria con fotos de 12 MP. Las imágenes de prueba (500 px) no se tocan. */
        private const val LADO_MAX = 2048

        fun leerConfig(context: Context): Config {
            val texto = context.assets.open("config.json").bufferedReader().use { it.readText() }
            val json = JSONObject(texto)
            val arregloClases = json.getJSONArray("clases")
            val clases = List(arregloClases.length()) { arregloClases.getString(it) }
            val tam = json.getJSONArray("tam_imagen").getInt(0)
            return Config(clases, tam, json.optDouble("umbral", 0.6).toFloat())
        }

        private fun cargarModelo(context: Context, nombre: String): MappedByteBuffer {
            return context.assets.openFd(nombre).use { fd ->
                FileInputStream(fd.fileDescriptor).use { entrada ->
                    entrada.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
        }

        /** Posiciones de muestreo de tf.image.resize (bilineal, centros de píxel a la mitad), en Float como TensorFlow. */
        private fun ejes(nEntrada: Int, nSalida: Int): Triple<IntArray, IntArray, FloatArray> {
            val bajo = IntArray(nSalida)
            val alto = IntArray(nSalida)
            val fraccion = FloatArray(nSalida)
            val escala = nEntrada.toFloat() / nSalida
            for (i in 0 until nSalida) {
                val pos = max((i + 0.5f) * escala - 0.5f, 0f)
                val b = floor(pos).toInt()
                bajo[i] = b
                alto[i] = min(b + 1, nEntrada - 1)
                fraccion[i] = pos - b
            }
            return Triple(bajo, alto, fraccion)
        }

        /** Decodifica una imagen sin escalarla (salvo fotos enormes) y aplica la orientación EXIF de la cámara. */
        fun decodificar(context: Context, uri: Uri): Bitmap {
            val resolver = context.contentResolver
            val limites = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, limites) }
            var muestreo = 1
            while (max(limites.outWidth, limites.outHeight) / muestreo > LADO_MAX) muestreo *= 2

            val opciones = BitmapFactory.Options().apply {
                inSampleSize = muestreo
                inScaled = false
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val bmp = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opciones) }
                ?: throw IllegalArgumentException("No se pudo leer la imagen")

            val orientacion = try {
                resolver.openInputStream(uri)?.use {
                    ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
                } ?: ExifInterface.ORIENTATION_NORMAL
            } catch (e: Exception) {
                ExifInterface.ORIENTATION_NORMAL
            }
            val m = Matrix()
            when (orientacion) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.setScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> m.setRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> { m.setRotate(180f); m.postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_TRANSPOSE -> { m.setRotate(90f); m.postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_90 -> m.setRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> { m.setRotate(-90f); m.postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_270 -> m.setRotate(-90f)
                else -> return bmp
            }
            return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }

        /** Tiempo de inferencia de un modelo: primera ejecución y promedio de las 20 siguientes (en ms). */
        fun medir(context: Context, nombreModelo: String, entrada: Array<Array<Array<FloatArray>>>): Pair<Double, Double> {
            return Clasificador(context, nombreModelo).use { c ->
                val primera = c.ejecutar(entrada).msInferencia
                var suma = 0.0
                repeat(20) { suma += c.ejecutar(entrada).msInferencia }
                Pair(primera, suma / 20)
            }
        }
    }
}
