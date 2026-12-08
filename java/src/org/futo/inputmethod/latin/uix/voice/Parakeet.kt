package org.futo.inputmethod.latin.uix.voice

import android.content.Context
import androidx.compose.runtime.mutableStateOf
import androidx.datastore.preferences.core.booleanPreferencesKey
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import org.futo.inputmethod.latin.uix.SettingsKey
import org.futo.voiceinput.shared.ExternalRecognizer
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

val USE_PARAKEET = SettingsKey(booleanPreferencesKey("use_parakeet_voice_engine"), false)

object Parakeet : ExternalRecognizer {
    private const val MODEL_DIR = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    private const val BASE_URL = "https://huggingface.co/csukuangfj/$MODEL_DIR/resolve/main/"
    private val FILES = listOf("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")

    /** null when idle, otherwise 0..1 progress; negative means the last download failed. */
    val downloadProgress = mutableStateOf<Float?>(null)

    private lateinit var appContext: Context
    private var recognizer: OfflineRecognizer? = null

    fun init(context: Context) = apply { appContext = context.applicationContext }

    private fun candidateDirs(): List<File> = listOfNotNull(
        appContext.getExternalFilesDir(null)?.let { File(it, MODEL_DIR) },
        File(appContext.filesDir, MODEL_DIR),
    )

    /** Auto-detects a model already present (downloaded, or pushed to Android/data/<pkg>/files). */
    fun modelDir(): File? = candidateDirs().firstOrNull { dir -> FILES.all { File(dir, it).isFile } }

    fun isAvailable(): Boolean = modelDir() != null

    /** Blocking; call off the main thread. */
    fun download() {
        val dir = candidateDirs().first().apply { mkdirs() }
        try {
            val sizes = FILES.map { name -> openConnection(name).run { contentLengthLong.also { disconnect() } } }
            val total = sizes.sum().coerceAtLeast(1)
            var done = 0L
            FILES.forEachIndexed { i, name ->
                val target = File(dir, name)
                if (target.isFile && target.length() == sizes[i]) {
                    done += sizes[i]
                    return@forEachIndexed
                }
                val part = File(dir, "$name.part")
                openConnection(name).inputStream.use { input ->
                    part.outputStream().use { output ->
                        val buf = ByteArray(1 shl 16)
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            done += n
                            downloadProgress.value = done.toFloat() / total
                        }
                    }
                }
                check(part.renameTo(target)) { "rename failed: $part" }
            }
            downloadProgress.value = null
        } catch (e: Exception) {
            e.printStackTrace()
            downloadProgress.value = -1f
        }
    }

    private fun openConnection(name: String): HttpURLConnection =
        (URL(BASE_URL + name).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 30_000
        }

    @Synchronized
    override fun load() {
        if (recognizer != null) return
        val dir = modelDir() ?: error("Parakeet model not found")
        recognizer = OfflineRecognizer(
            assetManager = null,
            config = OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = 16000, featureDim = 128),
                modelConfig = OfflineModelConfig(
                    transducer = OfflineTransducerModelConfig(
                        encoder = File(dir, "encoder.int8.onnx").path,
                        decoder = File(dir, "decoder.int8.onnx").path,
                        joiner = File(dir, "joiner.int8.onnx").path,
                    ),
                    tokens = File(dir, "tokens.txt").path,
                    modelType = "nemo_transducer",
                    numThreads = 4,
                ),
            ),
        )
    }

    override fun recognize(samples: FloatArray): String {
        load()
        val r = recognizer!!
        val stream = r.createStream()
        try {
            stream.acceptWaveform(samples, 16000)
            r.decode(stream)
            return r.getResult(stream).text
        } finally {
            stream.release()
        }
    }
}
