package org.futo.voiceinput.shared

/** Non-Whisper engine; takes 16 kHz mono float samples. */
interface ExternalRecognizer {
    fun load()
    fun recognize(samples: FloatArray): String
}
