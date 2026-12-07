package com.vsltranslator.app.core

import android.content.Context
import org.tensorflow.lite.Interpreter
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * LiteRT (TFLite) 400-word Conformer classifier.
 * Uses numThreads = 2 to stay pinned on Snapdragon 730's two 2.21 GHz Cortex-A76 big cores.
 */
class ConformerClassifier(
    context: Context,
    modelAssets: List<String> = listOf("vsl_conformer_s1.tflite"),
    numThreads: Int = 2
) {
    val labels: List<String>
    private val interpreters: List<Interpreter>
    private val inputBuf: ByteBuffer
    private val outputArr: Array<FloatArray>

    init {
        val json = context.assets.open("labels.json").bufferedReader(Charsets.UTF_8).use { it.readText() }
        val type = object : TypeToken<List<String>>() {}.type
        labels = Gson().fromJson(json, type)

        val opts = Interpreter.Options().apply {
            setNumThreads(numThreads)
            setUseXNNPACK(true)
        }
        interpreters = modelAssets.map { asset ->
            Interpreter(loadAssetBuffer(context, asset), opts)
        }
        inputBuf = ByteBuffer.allocateDirect(4 * VslFeatures.SEQ_LEN * VslFeatures.FEAT)
            .order(ByteOrder.nativeOrder())
        outputArr = Array(1) { FloatArray(labels.size) }
    }

    private fun loadAssetBuffer(context: Context, assetName: String): ByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            val ch = fis.channel
            return ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    fun probs(rawSeq: Array<FloatArray>, fillGaps: Int = 8): FloatArray {
        val filled = VslFeatures.fillHandGaps(rawSeq, fillGaps)
        inputBuf.rewind()
        for (t in 0 until VslFeatures.SEQ_LEN) {
            val row = filled[t]
            for (f in 0 until VslFeatures.FEAT) {
                inputBuf.putFloat(row[f])
            }
        }
        val avg = FloatArray(labels.size)
        for (itp in interpreters) {
            inputBuf.rewind()
            itp.run(inputBuf, outputArr)
            val p = outputArr[0]
            for (i in avg.indices) avg[i] += p[i]
        }
        val inv = 1.0f / interpreters.size.toFloat()
        for (i in avg.indices) avg[i] *= inv
        return avg
    }

    fun topK(probs: FloatArray, k: Int = 3): List<Pair<String, Float>> {
        return probs.indices
            .sortedByDescending { probs[it] }
            .take(k)
            .map { labels[it] to probs[it] }
    }

    fun close() {
        interpreters.forEach { it.close() }
    }
}
