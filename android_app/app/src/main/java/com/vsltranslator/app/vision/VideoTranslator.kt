package com.vsltranslator.app.vision

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import com.vsltranslator.app.core.ConformerClassifier
import com.vsltranslator.app.core.GlossItem
import com.vsltranslator.app.core.RuleTranslator
import com.vsltranslator.app.core.TranslationResult
import com.vsltranslator.app.core.VslFeatures
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

data class VideoSegmentResult(
    val startSec: Float,
    val endSec: Float,
    val word: String,
    val conf: Float,
    val top3: List<Pair<String, Float>>,
    val accepted: Boolean
)

data class VideoTranslationOutput(
    val segments: List<VideoSegmentResult>,
    val glosses: List<String>,
    val translation: TranslationResult,
    val elapsedSec: Float,
    val framesProcessed: Int,
    val annotatedVideoPath: String? = null
)

/**
 * Offline Gallery Video translator (uses MediaMetadataRetriever + MediaPipe IMAGE mode
 * + 3x fp16 Conformer Ensemble + 5-window Temporal TTA + wrist-velocity segmentation).
 */
object VideoTranslator {
    fun translateUri(
        context: Context,
        uri: Uri,
        useEnsemble: Boolean = true,
        tta: Int = 5,
        mode: String = "auto",
        ollamaUrl: String = "",
        lang: String = "vi",
        onProgress: (Float, String) -> Unit
    ): VideoTranslationOutput {
        val t0 = System.currentTimeMillis()
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, uri)
        val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        val durSec = durMs / 1000f
        if (durMs <= 0L) {
            retriever.release()
            throw IllegalArgumentException("Could not read video duration.")
        }

        // Sample ~12 FPS (capped at 240 frames = 20s) for fast, accurate mobile decoding
        val sampleFps = if (durSec <= 4.5f) 16f else 12f
        val nSamples = max(16, (durSec * sampleFps).roundToInt()).coerceAtMost(240)
        val stepUs = (durMs * 1000L) / max(1, nSamples - 1)

        onProgress(0.05f, "Loading models...")
        val extractor = MediaPipeExtractor(context, tracking = false, faceEveryN = 1, raiseLevel = 1.45f)
        val assets = if (useEnsemble) {
            listOf("vsl_conformer_s1.tflite", "vsl_conformer_s2.tflite", "vsl_conformer_s3.tflite")
        } else {
            listOf("vsl_conformer_s1.tflite")
        }
        val classifier = ConformerClassifier(context, modelAssets = assets, numThreads = 2)

        val feats = ArrayList<FloatArray>(nSamples)
        val raised = ArrayList<Boolean>(nSamples)
        val timesSec = ArrayList<Float>(nSamples)

        try {
            for (i in 0 until nSamples) {
                val tUs = (i * stepUs).coerceAtMost(durMs * 1000L)
                val bmp = retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (bmp != null) {
                    val sq = MediaPipeExtractor.toUprightSquare(bmp, 0, targetSize = 480)
                    bmp.recycle()
                    val out = extractor.extract(sq)
                    sq.recycle()
                    feats.add(out.frame.vector)
                    raised.add(out.frame.anyRaised)
                    timesSec.add(tUs / 1_000_000f)
                }
                if (i % 4 == 0 || i == nSamples - 1) {
                    onProgress(0.08f + 0.78f * (i + 1f) / nSamples, "Extracting ${i + 1}/$nSamples...")
                }
            }

            if (feats.size < 4) {
                throw IllegalStateException("Too few readable frames (${feats.size}).")
            }

            val featArr = feats.toTypedArray()
            val raisedArr = raised.toBooleanArray()
            val effFps = feats.size / max(durSec, 0.5f)
            val isClip = mode == "clip" || (mode == "auto" && durSec <= 4.5f)
            val segRanges = if (isClip) {
                listOf(0 to (feats.size - 1))
            } else {
                VslFeatures.segmentVideo(raisedArr, featArr, effFps)
                    .ifEmpty { listOf(0 to (feats.size - 1)) }
            }

            onProgress(0.90f, "Classifying ${segRanges.size} segment(s)...")
            val results = mutableListOf<VideoSegmentResult>()
            val acceptedItems = mutableListOf<GlossItem>()

            for ((s, e) in segRanges) {
                val segLen = e - s + 1
                if (segLen < 2) continue
                val segFeats = featArr.sliceArray(s..e)
                // Hard guard: skip segments with < 20% hand presence
                val handShare = segFeats.count { row ->
                    row[VslFeatures.PER_HAND - 1] > 0.5f || row[2 * VslFeatures.PER_HAND - 1] > 0.5f
                }.toFloat() / segLen.toFloat()

                val crops = VslFeatures.ttaCropRanges(segLen, tta)
                val avgProbs = FloatArray(classifier.labels.size)
                for ((lo, hi) in crops) {
                    val sub = segFeats.sliceArray(lo..hi)
                    val idx = VslFeatures.sampleIndices(sub.size, VslFeatures.SEQ_LEN)
                    val seq = Array(VslFeatures.SEQ_LEN) { k -> sub[idx[k]] }
                    val p = classifier.probs(seq, fillGaps = 8)
                    for (j in avgProbs.indices) avgProbs[j] += p[j]
                }
                for (j in avgProbs.indices) avgProbs[j] /= crops.size.toFloat()

                val top3 = classifier.topK(avgProbs, k = 3)
                val (w1, p1) = top3[0]
                val ok = handShare >= 0.20f && p1 >= 0.30f && w1 != "no_sign"
                results += VideoSegmentResult(
                    startSec = timesSec[s],
                    endSec = timesSec[e],
                    word = w1,
                    conf = p1,
                    top3 = top3,
                    accepted = ok
                )
                if (ok) {
                    acceptedItems += GlossItem(w1, p1, top3)
                }
            }

            onProgress(0.86f, "Translating sentence...")
            val trans = RuleTranslator.translate(acceptedItems, ollamaUrl = ollamaUrl, lang = lang)
            val glossWords = acceptedItems.map { it.word }

            onProgress(0.88f, "Rendering translated video...")
            val annotatedPath: String? = try {
                val outFile = File(context.cacheDir, "vsl_translated_${System.currentTimeMillis()}.mp4")
                VideoAnnotator.renderAnnotatedMp4(
                    context = context,
                    sourceUri = uri,
                    segments = results,
                    sentence = trans.sentence,
                    glosses = glossWords,
                    outputFile = outFile
                ) { rp ->
                    onProgress(0.88f + 0.11f * rp, "Rendering video ${(rp * 100).roundToInt()}%...")
                }
                outFile.absolutePath
            } catch (_: Exception) {
                null
            }

            val elapsed = (System.currentTimeMillis() - t0) / 1000f
            onProgress(1.0f, "Done")
            return VideoTranslationOutput(
                segments = results,
                glosses = glossWords,
                translation = trans,
                elapsedSec = elapsed,
                framesProcessed = feats.size,
                annotatedVideoPath = annotatedPath
            )
        } finally {
            retriever.release()
            extractor.close()
            classifier.close()
        }
    }
}
