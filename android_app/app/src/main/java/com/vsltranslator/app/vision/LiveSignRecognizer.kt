package com.vsltranslator.app.vision

import android.content.Context
import android.graphics.Bitmap
import com.vsltranslator.app.core.ConformerClassifier
import com.vsltranslator.app.core.GlossItem
import com.vsltranslator.app.core.Pt3
import com.vsltranslator.app.core.VslFeatures
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class LiveTelemetry(
    val fps: Float = 0f,
    val poseMs: Float = 0f,
    val faceMs: Float = 0f,
    val handMs: Float = 0f,
    val clsMs: Float = 0f,
    val backend: String = "",
    val bufFill: Int = 0,
    val anyHand: Boolean = false,
    val anyRaised: Boolean = false,
    val isStill: Boolean = false,
    val curWord: String = "",
    val curConf: Float = 0f,
    val curTop3: List<Pair<String, Float>> = emptyList(),
    val posePts: List<Pt3>? = null,
    val hands: List<List<Pt3>> = emptyList()
)

/**
 * Stateful real-time VSL recognizer for CameraX ImageAnalysis frames.
 * - Runs LiteRT Conformer asynchronously on a dedicated background thread so classification
 *   never blocks camera FPS.
 * - Tuned for mobile 10-15 FPS: minFrames=8, stableReq=2 (or 1-hit fast commit >= 0.85),
 *   1.5s rest auto-translate.
 */
class LiveSignRecognizer(
    context: Context,
    useEnsemble: Boolean = false,
    handUseGpu: Boolean = true,
    private val windowLen: Int = LIVE_WINDOW,
    private val shortWindowLen: Int = 14,
    private val minFrames: Int = 8,
    private val smoothAlpha: Float = 0.55f,
    private val stableReq: Int = 2,
    private val fastCommitConf: Float = 0.80f,
    private val minMargin: Float = 0.15f,
    private val fastMargin: Float = 0.30f,
    private val restResetFrames: Int = 4,
    private val autoTranslateMs: Long = 1200L
) {
    private val extractor = MediaPipeExtractor(
        context = context,
        tracking = true,
        faceEveryN = 10,
        raiseLevel = 1.35f,
        poseAsset = "pose_landmarker_lite.task",
        handUseGpu = handUseGpu,
        conf = 0.5f
    )
    private val classifier = ConformerClassifier(
        context = context,
        modelAssets = if (useEnsemble) {
            listOf("vsl_conformer_s1.tflite", "vsl_conformer_s2.tflite", "vsl_conformer_s3.tflite")
        } else {
            listOf("vsl_conformer_live_int8.tflite")
        },
        numThreads = 2
    )

    private val clsExecutor = Executors.newSingleThreadExecutor()
    private val clsBusy = AtomicBoolean(false)

    private val ring = ArrayDeque<FloatArray>(windowLen)
    @Volatile private var requestTrimAfterCommit = false
    @Volatile private var requestTrimOnStill = false
    @Volatile private var handStill = false
    @Volatile private var smoothProbs: FloatArray? = null
    private var restStreak = 0
    @Volatile private var lastWord = ""
    @Volatile private var stableCount = 0
    @Volatile private var lastCommitted = ""
    @Volatile private var lastCommitTime = 0L
    private var restStartTime = 0L
    @Volatile private var hasPendingAutoTranslate = false

    private var emaFps = 0f
    private var lastFrameNs = 0L
    @Volatile private var lastClsMs = 0f
    @Volatile private var lastCurWord = ""
    @Volatile private var lastCurConf = 0f
    @Volatile private var lastCurTop3: List<Pair<String, Float>> = emptyList()

    @Volatile
    var confidenceThreshold: Float = 0.70f

    fun resetBuffer() {
        ring.clear()
        smoothProbs = null
        restStreak = 0
        lastWord = ""
        stableCount = 0
        lastCommitted = ""
        lastCurWord = ""
        lastCurConf = 0f
        lastCurTop3 = emptyList()
        hasPendingAutoTranslate = false
        handStill = false
        requestTrimOnStill = false
    }

    fun processFrame(
        squareRgb: Bitmap,
        onCommit: (GlossItem) -> Unit,
        onAutoTranslate: () -> Unit
    ): LiveTelemetry {
        val nowNs = System.nanoTime()
        if (lastFrameNs > 0L) {
            val dtSec = (nowNs - lastFrameNs) / 1e9f
            if (dtSec > 0.001f) {
                val instFps = 1f / dtSec
                emaFps = if (emaFps == 0f) instFps else 0.85f * emaFps + 0.15f * instFps
            }
        }
        lastFrameNs = nowNs

        val ext = extractor.extract(squareRgb)
        val fr = ext.frame

        val nowMs = System.currentTimeMillis()
        if (!fr.anyRaised) {
            handStill = false
            requestTrimOnStill = false
            restStreak++
            if (restStartTime == 0L) restStartTime = nowMs
            if (restStreak >= restResetFrames) {
                ring.clear()
                smoothProbs = null
                stableCount = 0
                lastWord = ""
                lastCommitted = ""
                lastCurWord = ""
                lastCurConf = 0f
            }
            if (hasPendingAutoTranslate && (nowMs - restStartTime) >= autoTranslateMs) {
                hasPendingAutoTranslate = false
                onAutoTranslate()
            }
        } else {
            restStreak = 0
            restStartTime = 0L
            if (requestTrimAfterCommit) {
                requestTrimAfterCommit = false
                while (ring.size > 4) ring.removeFirst()
                smoothProbs = null
                stableCount = 0
                lastWord = ""
            }
            if (requestTrimOnStill) {
                requestTrimOnStill = false
                while (ring.size > 3) ring.removeFirst()
                smoothProbs = null
                stableCount = 0
                lastWord = ""
            }
            if (ring.size >= windowLen) ring.removeFirst()
            ring.addLast(fr.vector)

            if (ring.size >= minFrames && clsBusy.compareAndSet(false, true)) {
                val rawList = ring.toTypedArray()
                clsExecutor.execute {
                    try {
                        // Signing motion gate: block closed-set softmax hallucinations (e.g. 'Chạy')
                        // when a flat hand is held motionless in front of the camera.
                        val (wdAll, fsAll) = spanMotion(rawList, 0)
                        val recStart = maxOf(0, rawList.size - 6)
                        val (wdRec, fsRec) = spanMotion(rawList, recStart)
                        val hasMotion = wdAll >= 0.18f || fsAll >= 0.60f
                        val recentStill = rawList.size >= 6 && wdRec < 0.09f && fsRec < 0.35f
                        if (!hasMotion || recentStill) {
                            handStill = true
                            smoothProbs = null
                            stableCount = 0
                            lastWord = ""
                            lastCurWord = ""
                            lastCurConf = 0f
                            lastCurTop3 = emptyList()
                            if (recentStill) requestTrimOnStill = true
                            return@execute
                        }
                        handStill = false

                        fun scoreSpan(span: Array<FloatArray>): FloatArray {
                            val idx = VslFeatures.sampleIndices(span.size, VslFeatures.SEQ_LEN)
                            val seq = Array(VslFeatures.SEQ_LEN) { i -> span[idx[i]] }
                            return classifier.probs(seq, fillGaps = 8)
                        }

                        val t0 = System.nanoTime()
                        val pFull = scoreSpan(rawList)
                        val probs = if (rawList.size >= shortWindowLen + 4) {
                            val shortSpan = rawList.copyOfRange(rawList.size - shortWindowLen, rawList.size)
                            val (wdS, fsS) = spanMotion(shortSpan, 0)
                            if (wdS >= 0.14f || fsS >= 0.50f) {
                                val pShort = scoreSpan(shortSpan)
                                val maxShort = pShort.maxOrNull() ?: 0f
                                val maxFull = pFull.maxOrNull() ?: 0f
                                if (maxShort > maxFull + 0.05f) pShort else pFull
                            } else {
                                pFull
                            }
                        } else {
                            pFull
                        }
                        lastClsMs = (System.nanoTime() - t0) / 1e6f

                        val sp = smoothProbs
                        val fused = if (sp == null) {
                            probs.copyOf()
                        } else {
                            FloatArray(probs.size) { i ->
                                smoothAlpha * probs[i] + (1f - smoothAlpha) * sp[i]
                            }
                        }
                        smoothProbs = fused

                        val top3 = classifier.topK(fused, k = 3)
                        val (w1, p1) = top3[0]
                        val p2 = if (top3.size > 1) top3[1].second else 0f
                        val marginVal = p1 - p2
                        lastCurWord = w1
                        lastCurConf = p1
                        lastCurTop3 = top3

                        val commitNowMs = System.currentTimeMillis()
                        if (w1 != "no_sign" && p1 >= confidenceThreshold && marginVal >= minMargin) {
                            if (w1 == lastWord) {
                                stableCount++
                            } else {
                                lastWord = w1
                                stableCount = 1
                            }
                            val fastHit = p1 >= fastCommitConf && marginVal >= fastMargin
                            val meetsStability = stableCount >= stableReq || fastHit
                            if (meetsStability && (w1 != lastCommitted || (commitNowMs - lastCommitTime) > 1300L)) {
                                lastCommitted = w1
                                lastCommitTime = commitNowMs
                                hasPendingAutoTranslate = true
                                requestTrimAfterCommit = true
                                onCommit(GlossItem(w1, p1, top3))
                            }
                        } else {
                            stableCount = 0
                        }
                    } finally {
                        clsBusy.set(false)
                    }
                }
            }
        }

        return LiveTelemetry(
            fps = emaFps,
            poseMs = ext.poseMs,
            faceMs = ext.faceMs,
            handMs = ext.handMs,
            clsMs = lastClsMs,
            backend = extractor.backendLabel,
            bufFill = ring.size,
            anyHand = fr.anyHand,
            anyRaised = fr.anyRaised,
            isStill = handStill,
            curWord = lastCurWord,
            curConf = lastCurConf,
            curTop3 = lastCurTop3,
            posePts = ext.posePts,
            hands = ext.hands
        )
    }

    fun close() {
        clsExecutor.shutdown()
        try {
            clsExecutor.awaitTermination(500, java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
        }
        extractor.close()
        classifier.close()
    }

    companion object {
        const val LIVE_WINDOW = 32

        /**
         * Compute (maxWristDisp, maxFingerStd) across visible hand slots in a 183-D feature span.
         * Matches Python _span_motion() in app.py: real VSL400 signs have wd >= 0.18 or fs >= 0.60,
         * while a flat stationary hand held up stays near 0.01-0.06.
         */
        fun spanMotion(span: Array<FloatArray>, fromIdx: Int = 0): Pair<Float, Float> {
            val n = span.size - fromIdx
            if (n < 2) return 0f to 0f
            var maxWd = 0f
            var maxFs = 0f
            for (off in intArrayOf(0, 66)) {
                var visCount = 0
                var minWx = Float.POSITIVE_INFINITY
                var maxWx = Float.NEGATIVE_INFINITY
                var minWy = Float.POSITIVE_INFINITY
                var maxWy = Float.NEGATIVE_INFINITY
                val meanF = FloatArray(63)
                for (i in fromIdx until span.size) {
                    val v = span[i]
                    if (v.size < 132 || v[off + 65] <= 0.5f) continue
                    visCount++
                    val wx = v[off + 63]
                    val wy = v[off + 64]
                    if (wx < minWx) minWx = wx
                    if (wx > maxWx) maxWx = wx
                    if (wy < minWy) minWy = wy
                    if (wy > maxWy) maxWy = wy
                    for (j in 0 until 63) meanF[j] += v[off + j]
                }
                if (visCount >= 2) {
                    val dx = maxWx - minWx
                    val dy = maxWy - minWy
                    val wd = kotlin.math.sqrt(dx * dx + dy * dy)
                    if (wd > maxWd) maxWd = wd
                    val invN = 1f / visCount
                    for (j in 0 until 63) meanF[j] *= invN
                    var varSum = 0f
                    for (i in fromIdx until span.size) {
                        val v = span[i]
                        if (v.size < 132 || v[off + 65] <= 0.5f) continue
                        for (j in 0 until 63) {
                            val d = v[off + j] - meanF[j]
                            varSum += d * d
                        }
                    }
                    val fs = kotlin.math.sqrt(varSum * invN)
                    if (fs > maxFs) maxFs = fs
                }
            }
            return maxWd to maxFs
        }
    }
}
