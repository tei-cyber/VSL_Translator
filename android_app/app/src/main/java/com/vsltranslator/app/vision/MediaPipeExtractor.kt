package com.vsltranslator.app.vision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.vsltranslator.app.core.FrameResult
import com.vsltranslator.app.core.Pt3
import com.vsltranslator.app.core.VslFeatures
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.min

data class ExtractOutput(
    val frame: FrameResult,
    val poseMs: Float,
    val faceMs: Float,
    val handMs: Float,
    val posePts: List<Pt3>? = null,
    val hands: List<List<Pt3>> = emptyList()
)

/**
 * Hardware-parallel MediaPipe Tasks extractor tuned for Snapdragon 730 (Adreno 618 + 2x Cortex-A76):
 * - In live mode (tracking = true):
 *   * HandLandmarker runs on Adreno 618 GPU (dedicated single GPU context -> no EGL contention,
 *     continuous VIDEO tracking on every frame so palm detector doesn't re-trigger).
 *   * PoseLandmarker + throttled FaceLandmarker (every 6th frame) run in PARALLEL on a dedicated
 *     CPU XNNPACK thread so total latency = max(Pose, Hand) instead of Pose + Hand!
 * - In offline Gallery mode (tracking = false): uses GPU with CPU fallback sequentially.
 */
class MediaPipeExtractor(
    context: Context,
    private val tracking: Boolean = true,
    private val faceEveryN: Int = 10,
    private val raiseLevel: Float = 1.35f,
    private val poseAsset: String = if (tracking) "pose_landmarker_lite.task" else "pose_landmarker_full.task",
    private val handUseGpu: Boolean = true,
    conf: Float = 0.5f
) {
    private val pose: PoseLandmarker
    private val face: FaceLandmarker
    private val hand: HandLandmarker
    val backendLabel: String

    private val poseExecutor = Executors.newSingleThreadExecutor()
    private var frameCount = 0
    private var tsMs = 0L
    private var cachedFace: List<Pt3>? = null

    init {
        val mode = if (tracking) RunningMode.VIDEO else RunningMode.IMAGE
        val gpuTags = mutableListOf<String>()

        // In live mode, run Pose & Face on CPU in parallel with GPU Hand to eliminate Adreno EGL
        // context switching and overlap CPU+GPU silicon simultaneously.
        val poseUseGpu = !tracking
        val faceUseGpu = !tracking

        pose = if (poseUseGpu) {
            createWithFallback(
                onGpu = { buildPose(context, mode, conf, Delegate.GPU).also { gpuTags += "P:GPU" } },
                onCpu = { buildPose(context, mode, conf, Delegate.CPU).also { gpuTags += "P:CPU" } }
            )
        } else {
            val tag = if (poseAsset.contains("lite")) "PLite:CPU" else "P:CPU"
            buildPose(context, mode, conf, Delegate.CPU).also { gpuTags += tag }
        }

        face = if (faceUseGpu) {
            createWithFallback(
                onGpu = { buildFace(context, mode, conf, Delegate.GPU).also { gpuTags += "F:GPU" } },
                onCpu = { buildFace(context, mode, conf, Delegate.CPU).also { gpuTags += "F:CPU" } }
            )
        } else {
            buildFace(context, mode, conf, Delegate.CPU).also { gpuTags += "F:CPU" }
        }

        hand = if (handUseGpu) {
            createWithFallback(
                onGpu = { buildHand(context, mode, conf, Delegate.GPU).also { gpuTags += "H:GPU" } },
                onCpu = { buildHand(context, mode, conf, Delegate.CPU).also { gpuTags += "H:CPU" } }
            )
        } else {
            buildHand(context, mode, conf, Delegate.CPU).also { gpuTags += "H:CPU" }
        }

        backendLabel = gpuTags.joinToString(" ") + if (tracking) " ||" else ""
    }

    private fun buildPose(context: Context, mode: RunningMode, conf: Float, delegate: Delegate): PoseLandmarker =
        PoseLandmarker.createFromOptions(
            context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath(poseAsset).setDelegate(delegate).build())
                .setRunningMode(mode).setNumPoses(1)
                .setMinPoseDetectionConfidence(conf).setMinPosePresenceConfidence(conf).setMinTrackingConfidence(conf)
                .build()
        )

    private fun buildFace(context: Context, mode: RunningMode, conf: Float, delegate: Delegate): FaceLandmarker =
        FaceLandmarker.createFromOptions(
            context,
            FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("face_landmarker.task").setDelegate(delegate).build())
                .setRunningMode(mode).setNumFaces(1)
                .setMinFaceDetectionConfidence(conf).setMinFacePresenceConfidence(conf).setMinTrackingConfidence(conf)
                .build()
        )

    private fun buildHand(context: Context, mode: RunningMode, conf: Float, delegate: Delegate): HandLandmarker =
        HandLandmarker.createFromOptions(
            context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").setDelegate(delegate).build())
                .setRunningMode(mode).setNumHands(2)
                .setMinHandDetectionConfidence(conf).setMinHandPresenceConfidence(conf).setMinTrackingConfidence(conf)
                .build()
        )

    private fun <T> createWithFallback(onGpu: () -> T, onCpu: () -> T): T {
        return try {
            onGpu()
        } catch (_: Throwable) {
            onCpu()
        }
    }

    private data class PoseFaceOut(
        val posePts: List<Pt3>?,
        val facePts: List<Pt3>?,
        val poseMs: Float,
        val faceMs: Float
    )

    fun extract(squareRgbBitmap: Bitmap): ExtractOutput {
        val w = squareRgbBitmap.width
        val h = squareRgbBitmap.height
        frameCount++
        tsMs += 33L
        val curTs = tsMs
        val curFrame = frameCount

        val mpImgHand = BitmapImageBuilder(squareRgbBitmap).build()
        val mpImgPose = BitmapImageBuilder(squareRgbBitmap).build()

        // Launch Pose (+ throttled Face) asynchronously on CPU thread while Hand runs on GPU!
        val pfFuture: Future<PoseFaceOut> = poseExecutor.submit<PoseFaceOut> {
            val t0 = System.nanoTime()
            val pr = if (tracking) pose.detectForVideo(mpImgPose, curTs) else pose.detect(mpImgPose)
            val t1 = System.nanoTime()
            val posePts = pr.landmarks().firstOrNull()?.map {
                Pt3(it.x(), it.y(), it.z(), it.visibility().orElse(1f))
            }

            val runFace = !tracking || cachedFace == null || (curFrame % faceEveryN == 1)
            val facePts: List<Pt3>? = if (runFace) {
                val fr = if (tracking) face.detectForVideo(mpImgPose, curTs) else face.detect(mpImgPose)
                val lms = fr.faceLandmarks().firstOrNull()?.map { Pt3(it.x(), it.y(), it.z(), 1f) }
                if (lms != null) cachedFace = lms
                lms ?: cachedFace
            } else {
                cachedFace
            }
            val t2 = System.nanoTime()
            PoseFaceOut(posePts, facePts, (t1 - t0) / 1e6f, (t2 - t1) / 1e6f)
        }

        // Run HandLandmarker continuously on GPU on the caller's thread (keeps VIDEO tracking locked!)
        val th0 = System.nanoTime()
        val hr = if (tracking) hand.detectForVideo(mpImgHand, curTs) else hand.detect(mpImgHand)
        val th1 = System.nanoTime()
        val handList = hr.landmarks().map { hl -> hl.map { Pt3(it.x(), it.y(), it.z(), 1f) } }

        val pf = pfFuture.get()
        val frameRes = VslFeatures.frameVector(
            pose = pf.posePts,
            face = pf.facePts,
            hands = handList,
            width = w,
            height = h,
            raiseLevel = raiseLevel
        )

        return ExtractOutput(
            frame = frameRes,
            poseMs = pf.poseMs,
            faceMs = pf.faceMs,
            handMs = (th1 - th0) / 1e6f,
            posePts = pf.posePts,
            hands = handList
        )
    }

    fun close() {
        poseExecutor.shutdown()
        try {
            poseExecutor.awaitTermination(500, java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
        }
        pose.close()
        face.close()
        hand.close()
    }

    companion object {
        private val FILTER_PAINT = Paint(Paint.FILTER_BITMAP_FLAG)

        /**
         * Single-pass rotate + 1:1 center-crop + resize into a reusable ARGB_8888 destination Bitmap.
         */
        fun toUprightSquareInto(src: Bitmap, rotationDegrees: Int, dst: Bitmap) {
            val safeSrc = if (src.config == Bitmap.Config.HARDWARE) {
                src.copy(Bitmap.Config.ARGB_8888, false)
            } else src
            val targetSize = dst.width.toFloat()
            val sw = safeSrc.width.toFloat()
            val sh = safeSrc.height.toFloat()
            val rot90 = (rotationDegrees % 180) != 0
            val uw = if (rot90) sh else sw
            val uh = if (rot90) sw else sh
            val side = min(uw, uh)
            val scale = targetSize / side

            val m = Matrix().apply {
                postTranslate(-sw / 2f, -sh / 2f)
                if (rotationDegrees != 0) postRotate(rotationDegrees.toFloat())
                postScale(scale, scale)
                postTranslate(targetSize / 2f, targetSize / 2f)
            }
            val canvas = Canvas(dst)
            canvas.drawBitmap(safeSrc, m, FILTER_PAINT)
            if (safeSrc !== src) safeSrc.recycle()
        }

        /** Allocating variant used by Gallery Video mode. */
        fun toUprightSquare(src: Bitmap, rotationDegrees: Int, targetSize: Int = 480): Bitmap {
            val dst = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
            toUprightSquareInto(src, rotationDegrees, dst)
            return dst
        }
    }
}
