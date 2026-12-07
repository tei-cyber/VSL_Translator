package com.vsltranslator.app.vision

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import com.vsltranslator.app.core.RuleTranslator
import java.io.File
import java.io.FileInputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Hardware-accelerated H.264 MP4 annotator (MediaCodec Surface + MediaMuxer) and
 * scoped MediaStore Gallery exporter (Android 10-14, zero storage permission needed).
 */
object VideoAnnotator {

    fun renderAnnotatedMp4(
        context: Context,
        sourceUri: Uri,
        segments: List<VideoSegmentResult>,
        sentence: String,
        glosses: List<String>,
        outputFile: File,
        onProgress: (Float) -> Unit = {}
    ): File {
        val retriever = MediaMetadataRetriever()
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        try {
            retriever.setDataSource(context, sourceUri)
            val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            if (durMs <= 0L) throw IllegalArgumentException("Invalid video duration")

            val firstFrame = retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: throw IllegalStateException("Could not decode first frame")

            val srcW = firstFrame.width
            val srcH = firstFrame.height
            firstFrame.recycle()

            // Scale to <= 640px max side with even dimensions (required by H.264 AVC encoders)
            val scale = min(1.0f, 640f / max(srcW, srcH).toFloat())
            val encW = max(256, ((srcW * scale).roundToInt() / 16) * 16)
            val encH = max(256, ((srcH * scale).roundToInt() / 16) * 16)

            val outFps = 12
            val totalFrames = max(8, ((durMs / 1000f) * outFps).roundToInt()).coerceAtMost(240)
            val stepUs = (durMs * 1000L) / max(1, totalFrames - 1)

            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, encW, encH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, 2_000_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, outFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }

            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val inputSurface = encoder.createInputSurface()
            encoder.start()

            if (outputFile.exists()) outputFile.delete()
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            var outFrameIdx = 0L
            val bufInfo = MediaCodec.BufferInfo()

            fun drainEncoder(endOfStream: Boolean) {
                val enc = encoder ?: return
                val mx = muxer ?: return
                if (endOfStream) enc.signalEndOfInputStream()
                while (true) {
                    val outIdx = enc.dequeueOutputBuffer(bufInfo, if (endOfStream) 10_000L else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) break
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                trackIndex = mx.addTrack(enc.outputFormat)
                                mx.start()
                                muxerStarted = true
                            }
                        }
                        outIdx >= 0 -> {
                            val encoded = enc.getOutputBuffer(outIdx)
                            if (encoded != null && bufInfo.size > 0 && (bufInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && muxerStarted) {
                                encoded.position(bufInfo.offset)
                                encoded.limit(bufInfo.offset + bufInfo.size)
                                val fixedInfo = MediaCodec.BufferInfo().apply {
                                    set(bufInfo.offset, bufInfo.size, (outFrameIdx * 1_000_000L) / outFps, bufInfo.flags)
                                }
                                mx.writeSampleData(trackIndex, encoded, fixedInfo)
                                outFrameIdx++
                            }
                            enc.releaseOutputBuffer(outIdx, false)
                            if ((bufInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                        }
                    }
                }
            }

            val dstRect = Rect(0, 0, encW, encH)
            val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
            val barPaint = Paint().apply { color = Color.argb(210, 20, 36, 59) }
            val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(230, 31, 58, 95) }
            val textSizeMain = max(18f, encW * 0.045f)
            val textSizeSub = max(14f, encW * 0.033f)

            val mainPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                textSize = textSizeMain
                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            }
            val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(191, 219, 254)
                textSize = textSizeSub
                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            }

            val glossChain = glosses.joinToString(" -> ") { RuleTranslator.cleanGloss(it) }
            val frameDurationNs = 1_000_000_000L / outFps

            for (i in 0 until totalFrames) {
                val tUs = (i * stepUs).coerceAtMost(durMs * 1000L)
                val tSec = tUs / 1_000_000f
                val rawBmp = retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (rawBmp != null) {
                    val safeBmp = if (rawBmp.config == Bitmap.Config.HARDWARE) {
                        rawBmp.copy(Bitmap.Config.ARGB_8888, false)
                    } else rawBmp

                    val canvas: Canvas = inputSurface.lockCanvas(null)
                    try {
                        canvas.drawColor(Color.BLACK)
                        canvas.drawBitmap(safeBmp, null, dstRect, bitmapPaint)

                        // Active gloss pill at top-left
                        val activeSeg = segments.lastOrNull { it.accepted && tSec >= it.startSec - 0.15f && tSec <= it.endSec + 0.15f }
                        if (activeSeg != null) {
                            val badge = "${RuleTranslator.cleanGloss(activeSeg.word)}  ${(activeSeg.conf * 100).roundToInt()}%"
                            val padX = 14f
                            val padY = 8f
                            val tw = mainPaint.measureText(badge)
                            val pillRect = RectF(16f, 16f, 16f + tw + 2 * padX, 16f + textSizeMain + 2 * padY)
                            canvas.drawRoundRect(pillRect, 10f, 10f, pillPaint)
                            canvas.drawText(badge, 16f + padX, 16f + padY + textSizeMain * 0.82f, mainPaint)
                        }

                        // Bottom subtitle banner with translated sentence + gloss chain
                        val displaySent = sentence.ifBlank { "(No sign detected)" }
                        val lines = wrapText(displaySent, mainPaint, encW - 32f).take(2)
                        val barH = 22f + lines.size * (textSizeMain * 1.25f) + if (glossChain.isNotBlank()) textSizeSub * 1.35f else 0f
                        val barTop = encH - barH
                        canvas.drawRect(0f, barTop, encW.toFloat(), encH.toFloat(), barPaint)

                        var y = barTop + 12f + textSizeMain * 0.85f
                        for (line in lines) {
                            canvas.drawText(line, 16f, y, mainPaint)
                            y += textSizeMain * 1.22f
                        }
                        if (glossChain.isNotBlank()) {
                            canvas.drawText(glossChain, 16f, y + textSizeSub * 0.15f, subPaint)
                        }
                    } finally {
                        inputSurface.unlockCanvasAndPost(canvas)
                    }

                    if (safeBmp !== rawBmp) safeBmp.recycle()
                    rawBmp.recycle()
                    drainEncoder(false)
                }
                if (i % 6 == 0 || i == totalFrames - 1) {
                    onProgress((i + 1f) / totalFrames)
                }
                // Tiny pacing hint isn't required since MediaCodec Surface timestamps use System.nanoTime;
                // ensure frames advance monotonically.
                if (frameDurationNs > 0L) { /* handled by encoder */ }
            }

            drainEncoder(true)
            inputSurface.release()
            return outputFile
        } finally {
            try { retriever.release() } catch (_: Exception) {}
            try { encoder?.stop() } catch (_: Exception) {}
            try { encoder?.release() } catch (_: Exception) {}
            try { if (muxerStarted) muxer?.stop() } catch (_: Exception) {}
            try { muxer?.release() } catch (_: Exception) {}
        }
    }

    private fun wrapText(text: String, paint: Paint, maxWidth: Float): List<String> {
        val words = text.split(Regex("\\s+")).filter { it.isNotEmpty() }
        if (words.isEmpty()) return listOf("")
        val lines = mutableListOf<String>()
        var cur = StringBuilder(words[0])
        for (i in 1 until words.size) {
            val cand = "$cur ${words[i]}"
            if (paint.measureText(cand) <= maxWidth) {
                cur.append(' ').append(words[i])
            } else {
                lines.add(cur.toString())
                cur = StringBuilder(words[i])
            }
        }
        lines.add(cur.toString())
        return lines
    }

    /**
     * Saves the annotated MP4 into Android Gallery (Movies/VSL_Translator/) via scoped MediaStore.
     * Works on Android 10-14 without WRITE_EXTERNAL_STORAGE permission.
     */
    fun saveMp4ToGallery(context: Context, mp4File: File): String {
        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val displayName = "VSL_Translated_$ts.mp4"
        val relPath = "${Environment.DIRECTORY_MOVIES}/VSL_Translator"

        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, relPath)
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }

        val resolver = context.contentResolver
        val itemUri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("Could not create MediaStore entry")

        try {
            resolver.openOutputStream(itemUri)?.use { os ->
                FileInputStream(mp4File).use { fis ->
                    fis.copyTo(os, bufferSize = 64 * 1024)
                }
            } ?: throw IllegalStateException("Could not open output stream")

            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            resolver.update(itemUri, values, null, null)
            return "$relPath/$displayName"
        } catch (e: Exception) {
            resolver.delete(itemUri, null, null)
            throw e
        }
    }
}
