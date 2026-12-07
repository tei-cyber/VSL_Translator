package com.vsltranslator.app.core

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class Pt3(val x: Float, val y: Float, val z: Float = 0f, val vis: Float = 1f)

data class FrameResult(
    val vector: FloatArray,
    val anyHand: Boolean,
    val anyRaised: Boolean,
    val leftHand2d: List<Pair<Float, Float>>?,
    val rightHand2d: List<Pair<Float, Float>>?,
    val posePoints: Map<String, Pt3>?
)

/**
 * Exact Kotlin port of vsl_features.py (183-D body-aware landmark features, SEQ_LEN = 64).
 */
object VslFeatures {
    const val SEQ_LEN = 64
    const val NUM_HANDS = 2
    const val LM = 21
    const val PER_HAND = LM * 3 + 2 + 1 // 66
    const val HAND_FEAT = NUM_HANDS * PER_HAND // 132
    const val CONTACT_PER_HAND = 5
    const val CONTACT = NUM_HANDS * CONTACT_PER_HAND // 10
    const val UPPER = 10
    const val FACE = 26
    const val HEAD = 1
    const val TORSO = 2
    const val POSE_FLAG = 1
    const val FACE_FLAG = 1
    const val FEAT = HAND_FEAT + CONTACT + UPPER + FACE + HEAD + TORSO + POSE_FLAG + FACE_FLAG // 183

    // MediaPipe Pose indices
    const val P_SH_L = 11
    const val P_SH_R = 12
    const val P_EL_L = 13
    const val P_EL_R = 14
    const val P_WR_L = 15
    const val P_WR_R = 16
    const val P_HIP_L = 23
    const val P_HIP_R = 24

    // Exact order of FACE_IDX in vsl_features.py
    val FACE_INDICES = intArrayOf(
        10,  // forehead
        1,   // nose
        152, // chin
        55,  // brow_r
        285, // brow_l
        33,  // eye_out_r
        263, // eye_out_l
        61,  // mouth_r
        291, // mouth_l
        13,  // lip_up
        14,  // lip_lo
        50,  // cheek_r
        280  // cheek_l
    )
    private const val F_FOREHEAD = 10
    private const val F_NOSE = 1
    private const val F_CHIN = 152
    private const val F_EYE_OUT_R = 33
    private const val F_EYE_OUT_L = 263

    private fun px(p: Pt3, w: Int, h: Int): FloatArray = floatArrayOf(p.x * w, p.y * h)

    private fun dist2(a: FloatArray, b: FloatArray): Float {
        val dx = a[0] - b[0]
        val dy = a[1] - b[1]
        return sqrt(dx * dx + dy * dy)
    }

    fun handBlock(pts: List<Pt3>, wristRelX: Float, wristRelY: Float): FloatArray {
        val out = FloatArray(PER_HAND)
        val p0 = pts[0]
        val rx9 = pts[9].x - p0.x
        val ry9 = pts[9].y - p0.y
        val scale = sqrt(rx9 * rx9 + ry9 * ry9) + 1e-6f
        var o = 0
        for (i in 0 until LM) {
            val p = pts[i]
            out[o++] = (p.x - p0.x) / scale
            out[o++] = (p.y - p0.y) / scale
            out[o++] = (p.z - p0.z) / scale
        }
        out[o++] = wristRelX
        out[o++] = wristRelY
        out[o] = 1.0f
        return out
    }

    fun frameVector(
        pose: List<Pt3>?,
        face: List<Pt3>?,
        hands: List<List<Pt3>>,
        width: Int,
        height: Int,
        raiseLevel: Float = 1.35f
    ): FrameResult {
        val vec = FloatArray(FEAT)
        val body = pose != null && pose.size > P_HIP_R
        val haveFace = face != null && face.size > 291

        var shL = FloatArray(2)
        var shR = FloatArray(2)
        var neck = FloatArray(2)
        var scale = 1.0f
        var lean = FloatArray(2)
        var chest = FloatArray(2)
        var wrL = FloatArray(2)
        var wrR = FloatArray(2)

        if (body) {
            shL = px(pose!![P_SH_L], width, height)
            shR = px(pose[P_SH_R], width, height)
            val hipL = px(pose[P_HIP_L], width, height)
            val hipR = px(pose[P_HIP_R], width, height)
            val hipM = floatArrayOf((hipL[0] + hipR[0]) / 2f, (hipL[1] + hipR[1]) / 2f)
            neck = floatArrayOf((shL[0] + shR[0]) / 2f, (shL[1] + shR[1]) / 2f)
            scale = max(dist2(shL, shR), 1.0f)
            val tx = hipM[0] - neck[0]
            val ty = hipM[1] - neck[1]
            val tn = sqrt(tx * tx + ty * ty) + 1e-6f
            lean = floatArrayOf(tx / tn, ty / tn)
            chest = floatArrayOf(neck[0] + 0.5f * tx, neck[1] + 0.5f * ty)
            wrL = px(pose[P_WR_L], width, height)
            wrR = px(pose[P_WR_R], width, height)
        }

        fun rel(p: FloatArray?): FloatArray {
            if (!body || p == null) return floatArrayOf(0f, 0f)
            return floatArrayOf((p[0] - neck[0]) / scale, (p[1] - neck[1]) / scale)
        }

        fun facePt(idx: Int): FloatArray? = if (haveFace) px(face!![idx], width, height) else null

        // Assign detected hands to slot 0 (subject's left) / slot 1 (right) by nearest pose wrist
        val slots = arrayOfNulls<Pair<List<Pt3>, FloatArray>>(NUM_HANDS)
        for (hl in hands) {
            if (hl.size < LM) continue
            val wpx = floatArrayOf(hl[0].x * width, hl[0].y * height)
            var s = if (body) {
                if (dist2(wpx, wrL) <= dist2(wpx, wrR)) 0 else 1
            } else {
                if (slots[0] == null) 0 else 1
            }
            if (slots[s] != null) s = 1 - s
            if (slots[s] != null) continue
            slots[s] = Pair(hl, wpx)
        }
        val anyHand = slots[0] != null || slots[1] != null

        val wristPx = arrayOfNulls<FloatArray>(NUM_HANDS)
        for (s in 0 until NUM_HANDS) {
            val pair = slots[s] ?: continue
            wristPx[s] = pair.second
            val wRel = rel(pair.second)
            val blk = handBlock(pair.first, wRel[0], wRel[1])
            blk.copyInto(vec, s * PER_HAND)
        }

        // Contact distances (10)
        var o = HAND_FEAT
        if (body) {
            val fFore = facePt(F_FOREHEAD)
            val fNose = facePt(F_NOSE)
            val fChin = facePt(F_CHIN)
            for (s in 0 until NUM_HANDS) {
                val opp = if (s == 0) shR else shL
                val targets = arrayOf(fFore, fNose, fChin, chest, opp)
                val wp = wristPx[s]
                for (k in 0 until CONTACT_PER_HAND) {
                    val t = targets[k]
                    if (wp != null && t != null) {
                        vec[o + s * CONTACT_PER_HAND + k] = dist2(wp, t) / scale
                    }
                }
            }
        }
        o += CONTACT

        // Upper body (10)
        if (body) {
            val ups = arrayOf(shL, shR, px(pose!![P_EL_L], width, height), px(pose[P_EL_R], width, height))
            for (k in 0 until 4) {
                val r = rel(ups[k])
                vec[o + 2 * k] = r[0]
                vec[o + 2 * k + 1] = r[1]
            }
            val rHead = rel(facePt(F_FOREHEAD))
            vec[o + 8] = rHead[0]
            vec[o + 9] = rHead[1]
        }
        o += UPPER

        // Face touch points (26)
        if (body && haveFace) {
            for (k in FACE_INDICES.indices) {
                val r = rel(facePt(FACE_INDICES[k]))
                vec[o + 2 * k] = r[0]
                vec[o + 2 * k + 1] = r[1]
            }
        }
        o += FACE

        // Head roll (1)
        if (haveFace) {
            val el = facePt(F_EYE_OUT_L)!!
            val er = facePt(F_EYE_OUT_R)!!
            vec[o] = atan2((el[1] - er[1]).toDouble(), (el[0] - er[0]).toDouble()).toFloat()
        }
        o += HEAD

        // Torso lean (2)
        if (body) {
            vec[o] = lean[0]
            vec[o + 1] = lean[1]
        }
        o += TORSO

        vec[o++] = if (body) 1.0f else 0.0f
        vec[o] = if (haveFace) 1.0f else 0.0f

        // Compute raised-hand status + overlay points (matches _describe_res in vsl_features.py)
        val aspect = width.toFloat() / height.toFloat()
        var anyRaised = false
        for (s in 0 until NUM_HANDS) {
            val hl = slots[s]?.first ?: continue
            val isRaised = if (!body) {
                true
            } else {
                val neckY = (pose!![P_SH_L].y + pose[P_SH_R].y) / 2f
                val sw = max(
                    hypot(((pose[P_SH_L].x - pose[P_SH_R].x) * aspect).toDouble(), (pose[P_SH_L].y - pose[P_SH_R].y).toDouble()).toFloat(),
                    1e-3f
                )
                (hl[0].y - neckY) / sw < raiseLevel
            }
            if (isRaised) anyRaised = true
        }

        val poseMap = if (body) {
            mapOf(
                "sh_l" to pose!![P_SH_L], "sh_r" to pose[P_SH_R],
                "el_l" to pose[P_EL_L], "el_r" to pose[P_EL_R],
                "wr_l" to pose[P_WR_L], "wr_r" to pose[P_WR_R]
            )
        } else null

        return FrameResult(
            vector = vec,
            anyHand = anyHand,
            anyRaised = anyRaised,
            leftHand2d = slots[0]?.first?.map { Pair(it.x, it.y) },
            rightHand2d = slots[1]?.first?.map { Pair(it.x, it.y) },
            posePoints = poseMap
        )
    }

    fun fillHandGaps(seq: Array<FloatArray>, maxGap: Int = 8): Array<FloatArray> {
        val out = Array(seq.size) { i -> seq[i].copyOf() }
        if (maxGap <= 0 || out.isEmpty()) return out
        for (s in 0 until NUM_HANDS) {
            val flagCol = s * PER_HAND + PER_HAND - 1
            val present = ArrayList<Int>(out.size)
            for (t in out.indices) {
                if (out[t][flagCol] > 0.5f) present.add(t)
            }
            if (present.size < 2) continue
            val hStart = s * PER_HAND
            val cStart = HAND_FEAT + s * CONTACT_PER_HAND
            for (p in 0 until present.size - 1) {
                val a = present[p]
                val b = present[p + 1]
                val gap = b - a - 1
                if (gap in 1..maxGap) {
                    for (k in 1..gap) {
                        val w = k.toFloat() / (gap + 1).toFloat()
                        val iw = 1.0f - w
                        val row = out[a + k]
                        val rowA = out[a]
                        val rowB = out[b]
                        for (c in hStart until hStart + PER_HAND) {
                            row[c] = iw * rowA[c] + w * rowB[c]
                        }
                        for (c in cStart until cStart + CONTACT_PER_HAND) {
                            row[c] = iw * rowA[c] + w * rowB[c]
                        }
                    }
                }
            }
        }
        return out
    }

    fun sampleIndices(nFrames: Int, seqLen: Int = SEQ_LEN): IntArray {
        val out = IntArray(seqLen)
        if (nFrames <= 1) return out
        val step = (nFrames - 1).toDouble() / (seqLen - 1).toDouble()
        for (i in 0 until seqLen) {
            out[i] = (i * step).roundToInt().coerceIn(0, nFrames - 1)
        }
        return out
    }

    /** Temporal TTA crops matching translate_video.py (1 or 5 windows). */
    fun ttaCropRanges(n: Int, tta: Int = 5): List<Pair<Int, Int>> {
        val fracs = mutableListOf(0.0f to 1.0f)
        if (tta >= 3 && n >= 12) {
            fracs += 0.06f to 1.0f
            fracs += 0.0f to 0.94f
        }
        if (tta >= 5 && n >= 16) {
            fracs += 0.05f to 0.95f
            fracs += 0.10f to 0.90f
        }
        return fracs.take(tta).map { (loF, hiF) ->
            val lo = (loF * (n - 1)).roundToInt().coerceIn(0, n - 1)
            val hi = max(lo + 1, (hiF * (n - 1)).roundToInt()).coerceIn(lo, n - 1)
            lo to hi
        }
    }

    /** Wrist-velocity-valley multi-sign segmentation matching translate_video.py. */
    fun segmentVideo(
        raised: BooleanArray,
        feats: Array<FloatArray>,
        fps: Float,
        minSec: Float = 0.5f,
        gapSec: Float = 0.4f,
        maxSec: Float = 4.5f
    ): List<Pair<Int, Int>> {
        val n = raised.size
        if (n == 0) return emptyList()
        val r = raised.copyOf()
        val gap = max(1, (gapSec * fps).roundToInt())
        var i = 0
        while (i < n) {
            if (r[i]) {
                var j = i
                while (j < n && r[j]) j++
                var k = j
                while (k < n && !r[k] && (k - j) <= gap) k++
                if (k < n && r[k] && (k - j) <= gap) {
                    for (m in j until k) r[m] = true
                }
                i = j
            } else i++
        }

        val minF = max(6, (minSec * fps).roundToInt())
        val maxF = max(minF + 1, (maxSec * fps).roundToInt())
        val speed = wristSpeed(feats)
        val segs = mutableListOf<Pair<Int, Int>>()
        i = 0
        while (i < n) {
            if (r[i]) {
                var j = i
                while (j < n && r[j]) j++
                if (j - i >= minF) {
                    if (j - i <= maxF) {
                        segs += i to (j - 1)
                    } else {
                        var s = i
                        while (s + minF <= j) {
                            if (j - s <= maxF) {
                                segs += s to (j - 1)
                                break
                            }
                            val lo = s + max(minF, (1.0f * fps).roundToInt())
                            val hi = min(j - minF, s + maxF)
                            val cut = if (hi > lo) {
                                var bestIdx = lo
                                var bestVal = speed[lo]
                                for (idx in lo until hi) {
                                    if (speed[idx] < bestVal) {
                                        bestVal = speed[idx]
                                        bestIdx = idx
                                    }
                                }
                                bestIdx
                            } else min(s + maxF / 2, hi)
                            segs += s to cut
                            s = cut + 1
                        }
                    }
                }
                i = j
            } else i++
        }
        return segs
    }

    private fun wristSpeed(feats: Array<FloatArray>): FloatArray {
        val n = feats.size
        val sp = FloatArray(n)
        for (t in 1 until n) {
            var total = 0f
            for (s in 0 until NUM_HANDS) {
                val col = s * PER_HAND + 63
                val flag = col + 2
                if (feats[t][flag] > 0.5f && feats[t - 1][flag] > 0.5f) {
                    val dx = feats[t][col] - feats[t - 1][col]
                    val dy = feats[t][col + 1] - feats[t - 1][col + 1]
                    total += sqrt(dx * dx + dy * dy)
                }
            }
            sp[t] = total
        }
        // 5-frame moving average
        val smooth = FloatArray(n)
        for (t in 0 until n) {
            var sum = 0f
            for (d in -2..2) {
                val idx = t + d
                if (idx in 0 until n) sum += sp[idx]
            }
            smooth[t] = sum / 5f
        }
        return smooth
    }
}
