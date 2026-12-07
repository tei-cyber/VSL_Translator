package com.vsltranslator.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import com.vsltranslator.app.core.Pt3

private val POSE_EDGES = listOf(
    11 to 12, 11 to 13, 13 to 15, 12 to 14, 14 to 16, 11 to 23, 12 to 24
)

private val HAND_EDGES = listOf(
    0 to 1, 1 to 2, 2 to 3, 3 to 4,
    0 to 5, 5 to 6, 6 to 7, 7 to 8,
    5 to 9, 9 to 10, 10 to 11, 11 to 12,
    9 to 13, 13 to 14, 14 to 15, 15 to 16,
    13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
)

@Composable
fun SkeletonOverlay(
    posePts: List<Pt3>?,
    hands: List<List<Pt3>>,
    isFrontCamera: Boolean,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        fun pt(p: Pt3): Offset {
            val nx = if (isFrontCamera) 1f - p.x else p.x
            return Offset(nx * w, p.y * h)
        }

        if (posePts != null && posePts.size >= 25) {
            val poseColor = Color(0xFF1F3A5F).copy(alpha = 0.85f)
            for ((a, b) in POSE_EDGES) {
                val pa = posePts[a]
                val pb = posePts[b]
                if (pa.vis > 0.35f && pb.vis > 0.35f) {
                    drawLine(poseColor, pt(pa), pt(pb), strokeWidth = 4f, cap = StrokeCap.Round)
                }
            }
            for (idx in listOf(11, 12, 13, 14, 15, 16)) {
                val p = posePts[idx]
                if (p.vis > 0.35f) {
                    drawCircle(Color.White, radius = 6f, center = pt(p))
                    drawCircle(poseColor, radius = 4f, center = pt(p))
                }
            }
        }

        val handColors = listOf(Color(0xFF2563EB), Color(0xFF0D9488))
        hands.forEachIndexed { hIdx, lm ->
            if (lm.size >= 21) {
                val c = handColors[hIdx % handColors.size]
                for ((a, b) in HAND_EDGES) {
                    drawLine(c, pt(lm[a]), pt(lm[b]), strokeWidth = 3.5f, cap = StrokeCap.Round)
                }
                for (p in lm) {
                    drawCircle(Color.White, radius = 4.5f, center = pt(p))
                    drawCircle(c, radius = 3f, center = pt(p))
                }
            }
        }
    }
}
