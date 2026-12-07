package com.vsltranslator.app.core

import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class VslFeaturesParityTest {

    data class FrameCase(
        val id: Int,
        val width: Int,
        val height: Int,
        val pose: List<List<Float>>?,
        val face: List<List<Float>>?,
        val hands: List<List<List<Float>>>,
        val expected_vec: List<Float>,
        val expected_any_hand: Boolean,
        val expected_any_raised_135: Boolean
    )

    data class SeqCase(
        val test_idx: Int,
        val true_word: String,
        val fill_gaps: Int,
        val raw_seq: List<List<Float>>,
        val filled_seq: List<List<Float>>,
        val expected_top1: String
    )

    @Test
    fun frameVectorMatchesPythonWithin1e4() {
        val stream = javaClass.classLoader!!.getResourceAsStream("golden_frame_vectors.json")!!
        val json = stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        val type = object : TypeToken<List<FrameCase>>() {}.type
        val cases: List<FrameCase> = Gson().fromJson(json, type)
        assertTrue("Expected >= 5 frame cases", cases.size >= 5)

        var maxDiff = 0f
        for (c in cases) {
            val pose = c.pose?.map { Pt3(it[0], it[1], 0f, it[2]) }
            val face = c.face?.map { Pt3(it[0], it[1], 0f, 1f) }
            val hands = c.hands.map { hl -> hl.map { Pt3(it[0], it[1], it[2], 1f) } }
            val res = VslFeatures.frameVector(pose, face, hands, c.width, c.height, raiseLevel = 1.35f)
            assertEquals("anyHand mismatch on case ${c.id}", c.expected_any_hand, res.anyHand)
            assertEquals("anyRaised mismatch on case ${c.id}", c.expected_any_raised_135, res.anyRaised)
            for (i in 0 until VslFeatures.FEAT) {
                val d = abs(res.vector[i] - c.expected_vec[i])
                if (d > maxDiff) maxDiff = d
                assertTrue("Feature[$i] diff $d > 1e-4 on case ${c.id}", d < 1e-4f)
            }
        }
        println("PARITY_FRAME_OK | cases=${cases.size} | maxDiff=$maxDiff")
    }

    @Test
    fun fillHandGapsMatchesPythonWithin1e4() {
        val stream = javaClass.classLoader!!.getResourceAsStream("golden_sequences.json")!!
        val json = stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        val type = object : TypeToken<List<SeqCase>>() {}.type
        val cases: List<SeqCase> = Gson().fromJson(json, type)
        assertEquals(10, cases.size)

        var maxDiff = 0f
        for (c in cases) {
            val raw = Array(c.raw_seq.size) { t -> c.raw_seq[t].toFloatArray() }
            val got = VslFeatures.fillHandGaps(raw, c.fill_gaps)
            for (t in got.indices) {
                for (f in 0 until VslFeatures.FEAT) {
                    val d = abs(got[t][f] - c.filled_seq[t][f])
                    if (d > maxDiff) maxDiff = d
                    assertTrue("GapFill[$t][$f] diff $d > 1e-4 on ${c.true_word}", d < 1e-4f)
                }
            }
        }
        println("PARITY_GAPFILL_OK | cases=${cases.size} | maxDiff=$maxDiff")
    }

    @Test
    fun ruleTranslatorFormatsVietnameseCleanly() {
        val items = listOf(
            GlossItem("Cái áo", 0.95f),
            GlossItem("Màu trắng", 0.92f),
            GlossItem("Đẹp (vật)", 0.91f),
            GlossItem("Đẹp (vật)", 0.88f)
        )
        assertEquals("Cái áo màu trắng đẹp.", RuleTranslator.ruleBasedVi(items))
    }
}
