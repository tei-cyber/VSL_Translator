package com.vsltranslator.app.core

import com.google.gson.Gson
import com.google.gson.JsonObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

data class GlossItem(
    val word: String,
    val conf: Float,
    val top3: List<Pair<String, Float>> = emptyList()
)

data class TranslationResult(
    val sentence: String,
    val backend: String,
    val latencyMs: Long,
    val fallback: Boolean = false
)

/**
 * Offline rule-based Stage 2 formatter (0 MB RAM, default on mobile) + optional LAN Ollama hook.
 */
object RuleTranslator {
    private val TAG_RE = Regex("\\s*\\([^)]*\\)")
    private val PROPER_NOUNS = listOf(
        "Việt Nam", "Hàn Quốc", "Nhật Bản", "Trung Quốc", "Thái Lan", "Mỹ", "Tết Âm lịch",
        "Ngày Nhà giáo Việt Nam", "Ngày Quốc tế Lao động", "Ngày Quốc tế Phụ nữ", "Ngày Quốc tế Thiếu nhi"
    )

    fun cleanGloss(word: String): String = TAG_RE.replace(word, "").trim()

    fun ruleBasedVi(items: List<GlossItem>): String {
        val words = mutableListOf<String>()
        for (it in items) {
            val w = cleanGloss(it.word)
            if (w.isEmpty() || w == "no_sign") continue
            if (words.isEmpty() || !words.last().equals(w, ignoreCase = true)) {
                words.add(w)
            }
        }
        if (words.isEmpty()) return ""
        var sent = words.mapIndexed { i, w -> if (i == 0) w else w.lowercase() }.joinToString(" ")
        for (prop in PROPER_NOUNS) {
            sent = Regex(Regex.escape(prop), RegexOption.IGNORE_CASE).replace(sent, prop)
        }
        sent = sent.replaceFirstChar { it.uppercase() }
        if (sent.last() !in listOf('.', '?', '!')) sent += "."
        return sent
    }

    /**
     * Translates using offline rule-based formatter when ollamaUrl is blank,
     * or sends a 3-shot request to a LAN Ollama server (e.g. http://192.168.1.10:11434) with automatic fallback.
     */
    fun translate(
        items: List<GlossItem>,
        ollamaUrl: String = "",
        model: String = "qwen2.5:3b",
        lang: String = "vi"
    ): TranslationResult {
        val cleaned = items.filter { cleanGloss(it.word).let { c -> c.isNotEmpty() && c != "no_sign" } }
        if (cleaned.isEmpty()) return TranslationResult("", "none", 0)
        val url = ollamaUrl.trim().trimEnd('/')
        if (url.isEmpty() || (lang == "vi" && cleaned.size == 1 && cleaned[0].conf >= 0.85f)) {
            return TranslationResult(ruleBasedVi(cleaned), "offline", 0)
        }

        val t0 = System.currentTimeMillis()
        try {
            val parts = cleaned.map { it ->
                val w1 = cleanGloss(it.word)
                if (it.conf < 0.85f && it.top3.size > 1) {
                    val alts = it.top3.map { (w, p) -> cleanGloss(w) to p }
                        .filter { (w, p) -> w.isNotEmpty() && w != "no_sign" && (w == w1 || p >= 0.12f) }
                        .map { it.first }.distinct().take(3)
                    if (alts.size > 1) "[${alts.joinToString(" / ")}]" else w1
                } else w1
            }
            val sysPrompt = if (lang == "en") {
                "Translate Vietnamese Sign Language (VSL) glosses into ONE natural English sentence. Pick 1 word from [A / B] by context. No notes."
            } else {
                "Dịch chuỗi ký hiệu VSL sang DUY NHẤT 1 câu tiếng Việt tự nhiên có dấu câu. Chọn 1 từ trong [A / B] hợp ngữ cảnh. Không giải thích."
            }
            val userPrompt = (if (lang == "en") "VSL glosses: " else "Chuỗi ký hiệu: ") + parts.joinToString(" | ")

            val body = Gson().toJson(
                mapOf(
                    "model" to model,
                    "stream" to false,
                    "options" to mapOf("temperature" to 0.1, "num_predict" to 96),
                    "messages" to listOf(
                        mapOf("role" to "system", "content" to sysPrompt),
                        mapOf("role" to "user", "content" to userPrompt)
                    )
                )
            )
            val conn = (URL("$url/api/chat").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 4000
                readTimeout = 10000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(body) }
            if (conn.responseCode in 200..299) {
                val respText = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
                val obj = Gson().fromJson(respText, JsonObject::class.java)
                val text = obj.getAsJsonObject("message")?.get("content")?.asString
                    ?.trim()?.lineSequence()?.firstOrNull()?.trim()?.trim('"', '\'', ' ')
                if (!text.isNullOrEmpty()) {
                    return TranslationResult(cleanGloss(text), model, System.currentTimeMillis() - t0)
                }
            }
        } catch (_: Exception) {
        }
        return TranslationResult(ruleBasedVi(cleaned), "offline", System.currentTimeMillis() - t0, fallback = true)
    }
}
