package com.vsltranslator.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Size
import android.widget.MediaController
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.VolumeOff
import androidx.compose.material.icons.filled.VolumeUp
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.vsltranslator.app.core.GlossItem
import com.vsltranslator.app.core.RuleTranslator
import com.vsltranslator.app.core.TranslationResult
import com.vsltranslator.app.core.VslFeatures
import com.vsltranslator.app.ui.SkeletonOverlay
import com.vsltranslator.app.ui.VslColors
import com.vsltranslator.app.ui.VslTheme
import com.vsltranslator.app.vision.LiveSignRecognizer
import com.vsltranslator.app.vision.LiveTelemetry
import com.vsltranslator.app.vision.MediaPipeExtractor
import com.vsltranslator.app.vision.VideoAnnotator
import com.vsltranslator.app.vision.VideoTranslationOutput
import com.vsltranslator.app.vision.VideoTranslator
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        tts = TextToSpeech(this) { status ->
            ttsReady = (status == TextToSpeech.SUCCESS)
        }
        setContent {
            VslTheme {
                VslAppScreen(onSpeak = { text, lang -> speakText(text, lang) })
            }
        }
    }

    private fun speakText(text: String, lang: String) {
        if (!ttsReady || text.isBlank()) return
        val locale = if (lang == "en") Locale.US else Locale("vi", "VN")
        tts?.language = locale
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "vsl_tts")
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        super.onDestroy()
    }
}

@Composable
private fun VslAppScreen(onSpeak: (String, String) -> Unit) {
    var uiLang by remember { mutableStateOf("vi") } // "vi" or "en"
    var outputLang by remember { mutableStateOf("vi") }
    var ttsEnabled by remember { mutableStateOf(false) }
    var ollamaUrl by remember { mutableStateOf("") }
    var liveUseEnsemble by remember { mutableStateOf(false) }
    var handUseGpu by remember { mutableStateOf(true) }
    var showSettings by remember { mutableStateOf(false) }
    var selectedTab by remember { mutableIntStateOf(0) } // 0 = Live, 1 = Video

    val isVi = uiLang == "vi"

    Scaffold(
        containerColor = VslColors.Bg,
        topBar = {
            Surface(
                color = VslColors.Card,
                shadowElevation = 0.dp,
                border = BorderStroke(1.dp, VslColors.Border)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .statusBarsPadding()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column {
                        Text(
                            text = "VSL Translator",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = VslColors.Ink
                        )
                        Text(
                            text = if (isVi) "400 từ VSL • Ngoại tuyến trên thiết bị" else "400 VSL words • On-device offline",
                            fontSize = 11.sp,
                            color = VslColors.Muted
                        )
                    }
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        // VI | EN toggle
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            border = BorderStroke(1.dp, VslColors.Border),
                            color = VslColors.Bg
                        ) {
                            Row {
                                listOf("vi" to "VI", "en" to "EN").forEach { (code, label) ->
                                    val active = uiLang == code
                                    Box(
                                        modifier = Modifier
                                            .background(if (active) VslColors.Navy else Color.Transparent)
                                            .clickable { uiLang = code }
                                            .padding(horizontal = 10.dp, vertical = 6.dp)
                                    ) {
                                        Text(
                                            text = label,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.Medium,
                                            color = if (active) Color.White else VslColors.Muted
                                        )
                                    }
                                }
                            }
                        }
                        IconButton(
                            onClick = { ttsEnabled = !ttsEnabled },
                            modifier = Modifier.size(34.dp)
                        ) {
                            Icon(
                                imageVector = if (ttsEnabled) Icons.Default.VolumeUp else Icons.Default.VolumeOff,
                                contentDescription = "TTS",
                                tint = if (ttsEnabled) VslColors.Navy else VslColors.Muted,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                        IconButton(
                            onClick = { showSettings = true },
                            modifier = Modifier.size(34.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.Settings,
                                contentDescription = "Settings",
                                tint = VslColors.Ink,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                    }
                }
            }
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            TabRow(
                selectedTabIndex = selectedTab,
                containerColor = VslColors.Card,
                contentColor = VslColors.Navy
            ) {
                Tab(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    text = { Text(if (isVi) "Camera" else "Live Camera", fontWeight = FontWeight.Medium, maxLines = 1) }
                )
                Tab(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    text = { Text(if (isVi) "Dịch video" else "Video", fontWeight = FontWeight.Medium, maxLines = 1) }
                )
            }

            when (selectedTab) {
                0 -> LiveCameraTab(
                    isVi = isVi,
                    outputLang = outputLang,
                    ollamaUrl = ollamaUrl,
                    useEnsemble = liveUseEnsemble,
                    handUseGpu = handUseGpu,
                    ttsEnabled = ttsEnabled,
                    onSpeak = onSpeak
                )
                else -> VideoTranslationTab(
                    isVi = isVi,
                    outputLang = outputLang,
                    ollamaUrl = ollamaUrl,
                    ttsEnabled = ttsEnabled,
                    onSpeak = onSpeak
                )
            }
        }
    }

    if (showSettings) {
        SettingsDialog(
            isVi = isVi,
            ollamaUrl = ollamaUrl,
            outputLang = outputLang,
            liveUseEnsemble = liveUseEnsemble,
            handUseGpu = handUseGpu,
            onDismiss = { showSettings = false },
            onSave = { url, lang, ens, hGpu ->
                ollamaUrl = url
                outputLang = lang
                liveUseEnsemble = ens
                handUseGpu = hGpu
                showSettings = false
            }
        )
    }
}

@Composable
private fun LiveCameraTab(
    isVi: Boolean,
    outputLang: String,
    ollamaUrl: String,
    useEnsemble: Boolean,
    handUseGpu: Boolean,
    ttsEnabled: Boolean,
    onSpeak: (String, String) -> Unit
) {
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var hasCamPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasCamPerm = granted
    }

    var isRunning by remember { mutableStateOf(false) }
    var isFrontCamera by remember { mutableStateOf(true) }
    var showStats by remember { mutableStateOf(false) }
    var confThreshold by remember { mutableFloatStateOf(0.70f) }

    var telemetry by remember { mutableStateOf(LiveTelemetry()) }
    var glosses by remember { mutableStateOf<List<GlossItem>>(emptyList()) }
    val latestGlosses by rememberUpdatedState(glosses)
    var selectedGlossIdx by remember { mutableStateOf<Int?>(null) }
    var translation by remember { mutableStateOf<TranslationResult?>(null) }
    var isTranslating by remember { mutableStateOf(false) }

    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }
    val reusableSquareBmp = remember { Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888) }
    var recognizer by remember { mutableStateOf<LiveSignRecognizer?>(null) }

    fun triggerTranslate(currentGlosses: List<GlossItem>) {
        if (currentGlosses.isEmpty() || isTranslating) return
        isTranslating = true
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                RuleTranslator.translate(currentGlosses, ollamaUrl = ollamaUrl, lang = outputLang)
            }
            translation = res
            isTranslating = false
            if (ttsEnabled && res.sentence.isNotBlank()) {
                onSpeak(res.sentence, outputLang)
            }
        }
    }

    // Lifecycle cleanup
    DisposableEffect(Unit) {
        onDispose {
            recognizer?.close()
            analyzerExecutor.shutdown()
        }
    }

    // Recreate recognizer when running state, ensemble mode, or hand delegate changes
    LaunchedEffect(isRunning, useEnsemble, handUseGpu) {
        if (isRunning) {
            withContext(Dispatchers.IO) {
                recognizer?.close()
                recognizer = LiveSignRecognizer(context, useEnsemble = useEnsemble, handUseGpu = handUseGpu).apply {
                    confidenceThreshold = confThreshold
                }
            }
        } else {
            withContext(Dispatchers.IO) {
                recognizer?.close()
                recognizer = null
            }
            telemetry = LiveTelemetry()
        }
    }

    LaunchedEffect(confThreshold) {
        recognizer?.confidenceThreshold = confThreshold
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1:1 Square Camera Card
        Surface(
            shape = RoundedCornerShape(12.dp),
            color = Color.Black,
            border = BorderStroke(1.dp, VslColors.Border),
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(1f)
        ) {
            Box(modifier = Modifier.fillMaxSize()) {
                if (!hasCamPerm) {
                    Column(
                        modifier = Modifier.align(Alignment.Center).padding(20.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Text(
                            text = if (isVi) "Cần quyền Camera để nhận dạng ký hiệu" else "Camera permission required",
                            color = Color.White,
                            fontSize = 14.sp
                        )
                        Button(
                            onClick = { permLauncher.launch(Manifest.permission.CAMERA) },
                            colors = ButtonDefaults.buttonColors(containerColor = VslColors.Navy)
                        ) {
                            Text(if (isVi) "Cấp quyền Camera" else "Grant Camera")
                        }
                    }
                } else if (isRunning) {
                    val previewView = remember {
                        PreviewView(context).apply {
                            scaleType = PreviewView.ScaleType.FILL_CENTER
                        }
                    }
                    DisposableEffect(isFrontCamera, isRunning) {
                        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
                        val listener = Runnable {
                            val provider = cameraProviderFuture.get()
                            val preview = Preview.Builder().build().also {
                                it.setSurfaceProvider(previewView.surfaceProvider)
                            }
                            val resSelector = ResolutionSelector.Builder()
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        Size(320, 240),
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                    )
                                )
                                .build()
                            val analysis = ImageAnalysis.Builder()
                                .setResolutionSelector(resSelector)
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                                .build()

                            analysis.setAnalyzer(analyzerExecutor) { imageProxy ->
                                try {
                                    val rec = recognizer
                                    if (rec != null) {
                                        val rot = imageProxy.imageInfo.rotationDegrees
                                        val rawBmp = imageProxy.toBitmap()
                                        MediaPipeExtractor.toUprightSquareInto(rawBmp, rot, reusableSquareBmp)
                                        rawBmp.recycle()
                                        val out = rec.processFrame(
                                            squareRgb = reusableSquareBmp,
                                            onCommit = { item ->
                                                scope.launch(Dispatchers.Main) {
                                                    val updated = latestGlosses + item
                                                    glosses = updated
                                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                                    // Instant word-by-word offline sentence preview (< 1 ms)
                                                    val preview = RuleTranslator.ruleBasedVi(updated)
                                                    if (preview.isNotBlank()) {
                                                        translation = TranslationResult(preview, "offline", 0L)
                                                    }
                                                }
                                            },
                                            onAutoTranslate = {
                                                scope.launch(Dispatchers.Main) {
                                                    triggerTranslate(latestGlosses)
                                                }
                                            }
                                        )
                                        scope.launch(Dispatchers.Main) {
                                            telemetry = out
                                        }
                                    }
                                } finally {
                                    imageProxy.close()
                                }
                            }

                            val selector = if (isFrontCamera) {
                                CameraSelector.DEFAULT_FRONT_CAMERA
                            } else {
                                CameraSelector.DEFAULT_BACK_CAMERA
                            }
                            try {
                                provider.unbindAll()
                                provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
                            } catch (_: Exception) {
                            }
                        }
                        cameraProviderFuture.addListener(listener, ContextCompat.getMainExecutor(context))
                        onDispose {
                            try {
                                cameraProviderFuture.get().unbindAll()
                            } catch (_: Exception) {
                            }
                        }
                    }

                    AndroidView(
                        factory = { previewView },
                        modifier = Modifier.fillMaxSize()
                    )
                    SkeletonOverlay(
                        posePts = telemetry.posePts,
                        hands = telemetry.hands,
                        isFrontCamera = isFrontCamera,
                        modifier = Modifier.fillMaxSize()
                    )
                } else {
                    Text(
                        text = if (isVi) "Nhấn Bắt đầu để mở camera" else "Tap Start to open camera",
                        color = Color(0xFFCCCCCC),
                        fontSize = 14.sp,
                        modifier = Modifier.align(Alignment.Center)
                    )
                }

                // Top-left status pill
                val statusText = when {
                    !isRunning -> if (isVi) "Đã dừng" else "Stopped"
                    telemetry.anyRaised && telemetry.isStill -> if (isVi) "Tay đứng yên (di chuyển để ký hiệu)" else "Hand still (move to sign)"
                    telemetry.anyRaised -> if (isVi) "Đang ký hiệu (${telemetry.bufFill}/${LiveSignRecognizer.LIVE_WINDOW})" else "Signing (${telemetry.bufFill}/${LiveSignRecognizer.LIVE_WINDOW})"
                    else -> if (isVi) "Tay đang nghỉ" else "Hands at rest"
                }
                val statusBg = when {
                    !isRunning -> Color.Black.copy(alpha = 0.65f)
                    telemetry.anyRaised && telemetry.isStill -> Color(0xFFB45309).copy(alpha = 0.85f)
                    telemetry.anyRaised -> VslColors.Ok.copy(alpha = 0.85f)
                    else -> Color(0xFF374151).copy(alpha = 0.80f)
                }
                Box(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(10.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(statusBg)
                        .padding(horizontal = 10.dp, vertical = 5.dp)
                ) {
                    Text(statusText, color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                }

                // Top-right Flip Camera + Stats buttons
                Row(
                    modifier = Modifier.align(Alignment.TopEnd).padding(10.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = Color.Black.copy(alpha = 0.65f),
                        modifier = Modifier.clickable { showStats = !showStats }
                    ) {
                        Text(
                            text = if (showStats) (if (isVi) "Ẩn thông số" else "Hide Stats") else (if (isVi) "Thông số" else "Stats"),
                            color = Color.White,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp)
                        )
                    }
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = Color.Black.copy(alpha = 0.65f),
                        modifier = Modifier.clickable { isFrontCamera = !isFrontCamera }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 5.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(Icons.Default.Cameraswitch, contentDescription = "Switch", tint = Color.White, modifier = Modifier.size(16.dp))
                            Text(
                                text = if (isFrontCamera) (if (isVi) "Trước" else "Front") else (if (isVi) "Sau" else "Rear"),
                                color = Color.White,
                                fontSize = 11.sp
                            )
                        }
                    }
                }

                // Collapsible Stats HUD
                if (showStats && isRunning) {
                    Column(
                        modifier = Modifier
                            .align(Alignment.BottomStart)
                            .padding(10.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color.Black.copy(alpha = 0.72f))
                            .padding(horizontal = 10.dp, vertical = 6.dp)
                    ) {
                        Text(
                            text = String.format(
                                Locale.US,
                                "%.1f FPS | %s",
                                telemetry.fps,
                                telemetry.backend
                            ),
                            color = Color(0xFF93C5FD),
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace
                        )
                        Text(
                            text = String.format(
                                Locale.US,
                                "P:%.1f F:%.1f H:%.1f Cls:%.1f ms",
                                telemetry.poseMs,
                                telemetry.faceMs,
                                telemetry.handMs,
                                telemetry.clsMs
                            ),
                            color = Color.White,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                }

                // Bottom-right live prediction badge
                if (isRunning && telemetry.curWord.isNotEmpty() && telemetry.curWord != "no_sign") {
                    Box(
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(10.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(VslColors.Navy.copy(alpha = 0.9f))
                            .padding(horizontal = 10.dp, vertical = 6.dp)
                    ) {
                        Text(
                            text = "${RuleTranslator.cleanGloss(telemetry.curWord)} ${(telemetry.curConf * 100).roundToInt()}%",
                            color = Color.White,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }
        }

        // Controls Card
        AcademicCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    onClick = {
                        if (!hasCamPerm) {
                            permLauncher.launch(Manifest.permission.CAMERA)
                        } else {
                            isRunning = !isRunning
                        }
                    },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (isRunning) Color(0xFFB91C1C) else VslColors.Navy
                    ),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Text(
                        text = if (isRunning) (if (isVi) "Dừng" else "Stop") else (if (isVi) "Bắt đầu" else "Start"),
                        fontWeight = FontWeight.Medium
                    )
                }
                Column(modifier = Modifier.weight(1.4f)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(if (isVi) "Ngưỡng tin cậy" else "Confidence", fontSize = 12.sp, color = VslColors.Muted)
                        Text("${(confThreshold * 100).roundToInt()}%", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = VslColors.Ink)
                    }
                    Slider(
                        value = confThreshold,
                        onValueChange = { confThreshold = it },
                        valueRange = 0.40f..0.90f,
                        modifier = Modifier.height(28.dp)
                    )
                }
            }
        }

        // Gloss Buffer + Top-3 Fix Chips Card
        AcademicCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (isVi) "Bộ đệm ký hiệu (${glosses.size})" else "Gloss Buffer (${glosses.size})",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = VslColors.Ink
                )
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    SmallOutlineBtn(if (isVi) "Hoàn tác" else "Undo", enabled = glosses.isNotEmpty()) {
                        glosses = glosses.dropLast(1)
                        selectedGlossIdx = null
                    }
                    SmallOutlineBtn(if (isVi) "Xóa" else "Clear", enabled = glosses.isNotEmpty() || translation != null) {
                        glosses = emptyList()
                        translation = null
                        selectedGlossIdx = null
                        recognizer?.resetBuffer()
                    }
                    SmallPrimaryBtn(if (isVi) "Dịch ngay" else "Translate", enabled = glosses.isNotEmpty() && !isTranslating) {
                        triggerTranslate(glosses)
                    }
                }
            }

            Spacer(Modifier.height(8.dp))
            if (glosses.isEmpty()) {
                Text(
                    text = if (isVi) "Các từ nhận dạng được sẽ hiện ở đây. Chạm vào từ để đổi Top-3." else "Recognized words appear here. Tap a word to pick Top-3 alternatives.",
                    fontSize = 12.sp,
                    color = VslColors.Muted
                )
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    glosses.forEachIndexed { idx, item ->
                        val isSel = selectedGlossIdx == idx
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            color = if (isSel) VslColors.Navy else VslColors.NavySoft,
                            border = BorderStroke(1.dp, if (isSel) VslColors.Navy else VslColors.Border),
                            modifier = Modifier.clickable {
                                selectedGlossIdx = if (isSel) null else idx
                            }
                        ) {
                            Text(
                                text = "${RuleTranslator.cleanGloss(item.word)} ${(item.conf * 100).roundToInt()}%",
                                fontSize = 13.sp,
                                color = if (isSel) Color.White else VslColors.Navy,
                                fontWeight = FontWeight.Medium,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                            )
                        }
                    }
                }

                // Top-3 Replacement Row for selected gloss
                val selIdx = selectedGlossIdx
                if (selIdx != null && selIdx in glosses.indices) {
                    val top3 = glosses[selIdx].top3
                    if (top3.isNotEmpty()) {
                        Spacer(Modifier.height(8.dp))
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.horizontalScroll(rememberScrollState())
                        ) {
                            Text(
                                text = if (isVi) "Thay bằng:" else "Replace:",
                                fontSize = 11.sp,
                                color = VslColors.Muted
                            )
                            top3.forEach { (altW, altP) ->
                                Surface(
                                    shape = RoundedCornerShape(6.dp),
                                    color = VslColors.Bg,
                                    border = BorderStroke(1.dp, VslColors.Border),
                                    modifier = Modifier.clickable {
                                        val updated = glosses.toMutableList()
                                        updated[selIdx] = updated[selIdx].copy(word = altW, conf = altP)
                                        glosses = updated
                                        selectedGlossIdx = null
                                        triggerTranslate(updated)
                                    }
                                ) {
                                    Text(
                                        text = "${RuleTranslator.cleanGloss(altW)} ${(altP * 100).roundToInt()}%",
                                        fontSize = 12.sp,
                                        color = VslColors.Ink,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // Translated Sentence Card
        AcademicCard {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (isVi) "Câu dịch" else "Translated Sentence",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = VslColors.Ink
                )
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    translation?.let { tr ->
                        Surface(
                            shape = RoundedCornerShape(6.dp),
                            color = VslColors.Bg,
                            border = BorderStroke(1.dp, VslColors.Border)
                        ) {
                            Text(
                                text = if (tr.backend == "offline") (if (isVi) "Ngoại tuyến" else "Offline") else tr.backend,
                                fontSize = 11.sp,
                                color = VslColors.Muted,
                                modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp)
                            )
                        }
                        if (tr.sentence.isNotBlank()) {
                            IconButton(
                                onClick = { onSpeak(tr.sentence, outputLang) },
                                modifier = Modifier.size(28.dp)
                            ) {
                                Icon(Icons.Default.VolumeUp, contentDescription = "Speak", tint = VslColors.Navy, modifier = Modifier.size(18.dp))
                            }
                        }
                    }
                }
            }
            Spacer(Modifier.height(8.dp))
            Text(
                text = when {
                    isTranslating -> if (isVi) "Đang dịch..." else "Translating..."
                    translation?.sentence?.isNotBlank() == true -> translation!!.sentence
                    else -> if (isVi) "Chưa có câu dịch. Giơ tay ký hiệu hoặc nhấn Dịch ngay." else "No translation yet. Sign in front of camera or tap Translate."
                },
                fontSize = 18.sp,
                fontWeight = if (translation?.sentence?.isNotBlank() == true) FontWeight.Medium else FontWeight.Normal,
                color = if (translation?.sentence?.isNotBlank() == true) VslColors.Ink else VslColors.Muted,
                lineHeight = 25.sp
            )
        }
    }
}

@Composable
private fun VideoTranslationTab(
    isVi: Boolean,
    outputLang: String,
    ollamaUrl: String,
    ttsEnabled: Boolean,
    onSpeak: (String, String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var useEnsemble by remember { mutableStateOf(true) }
    var useMultiWindow by remember { mutableStateOf(true) }
    var isProcessing by remember { mutableStateOf(false) }
    var progress by remember { mutableFloatStateOf(0f) }
    var statusMsg by remember { mutableStateOf("") }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var output by remember { mutableStateOf<VideoTranslationOutput?>(null) }
    var savedPathMsg by remember { mutableStateOf<String?>(null) }
    var isSaving by remember { mutableStateOf(false) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        isProcessing = true
        errorMsg = null
        output = null
        savedPathMsg = null
        progress = 0.02f
        statusMsg = if (isVi) "Đang chuẩn bị..." else "Preparing..."

        scope.launch {
            try {
                val res = withContext(Dispatchers.IO) {
                    VideoTranslator.translateUri(
                        context = context,
                        uri = uri,
                        useEnsemble = useEnsemble,
                        tta = if (useMultiWindow) 5 else 1,
                        mode = "auto",
                        ollamaUrl = ollamaUrl,
                        lang = outputLang
                    ) { p, msg ->
                        scope.launch(Dispatchers.Main) {
                            progress = p
                            statusMsg = msg
                        }
                    }
                }
                output = res
                if (ttsEnabled && res.translation.sentence.isNotBlank()) {
                    onSpeak(res.translation.sentence, outputLang)
                }
            } catch (e: Exception) {
                errorMsg = e.message ?: "Video processing failed"
            } finally {
                isProcessing = false
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        AcademicCard {
            Text(
                text = if (isVi) "Dịch video từ thư viện" else "Translate Video from Gallery",
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                color = VslColors.Ink
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = if (isVi) "Hỗ trợ clip đơn hoặc video nhiều ký hiệu (tự động phân đoạn, 100% ngoại tuyến)." else "Supports single-word clips or multi-sign videos (auto-segmented, 100% offline).",
                fontSize = 12.sp,
                color = VslColors.Muted
            )
            Spacer(Modifier.height(12.dp))

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TogglePill(
                    label = if (useEnsemble) (if (isVi) "Mô hình: 3× Ensemble" else "Model: 3× Ensemble") else (if (isVi) "Mô hình: 1× Nhanh" else "Model: 1× Fast"),
                    active = useEnsemble,
                    onClick = { useEnsemble = !useEnsemble },
                    modifier = Modifier.weight(1f)
                )
                TogglePill(
                    label = if (useMultiWindow) (if (isVi) "Đa khung 5×" else "Multi-window 5×") else (if (isVi) "Toàn clip 1×" else "Full clip 1×"),
                    active = useMultiWindow,
                    onClick = { useMultiWindow = !useMultiWindow },
                    modifier = Modifier.weight(1f)
                )
            }

            Spacer(Modifier.height(12.dp))
            Button(
                onClick = {
                    picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                },
                enabled = !isProcessing,
                colors = ButtonDefaults.buttonColors(containerColor = VslColors.Navy),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(if (isVi) "Chọn video từ máy" else "Pick Video from Gallery")
            }

            if (isProcessing) {
                Spacer(Modifier.height(12.dp))
                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp)),
                    color = VslColors.Navy
                )
                Spacer(Modifier.height(4.dp))
                Text(statusMsg, fontSize = 12.sp, color = VslColors.Muted)
            }

            errorMsg?.let { err ->
                Spacer(Modifier.height(8.dp))
                Text(err, fontSize = 12.sp, color = Color(0xFFB91C1C))
            }
        }

        output?.let { res ->
            // Annotated Translated Video Player + Save to Gallery
            val vidPath = res.annotatedVideoPath
            if (vidPath != null && File(vidPath).exists()) {
                AcademicCard {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = if (isVi) "Video kết quả đã dịch" else "Translated Video Preview",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = VslColors.Ink
                        )
                        Button(
                            onClick = {
                                if (isSaving) return@Button
                                isSaving = true
                                scope.launch {
                                    try {
                                        val savedRel = withContext(Dispatchers.IO) {
                                            VideoAnnotator.saveMp4ToGallery(context, File(vidPath))
                                        }
                                        savedPathMsg = savedRel
                                        Toast.makeText(
                                            context,
                                            if (isVi) "Đã lưu vào $savedRel" else "Saved to $savedRel",
                                            Toast.LENGTH_LONG
                                        ).show()
                                    } catch (e: Exception) {
                                        Toast.makeText(context, "Save failed: ${e.message}", Toast.LENGTH_LONG).show()
                                    } finally {
                                        isSaving = false
                                    }
                                }
                            },
                            enabled = !isSaving,
                            colors = ButtonDefaults.buttonColors(containerColor = VslColors.Navy),
                            shape = RoundedCornerShape(8.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            modifier = Modifier.height(34.dp)
                        ) {
                            Text(
                                text = when {
                                    isSaving -> if (isVi) "Đang lưu..." else "Saving..."
                                    savedPathMsg != null -> if (isVi) "Đã lưu ✓" else "Saved ✓"
                                    else -> if (isVi) "Lưu video" else "Save Video"
                                },
                                fontSize = 12.sp
                            )
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(270.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color.Black)
                    ) {
                        AndroidView(
                            factory = { ctx ->
                                VideoView(ctx).apply {
                                    val mc = MediaController(ctx)
                                    mc.setAnchorView(this)
                                    setMediaController(mc)
                                    setVideoPath(vidPath)
                                    setOnPreparedListener { mp ->
                                        mp.isLooping = true
                                        start()
                                    }
                                }
                            },
                            update = { vv ->
                                if (vv.tag != vidPath) {
                                    vv.tag = vidPath
                                    vv.setVideoPath(vidPath)
                                    vv.start()
                                }
                            },
                            modifier = Modifier.fillMaxSize().align(Alignment.Center)
                        )
                    }
                    savedPathMsg?.let { rel ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = if (isVi) "Đã lưu vào Thư viện: $rel" else "Saved to Gallery: $rel",
                            fontSize = 11.sp,
                            color = VslColors.Ok,
                            fontWeight = FontWeight.Medium
                        )
                    }
                }
            }

            // Translated Sentence
            AcademicCard {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = if (isVi) "Kết quả dịch" else "Translation Result",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = VslColors.Ink
                    )
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = String.format(Locale.US, "%.1fs • %d frames", res.elapsedSec, res.framesProcessed),
                            fontSize = 11.sp,
                            color = VslColors.Muted
                        )
                        if (res.translation.sentence.isNotBlank()) {
                            IconButton(
                                onClick = { onSpeak(res.translation.sentence, outputLang) },
                                modifier = Modifier.size(28.dp)
                            ) {
                                Icon(Icons.Default.VolumeUp, contentDescription = "Speak", tint = VslColors.Navy, modifier = Modifier.size(18.dp))
                            }
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
                Text(
                    text = res.translation.sentence.ifBlank { if (isVi) "(Không phát hiện ký hiệu hợp lệ)" else "(No valid sign detected)" },
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Medium,
                    color = VslColors.Ink
                )
                if (res.glosses.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = res.glosses.joinToString("  →  ") { RuleTranslator.cleanGloss(it) },
                        fontSize = 12.sp,
                        color = VslColors.Navy,
                        fontWeight = FontWeight.Medium
                    )
                }
            }

            // Per-Segment Breakdown
            AcademicCard {
                Text(
                    text = if (isVi) "Chi tiết phân đoạn (${res.segments.size})" else "Segment Breakdown (${res.segments.size})",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = VslColors.Ink
                )
                Spacer(Modifier.height(8.dp))
                res.segments.forEachIndexed { idx, seg ->
                    if (idx > 0) HorizontalDivider(color = VslColors.Border, modifier = Modifier.padding(vertical = 8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "${RuleTranslator.cleanGloss(seg.word)}  (${(seg.conf * 100).roundToInt()}%)",
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = if (seg.accepted) VslColors.Ink else VslColors.Muted
                            )
                            val alts = seg.top3.joinToString(" • ") { (w, p) ->
                                "${RuleTranslator.cleanGloss(w)} ${(p * 100).roundToInt()}%"
                            }
                            Text(alts, fontSize = 11.sp, color = VslColors.Muted, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                        Text(
                            text = String.format(Locale.US, "%.1f–%.1fs", seg.startSec, seg.endSec),
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            color = VslColors.Muted
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun SettingsDialog(
    isVi: Boolean,
    ollamaUrl: String,
    outputLang: String,
    liveUseEnsemble: Boolean,
    handUseGpu: Boolean,
    onDismiss: () -> Unit,
    onSave: (String, String, Boolean, Boolean) -> Unit
) {
    var url by remember { mutableStateOf(ollamaUrl) }
    var lang by remember { mutableStateOf(outputLang) }
    var ens by remember { mutableStateOf(liveUseEnsemble) }
    var hGpu by remember { mutableStateOf(handUseGpu) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = VslColors.Card,
        title = { Text(if (isVi) "Cài đặt" else "Settings", fontWeight = FontWeight.SemiBold) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Column {
                    Text(if (isVi) "Ngôn ngữ câu dịch" else "Output Sentence Language", fontSize = 12.sp, color = VslColors.Muted)
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TogglePill("Tiếng Việt", lang == "vi", { lang = "vi" }, Modifier.weight(1f))
                        TogglePill("English", lang == "en", { lang = "en" }, Modifier.weight(1f))
                    }
                }
                Column {
                    Text(if (isVi) "Mô hình Camera trực tiếp" else "Live Camera Model", fontSize = 12.sp, color = VslColors.Muted)
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TogglePill(if (isVi) "1× Nhanh (INT8)" else "1× Fast (INT8)", !ens, { ens = false }, Modifier.weight(1f))
                        TogglePill("3× Ensemble", ens, { ens = true }, Modifier.weight(1f))
                    }
                }
                Column {
                    Text(if (isVi) "Bộ xử lý nhận dạng tay (Live)" else "Live Hand Tracker Delegate", fontSize = 12.sp, color = VslColors.Muted)
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TogglePill("GPU (Adreno)", hGpu, { hGpu = true }, Modifier.weight(1f))
                        TogglePill("CPU (XNNPACK)", !hGpu, { hGpu = false }, Modifier.weight(1f))
                    }
                }
                Column {
                    Text(
                        text = if (isVi) "LAN Ollama URL (để trống = 100% ngoại tuyến)" else "LAN Ollama URL (blank = 100% offline)",
                        fontSize = 12.sp,
                        color = VslColors.Muted
                    )
                    Spacer(Modifier.height(4.dp))
                    OutlinedTextField(
                        value = url,
                        onValueChange = { url = it },
                        placeholder = { Text("http://192.168.1.10:11434", fontSize = 13.sp) },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = { onSave(url, lang, ens, hGpu) },
                colors = ButtonDefaults.buttonColors(containerColor = VslColors.Navy)
            ) {
                Text(if (isVi) "Lưu" else "Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(if (isVi) "Hủy" else "Cancel", color = VslColors.Muted)
            }
        }
    )
}

@Composable
private fun AcademicCard(content: @Composable ColumnScope.() -> Unit) {
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = VslColors.Card,
        border = BorderStroke(1.dp, VslColors.Border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(14.dp), content = content)
    }
}

@Composable
private fun TogglePill(
    label: String,
    active: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(8.dp),
        color = if (active) VslColors.NavySoft else VslColors.Bg,
        border = BorderStroke(1.dp, if (active) VslColors.Navy else VslColors.Border),
        modifier = modifier.clickable(onClick = onClick)
    ) {
        Box(modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp), contentAlignment = Alignment.Center) {
            Text(
                text = label,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                color = if (active) VslColors.Navy else VslColors.Muted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun SmallOutlineBtn(text: String, enabled: Boolean, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .border(1.dp, VslColors.Border, RoundedCornerShape(6.dp))
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 5.dp)
    ) {
        Text(
            text = text,
            fontSize = 12.sp,
            color = if (enabled) VslColors.Ink else VslColors.Border
        )
    }
}

@Composable
private fun SmallPrimaryBtn(text: String, enabled: Boolean, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(if (enabled) VslColors.Navy else VslColors.Border)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 5.dp)
    ) {
        Text(
            text = text,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            color = Color.White
        )
    }
}
