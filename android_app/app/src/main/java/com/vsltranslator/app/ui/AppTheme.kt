package com.vsltranslator.app.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object VslColors {
    val Bg = Color(0xFFF6F6F4)
    val Card = Color(0xFFFFFFFF)
    val Border = Color(0xFFE2E2DC)
    val Navy = Color(0xFF1F3A5F)
    val NavySoft = Color(0xFFEAF0F7)
    val Ink = Color(0xFF1B1B1B)
    val Muted = Color(0xFF5A5A55)
    val Ok = Color(0xFF166534)
    val OkBg = Color(0xFFDCFCE7)
    val Warn = Color(0xFF92400E)
    val WarnBg = Color(0xFFFEF3C7)
}

private val LightScheme = lightColorScheme(
    primary = VslColors.Navy,
    onPrimary = Color.White,
    primaryContainer = VslColors.NavySoft,
    onPrimaryContainer = VslColors.Navy,
    background = VslColors.Bg,
    onBackground = VslColors.Ink,
    surface = VslColors.Card,
    onSurface = VslColors.Ink,
    surfaceVariant = Color(0xFFEFEEEA),
    onSurfaceVariant = VslColors.Muted,
    outline = VslColors.Border
)

@Composable
fun VslTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LightScheme,
        content = content
    )
}
