package com.magiceraser.app

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import java.util.UUID

enum class InpaintingModel(
    val displayName: String,
    val shortName: String,
    val assetName: String
) {
    MIGAN("MI-GAN (Nhanh)", "MI-GAN", "migan_pipeline_v2.onnx"),
    LAMA("LaMa (Nền khó)", "LaMa", "lama_fp32.onnx")
}

enum class EditorMode(val title: String) {
    BRUSH("Tô nét"),
    OBJECT_TAP("Khoanh / Chạm"),
    ZOOM("Zoom")
}

data class EraseStroke(
    val id: String = UUID.randomUUID().toString(),
    val normalizedPoints: List<PointF>,
    val normalizedLineWidth: Float
)

data class DetectedObjectMask(
    val id: String = UUID.randomUUID().toString(),
    val maskBitmap: Bitmap,
    val overlayBitmap: Bitmap,
    val normalizedBounds: RectF
)

enum class MaskEditType {
    STROKE,
    OBJECT_MASK
}
