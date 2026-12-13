package com.magiceraser.app

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@Composable
fun MaskCanvasView(
    bitmap: Bitmap,
    strokes: List<EraseStroke>,
    detectedMasks: List<DetectedObjectMask>,
    brushSizeRatio: Float,
    editorMode: EditorMode,
    zoomScale: Float,
    panOffset: Offset,
    isLocked: Boolean,
    showMasks: Boolean,
    onZoomPanChange: (Float, Offset) -> Unit,
    onCommitStroke: (EraseStroke) -> Unit,
    onTapDetectObject: (PointF) -> Unit,
    onBoxDetectObject: (RectF) -> Unit,
    modifier: Modifier = Modifier
) {
    val density = LocalDensity.current
    val loupeDp = 118.dp
    val loupePx = with(density) { loupeDp.toPx() }

    var activePoints by remember { mutableStateOf<List<PointF>>(emptyList()) }
    var lassoPoints by remember { mutableStateOf<List<PointF>>(emptyList()) }
    var activeTouchNorm by remember { mutableStateOf<PointF?>(null) }

    LaunchedEffect(editorMode) {
        if (editorMode != EditorMode.BRUSH) {
            activePoints = emptyList()
            activeTouchNorm = null
        }
        if (editorMode != EditorMode.OBJECT_TAP) {
            lassoPoints = emptyList()
        }
    }

    val curMode by rememberUpdatedState(editorMode)
    val curBrush by rememberUpdatedState(brushSizeRatio)
    val curZoom by rememberUpdatedState(zoomScale)
    val curPan by rememberUpdatedState(panOffset)
    val curLocked by rememberUpdatedState(isLocked)

    BoxWithConstraints(
        modifier = modifier
            .fillMaxSize()
            .background(Color(0xFF0D0F14))
            .clipToBounds()
    ) {
        val cw = constraints.maxWidth.toFloat()
        val ch = constraints.maxHeight.toFloat()
        val (fw, fh) = remember(bitmap.width, bitmap.height, cw, ch) {
            aspectFit(bitmap.width.toFloat(), bitmap.height.toFloat(), cw, ch)
        }

        val imgBmp = remember(bitmap) { bitmap.asImageBitmap() }
        val overlayImgs = remember(detectedMasks) {
            detectedMasks.map { it.overlayBitmap.asImageBitmap() }
        }

        val gestureMod = Modifier.pointerInput(fw, fh, cw, ch) {
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                if (curLocked || fw <= 0f || fh <= 0f) return@awaitEachGesture

                var wasMultiTouch = false
                val startNorm = screenToNorm(
                    pos = down.position,
                    cw = cw,
                    ch = ch,
                    fw = fw,
                    fh = fh,
                    zoom = curZoom,
                    pan = curPan
                )

                if (curMode == EditorMode.BRUSH) {
                    activeTouchNorm = startNorm
                    activePoints = listOf(startNorm)
                } else if (curMode == EditorMode.OBJECT_TAP) {
                    lassoPoints = listOf(startNorm)
                }

                var lastNorm = startNorm

                while (true) {
                    val event = awaitPointerEvent()
                    val pressed = event.changes.filter { it.pressed }
                    if (pressed.isEmpty()) break

                    if (pressed.size >= 2) {
                        wasMultiTouch = true
                        activePoints = emptyList()
                        lassoPoints = emptyList()
                        activeTouchNorm = null

                        val zoomDelta = event.calculateZoom()
                        val panDelta = event.calculatePan()
                        val newScale = (curZoom * zoomDelta).coerceIn(1f, 6f)
                        val newPan = if (newScale <= 1.02f) {
                            Offset.Zero
                        } else {
                            curPan + panDelta
                        }
                        onZoomPanChange(
                            if (newScale <= 1.02f) 1f else newScale,
                            newPan
                        )
                        event.changes.forEach { it.consume() }
                    } else if (!wasMultiTouch) {
                        val change = pressed.first()
                        if (curMode == EditorMode.ZOOM) {
                            val delta = change.position - change.previousPosition
                            onZoomPanChange(curZoom, curPan + delta)
                        } else {
                            val pt = screenToNorm(
                                pos = change.position,
                                cw = cw,
                                ch = ch,
                                fw = fw,
                                fh = fh,
                                zoom = curZoom,
                                pan = curPan
                            )
                            lastNorm = pt
                            if (curMode == EditorMode.BRUSH) {
                                activeTouchNorm = pt
                                activePoints = activePoints + pt
                            } else if (curMode == EditorMode.OBJECT_TAP) {
                                lassoPoints = lassoPoints + pt
                            }
                        }
                        change.consume()
                    }
                }

                activeTouchNorm = null
                if (!wasMultiTouch && !curLocked) {
                    if (curMode == EditorMode.BRUSH) {
                        val pts = activePoints
                        activePoints = emptyList()
                        if (pts.isNotEmpty()) {
                            onCommitStroke(
                                EraseStroke(
                                    normalizedPoints = pts,
                                    normalizedLineWidth = curBrush
                                )
                            )
                        }
                    } else if (curMode == EditorMode.OBJECT_TAP) {
                        val drawn = lassoPoints
                        lassoPoints = emptyList()
                        if (drawn.isEmpty()) {
                            onTapDetectObject(lastNorm)
                        } else {
                            val minX = drawn.minOf { it.x }
                            val maxX = drawn.maxOf { it.x }
                            val minY = drawn.minOf { it.y }
                            val maxY = drawn.maxOf { it.y }
                            val boxW = (maxX - minX) * fw * curZoom
                            val boxH = (maxY - minY) * fh * curZoom
                            if (max(boxW, boxH) >= 22f) {
                                onBoxDetectObject(
                                    RectF(
                                        minX,
                                        minY,
                                        max(minX + 0.01f, maxX),
                                        max(minY + 0.01f, maxY)
                                    )
                                )
                            } else {
                                onTapDetectObject(lastNorm)
                            }
                        }
                    }
                }
            }
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .then(gestureMod),
            contentAlignment = Alignment.Center
        ) {
            val fittedDpW = with(density) { fw.toDp() }
            val fittedDpH = with(density) { fh.toDp() }

            Box(
                modifier = Modifier
                    .size(fittedDpW, fittedDpH)
                    .graphicsLayer {
                        scaleX = zoomScale
                        scaleY = zoomScale
                        translationX = panOffset.x
                        translationY = panOffset.y
                    }
            ) {
                Image(
                    bitmap = imgBmp,
                    contentDescription = null,
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier.fillMaxSize()
                )

                if (showMasks) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        for (ov in overlayImgs) {
                            drawImage(
                                image = ov,
                                dstSize = IntSize(
                                    size.width.roundToInt(),
                                    size.height.roundToInt()
                                )
                            )
                        }
                        for (stroke in strokes) {
                            drawStroke(stroke, size)
                        }
                        if (activePoints.isNotEmpty()) {
                            drawStroke(
                                EraseStroke(
                                    normalizedPoints = activePoints,
                                    normalizedLineWidth = brushSizeRatio
                                ),
                                size
                            )
                        }
                        if (lassoPoints.size > 1) {
                            drawLasso(lassoPoints, size, zoomScale)
                        }
                    }
                }
            }
        }

        val normPt = activeTouchNorm
        if (showMasks && editorMode == EditorMode.BRUSH &&
            normPt != null && fw > 0f && fh > 0f
        ) {
            val localX = normPt.x * fw
            val localY = normPt.y * fh
            val screenX = cw * 0.5f + (localX - fw * 0.5f) * zoomScale +
                panOffset.x
            val screenY = ch * 0.5f + (localY - fh * 0.5f) * zoomScale +
                panOffset.y

            val half = loupePx * 0.5f
            val loupeScale = max(2.4f, zoomScale * 1.8f)
            val cursorPx = max(6f, brushSizeRatio * fw) * loupeScale
            val cursorDp = with(density) { cursorPx.toDp() }

            val marginPx = with(density) { 14.dp.toPx() }
            val nearTop = screenY < with(density) { 175.dp.toPx() }
            val posX = if (nearTop) {
                if (screenX < cw * 0.5f) cw - half - marginPx
                else half + marginPx
            } else {
                screenX.coerceIn(
                    half + marginPx,
                    max(half + marginPx, cw - half - marginPx)
                )
            }
            val posY = if (nearTop) {
                half + with(density) { 64.dp.toPx() }
            } else {
                screenY - with(density) { 108.dp.toPx() }
            }

            Box(
                modifier = Modifier
                    .offset {
                        IntOffset(
                            (posX - half).roundToInt(),
                            (posY - half).roundToInt()
                        )
                    }
                    .size(loupeDp)
                    .clip(CircleShape)
                    .background(Color.Black)
                    .border(2.5.dp, Color.White, CircleShape),
                contentAlignment = Alignment.Center
            ) {
                val fittedDpW = with(density) { fw.toDp() }
                val fittedDpH = with(density) { fh.toDp() }

                Box(
                    modifier = Modifier
                        .size(fittedDpW, fittedDpH)
                        .graphicsLayer {
                            translationX = (0.5f - normPt.x) * fw * loupeScale
                            translationY = (0.5f - normPt.y) * fh * loupeScale
                            scaleX = loupeScale
                            scaleY = loupeScale
                        }
                ) {
                    Image(
                        bitmap = imgBmp,
                        contentDescription = null,
                        contentScale = ContentScale.FillBounds,
                        modifier = Modifier.fillMaxSize()
                    )
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        for (ov in overlayImgs) {
                            drawImage(
                                image = ov,
                                dstSize = IntSize(
                                    size.width.roundToInt(),
                                    size.height.roundToInt()
                                )
                            )
                        }
                        for (stroke in strokes) {
                            drawStroke(stroke, size)
                        }
                        if (activePoints.isNotEmpty()) {
                            drawStroke(
                                EraseStroke(
                                    normalizedPoints = activePoints,
                                    normalizedLineWidth = brushSizeRatio
                                ),
                                size
                            )
                        }
                    }
                }

                Box(
                    modifier = Modifier
                        .size(cursorDp)
                        .clip(CircleShape)
                        .background(Color(0x2EEF4444))
                        .border(1.5.dp, Color.White, CircleShape)
                )

                Icon(
                    imageVector = Icons.Rounded.Add,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(14.dp)
                )
            }
        }
    }
}

private fun aspectFit(
    imgW: Float,
    imgH: Float,
    maxW: Float,
    maxH: Float
): Pair<Float, Float> {
    if (imgW <= 0f || imgH <= 0f || maxW <= 0f || maxH <= 0f) {
        return 0f to 0f
    }
    val ratio = min(maxW / imgW, maxH / imgH)
    return (imgW * ratio) to (imgH * ratio)
}

private fun screenToNorm(
    pos: Offset,
    cw: Float,
    ch: Float,
    fw: Float,
    fh: Float,
    zoom: Float,
    pan: Offset
): PointF {
    val localX = (pos.x - cw * 0.5f - pan.x) / zoom + fw * 0.5f
    val localY = (pos.y - ch * 0.5f - pan.y) / zoom + fh * 0.5f
    return PointF(
        (localX / fw).coerceIn(0f, 1f),
        (localY / fh).coerceIn(0f, 1f)
    )
}

private fun DrawScope.drawStroke(stroke: EraseStroke, canvasSize: Size) {
    val pts = stroke.normalizedPoints
    if (pts.isEmpty()) return
    val lw = max(4f, stroke.normalizedLineWidth * canvasSize.width)
    val color = Color(0x8CEF4444)

    if (pts.size == 1) {
        drawCircle(
            color = color,
            radius = lw * 0.5f,
            center = Offset(
                pts[0].x * canvasSize.width,
                pts[0].y * canvasSize.height
            )
        )
    } else {
        val path = Path().apply {
            moveTo(
                pts[0].x * canvasSize.width,
                pts[0].y * canvasSize.height
            )
            for (i in 1 until pts.size) {
                lineTo(
                    pts[i].x * canvasSize.width,
                    pts[i].y * canvasSize.height
                )
            }
        }
        drawPath(
            path = path,
            color = color,
            style = Stroke(
                width = lw,
                cap = StrokeCap.Round,
                join = StrokeJoin.Round
            )
        )
    }
}

private fun DrawScope.drawLasso(
    points: List<PointF>,
    canvasSize: Size,
    zoomScale: Float
) {
    if (points.size < 2) return
    val path = Path().apply {
        moveTo(
            points[0].x * canvasSize.width,
            points[0].y * canvasSize.height
        )
        for (i in 1 until points.size) {
            lineTo(
                points[i].x * canvasSize.width,
                points[i].y * canvasSize.height
            )
        }
    }
    val glowW = max(7f, 10f / max(1f, zoomScale))
    val coreW = max(2.5f, 3.5f / max(1f, zoomScale))

    drawPath(
        path = path,
        color = Color(0x7322D3EE),
        style = Stroke(
            width = glowW,
            cap = StrokeCap.Round,
            join = StrokeJoin.Round
        )
    )
    drawPath(
        path = path,
        color = Color(0xF2FFFFFF),
        style = Stroke(
            width = coreW,
            cap = StrokeCap.Round,
            join = StrokeJoin.Round
        )
    )
}