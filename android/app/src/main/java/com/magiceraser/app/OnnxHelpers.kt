package com.magiceraser.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object OnnxHelpers {

    fun ensureAssetModelFile(context: Context, assetName: String): File {
        val dir = File(context.filesDir, "onnx_models")
        if (!dir.exists()) dir.mkdirs()

        val target = File(dir, assetName)
        val assetFd = try {
            context.assets.openFd(assetName)
        } catch (_: Exception) {
            null
        }
        val expectedLen = assetFd?.length ?: -1L
        assetFd?.close()

        val validExisting = target.exists() &&
            target.length() > 0L &&
            (expectedLen <= 0L || target.length() == expectedLen)

        if (validExisting) {
            return target
        }

        val tempFile = File(dir, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
            FileOutputStream(tempFile).use { output ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    output.write(buf, 0, read)
                }
                output.flush()
            }
        }
        if (target.exists()) target.delete()
        tempFile.renameTo(target)
        return target
    }

    fun directFloatBuffer(array: FloatArray): FloatBuffer {
        val fb = ByteBuffer.allocateDirect(array.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        fb.put(array)
        fb.rewind()
        return fb
    }

    fun directByteBuffer(array: ByteArray): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(array.size)
            .order(ByteOrder.nativeOrder())
        buf.put(array)
        buf.rewind()
        return buf
    }

    fun dilateMaskBytes(
        src: ByteArray,
        width: Int,
        height: Int,
        radius: Int
    ): ByteArray {
        if (radius <= 0 || width <= 0 || height <= 0) return src
        val temp = ByteArray(width * height)
        val dst = ByteArray(width * height)

        for (y in 0 until height) {
            val row = y * width
            var active = 0
            val initEnd = min(width - 1, radius)
            for (x in 0..initEnd) {
                if ((src[row + x].toInt() and 0xFF) > 0) active++
            }
            for (x in 0 until width) {
                if (active > 0) temp[row + x] = 255.toByte()
                val leftOut = x - radius
                if (leftOut >= 0 &&
                    (src[row + leftOut].toInt() and 0xFF) > 0
                ) {
                    active--
                }
                val rightIn = x + radius + 1
                if (rightIn < width &&
                    (src[row + rightIn].toInt() and 0xFF) > 0
                ) {
                    active++
                }
            }
        }

        for (x in 0 until width) {
            var active = 0
            val initEnd = min(height - 1, radius)
            for (y in 0..initEnd) {
                if ((temp[y * width + x].toInt() and 0xFF) > 0) active++
            }
            for (y in 0 until height) {
                if (active > 0) dst[y * width + x] = 255.toByte()
                val topOut = y - radius
                if (topOut >= 0 &&
                    (temp[topOut * width + x].toInt() and 0xFF) > 0
                ) {
                    active--
                }
                val botIn = y + radius + 1
                if (botIn < height &&
                    (temp[botIn * width + x].toInt() and 0xFF) > 0
                ) {
                    active++
                }
            }
        }
        return dst
    }

    fun renderUnifiedMask(
        outW: Int,
        outH: Int,
        cropRect: RectF,
        fullW: Float,
        fullH: Float,
        strokes: List<EraseStroke>,
        objectMasks: List<DetectedObjectMask>
    ): ByteArray {
        val bmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        canvas.drawColor(android.graphics.Color.BLACK)

        val scaleX = outW / max(1f, cropRect.width())
        val scaleY = outH / max(1f, cropRect.height())
        val avgScale = (scaleX + scaleY) * 0.5f

        val mappedRect = RectF(
            -cropRect.left * scaleX,
            -cropRect.top * scaleY,
            (-cropRect.left + fullW) * scaleX,
            (-cropRect.top + fullH) * scaleY
        )
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        for (obj in objectMasks) {
            canvas.drawBitmap(obj.maskBitmap, null, mappedRect, maskPaint)
        }

        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }

        for (stroke in strokes) {
            val pts = stroke.normalizedPoints
            if (pts.isEmpty()) continue
            val fullLw = max(4f, stroke.normalizedLineWidth * fullW)
            val lw = max(2f, fullLw * avgScale)
            strokePaint.strokeWidth = lw

            val fx = (pts[0].x * fullW - cropRect.left) * scaleX
            val fy = (pts[0].y * fullH - cropRect.top) * scaleY
            if (pts.size == 1) {
                strokePaint.style = Paint.Style.FILL
                canvas.drawCircle(fx, fy, lw * 0.5f, strokePaint)
            } else {
                strokePaint.style = Paint.Style.STROKE
                val path = android.graphics.Path()
                path.moveTo(fx, fy)
                for (i in 1 until pts.size) {
                    val px = (pts[i].x * fullW - cropRect.left) * scaleX
                    val py = (pts[i].y * fullH - cropRect.top) * scaleY
                    path.lineTo(px, py)
                }
                canvas.drawPath(path, strokePaint)
            }
        }

        val pixels = IntArray(outW * outH)
        bmp.getPixels(pixels, 0, outW, 0, 0, outW, outH)
        bmp.recycle()

        val flags = ByteArray(outW * outH)
        for (i in pixels.indices) {
            if ((pixels[i] and 0xFF) > 0) {
                flags[i] = 255.toByte()
            }
        }
        return flags
    }

    fun blurMaskAlpha(
        mask: ByteArray,
        w: Int,
        h: Int,
        radius: Int
    ): IntArray {
        val count = w * h
        val curr = IntArray(count) { mask[it].toInt() and 0xFF }
        if (radius <= 0) return curr

        val next = IntArray(count)
        val win = radius * 2 + 1
        repeat(2) {
            for (y in 0 until h) {
                val row = y * w
                var sum = 0
                for (dx in -radius..radius) {
                    val sx = dx.coerceIn(0, w - 1)
                    sum += curr[row + sx]
                }
                for (x in 0 until w) {
                    next[row + x] = (sum / win).coerceIn(0, 255)
                    val outX = (x - radius).coerceIn(0, w - 1)
                    val inX = (x + radius + 1).coerceIn(0, w - 1)
                    sum += curr[row + inX] - curr[row + outX]
                }
            }
            for (x in 0 until w) {
                var sum = 0
                for (dy in -radius..radius) {
                    val sy = dy.coerceIn(0, h - 1)
                    sum += next[sy * w + x]
                }
                for (y in 0 until h) {
                    curr[y * w + x] = (sum / win).coerceIn(0, 255)
                    val outY = (y - radius).coerceIn(0, h - 1)
                    val inY = (y + radius + 1).coerceIn(0, h - 1)
                    sum += next[inY * w + x] - next[outY * w + x]
                }
            }
        }
        return curr
    }

    fun compositeCrop(
        aiCrop: Bitmap,
        original: Bitmap,
        cropRect: RectF,
        dilatedMask: ByteArray,
        maskW: Int,
        maskH: Int
    ): Bitmap {
        val cx = cropRect.left.roundToInt().coerceIn(0, original.width - 1)
        val cy = cropRect.top.roundToInt().coerceIn(0, original.height - 1)
        val cw = cropRect.width().roundToInt()
            .coerceIn(1, original.width - cx)
        val ch = cropRect.height().roundToInt()
            .coerceIn(1, original.height - cy)

        val resizedAi = Bitmap.createScaledBitmap(aiCrop, cw, ch, true)
        val maskBmp = Bitmap.createBitmap(
            maskW, maskH, Bitmap.Config.ARGB_8888
        )
        val maskPixels = IntArray(maskW * maskH) { i ->
            val v = dilatedMask[i].toInt() and 0xFF
            (255 shl 24) or (v shl 16) or (v shl 8) or v
        }
        maskBmp.setPixels(maskPixels, 0, maskW, 0, 0, maskW, maskH)

        val scaledMask = Bitmap.createScaledBitmap(maskBmp, cw, ch, true)
        maskBmp.recycle()

        val scaledPx = IntArray(cw * ch)
        scaledMask.getPixels(scaledPx, 0, cw, 0, 0, cw, ch)
        scaledMask.recycle()

        val rawAlpha = ByteArray(cw * ch) {
            (scaledPx[it] and 0xFF).toByte()
        }
        val feather = max(3, min(10, (original.width * 0.0025f).roundToInt()))
        val softAlpha = blurMaskAlpha(rawAlpha, cw, ch, feather)

        val outBmp = original.copy(Bitmap.Config.ARGB_8888, true)
        val origCropPx = IntArray(cw * ch)
        val aiCropPx = IntArray(cw * ch)
        outBmp.getPixels(origCropPx, 0, cw, cx, cy, cw, ch)
        resizedAi.getPixels(aiCropPx, 0, cw, 0, 0, cw, ch)
        resizedAi.recycle()

        for (i in origCropPx.indices) {
            val a = softAlpha[i]
            if (a == 0) continue
            if (a == 255) {
                origCropPx[i] = aiCropPx[i]
            } else {
                val inv = 255 - a
                val op = origCropPx[i]
                val ap = aiCropPx[i]
                val r = (((ap ushr 16) and 0xFF) * a +
                    ((op ushr 16) and 0xFF) * inv) / 255
                val g = (((ap ushr 8) and 0xFF) * a +
                    ((op ushr 8) and 0xFF) * inv) / 255
                val b = ((ap and 0xFF) * a + (op and 0xFF) * inv) / 255
                origCropPx[i] = (255 shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        outBmp.setPixels(origCropPx, 0, cw, cx, cy, cw, ch)
        return outBmp
    }
}
