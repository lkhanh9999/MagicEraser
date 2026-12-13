package com.magiceraser.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class SamObjectDetector(private val context: Context) {

    private val mutex = Mutex()
    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var decoderSession: OrtSession? = null

    private var cachedImageId: String? = null
    private var cachedEmbedding: FloatArray? = null
    private var cachedEncW: Int = 0
    private var cachedEncH: Int = 0

    suspend fun invalidateCache() = mutex.withLock {
        cachedImageId = null
        cachedEmbedding = null
        cachedEncW = 0
        cachedEncH = 0
    }

    suspend fun releaseSessions() = mutex.withLock {
        decoderSession?.close()
        decoderSession = null
    }

    private fun getDecoderSession(): OrtSession {
        decoderSession?.let { return it }
        val file = OnnxHelpers.ensureAssetModelFile(
            context,
            "sam_mask_decoder_single.onnx"
        )
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return env.createSession(file.absolutePath, opts).also {
            decoderSession = it
        }
    }

    private fun ensureEmbeddings(
        bitmap: Bitmap,
        imageId: String
    ): Triple<FloatArray, Int, Int> {
        val existing = cachedEmbedding
        if (cachedImageId == imageId &&
            existing != null &&
            cachedEncW > 0 &&
            cachedEncH > 0
        ) {
            return Triple(existing, cachedEncW, cachedEncH)
        }

        decoderSession?.close()
        decoderSession = null

        val origW = max(1, bitmap.width)
        val origH = max(1, bitmap.height)
        val scale = 1024f / max(origW, origH).toFloat()
        val encW = max(1, (origW * scale).roundToInt())
        val encH = max(1, (origH * scale).roundToInt())

        val resized = Bitmap.createScaledBitmap(bitmap, encW, encH, true)
        val px = IntArray(encW * encH)
        resized.getPixels(px, 0, encW, 0, 0, encW, encH)
        if (resized !== bitmap) resized.recycle()

        val hwc = FloatArray(encW * encH * 3)
        for (i in px.indices) {
            val c = px[i]
            val base = i * 3
            hwc[base] = ((c ushr 16) and 0xFF).toFloat()
            hwc[base + 1] = ((c ushr 8) and 0xFF).toFloat()
            hwc[base + 2] = (c and 0xFF).toFloat()
        }

        val encFile = OnnxHelpers.ensureAssetModelFile(
            context,
            "mobile_sam_image_encoder.onnx"
        )
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        val embArray: FloatArray
        env.createSession(encFile.absolutePath, opts).use { encSession ->
            val inName = encSession.inputNames.firstOrNull() ?: "input_image"
            val outName =
                encSession.outputNames.firstOrNull() ?: "image_embeddings"
            val shape = longArrayOf(encH.toLong(), encW.toLong(), 3L)

            val buf = OnnxHelpers.directFloatBuffer(hwc)
            OnnxTensor.createTensor(env, buf, shape).use { inTensor ->
                encSession.run(mapOf(inName to inTensor)).use { results ->
                    val outTensor = results.get(outName).get() as OnnxTensor
                    val fb = outTensor.floatBuffer
                    embArray = FloatArray(fb.remaining())
                    fb.get(embArray)
                }
            }
        }

        cachedImageId = imageId
        cachedEmbedding = embArray
        cachedEncW = encW
        cachedEncH = encH
        return Triple(embArray, encW, encH)
    }

    suspend fun detectPoint(
        bitmap: Bitmap,
        imageId: String,
        normPoint: PointF
    ): DetectedObjectMask? = withContext(Dispatchers.Default) {
        mutex.withLock {
            val (emb, encW, encH) = ensureEmbeddings(bitmap, imageId)
            val ptX = normPoint.x.coerceIn(0f, 1f) * encW
            val ptY = normPoint.y.coerceIn(0f, 1f) * encH
            decodeMask(
                emb = emb,
                encW = encW,
                encH = encH,
                coords = floatArrayOf(ptX, ptY),
                labels = floatArrayOf(1f)
            )
        }
    }

    suspend fun detectBox(
        bitmap: Bitmap,
        imageId: String,
        normBox: RectF
    ): DetectedObjectMask? = withContext(Dispatchers.Default) {
        mutex.withLock {
            val (emb, encW, encH) = ensureEmbeddings(bitmap, imageId)
            val maxW = encW.toFloat()
            val maxH = encH.toFloat()

            val x1 = (normBox.left * maxW).coerceIn(0f, max(0f, maxW - 4f))
            val y1 = (normBox.top * maxH).coerceIn(0f, max(0f, maxH - 4f))
            val x2 = (normBox.right * maxW).coerceIn(x1 + 4f, maxW)
            val y2 = (normBox.bottom * maxH).coerceIn(y1 + 4f, maxH)

            decodeMask(
                emb = emb,
                encW = encW,
                encH = encH,
                coords = floatArrayOf(x1, y1, x2, y2),
                labels = floatArrayOf(2f, 3f)
            )
        }
    }

    private fun decodeMask(
        emb: FloatArray,
        encW: Int,
        encH: Int,
        coords: FloatArray,
        labels: FloatArray
    ): DetectedObjectMask? {
        val decoder = getDecoderSession()
        val ptCount = labels.size.toLong()

        val embBuf = OnnxHelpers.directFloatBuffer(emb)
        val coordBuf = OnnxHelpers.directFloatBuffer(coords)
        val labelBuf = OnnxHelpers.directFloatBuffer(labels)
        val maskInBuf = OnnxHelpers.directFloatBuffer(FloatArray(256 * 256))
        val hasMaskBuf = OnnxHelpers.directFloatBuffer(floatArrayOf(0f))
        val origSzBuf = OnnxHelpers.directFloatBuffer(
            floatArrayOf(encH.toFloat(), encW.toFloat())
        )

        val embT = OnnxTensor.createTensor(
            env, embBuf, longArrayOf(1, 256, 64, 64)
        )
        val coordT = OnnxTensor.createTensor(
            env, coordBuf, longArrayOf(1, ptCount, 2)
        )
        val labelT = OnnxTensor.createTensor(
            env, labelBuf, longArrayOf(1, ptCount)
        )
        val maskInT = OnnxTensor.createTensor(
            env, maskInBuf, longArrayOf(1, 1, 256, 256)
        )
        val hasMaskT = OnnxTensor.createTensor(
            env, hasMaskBuf, longArrayOf(1)
        )
        val origSzT = OnnxTensor.createTensor(
            env, origSzBuf, longArrayOf(2)
        )

        val logits = FloatArray(encW * encH)
        try {
            val inputs = mapOf(
                "image_embeddings" to embT,
                "point_coords" to coordT,
                "point_labels" to labelT,
                "mask_input" to maskInT,
                "has_mask_input" to hasMaskT,
                "orig_im_size" to origSzT
            )
            decoder.run(inputs, setOf("masks")).use { res ->
                val outT = res.get("masks").get() as OnnxTensor
                val fb = outT.floatBuffer
                if (fb.remaining() < logits.size) return null
                fb.get(logits, 0, logits.size)
            }
        } finally {
            embT.close()
            coordT.close()
            labelT.close()
            maskInT.close()
            hasMaskT.close()
            origSzT.close()
        }

        return buildDetectedMask(logits, encW, encH)
    }

    private fun buildDetectedMask(
        logits: FloatArray,
        width: Int,
        height: Int
    ): DetectedObjectMask? {
        val count = width * height
        val whitePx = IntArray(count)
        val tintPx = IntArray(count)

        var minX = width
        var maxX = -1
        var minY = height
        var maxY = -1
        var fgCount = 0

        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                val idx = row + x
                if (logits[idx] > 0f) {
                    whitePx[idx] = 0xFFFFFFFF.toInt()
                    tintPx[idx] = 0x8CEF4444.toInt()
                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
                    fgCount++
                }
            }
        }

        if (fgCount == 0 || maxX < minX || maxY < minY) return null

        val maskBmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        maskBmp.setPixels(whitePx, 0, width, 0, 0, width, height)

        val overlayBmp = Bitmap.createBitmap(
            width, height, Bitmap.Config.ARGB_8888
        )
        overlayBmp.setPixels(tintPx, 0, width, 0, 0, width, height)

        val bounds = RectF(
            minX.toFloat() / width,
            minY.toFloat() / height,
            (maxX + 1).toFloat() / width,
            (maxY + 1).toFloat() / height
        )

        return DetectedObjectMask(
            maskBitmap = maskBmp,
            overlayBitmap = overlayBmp,
            normalizedBounds = bounds
        )
    }
}