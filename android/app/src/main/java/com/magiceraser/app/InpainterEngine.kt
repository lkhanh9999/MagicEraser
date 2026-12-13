package com.magiceraser.app

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class InpainterEngine(private val context: Context) {

    private val mutex = Mutex()
    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var activeModel: InpaintingModel? = null
    private var activeSession: OrtSession? = null

    suspend fun releaseSession() = mutex.withLock {
        activeSession?.close()
        activeSession = null
        activeModel = null
    }

    private fun getSession(model: InpaintingModel): OrtSession {
        val current = activeSession
        if (current != null && activeModel == model) return current

        activeSession?.close()
        activeSession = null
        activeModel = null

        val file = OnnxHelpers.ensureAssetModelFile(context, model.assetName)
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return env.createSession(file.absolutePath, opts).also {
            activeModel = model
            activeSession = it
        }
    }

    suspend fun inpaint(
        image: Bitmap,
        strokes: List<EraseStroke>,
        objectMasks: List<DetectedObjectMask>,
        model: InpaintingModel
    ): Bitmap = withContext(Dispatchers.Default) {
        mutex.withLock {
            val session = getSession(model)
            when (model) {
                InpaintingModel.MIGAN ->
                    runMigan(session, image, strokes, objectMasks)
                InpaintingModel.LAMA ->
                    runLama(session, image, strokes, objectMasks)
            }
        }
    }

    private fun runMigan(
        session: OrtSession,
        fullRes: Bitmap,
        strokes: List<EraseStroke>,
        objectMasks: List<DetectedObjectMask>
    ): Bitmap {
        val fullW = fullRes.width
        val fullH = fullRes.height
        val maxDim = 2048
        val needsDownscale = max(fullW, fullH) > maxDim

        val workBmp: Bitmap
        if (needsDownscale) {
            val scale = maxDim.toFloat() / max(fullW, fullH).toFloat()
            val w = max(1, floor(fullW * scale).toInt())
            val h = max(1, floor(fullH * scale).toInt())
            workBmp = Bitmap.createScaledBitmap(fullRes, w, h, true)
        } else {
            workBmp = fullRes
        }

        val w = workBmp.width
        val h = workBmp.height
        val count = w * h

        val eraseBytes = OnnxHelpers.renderUnifiedMask(
            outW = w,
            outH = h,
            cropRect = RectF(0f, 0f, w.toFloat(), h.toFloat()),
            fullW = w.toFloat(),
            fullH = h.toFloat(),
            strokes = strokes,
            objectMasks = objectMasks
        )

        val radius = if (objectMasks.isEmpty()) {
            max(2, (w * 0.004f).roundToInt())
        } else {
            max(6, (w * 0.012f).roundToInt())
        }
        val dilated = OnnxHelpers.dilateMaskBytes(eraseBytes, w, h, radius)

        val miganMask = ByteArray(count) { i ->
            if ((dilated[i].toInt() and 0xFF) > 0) 0 else 255.toByte()
        }

        val px = IntArray(count)
        workBmp.getPixels(px, 0, w, 0, 0, w, h)
        if (workBmp !== fullRes) workBmp.recycle()

        val nchwImg = ByteArray(count * 3)
        for (i in 0 until count) {
            val c = px[i]
            nchwImg[i] = ((c ushr 16) and 0xFF).toByte()
            nchwImg[count + i] = ((c ushr 8) and 0xFF).toByte()
            nchwImg[2 * count + i] = (c and 0xFF).toByte()
        }

        val imgShape = longArrayOf(1, 3, h.toLong(), w.toLong())
        val maskShape = longArrayOf(1, 1, h.toLong(), w.toLong())

        val imgBuf = OnnxHelpers.directByteBuffer(nchwImg)
        val maskBuf = OnnxHelpers.directByteBuffer(miganMask)

        val imgT = OnnxTensor.createTensor(
            env, imgBuf, imgShape, OnnxJavaType.UINT8
        )
        val maskT = OnnxTensor.createTensor(
            env, maskBuf, maskShape, OnnxJavaType.UINT8
        )

        val outBytes = ByteArray(count * 3)
        try {
            val inputs = mapOf("image" to imgT, "mask" to maskT)
            session.run(inputs, setOf("result")).use { res ->
                val outT = res.get("result").get() as OnnxTensor
                val bb = outT.byteBuffer
                bb.get(outBytes, 0, outBytes.size)
            }
        } finally {
            imgT.close()
            maskT.close()
        }

        val outPx = IntArray(count) { i ->
            val r = outBytes[i].toInt() and 0xFF
            val g = outBytes[count + i].toInt() and 0xFF
            val b = outBytes[2 * count + i].toInt() and 0xFF
            (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        val aiResult = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        aiResult.setPixels(outPx, 0, w, 0, 0, w, h)

        return if (needsDownscale) {
            val composited = OnnxHelpers.compositeCrop(
                aiCrop = aiResult,
                original = fullRes,
                cropRect = RectF(0f, 0f, fullW.toFloat(), fullH.toFloat()),
                dilatedMask = dilated,
                maskW = w,
                maskH = h
            )
            aiResult.recycle()
            composited
        } else {
            aiResult
        }
    }

    private fun computeLamaCropRect(
        fullW: Float,
        fullH: Float,
        strokes: List<EraseStroke>,
        objectMasks: List<DetectedObjectMask>
    ): RectF {
        var minX = fullW
        var maxX = 0f
        var minY = fullH
        var maxY = 0f

        for (stroke in strokes) {
            val halfW = max(4f, stroke.normalizedLineWidth * fullW) * 0.7f + 16f
            for (pt in stroke.normalizedPoints) {
                val px = pt.x * fullW
                val py = pt.y * fullH
                minX = min(minX, px - halfW)
                maxX = max(maxX, px + halfW)
                minY = min(minY, py - halfW)
                maxY = max(maxY, py + halfW)
            }
        }

        val pad = max(32f, fullW * 0.03f)
        for (obj in objectMasks) {
            val b = obj.normalizedBounds
            minX = min(minX, b.left * fullW - pad)
            maxX = max(maxX, b.right * fullW + pad)
            minY = min(minY, b.top * fullH - pad)
            maxY = max(maxY, b.bottom * fullH + pad)
        }

        minX = max(0f, minX)
        minY = max(0f, minY)
        maxX = min(fullW, maxX)
        maxY = min(fullH, maxY)

        val boxW = max(1f, maxX - minX)
        val boxH = max(1f, maxY - minY)
        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f

        val desiredSide = max(512f, max(boxW, boxH) * 2.1f)
        val cropW = min(fullW, desiredSide)
        val cropH = min(fullH, desiredSide)

        val ox = (cx - cropW * 0.5f).coerceIn(0f, fullW - cropW)
        val oy = (cy - cropH * 0.5f).coerceIn(0f, fullH - cropH)

        val left = floor(ox)
        val top = floor(oy)
        val w = max(1f, floor(cropW))
        val h = max(1f, floor(cropH))
        return RectF(left, top, left + w, top + h)
    }

    private fun runLama(
        session: OrtSession,
        fullRes: Bitmap,
        strokes: List<EraseStroke>,
        objectMasks: List<DetectedObjectMask>
    ): Bitmap {
        val side = 512
        val fullW = fullRes.width.toFloat()
        val fullH = fullRes.height.toFloat()
        val cropRect = computeLamaCropRect(fullW, fullH, strokes, objectMasks)

        val cx = cropRect.left.toInt().coerceIn(0, fullRes.width - 1)
        val cy = cropRect.top.toInt().coerceIn(0, fullRes.height - 1)
        val cw = cropRect.width().toInt().coerceIn(1, fullRes.width - cx)
        val ch = cropRect.height().toInt().coerceIn(1, fullRes.height - cy)

        val cropped = Bitmap.createBitmap(fullRes, cx, cy, cw, ch)
        val inputBmp = Bitmap.createScaledBitmap(cropped, side, side, true)
        cropped.recycle()

        val eraseBytes = OnnxHelpers.renderUnifiedMask(
            outW = side,
            outH = side,
            cropRect = cropRect,
            fullW = fullW,
            fullH = fullH,
            strokes = strokes,
            objectMasks = objectMasks
        )
        val radius = if (objectMasks.isEmpty()) 4 else 12
        val dilated = OnnxHelpers.dilateMaskBytes(eraseBytes, side, side, radius)

        val count = side * side
        val maskFloats = FloatArray(count) { i ->
            if ((dilated[i].toInt() and 0xFF) > 0) 1f else 0f
        }

        val px = IntArray(count)
        inputBmp.getPixels(px, 0, side, 0, 0, side, side)
        inputBmp.recycle()

        val imgFloats = FloatArray(count * 3)
        for (i in 0 until count) {
            val c = px[i]
            imgFloats[i] = ((c ushr 16) and 0xFF) / 255f
            imgFloats[count + i] = ((c ushr 8) and 0xFF) / 255f
            imgFloats[2 * count + i] = (c and 0xFF) / 255f
        }

        val imgShape = longArrayOf(1, 3, side.toLong(), side.toLong())
        val maskShape = longArrayOf(1, 1, side.toLong(), side.toLong())

        val imgBuf = OnnxHelpers.directFloatBuffer(imgFloats)
        val maskBuf = OnnxHelpers.directFloatBuffer(maskFloats)

        val imgT = OnnxTensor.createTensor(env, imgBuf, imgShape)
        val maskT = OnnxTensor.createTensor(env, maskBuf, maskShape)

        val inNames = session.inputNames.toList()
        val outNames = session.outputNames.toList()
        val imgKey = if ("image" in inNames) "image" else inNames.first()
        val maskKey = if ("mask" in inNames) "mask" else inNames[1]
        val outKey = outNames.first()

        val outFloats = FloatArray(count * 3)
        try {
            val inputs = mapOf(imgKey to imgT, maskKey to maskT)
            session.run(inputs, setOf(outKey)).use { res ->
                val outT = res.get(outKey).get() as OnnxTensor
                val fb = outT.floatBuffer
                fb.get(outFloats, 0, outFloats.size)
            }
        } finally {
            imgT.close()
            maskT.close()
        }

        val outPx = IntArray(count) { i ->
            val r = outFloats[i].roundToInt().coerceIn(0, 255)
            val g = outFloats[count + i].roundToInt().coerceIn(0, 255)
            val b = outFloats[2 * count + i].roundToInt().coerceIn(0, 255)
            (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        val aiCrop = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        aiCrop.setPixels(outPx, 0, side, 0, 0, side, side)

        val composited = OnnxHelpers.compositeCrop(
            aiCrop = aiCrop,
            original = fullRes,
            cropRect = cropRect,
            dilatedMask = dilated,
            maskW = side,
            maskH = side
        )
        aiCrop.recycle()
        return composited
    }
}