import UIKit
import OnnxRuntimeBindings

enum InpaintingModel: String, CaseIterable, Identifiable {
    case migan
    case lama

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .migan: return "MI-GAN (Nhanh)"
        case .lama: return "LaMa (Nền khó)"
        }
    }

    var shortName: String {
        switch self {
        case .migan: return "MI-GAN"
        case .lama: return "LaMa"
        }
    }

    var resourceName: String {
        switch self {
        case .migan: return "migan_pipeline_v2"
        case .lama: return "lama_fp32"
        }
    }
}

struct DetectedObjectMask: Identifiable {
    let id = UUID()
    let maskImage: UIImage
    let normalizedBounds: CGRect
}

enum InpainterError: LocalizedError {
    case modelNotFound(String)
    case imageProcessingFailed
    case inferenceFailed(String)

    var errorDescription: String? {
        switch self {
        case .modelNotFound(let name):
            return "Không tìm thấy file \(name).onnx trong ứng dụng."
        case .imageProcessingFailed:
            return "Không thể xử lý dữ liệu ảnh."
        case .inferenceFailed(let msg):
            return "Lỗi khi chạy AI: \(msg)"
        }
    }
}

// MARK: - MobileSAM (Hỗ trợ cả Chạm điểm & Khoanh tròn kiểu S24 Ultra)
actor SAMObjectDetector {
    private var env: ORTEnv?
    private var decoderSession: ORTSession?

    private var cachedImageID: UUID?
    private var cachedEmbeddingData: Data?
    private var cachedEncWidth: Int = 0
    private var cachedEncHeight: Int = 0

    func releaseSessions() {
        decoderSession = nil
    }

    func invalidateCache() {
        cachedImageID = nil
        cachedEmbeddingData = nil
        cachedEncWidth = 0
        cachedEncHeight = 0
    }

    private func getEnv() throws -> ORTEnv {
        if let env { return env }
        let newEnv = try ORTEnv(loggingLevel: .warning)
        self.env = newEnv
        return newEnv
    }

    private func getDecoderSession() throws -> ORTSession {
        if let decoderSession { return decoderSession }
        guard let path = Bundle.main.path(
            forResource: "sam_mask_decoder_single",
            ofType: "onnx"
        ) else {
            throw InpainterError.modelNotFound("sam_mask_decoder_single")
        }
        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)
        let session = try ORTSession(
            env: try getEnv(),
            modelPath: path,
            sessionOptions: options
        )
        self.decoderSession = session
        return session
    }

    private func ensureEmbeddings(for image: UIImage, imageID: UUID) throws -> (Data, Int, Int) {
        if cachedImageID == imageID,
           let data = cachedEmbeddingData,
           cachedEncWidth > 0,
           cachedEncHeight > 0 {
            return (data, cachedEncWidth, cachedEncHeight)
        }

        decoderSession = nil

        guard let encoderPath = Bundle.main.path(
            forResource: "mobile_sam_image_encoder",
            ofType: "onnx"
        ) else {
            throw InpainterError.modelNotFound("mobile_sam_image_encoder")
        }

        let normalized = normalizeImageForSAM(image)
        let encW = Int(normalized.size.width)
        let encH = Int(normalized.size.height)

        guard encW > 0, encH > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        let inputData = try makeHWC255FloatData(from: normalized, width: encW, height: encH)
        let inputShape: [NSNumber] = [NSNumber(value: encH), NSNumber(value: encW), 3]
        let inputTensor = try ORTValue(
            tensorData: NSMutableData(data: inputData),
            elementType: .float,
            shape: inputShape
        )

        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)
        let encoderSession = try ORTSession(
            env: try getEnv(),
            modelPath: encoderPath,
            sessionOptions: options
        )

        let inName = (try? encoderSession.inputNames().first) ?? "input_image"
        let outName = (try? encoderSession.outputNames().first) ?? "image_embeddings"

        let outputs = try encoderSession.run(
            withInputs: [inName: inputTensor],
            outputNames: Set([outName]),
            runOptions: nil
        )

        guard let embTensor = outputs[outName] else {
            throw InpainterError.inferenceFailed("Không tạo được embedding từ MobileSAM.")
        }

        let embData = try embTensor.tensorData() as Data
        cachedImageID = imageID
        cachedEmbeddingData = embData
        cachedEncWidth = encW
        cachedEncHeight = encH

        return (embData, encW, encH)
    }

    // Chạm 1 điểm (label = 1)
    func detectObject(
        in image: UIImage,
        imageID: UUID,
        atNormalizedPoint normPoint: CGPoint
    ) async throws -> DetectedObjectMask? {
        let (embData, encW, encH) = try ensureEmbeddings(for: image, imageID: imageID)
        let ptX = Float(min(max(normPoint.x, 0), 1) * CGFloat(encW))
        let ptY = Float(min(max(normPoint.y, 0), 1) * CGFloat(encH))

        return try decodeMask(
            embData: embData,
            encW: encW,
            encH: encH,
            coords: [ptX, ptY],
            labels: [1.0]
        )
    }

    // Khoanh tròn -> Box prompt (label 2 = góc trên-trái, label 3 = góc dưới-phải)
    func detectObject(
        in image: UIImage,
        imageID: UUID,
        inNormalizedBox normBox: CGRect
    ) async throws -> DetectedObjectMask? {
        let (embData, encW, encH) = try ensureEmbeddings(for: image, imageID: imageID)
        let maxW = Float(encW)
        let maxH = Float(encH)

        let x1 = min(max(Float(normBox.minX) * maxW, 0), maxW - 4)
        let y1 = min(max(Float(normBox.minY) * maxH, 0), maxH - 4)
        let x2 = min(max(Float(normBox.maxX) * maxW, x1 + 4), maxW)
        let y2 = min(max(Float(normBox.maxY) * maxH, y1 + 4), maxH)

        return try decodeMask(
            embData: embData,
            encW: encW,
            encH: encH,
            coords: [x1, y1, x2, y2],
            labels: [2.0, 3.0]
        )
    }

    private func decodeMask(
        embData: Data,
        encW: Int,
        encH: Int,
        coords: [Float],
        labels: [Float]
    ) throws -> DetectedObjectMask? {
        let decoder = try getDecoderSession()
        let pointCount = labels.count

        let embTensor = try ORTValue(
            tensorData: NSMutableData(data: embData),
            elementType: .float,
            shape: [1, 256, 64, 64]
        )

        let coordsTensor = try ORTValue(
            tensorData: NSMutableData(data: floatsToData(coords)),
            elementType: .float,
            shape: [1, NSNumber(value: pointCount), 2]
        )

        let labelsTensor = try ORTValue(
            tensorData: NSMutableData(data: floatsToData(labels)),
            elementType: .float,
            shape: [1, NSNumber(value: pointCount)]
        )

        let zeroMaskInput = Data(count: 256 * 256 * MemoryLayout<Float>.size)
        let maskInputTensor = try ORTValue(
            tensorData: NSMutableData(data: zeroMaskInput),
            elementType: .float,
            shape: [1, 1, 256, 256]
        )

        let hasMaskTensor = try ORTValue(
            tensorData: NSMutableData(data: floatsToData([0.0])),
            elementType: .float,
            shape: [1]
        )

        let origSizeTensor = try ORTValue(
            tensorData: NSMutableData(data: floatsToData([Float(encH), Float(encW)])),
            elementType: .float,
            shape: [2]
        )

        let outputs = try decoder.run(
            withInputs: [
                "image_embeddings": embTensor,
                "point_coords": coordsTensor,
                "point_labels": labelsTensor,
                "mask_input": maskInputTensor,
                "has_mask_input": hasMaskTensor,
                "orig_im_size": origSizeTensor
            ],
            outputNames: Set(["masks"]),
            runOptions: nil
        )

        guard let maskTensor = outputs["masks"] else {
            throw InpainterError.inferenceFailed("Không nhận được mask từ MobileSAM.")
        }

        let maskData = try maskTensor.tensorData() as Data
        return try buildDetectedMask(fromLogits: maskData, width: encW, height: encH)
    }

    private func normalizeImageForSAM(_ image: UIImage) -> UIImage {
        let origW = max(1, image.size.width * image.scale)
        let origH = max(1, image.size.height * image.scale)
        let scale = 1024.0 / max(origW, origH)
        let targetSize = CGSize(
            width: max(1, round(origW * scale)),
            height: max(1, round(origH * scale))
        )

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }

    private func makeHWC255FloatData(from image: UIImage, width: Int, height: Int) throws -> Data {
        guard let cgImage = image.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let bitmapInfo =
            CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo
        ) else {
            throw InpainterError.imageProcessingFailed
        }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        let pixelCount = width * height
        var floats = [Float](repeating: 0, count: pixelCount * 3)
        for i in 0..<pixelCount {
            let rBase = i * 4
            let fBase = i * 3
            floats[fBase] = Float(rgba[rBase])
            floats[fBase + 1] = Float(rgba[rBase + 1])
            floats[fBase + 2] = Float(rgba[rBase + 2])
        }
        return floatsToData(floats)
    }

    private func floatsToData(_ array: [Float]) -> Data {
        array.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func buildDetectedMask(
        fromLogits data: Data,
        width: Int,
        height: Int
    ) throws -> DetectedObjectMask? {
        let count = width * height
        guard data.count >= count * MemoryLayout<Float>.size else {
            throw InpainterError.inferenceFailed("Kích thước mask MobileSAM không hợp lệ.")
        }

        var logits = [Float](repeating: 0, count: count)
        _ = logits.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, count: count * MemoryLayout<Float>.size)
        }

        var rgba = [UInt8](repeating: 0, count: count * 4)
        var minX = width
        var maxX = -1
        var minY = height
        var maxY = -1
        var foregroundCount = 0

        for y in 0..<height {
            let rowOffset = y * width
            for x in 0..<width {
                let idx = rowOffset + x
                if logits[idx] > 0.0 {
                    let base = idx * 4
                    rgba[base] = 255
                    rgba[base + 1] = 255
                    rgba[base + 2] = 255
                    rgba[base + 3] = 255

                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
                    foregroundCount += 1
                }
            }
        }

        guard foregroundCount > 0, maxX >= minX, maxY >= minY else {
            return nil
        }

        let outData = Data(rgba)
        guard let provider = CGDataProvider(data: outData as CFData) else {
            throw InpainterError.imageProcessingFailed
        }

        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue |
                CGBitmapInfo.byteOrder32Big.rawValue
        )
        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw InpainterError.imageProcessingFailed
        }

        let bounds = CGRect(
            x: CGFloat(minX) / CGFloat(width),
            y: CGFloat(minY) / CGFloat(height),
            width: CGFloat(maxX - minX + 1) / CGFloat(width),
            height: CGFloat(maxY - minY + 1) / CGFloat(height)
        )

        return DetectedObjectMask(maskImage: UIImage(cgImage: cgImage), normalizedBounds: bounds)
    }
}

// MARK: - MI-GAN & LaMa Inpainting
actor MIGANInpainter {
    private var env: ORTEnv?
    private var activeModel: InpaintingModel?
    private var activeSession: ORTSession?

    func releaseSession() {
        activeSession = nil
        activeModel = nil
    }

    private func getSession(for model: InpaintingModel) throws -> ORTSession {
        if let activeSession, activeModel == model {
            return activeSession
        }

        activeSession = nil
        activeModel = nil

        guard let modelPath = Bundle.main.path(
            forResource: model.resourceName,
            ofType: "onnx"
        ) else {
            throw InpainterError.modelNotFound(model.resourceName)
        }

        let ortEnv: ORTEnv
        if let existingEnv = env {
            ortEnv = existingEnv
        } else {
            ortEnv = try ORTEnv(loggingLevel: .warning)
            self.env = ortEnv
        }

        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)

        let session = try ORTSession(
            env: ortEnv,
            modelPath: modelPath,
            sessionOptions: options
        )
        self.activeModel = model
        self.activeSession = session
        return session
    }

    func inpaint(
        image: UIImage,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask] = [],
        model: InpaintingModel = .migan,
        maxDimension: CGFloat = 2048
    ) async throws -> UIImage {
        let session = try getSession(for: model)

        let fullResImage = normalizeOrientation(image: image)
        let fullWidth = Int(fullResImage.size.width)
        let fullHeight = Int(fullResImage.size.height)

        guard fullWidth > 0, fullHeight > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        switch model {
        case .migan:
            return try runMIGAN(
                session: session,
                fullResImage: fullResImage,
                fullWidth: fullWidth,
                fullHeight: fullHeight,
                strokes: strokes,
                objectMasks: objectMasks,
                maxDimension: maxDimension
            )
        case .lama:
            return try runLaMa(
                session: session,
                fullResImage: fullResImage,
                fullWidth: fullWidth,
                fullHeight: fullHeight,
                strokes: strokes,
                objectMasks: objectMasks
            )
        }
    }

    // MARK: - MI-GAN Pipeline
    private func runMIGAN(
        session: ORTSession,
        fullResImage: UIImage,
        fullWidth: Int,
        fullHeight: Int,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask],
        maxDimension: CGFloat
    ) throws -> UIImage {
        let needsDownscale = max(fullWidth, fullHeight) > Int(maxDimension)
        let workImage = needsDownscale
            ? resizeImage(fullResImage, maxDimension: maxDimension)
            : fullResImage

        let width = Int(workImage.size.width)
        let height = Int(workImage.size.height)

        guard width > 0, height > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        let rawMaskImage = renderUnifiedEraseMask(
            size: CGSize(width: width, height: height),
            cropRect: CGRect(x: 0, y: 0, width: width, height: height),
            fullImageSize: CGSize(width: width, height: height),
            strokes: strokes,
            objectMasks: objectMasks
        )

        let rawRGBA = try extractRGBAPixels(from: rawMaskImage, width: width, height: height)
        let pixelCount = width * height
        var eraseFlags = [UInt8](repeating: 0, count: pixelCount)
        for i in 0..<pixelCount {
            if rawRGBA[i * 4] > 0 { eraseFlags[i] = 255 }
        }

        let dilateRadius = objectMasks.isEmpty
            ? max(2, Int(round(CGFloat(width) * 0.004)))
            : max(6, Int(round(CGFloat(width) * 0.012)))
        let dilatedErase = dilateMaskBytes(
            eraseFlags,
            width: width,
            height: height,
            radius: dilateRadius
        )

        var miganMaskBytes = [UInt8](repeating: 255, count: pixelCount)
        for i in 0..<pixelCount {
            miganMaskBytes[i] = dilatedErase[i] > 0 ? 0 : 255
        }

        let imageTensorData = try makeNCHWUInt8RGBData(
            from: workImage,
            width: width,
            height: height
        )
        let maskTensorData = Data(miganMaskBytes)

        let imageShape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let maskShape: [NSNumber] = [1, 1, NSNumber(value: height), NSNumber(value: width)]

        let imageTensor = try ORTValue(
            tensorData: NSMutableData(data: imageTensorData),
            elementType: .uInt8,
            shape: imageShape
        )
        let maskTensor = try ORTValue(
            tensorData: NSMutableData(data: maskTensorData),
            elementType: .uInt8,
            shape: maskShape
        )

        let outputs = try session.run(
            withInputs: ["image": imageTensor, "mask": maskTensor],
            outputNames: ["result"],
            runOptions: nil
        )

        guard let resultTensor = outputs["result"] else {
            throw InpainterError.inferenceFailed("Không nhận được kết quả 'result' từ MI-GAN.")
        }

        let outputData = try resultTensor.tensorData() as Data
        let aiResult = try makeUIImage(fromNCHWUInt8Data: outputData, width: width, height: height)

        if needsDownscale {
            let maskOverlay = try makeMaskOverlayImage(
                fromEraseBytes: dilatedErase,
                width: width,
                height: height
            )
            return autoreleasepool {
                compositeCrop(
                    aiCropResult: aiResult,
                    onto: fullResImage,
                    cropRect: CGRect(origin: .zero, size: fullResImage.size),
                    maskOverlay: maskOverlay
                )
            }
        } else {
            return aiResult
        }
    }

    // MARK: - LaMa Pipeline
    private func runLaMa(
        session: ORTSession,
        fullResImage: UIImage,
        fullWidth: Int,
        fullHeight: Int,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) throws -> UIImage {
        let modelSide = 512
        let cropRect = computeLaMaCropRect(
            imageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        guard let fullCG = fullResImage.cgImage,
              let croppedCG = fullCG.cropping(to: cropRect) else {
            throw InpainterError.imageProcessingFailed
        }

        let croppedUI = UIImage(cgImage: croppedCG)
        let inputImage = resizeExact(
            croppedUI,
            targetSize: CGSize(width: modelSide, height: modelSide)
        )
        let rawMaskImage = renderUnifiedEraseMask(
            size: CGSize(width: modelSide, height: modelSide),
            cropRect: cropRect,
            fullImageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        let rawRGBA = try extractRGBAPixels(
            from: rawMaskImage,
            width: modelSide,
            height: modelSide
        )
        let pixelCount = modelSide * modelSide
        var eraseFlags = [UInt8](repeating: 0, count: pixelCount)
        for i in 0..<pixelCount {
            if rawRGBA[i * 4] > 0 { eraseFlags[i] = 255 }
        }

        let dilateRadius = objectMasks.isEmpty ? 4 : 12
        let dilatedErase = dilateMaskBytes(
            eraseFlags,
            width: modelSide,
            height: modelSide,
            radius: dilateRadius
        )

        var maskFloats = [Float](repeating: 0.0, count: pixelCount)
        for i in 0..<pixelCount {
            maskFloats[i] = dilatedErase[i] > 0 ? 1.0 : 0.0
        }
        let maskTensorData = maskFloats.withUnsafeBufferPointer { Data(buffer: $0) }
        let imageTensorData = try makeNCHWFloatRGBData(
            from: inputImage,
            width: modelSide,
            height: modelSide
        )

        let imageShape: [NSNumber] = [1, 3, NSNumber(value: modelSide), NSNumber(value: modelSide)]
        let maskShape: [NSNumber] = [1, 1, NSNumber(value: modelSide), NSNumber(value: modelSide)]

        let imageTensor = try ORTValue(
            tensorData: NSMutableData(data: imageTensorData),
            elementType: .float,
            shape: imageShape
        )
        let maskTensor = try ORTValue(
            tensorData: NSMutableData(data: maskTensorData),
            elementType: .float,
            shape: maskShape
        )

        let inNames = (try? session.inputNames()) ?? ["image", "mask"]
        let outNames = (try? session.outputNames()) ?? ["output"]
        let imageKey = inNames.contains("image") ? "image" : (inNames.first ?? "image")
        let maskKey = inNames.contains("mask") ? "mask" : (inNames.dropFirst().first ?? "mask")
        let outKey = outNames.first ?? "output"

        let outputs = try session.run(
            withInputs: [imageKey: imageTensor, maskKey: maskTensor],
            outputNames: Set([outKey]),
            runOptions: nil
        )

        guard let resultTensor = outputs[outKey] else {
            throw InpainterError.inferenceFailed("Không nhận được kết quả từ LaMa.")
        }

        let outputData = try resultTensor.tensorData() as Data
        let aiCropResult = try makeUIImage(
            fromNCHWFloatData: outputData,
            width: modelSide,
            height: modelSide
        )
        let maskOverlay = try makeMaskOverlayImage(
            fromEraseBytes: dilatedErase,
            width: modelSide,
            height: modelSide
        )

        return autoreleasepool {
            compositeCrop(
                aiCropResult: aiCropResult,
                onto: fullResImage,
                cropRect: cropRect,
                maskOverlay: maskOverlay
            )
        }
    }

    private func computeLaMaCropRect(
        imageSize: CGSize,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> CGRect {
        let w = imageSize.width
        let h = imageSize.height

        var minX = w
        var maxX: CGFloat = 0
        var minY = h
        var maxY: CGFloat = 0

        for stroke in strokes {
            let halfWidth = max(4.0, stroke.normalizedLineWidth * w) * 0.7 + 16.0
            for pt in stroke.normalizedPoints {
                let px = pt.x * w
                let py = pt.y * h
                minX = min(minX, px - halfWidth)
                maxX = max(maxX, px + halfWidth)
                minY = min(minY, py - halfWidth)
                maxY = max(maxY, py + halfWidth)
            }
        }

        let objPad = max(32.0, w * 0.03)
        for obj in objectMasks {
            minX = min(minX, obj.normalizedBounds.minX * w - objPad)
            maxX = max(maxX, obj.normalizedBounds.maxX * w + objPad)
            minY = min(minY, obj.normalizedBounds.minY * h - objPad)
            maxY = max(maxY, obj.normalizedBounds.maxY * h + objPad)
        }

        minX = max(0, minX)
        minY = max(0, minY)
        maxX = min(w, maxX)
        maxY = min(h, maxY)

        let boxW = max(1, maxX - minX)
        let boxH = max(1, maxY - minY)
        let centerX = (minX + maxX) / 2
        let centerY = (minY + maxY) / 2

        let desiredSide = max(512.0, max(boxW, boxH) * 2.1)
        let cropW = min(w, desiredSide)
        let cropH = min(h, desiredSide)

        var originX = centerX - cropW / 2
        var originY = centerY - cropH / 2
        originX = min(max(0, originX), w - cropW)
        originY = min(max(0, originY), h - cropH)

        return CGRect(
            x: floor(originX),
            y: floor(originY),
            width: max(1, floor(cropW)),
            height: max(1, floor(cropH))
        )
    }

    // MARK: - Mask Dilation & Compositing
    private func dilateMaskBytes(
        _ src: [UInt8],
        width: Int,
        height: Int,
        radius: Int
    ) -> [UInt8] {
        guard radius > 0, width > 0, height > 0 else { return src }
        var temp = [UInt8](repeating: 0, count: width * height)
        var dst = [UInt8](repeating: 0, count: width * height)

        for y in 0..<height {
            let row = y * width
            var activeCount = 0
            let initEnd = min(width - 1, radius)
            for x in 0...initEnd {
                if src[row + x] > 0 { activeCount += 1 }
            }
            for x in 0..<width {
                if activeCount > 0 { temp[row + x] = 255 }
                let leftOut = x - radius
                if leftOut >= 0, src[row + leftOut] > 0 { activeCount -= 1 }
                let rightIn = x + radius + 1
                if rightIn < width, src[row + rightIn] > 0 { activeCount += 1 }
            }
        }

        for x in 0..<width {
            var activeCount = 0
            let initEnd = min(height - 1, radius)
            for y in 0...initEnd {
                if temp[y * width + x] > 0 { activeCount += 1 }
            }
            for y in 0..<height {
                if activeCount > 0 { dst[y * width + x] = 255 }
                let topOut = y - radius
                if topOut >= 0, temp[topOut * width + x] > 0 { activeCount -= 1 }
                let bottomIn = y + radius + 1
                if bottomIn < height, temp[bottomIn * width + x] > 0 { activeCount += 1 }
            }
        }

        return dst
    }

    private func renderUnifiedEraseMask(
        size: CGSize,
        cropRect: CGRect,
        fullImageSize: CGSize,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        let scaleX = size.width / max(1, cropRect.width)
        let scaleY = size.height / max(1, cropRect.height)
        let avgScale = (scaleX + scaleY) / 2.0

        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.setFillColor(UIColor.black.cgColor)
            cgCtx.fill(CGRect(origin: .zero, size: size))

            let fullMappedRect = CGRect(
                x: -cropRect.minX * scaleX,
                y: -cropRect.minY * scaleY,
                width: fullImageSize.width * scaleX,
                height: fullImageSize.height * scaleY
            )
            for obj in objectMasks {
                obj.maskImage.draw(in: fullMappedRect)
            }

            cgCtx.setStrokeColor(UIColor.white.cgColor)
            cgCtx.setFillColor(UIColor.white.cgColor)
            cgCtx.setLineCap(.round)
            cgCtx.setLineJoin(.round)

            for stroke in strokes {
                guard !stroke.normalizedPoints.isEmpty else { continue }
                let fullLineWidth = max(4.0, stroke.normalizedLineWidth * fullImageSize.width)
                let lineWidth = max(2.0, fullLineWidth * avgScale)
                cgCtx.setLineWidth(lineWidth)

                let fx = (stroke.normalizedPoints[0].x * fullImageSize.width - cropRect.minX) * scaleX
                let fy = (stroke.normalizedPoints[0].y * fullImageSize.height - cropRect.minY) * scaleY
                let first = CGPoint(x: fx, y: fy)

                if stroke.normalizedPoints.count == 1 {
                    let dotRect = CGRect(
                        x: first.x - lineWidth / 2,
                        y: first.y - lineWidth / 2,
                        width: lineWidth,
                        height: lineWidth
                    )
                    cgCtx.fillEllipse(in: dotRect)
                } else {
                    cgCtx.beginPath()
                    cgCtx.move(to: first)
                    for pt in stroke.normalizedPoints.dropFirst() {
                        let px = (pt.x * fullImageSize.width - cropRect.minX) * scaleX
                        let py = (pt.y * fullImageSize.height - cropRect.minY) * scaleY
                        cgCtx.addLine(to: CGPoint(x: px, y: py))
                    }
                    cgCtx.strokePath()
                }
            }
        }
    }

    private func makeMaskOverlayImage(
        fromEraseBytes bytes: [UInt8],
        width: Int,
        height: Int
    ) throws -> UIImage {
        let count = width * height
        var rgba = [UInt8](repeating: 0, count: count * 4)
        for i in 0..<count where bytes[i] > 0 {
            let base = i * 4
            rgba[base] = 255
            rgba[base + 1] = 255
            rgba[base + 2] = 255
            rgba[base + 3] = 255
        }

        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw InpainterError.imageProcessingFailed
        }
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.premultipliedLast.rawValue |
                CGBitmapInfo.byteOrder32Big.rawValue
        )
        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw InpainterError.imageProcessingFailed
        }
        return UIImage(cgImage: cgImage)
    }

    private func compositeCrop(
        aiCropResult: UIImage,
        onto original: UIImage,
        cropRect: CGRect,
        maskOverlay: UIImage
    ) -> UIImage {
        let fullSize = original.size
        let cropSize = cropRect.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let feather = max(3.0, min(10.0, fullSize.width * 0.0025))

        let alphaMask = UIGraphicsImageRenderer(size: cropSize, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.clear(CGRect(origin: .zero, size: cropSize))
            cgCtx.setShadow(offset: .zero, blur: feather, color: UIColor.white.cgColor)
            maskOverlay.draw(in: CGRect(origin: .zero, size: cropSize))
        }

        let maskedCropAI = UIGraphicsImageRenderer(size: cropSize, format: format).image { _ in
            alphaMask.draw(in: CGRect(origin: .zero, size: cropSize))
            aiCropResult.draw(
                in: CGRect(origin: .zero, size: cropSize),
                blendMode: .sourceIn,
                alpha: 1.0
            )
        }

        let opaqueFormat = UIGraphicsImageRendererFormat()
        opaqueFormat.scale = 1.0
        opaqueFormat.opaque = true

        return UIGraphicsImageRenderer(size: fullSize, format: opaqueFormat).image { _ in
            original.draw(in: CGRect(origin: .zero, size: fullSize))
            maskedCropAI.draw(in: cropRect)
        }
    }

    // MARK: - Image & Tensor Helpers
    private func normalizeOrientation(image: UIImage) -> UIImage {
        let pixelSize = CGSize(
            width: max(1, round(image.size.width * image.scale)),
            height: max(1, round(image.size.height * image.scale))
        )

        if image.imageOrientation == .up,
           image.scale == 1.0,
           let cg = image.cgImage,
           cg.width == Int(pixelSize.width),
           cg.height == Int(pixelSize.height) {
            return image
        }

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        return UIGraphicsImageRenderer(size: pixelSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: pixelSize))
        }
    }

    private func resizeImage(_ image: UIImage, maxDimension: CGFloat) -> UIImage {
        let origSize = image.size
        let maxSide = max(origSize.width, origSize.height)
        let scaleFactor = maxSide > maxDimension ? (maxDimension / maxSide) : 1.0

        let targetSize = CGSize(
            width: max(1, floor(origSize.width * scaleFactor)),
            height: max(1, floor(origSize.height * scaleFactor))
        )
        return resizeExact(image, targetSize: targetSize)
    }

    private func resizeExact(_ image: UIImage, targetSize: CGSize) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }

    private func extractRGBAPixels(from image: UIImage, width: Int, height: Int) throws -> [UInt8] {
        guard let cgImage = image.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo =
            CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        guard let context = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw InpainterError.imageProcessingFailed
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return rgba
    }

    private func makeNCHWUInt8RGBData(from image: UIImage, width: Int, height: Int) throws -> Data {
        let rgba = try extractRGBAPixels(from: image, width: width, height: height)
        let pixelCount = width * height
        var nchw = [UInt8](repeating: 0, count: pixelCount * 3)

        for i in 0..<pixelCount {
            let base = i * 4
            nchw[i] = rgba[base]
            nchw[pixelCount + i] = rgba[base + 1]
            nchw[2 * pixelCount + i] = rgba[base + 2]
        }
        return Data(nchw)
    }

    private func makeNCHWFloatRGBData(from image: UIImage, width: Int, height: Int) throws -> Data {
        let rgba = try extractRGBAPixels(from: image, width: width, height: height)
        let pixelCount = width * height
        var floats = [Float](repeating: 0, count: pixelCount * 3)

        for i in 0..<pixelCount {
            let base = i * 4
            floats[i] = Float(rgba[base]) / 255.0
            floats[pixelCount + i] = Float(rgba[base + 1]) / 255.0
            floats[2 * pixelCount + i] = Float(rgba[base + 2]) / 255.0
        }
        return floats.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func makeUIImage(fromNCHWUInt8Data data: Data, width: Int, height: Int) throws -> UIImage {
        let pixelCount = width * height
        guard data.count >= pixelCount * 3 else {
            throw InpainterError.inferenceFailed("Dữ liệu đầu ra không đủ kích thước.")
        }

        var rgba = [UInt8](repeating: 255, count: pixelCount * 4)
        data.withUnsafeBytes { rawBuffer in
            guard let ptr = rawBuffer.bindMemory(to: UInt8.self).baseAddress else { return }
            for i in 0..<pixelCount {
                let base = i * 4
                rgba[base] = ptr[i]
                rgba[base + 1] = ptr[pixelCount + i]
                rgba[base + 2] = ptr[2 * pixelCount + i]
                rgba[base + 3] = 255
            }
        }

        return try buildUIImage(fromRGBA: rgba, width: width, height: height)
    }

    private func makeUIImage(fromNCHWFloatData data: Data, width: Int, height: Int) throws -> UIImage {
        let pixelCount = width * height
        let expectedFloats = pixelCount * 3
        guard data.count >= expectedFloats * MemoryLayout<Float>.size else {
            throw InpainterError.inferenceFailed("Dữ liệu đầu ra LaMa không đủ kích thước.")
        }

        var floats = [Float](repeating: 0, count: expectedFloats)
        _ = floats.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, count: expectedFloats * MemoryLayout<Float>.size)
        }

        var rgba = [UInt8](repeating: 255, count: pixelCount * 4)
        for i in 0..<pixelCount {
            let base = i * 4
            rgba[base] = UInt8(min(max(floats[i], 0.0), 255.0))
            rgba[base + 1] = UInt8(min(max(floats[pixelCount + i], 0.0), 255.0))
            rgba[base + 2] = UInt8(min(max(floats[2 * pixelCount + i], 0.0), 255.0))
            rgba[base + 3] = 255
        }

        return try buildUIImage(fromRGBA: rgba, width: width, height: height)
    }

    private func buildUIImage(fromRGBA rgba: [UInt8], width: Int, height: Int) throws -> UIImage {
        let outData = Data(rgba)
        guard let provider = CGDataProvider(data: outData as CFData) else {
            throw InpainterError.imageProcessingFailed
        }

        let bitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.noneSkipLast.rawValue |
                CGBitmapInfo.byteOrder32Big.rawValue
        )
        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw InpainterError.imageProcessingFailed
        }

        return UIImage(cgImage: cgImage)
    }
}
