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

// MARK: - MobileSAM (Nhận diện & tách vật thể khi chạm)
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
        guard let path = Bundle.main.path(forResource: "sam_mask_decoder_single", ofType: "onnx") else {
            throw InpainterError.modelNotFound("sam_mask_decoder_single")
        }
        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)
        let session = try ORTSession(env: try getEnv(), modelPath: path, sessionOptions: options)
        self.decoderSession = session
        return session
    }

    private func ensureEmbeddings(for image: UIImage, imageID: UUID) throws -> (Data, Int, Int) {
        if cachedImageID == imageID, let data = cachedEmbeddingData, cachedEncWidth > 0, cachedEncHeight > 0 {
            return (data, cachedEncWidth, cachedEncHeight)
        }

        // Giải phóng decoder tạm thời khi chạy encoder để tối ưu RAM
        decoderSession = nil

        guard let encoderPath = Bundle.main.path(forResource: "mobile_sam_image_encoder", ofType: "onnx") else {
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
        let encoderSession = try ORTSession(env: try getEnv(), modelPath: encoderPath, sessionOptions: options)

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

    func detectObject(
        in image: UIImage,
        imageID: UUID,
        atNormalizedPoint normPoint: CGPoint
    ) async throws -> DetectedObjectMask? {
        let (embData, encW, encH) = try ensureEmbeddings(for: image, imageID: imageID)
        let decoder = try getDecoderSession()

        let embTensor = try ORTValue(
            tensorData: NSMutableData(data: embData),
            elementType: .float,
            shape: [1, 256, 64, 64]
        )

        let ptX = Float(min(max(normPoint.x, 0), 1) * CGFloat(encW))
        let ptY = Float(min(max(normPoint.y, 0), 1) * CGFloat(encH))
        let coordsData = floatsToData([ptX, ptY])
        let coordsTensor = try ORTValue(
            tensorData: NSMutableData(data: coordsData),
            elementType: .float,
            shape: [1, 1, 2]
        )

        let labelsTensor = try ORTValue(
            tensorData: NSMutableData(data: floatsToData([1.0])),
            elementType: .float,
            shape: [1, 1]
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
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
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

    private func buildDetectedMask(fromLogits data: Data, width: Int, height: Int) throws -> DetectedObjectMask? {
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

        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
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

    private func getSession(for model: InpaintingModel) throws -> ORTSession {
        if let activeSession, activeModel == model {
            return activeSession
        }

        activeSession = nil
        activeModel = nil

        guard let modelPath = Bundle.main.path(forResource: model.resourceName, ofType: "onnx") else {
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

        let session = try ORTSession(env: ortEnv, modelPath: modelPath, sessionOptions: options)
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

        let maskImage = renderMIGANMaskImage(width: width, height: height, strokes: strokes, objectMasks: objectMasks)

        let imageTensorData = try makeNCHWUInt8RGBData(from: workImage, width: width, height: height)
        let maskTensorData = try makeUInt8MaskData(from: maskImage, width: width, height: height)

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
            return autoreleasepool {
                compositeCrop(
                    aiCropResult: aiResult,
                    onto: fullResImage,
                    cropRect: CGRect(origin: .zero, size: fullResImage.size),
                    strokes: strokes,
                    objectMasks: objectMasks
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
        let cropRect = computeLaMaCropRect(imageSize: fullResImage.size, strokes: strokes, objectMasks: objectMasks)

        guard let fullCG = fullResImage.cgImage,
              let croppedCG = fullCG.cropping(to: cropRect) else {
            throw InpainterError.imageProcessingFailed
        }

        let croppedUI = UIImage(cgImage: croppedCG)
        let inputImage = resizeExact(croppedUI, targetSize: CGSize(width: modelSide, height: modelSide))
        let maskImage = renderLaMaMaskImage(
            targetSide: modelSide,
            cropRect: cropRect,
            fullImageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        let imageTensorData = try makeNCHWFloatRGBData(from: inputImage, width: modelSide, height: modelSide)
        let maskTensorData = try makeFloatMaskData(from: maskImage, width: modelSide, height: modelSide)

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
        let aiCropResult = try makeUIImage(fromNCHWFloatData: outputData, width: modelSide, height: modelSide)

        return autoreleasepool {
            compositeCrop(
                aiCropResult: aiCropResult,
                onto: fullResImage,
                cropRect: cropRect,
                strokes: strokes,
                objectMasks: objectMasks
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
            let halfWidth = max(4.0, stroke.normalizedLineWidth * w) * 0.65 + 12.0
            for pt in stroke.normalizedPoints {
                let px = pt.x * w
                let py = pt.y * h
                minX = min(minX, px - halfWidth)
                maxX = max(maxX, px + halfWidth)
                minY = min(minY, py - halfWidth)
                maxY = max(maxY, py + halfWidth)
            }
        }

        for obj in objectMasks {
            let pad: CGFloat = 16.0
            minX = min(minX, obj.normalizedBounds.minX * w - pad)
            maxX = max(maxX, obj.normalizedBounds.maxX * w + pad)
            minY = min(minY, obj.normalizedBounds.minY * h - pad)
            maxY = max(maxY, obj.normalizedBounds.maxY * h + pad)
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

    // MARK: - Image & Mask Helpers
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

    private func compositeCrop(
        aiCropResult: UIImage,
        onto original: UIImage,
        cropRect: CGRect,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> UIImage {
        let fullSize = original.size
        let cropSize = cropRect.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let feather = max(4.0, min(14.0, fullSize.width * 0.004))

        let alphaMask = UIGraphicsImageRenderer(size: cropSize, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.clear(CGRect(origin: .zero, size: cropSize))
            cgCtx.setShadow(offset: .zero, blur: feather, color: UIColor.white.cgColor)

            let fullTargetRect = CGRect(
                x: -cropRect.minX,
                y: -cropRect.minY,
                width: fullSize.width,
                height: fullSize.height
            )
            for obj in objectMasks {
                obj.maskImage.draw(in: fullTargetRect)
            }

            cgCtx.setStrokeColor(UIColor.white.cgColor)
            cgCtx.setFillColor(UIColor.white.cgColor)
            cgCtx.setLineCap(.round)
            cgCtx.setLineJoin(.round)

            for stroke in strokes {
                guard !stroke.normalizedPoints.isEmpty else { continue }
                let lineWidth = max(4.0, stroke.normalizedLineWidth * fullSize.width * 1.15)
                cgCtx.setLineWidth(lineWidth)

                let first = CGPoint(
                    x: stroke.normalizedPoints[0].x * fullSize.width - cropRect.minX,
                    y: stroke.normalizedPoints[0].y * fullSize.height - cropRect.minY
                )

                if stroke.normalizedPoints.count == 1 {
                    let rect = CGRect(
                        x: first.x - lineWidth / 2,
                        y: first.y - lineWidth / 2,
                        width: lineWidth,
                        height: lineWidth
                    )
                    cgCtx.fillEllipse(in: rect)
                } else {
                    cgCtx.beginPath()
                    cgCtx.move(to: first)
                    for pt in stroke.normalizedPoints.dropFirst() {
                        cgCtx.addLine(to: CGPoint(
                            x: pt.x * fullSize.width - cropRect.minX,
                            y: pt.y * fullSize.height - cropRect.minY
                        ))
                    }
                    cgCtx.strokePath()
                }
            }
        }

        let maskedCropAI = UIGraphicsImageRenderer(size: cropSize, format: format).image { _ in
            alphaMask.draw(in: CGRect(origin: .zero, size: cropSize))
            aiCropResult.draw(in: CGRect(origin: .zero, size: cropSize), blendMode: .sourceIn, alpha: 1.0)
        }

        let opaqueFormat = UIGraphicsImageRendererFormat()
        opaqueFormat.scale = 1.0
        opaqueFormat.opaque = true

        return UIGraphicsImageRenderer(size: fullSize, format: opaqueFormat).image { _ in
            original.draw(in: CGRect(origin: .zero, size: fullSize))
            maskedCropAI.draw(in: cropRect)
        }
    }

    // MI-GAN mask: nền Trắng (255 = giữ), nét Đen (0 = xóa)
    private func renderMIGANMaskImage(
        width: Int,
        height: Int,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> UIImage {
        let size = CGSize(width: width, height: height)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.setFillColor(UIColor.white.cgColor)
            cgCtx.fill(CGRect(origin: .zero, size: size))

            // Vẽ vùng vật thể MobileSAM (trắng -> đen bằng .difference, hơi nở nhẹ viền 4px để xóa sạch mép)
            let dilate = max(2.0, CGFloat(width) * 0.003)
            cgCtx.saveGState()
            cgCtx.setShadow(offset: .zero, blur: dilate, color: UIColor.white.cgColor)
            for obj in objectMasks {
                obj.maskImage.draw(in: CGRect(origin: .zero, size: size), blendMode: .difference, alpha: 1.0)
            }
            cgCtx.restoreGState()

            cgCtx.setStrokeColor(UIColor.black.cgColor)
            cgCtx.setFillColor(UIColor.black.cgColor)
            cgCtx.setLineCap(.round)
            cgCtx.setLineJoin(.round)

            for stroke in strokes {
                guard !stroke.normalizedPoints.isEmpty else { continue }
                let lineWidth = max(2.0, stroke.normalizedLineWidth * CGFloat(width))
                cgCtx.setLineWidth(lineWidth)

                let first = CGPoint(
                    x: stroke.normalizedPoints[0].x * CGFloat(width),
                    y: stroke.normalizedPoints[0].y * CGFloat(height)
                )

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
                        cgCtx.addLine(to: CGPoint(
                            x: pt.x * CGFloat(width),
                            y: pt.y * CGFloat(height)
                        ))
                    }
                    cgCtx.strokePath()
                }
            }
        }
    }

    // LaMa mask: nền Đen (0.0 = giữ), nét Trắng (1.0 = xóa)
    private func renderLaMaMaskImage(
        targetSide: Int,
        cropRect: CGRect,
        fullImageSize: CGSize,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> UIImage {
        let size = CGSize(width: targetSide, height: targetSide)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        let scaleX = CGFloat(targetSide) / cropRect.width
        let scaleY = CGFloat(targetSide) / cropRect.height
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
            cgCtx.saveGState()
            cgCtx.setShadow(offset: .zero, blur: 3.0, color: UIColor.white.cgColor)
            for obj in objectMasks {
                obj.maskImage.draw(in: fullMappedRect)
            }
            cgCtx.restoreGState()

            cgCtx.setStrokeColor(UIColor.white.cgColor)
            cgCtx.setFillColor(UIColor.white.cgColor)
            cgCtx.setLineCap(.round)
            cgCtx.setLineJoin(.round)

            for stroke in strokes {
                guard !stroke.normalizedPoints.isEmpty else { continue }
                let fullLineWidth = max(4.0, stroke.normalizedLineWidth * fullImageSize.width)
                let lineWidth = max(2.0, fullLineWidth * avgScale)
                cgCtx.setLineWidth(lineWidth)

                let first = CGPoint(
                    x: (stroke.normalizedPoints[0].x * fullImageSize.width - cropRect.minX) * scaleX,
                    y: (stroke.normalizedPoints[0].y * fullImageSize.height - cropRect.minY) * scaleY
                )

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
                        cgCtx.addLine(to: CGPoint(
                            x: (pt.x * fullImageSize.width - cropRect.minX) * scaleX,
                            y: (pt.y * fullImageSize.height - cropRect.minY) * scaleY
                        ))
                    }
                    cgCtx.strokePath()
                }
            }
        }
    }

    // MARK: - Tensor Conversion
    private func extractRGBAPixels(from image: UIImage, width: Int, height: Int) throws -> [UInt8] {
        guard let cgImage = image.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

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

    private func makeUInt8MaskData(from maskImage: UIImage, width: Int, height: Int) throws -> Data {
        let rgba = try extractRGBAPixels(from: maskImage, width: width, height: height)
        let pixelCount = width * height
        var maskBytes = [UInt8](repeating: 255, count: pixelCount)

        for i in 0..<pixelCount {
            maskBytes[i] = rgba[i * 4] < 128 ? 0 : 255
        }
        return Data(maskBytes)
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

    private func makeFloatMaskData(from maskImage: UIImage, width: Int, height: Int) throws -> Data {
        let rgba = try extractRGBAPixels(from: maskImage, width: width, height: height)
        let pixelCount = width * height
        var floats = [Float](repeating: 0, count: pixelCount)

        for i in 0..<pixelCount {
            floats[i] = rgba[i * 4] >= 128 ? 1.0 : 0.0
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

        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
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
