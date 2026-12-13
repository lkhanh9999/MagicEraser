import UIKit
import CoreML
import CoreImage
import StableDiffusion
import os

enum SDComputePreference: String, CaseIterable, Identifiable {
    case neuralEngine
    case gpuFallback

    var id: String { rawValue }

    var title: String {
        switch self {
        case .neuralEngine: return "Neural Engine (Nhanh nhất)"
        case .gpuFallback: return "CPU + GPU (Ổn định RAM cho iOS 16)"
        }
    }

    var mlComputeUnits: MLComputeUnits {
        switch self {
        case .neuralEngine: return .cpuAndNeuralEngine
        case .gpuFallback: return .cpuAndGPU
        }
    }
}

enum SDGenerationCreativity: String, CaseIterable, Identifiable {
    case natural
    case balanced
    case creative

    var id: String { rawValue }

    var title: String {
        switch self {
        case .natural: return "Tự nhiên"
        case .balanced: return "Cân bằng"
        case .creative: return "Tự do"
        }
    }

    var strength: Float {
        switch self {
        case .natural: return 0.84
        case .balanced: return 0.90
        case .creative: return 0.95
        }
    }

    var stepCount: Int {
        switch self {
        case .natural: return 13
        case .balanced: return 15
        case .creative: return 18
        }
    }
}

final class SDGenerationCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    var isCancelled: Bool {
        lock.lock()
        let value = cancelled
        lock.unlock()
        return value
    }
}

enum SDAdderError: LocalizedError {
    case cancelled
    case lowMemory(availableMB: Int)

    var errorDescription: String? {
        switch self {
        case .cancelled:
            return "Đã hủy tạo vật thể."
        case .lowMemory(let mb):
            return "RAM khả dụng còn thấp (\(mb) MB). Hãy đóng bớt app nền rồi thử lại."
        }
    }
}

actor GenerativeObjectAdder {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func availableMemoryMB() -> Int {
        Int(os_proc_available_memory() / (1024 * 1024))
    }

    func addObject(
        to image: UIImage,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask],
        englishPrompt: String,
        modelDirectoryURL: URL,
        creativity: SDGenerationCreativity = .balanced,
        computePreference: SDComputePreference = .neuralEngine,
        cancelToken: SDGenerationCancelToken? = nil,
        onProgress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> UIImage {
        let freeMB = Self.availableMemoryMB()
        if freeMB > 0 && freeMB < 650 {
            throw SDAdderError.lowMemory(availableMB: freeMB)
        }

        let fullResImage = normalizeOrientation(image: image)
        guard fullResImage.size.width > 0, fullResImage.size.height > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        let cropRect = computeCropRect(
            imageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        guard let fullCG = fullResImage.cgImage,
              let croppedCG = fullCG.cropping(to: cropRect) else {
            throw InpainterError.imageProcessingFailed
        }

        let modelSide = 512
        let croppedUI = UIImage(cgImage: croppedCG)
        let resized512 = resizeExact(
            croppedUI,
            targetSize: CGSize(width: modelSide, height: modelSide)
        )

        let mask512 = renderUnifiedMask(
            size: CGSize(width: modelSide, height: modelSide),
            cropRect: cropRect,
            fullImageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        let preparedStartUI = prepareMaskedStartingImage(
            crop512: resized512,
            mask512: mask512
        ) ?? resized512

        guard let startingCG = preparedStartUI.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        if cancelToken?.isCancelled == true {
            throw SDAdderError.cancelled
        }

        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computePreference.mlComputeUnits

        var pipeline: StableDiffusionPipeline? = try StableDiffusionPipeline(
            resourcesAt: modelDirectoryURL,
            controlNet: [],
            configuration: mlConfig,
            disableSafety: true,
            reduceMemory: true
        )

        defer {
            pipeline?.unloadResources()
            pipeline = nil
        }

        guard let activePipeline = pipeline else {
            throw InpainterError.inferenceFailed(
                "Không khởi tạo được Stable Diffusion Pipeline."
            )
        }

        try activePipeline.loadResources()

        if cancelToken?.isCancelled == true {
            throw SDAdderError.cancelled
        }

        var sdConfig = StableDiffusionPipeline.Configuration(prompt: englishPrompt)
        sdConfig.negativePrompt =
            "blurry, deformed, distorted, disfigured, bad anatomy, " +
            "low quality, pixelated, artifact, watermark, text, signature, oversaturated"
        sdConfig.startingImage = startingCG
        sdConfig.strength = creativity.strength
        sdConfig.stepCount = creativity.stepCount
        sdConfig.guidanceScale = 7.5
        sdConfig.schedulerType = .dpmSolverMultistepScheduler
        sdConfig.imageCount = 1
        sdConfig.seed = UInt32.random(in: 0..<UInt32.max)

        let generated = try activePipeline.generateImages(configuration: sdConfig) { progress in
            onProgress(progress.step, progress.stepCount)
            return !(cancelToken?.isCancelled ?? false)
        }

        if cancelToken?.isCancelled == true {
            throw SDAdderError.cancelled
        }

        guard let resultCG = generated.compactMap({ $0 }).first else {
            throw InpainterError.inferenceFailed("Không tạo được ảnh từ Stable Diffusion.")
        }

        let generatedUI = UIImage(cgImage: resultCG)
        return autoreleasepool {
            compositeCrop(
                generatedCrop: generatedUI,
                onto: fullResImage,
                cropRect: cropRect,
                maskOverlay512: mask512
            )
        }
    }

    private func prepareMaskedStartingImage(crop512: UIImage, mask512: UIImage) -> UIImage? {
        guard let inputCG = crop512.cgImage, let maskCG = mask512.cgImage else { return nil }
        let inputCI = CIImage(cgImage: inputCG)
        let extent = inputCI.extent

        let blurredCI = inputCI
            .clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 26.0])
            .cropped(to: extent)

        let softNoise = CIFilter(name: "CIRandomGenerator")?.outputImage?
            .cropped(to: extent)
            .applyingFilter("CIColorControls", parameters: [
                kCIInputSaturationKey: 0.25,
                kCIInputContrastKey: 0.15
            ])
            .applyingFilter("CIColorMatrix", parameters: [
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0.08)
            ])

        let filledCI: CIImage
        if let softNoise {
            filledCI = softNoise.composited(over: blurredCI).cropped(to: extent)
        } else {
            filledCI = blurredCI
        }

        let rawMaskCI = CIImage(cgImage: maskCG)
        let alphaToGray = rawMaskCI.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 1),
            "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 1)
        ])

        let softMaskCI = alphaToGray
            .clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 6.0])
            .cropped(to: extent)

        let blended = filledCI.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: inputCI,
            kCIInputMaskImageKey: softMaskCI
        ])

        guard let outCG = ciContext.createCGImage(blended, from: extent) else { return nil }
        return UIImage(cgImage: outCG)
    }

    private func computeCropRect(
        imageSize: CGSize,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> CGRect {
        let w = imageSize.width
        let h = imageSize.height

        var minX = w, maxX: CGFloat = 0
        var minY = h, maxY: CGFloat = 0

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

        let objPad = max(24.0, w * 0.025)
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

        let desiredSide = max(512.0, max(boxW, boxH) * 1.85)
        let side = min(min(w, h), desiredSide)

        var originX = centerX - side / 2
        var originY = centerY - side / 2
        originX = min(max(0, originX), w - side)
        originY = min(max(0, originY), h - side)

        return CGRect(
            x: floor(originX),
            y: floor(originY),
            width: max(1, floor(side)),
            height: max(1, floor(side))
        )
    }

    private func renderUnifiedMask(
        size: CGSize,
        cropRect: CGRect,
        fullImageSize: CGSize,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask]
    ) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let scaleX = size.width / max(1, cropRect.width)
        let scaleY = size.height / max(1, cropRect.height)
        let avgScale = (scaleX + scaleY) / 2.0

        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.clear(CGRect(origin: .zero, size: size))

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

                let firstX = (stroke.normalizedPoints[0].x * fullImageSize.width - cropRect.minX) * scaleX
                let firstY = (stroke.normalizedPoints[0].y * fullImageSize.height - cropRect.minY) * scaleY
                let first = CGPoint(x: firstX, y: firstY)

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

    private func compositeCrop(
        generatedCrop: UIImage,
        onto original: UIImage,
        cropRect: CGRect,
        maskOverlay512: UIImage
    ) -> UIImage {
        let fullSize = original.size
        let cropSize = cropRect.size

        let featheredMaskUI: UIImage = {
            guard let maskCG = maskOverlay512.cgImage else { return maskOverlay512 }
            let rawMaskCI = CIImage(cgImage: maskCG)
            let extent = rawMaskCI.extent
            let blurred = rawMaskCI
                .clampedToExtent()
                .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 7.0])
                .cropped(to: extent)
            if let outCG = ciContext.createCGImage(blurred, from: extent) {
                return UIImage(cgImage: outCG)
            }
            return maskOverlay512
        }()

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let maskedGenerated = UIGraphicsImageRenderer(size: cropSize, format: format).image { _ in
            featheredMaskUI.draw(in: CGRect(origin: .zero, size: cropSize))
            generatedCrop.draw(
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
            maskedGenerated.draw(in: cropRect)
        }
    }

    private func normalizeOrientation(image: UIImage) -> UIImage {
        let pixelSize = CGSize(
            width: max(1, round(image.size.width * image.scale)),
            height: max(1, round(image.size.height * image.scale))
        )
        if image.imageOrientation == .up, image.scale == 1.0,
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

    private func resizeExact(_ image: UIImage, targetSize: CGSize) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }
}
