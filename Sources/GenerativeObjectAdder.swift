import UIKit
import CoreML
import StableDiffusion

actor GenerativeObjectAdder {
    func addObject(
        to image: UIImage,
        strokes: [EraseStroke],
        objectMasks: [DetectedObjectMask],
        englishPrompt: String,
        modelDirectoryURL: URL,
        strength: Float = 0.86,
        stepCount: Int = 15,
        onProgress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> UIImage {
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
        let resized512 = resizeExact(croppedUI, targetSize: CGSize(width: modelSide, height: modelSide))
        guard let startingCG = resized512.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        let mask512 = renderUnifiedMask(
            size: CGSize(width: modelSide, height: modelSide),
            cropRect: cropRect,
            fullImageSize: fullResImage.size,
            strokes: strokes,
            objectMasks: objectMasks
        )

        let mlConfig = MLModelConfiguration()
        // Dùng CPU + Neural Engine giúp tiết kiệm RAM tối đa trên máy 4GB (iPhone 11 Pro Max)
        mlConfig.computeUnits = .cpuAndNeuralEngine

        var pipeline: StableDiffusionPipeline? = try StableDiffusionPipeline(
            resourcesAt: modelDirectoryURL,
            controlNet: [],
            configuration: mlConfig,
            disableSafety: true,
            reduceMemory: true
        )

        defer {
            pipeline = nil
        }

        guard let activePipeline = pipeline else {
            throw InpainterError.inferenceFailed("Không khởi tạo được Stable Diffusion Pipeline.")
        }

        try activePipeline.loadResources()

        var sdConfig = StableDiffusionPipeline.Configuration(prompt: englishPrompt)
        sdConfig.negativePrompt = "blurry, deformed, distorted, low quality, artifact, ugly, watermark, text"
        sdConfig.startingImage = startingCG
        sdConfig.strength = strength
        sdConfig.stepCount = stepCount
        sdConfig.guidanceScale = 7.5
        sdConfig.imageCount = 1
        sdConfig.seed = UInt32.random(in: 0..<UInt32.max)

        let generated = try activePipeline.generateImages(configuration: sdConfig) { progress in
            onProgress(progress.step, progress.stepCount)
            return true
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
                maskOverlay: mask512
            )
        }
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

        let desiredSide = max(512.0, max(boxW, boxH) * 1.9)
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

    private func compositeCrop(
        generatedCrop: UIImage,
        onto original: UIImage,
        cropRect: CGRect,
        maskOverlay: UIImage
    ) -> UIImage {
        let fullSize = original.size
        let cropSize = cropRect.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let feather = max(8.0, min(20.0, cropSize.width * 0.025))

        let alphaMask = UIGraphicsImageRenderer(size: cropSize, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.clear(CGRect(origin: .zero, size: cropSize))
            cgCtx.setShadow(offset: .zero, blur: feather, color: UIColor.white.cgColor)
            maskOverlay.draw(in: CGRect(origin: .zero, size: cropSize))
        }

        let maskedGenerated = UIGraphicsImageRenderer(size: cropSize, format: format).image { _ in
            alphaMask.draw(in: CGRect(origin: .zero, size: cropSize))
            generatedCrop.draw(in: CGRect(origin: .zero, size: cropSize), blendMode: .sourceIn, alpha: 1.0)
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
           let cg = image.cgImage, cg.width == Int(pixelSize.width), cg.height == Int(pixelSize.height) {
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