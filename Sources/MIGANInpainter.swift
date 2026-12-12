import UIKit
import OnnxRuntimeBindings

enum InpainterError: LocalizedError {
    case modelNotFound
    case imageProcessingFailed
    case inferenceFailed(String)

    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "Không tìm thấy file migan_pipeline_v2.onnx trong ứng dụng."
        case .imageProcessingFailed:
            return "Không thể xử lý dữ liệu ảnh."
        case .inferenceFailed(let msg):
            return "Lỗi khi chạy AI: \(msg)"
        }
    }
}

actor MIGANInpainter {
    private var env: ORTEnv?
    private var session: ORTSession?

    private func getSession() throws -> ORTSession {
        if let session { return session }

        guard let modelPath = Bundle.main.path(forResource: "migan_pipeline_v2", ofType: "onnx") else {
            throw InpainterError.modelNotFound
        }

        let ortEnv = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)

        let ortSession = try ORTSession(env: ortEnv, modelPath: modelPath, sessionOptions: options)
        self.env = ortEnv
        self.session = ortSession
        return ortSession
    }

    func inpaint(image: UIImage, strokes: [EraseStroke], maxDimension: CGFloat = 2048) async throws -> UIImage {
        let session = try getSession()

        // 1. Chuẩn hóa hướng xoay ở đúng độ phân giải gốc (VD: 3024 x 4032)
        let fullResImage = normalizeOrientation(image: image)
        let fullWidth = Int(fullResImage.size.width)
        let fullHeight = Int(fullResImage.size.height)

        guard fullWidth > 0, fullHeight > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        // 2. Thu nhỏ bản làm việc về maxDimension (2048) để chạy AI nhẹ RAM
        let needsDownscale = max(fullWidth, fullHeight) > Int(maxDimension)
        let workImage = needsDownscale
            ? resizeImage(fullResImage, maxDimension: maxDimension)
            : fullResImage

        let width = Int(workImage.size.width)
        let height = Int(workImage.size.height)

        guard width > 0, height > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        let maskImage = renderMaskImage(width: width, height: height, strokes: strokes)

        let imageTensorData = try makeNCHWRGBData(from: workImage, width: width, height: height)
        let maskTensorData = try makeMaskData(from: maskImage, width: width, height: height)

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
            throw InpainterError.inferenceFailed("Không nhận được kết quả 'result' từ mô hình.")
        }

        let outputData = try resultTensor.tensorData() as Data
        let aiResult = try makeUIImage(fromNCHWRGBData: outputData, width: width, height: height)

        // 3. Nếu ảnh gốc lớn hơn 2048, chỉ ghép vùng vừa xóa lên ảnh gốc để giữ nguyên 12 MP
        if needsDownscale {
            return autoreleasepool {
                composite(aiResult: aiResult, onto: fullResImage, strokes: strokes)
            }
        } else {
            return aiResult
        }
    }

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

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }

    private func composite(aiResult: UIImage, onto original: UIImage, strokes: [EraseStroke]) -> UIImage {
        let size = original.size
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false

        let feather = max(4.0, min(14.0, size.width * 0.004))

        // Tạo mask alpha có viền mờ tự nhiên ở kích thước ảnh gốc
        let alphaMask = UIGraphicsImageRenderer(size: size, format: format).image { context in
            let cgCtx = context.cgContext
            cgCtx.clear(CGRect(origin: .zero, size: size))
            cgCtx.setShadow(offset: .zero, blur: feather, color: UIColor.black.cgColor)
            cgCtx.setStrokeColor(UIColor.black.cgColor)
            cgCtx.setFillColor(UIColor.black.cgColor)
            cgCtx.setLineCap(.round)
            cgCtx.setLineJoin(.round)

            for stroke in strokes {
                guard !stroke.normalizedPoints.isEmpty else { continue }
                let lineWidth = max(4.0, stroke.normalizedLineWidth * size.width * 1.15)
                cgCtx.setLineWidth(lineWidth)

                let first = CGPoint(
                    x: stroke.normalizedPoints[0].x * size.width,
                    y: stroke.normalizedPoints[0].y * size.height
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
                            x: pt.x * size.width,
                            y: pt.y * size.height
                        ))
                    }
                    cgCtx.strokePath()
                }
            }
        }

        // Lọc lấy đúng phần ảnh AI bên trong vùng nét tô
        let maskedAI = UIGraphicsImageRenderer(size: size, format: format).image { _ in
            alphaMask.draw(in: CGRect(origin: .zero, size: size))
            aiResult.draw(in: CGRect(origin: .zero, size: size), blendMode: .sourceIn, alpha: 1.0)
        }

        // Dán đè lên ảnh gốc 12 MP
        let opaqueFormat = UIGraphicsImageRendererFormat()
        opaqueFormat.scale = 1.0
        opaqueFormat.opaque = true

        return UIGraphicsImageRenderer(size: size, format: opaqueFormat).image { _ in
            original.draw(in: CGRect(origin: .zero, size: size))
            maskedAI.draw(in: CGRect(origin: .zero, size: size))
        }
    }

    private func renderMaskImage(width: Int, height: Int, strokes: [EraseStroke]) -> UIImage {
        let size = CGSize(width: width, height: height)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true

        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        return renderer.image { context in
            let cgCtx = context.cgContext
            cgCtx.setFillColor(UIColor.white.cgColor)
            cgCtx.fill(CGRect(origin: .zero, size: size))

            cgCtx.setStrokeColor(UIColor.black.cgColor)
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
                    cgCtx.setFillColor(UIColor.black.cgColor)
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

    private func makeNCHWRGBData(from image: UIImage, width: Int, height: Int) throws -> Data {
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

    private func makeMaskData(from maskImage: UIImage, width: Int, height: Int) throws -> Data {
        let rgba = try extractRGBAPixels(from: maskImage, width: width, height: height)
        let pixelCount = width * height
        var maskBytes = [UInt8](repeating: 255, count: pixelCount)

        for i in 0..<pixelCount {
            maskBytes[i] = rgba[i * 4] < 128 ? 0 : 255
        }
        return Data(maskBytes)
    }

    private func makeUIImage(fromNCHWRGBData data: Data, width: Int, height: Int) throws -> UIImage {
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