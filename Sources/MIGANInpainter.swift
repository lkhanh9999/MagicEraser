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

        let normalizedImage = normalizeAndResize(image: image, maxDimension: maxDimension)
        let width = Int(normalizedImage.size.width)
        let height = Int(normalizedImage.size.height)

        guard width > 0, height > 0 else {
            throw InpainterError.imageProcessingFailed
        }

        let maskImage = renderMaskImage(width: width, height: height, strokes: strokes)

        let imageTensorData = try makeNCHWRGBData(from: normalizedImage, width: width, height: height)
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
        return try makeUIImage(fromNCHWRGBData: outputData, width: width, height: height)
    }

    private func normalizeAndResize(image: UIImage, maxDimension: CGFloat) -> UIImage {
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

        let renderer = UIGraphicsImageRenderer(size: targetSize, format: format)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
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