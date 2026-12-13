import UIKit
import OnnxRuntimeBindings

struct TextDetectionResult {
    let mask: DetectedObjectMask
    let componentBoxes: [CGRect]
}

actor TextMaskDetector {
    private let inputSide = 352
    private var env: ORTEnv?
    private var session: ORTSession?
    private var tokenizer: CLIPTokenizer?

    func releaseSession() {
        session = nil
    }

    private func getSession() throws -> ORTSession {
        if let session { return session }
        guard let modelPath = Bundle.main.path(forResource: "clipseg_rd64_quantized", ofType: "onnx") else {
            throw InpainterError.modelNotFound("clipseg_rd64_quantized")
        }
        let ortEnv: ORTEnv
        if let env {
            ortEnv = env
        } else {
            ortEnv = try ORTEnv(loggingLevel: .warning)
            self.env = ortEnv
        }

        let options = try ORTSessionOptions()
        try options.setGraphOptimizationLevel(.all)
        let newSession = try ORTSession(env: ortEnv, modelPath: modelPath, sessionOptions: options)
        self.session = newSession
        return newSession
    }

    private func getTokenizer() throws -> CLIPTokenizer {
        if let tokenizer { return tokenizer }
        let tok = try CLIPTokenizer()
        self.tokenizer = tok
        return tok
    }

    func detectMask(
        in image: UIImage,
        phrases: [String],
        threshold: Float = 0.36
    ) async throws -> TextDetectionResult? {
        let validPhrases = phrases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !validPhrases.isEmpty else { return nil }

        let session = try getSession()
        let tokenizer = try getTokenizer()

        let pixelData = try makeCLIPSegPixelData(from: image)
        let pixelShape: [NSNumber] = [1, 3, NSNumber(value: inputSide), NSNumber(value: inputSide)]
        let pixelTensor = try ORTValue(
            tensorData: NSMutableData(data: pixelData),
            elementType: .float,
            shape: pixelShape
        )

        let outName = (try? session.outputNames().first) ?? "logits"
        let count = inputSide * inputSide
        var maxProbs = [Float](repeating: 0, count: count)

        for phrase in validPhrases {
            let encoded = tokenizer.encode(phrase)

            let idsData = encoded.inputIDs.withUnsafeBufferPointer { Data(buffer: $0) }
            let maskData = encoded.attentionMask.withUnsafeBufferPointer { Data(buffer: $0) }

            let idsTensor = try ORTValue(
                tensorData: NSMutableData(data: idsData),
                elementType: .int64,
                shape: [1, NSNumber(value: CLIPTokenizer.maxLength)]
            )
            let attTensor = try ORTValue(
                tensorData: NSMutableData(data: maskData),
                elementType: .int64,
                shape: [1, NSNumber(value: CLIPTokenizer.maxLength)]
            )

            let outputs = try session.run(
                withInputs: [
                    "input_ids": idsTensor,
                    "pixel_values": pixelTensor,
                    "attention_mask": attTensor
                ],
                outputNames: Set([outName]),
                runOptions: nil
            )

            guard let logitsTensor = outputs[outName] else {
                throw InpainterError.inferenceFailed("Không nhận được kết quả logits từ CLIPSeg.")
            }

            let logitsData = try logitsTensor.tensorData() as Data
            guard logitsData.count >= count * MemoryLayout<Float>.size else {
                throw InpainterError.inferenceFailed("Kích thước đầu ra CLIPSeg không hợp lệ.")
            }

            var logits = [Float](repeating: 0, count: count)
            _ = logits.withUnsafeMutableBytes { dst in
                logitsData.copyBytes(to: dst, count: count * MemoryLayout<Float>.size)
            }

            for i in 0..<count {
                let p = 1.0 / (1.0 + exp(-logits[i]))
                if p > maxProbs[i] {
                    maxProbs[i] = p
                }
            }
        }

        return try buildResult(fromProbs: maxProbs, threshold: threshold)
    }

    private func makeCLIPSegPixelData(from image: UIImage) throws -> Data {
        let upright = normalizeUpright(image)
        guard let cgImage = upright.cgImage else {
            throw InpainterError.imageProcessingFailed
        }

        var rgba = [UInt8](repeating: 0, count: inputSide * inputSide * 4)
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba,
            width: inputSide,
            height: inputSide,
            bitsPerComponent: 8,
            bytesPerRow: inputSide * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo
        ) else {
            throw InpainterError.imageProcessingFailed
        }

        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: inputSide, height: inputSide))

        let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
        let std: [Float] = [0.26862954, 0.26130258, 0.27577711]
        let pixelCount = inputSide * inputSide
        var floats = [Float](repeating: 0, count: pixelCount * 3)

        for i in 0..<pixelCount {
            let base = i * 4
            floats[i] = (Float(rgba[base]) / 255.0 - mean[0]) / std[0]
            floats[pixelCount + i] = (Float(rgba[base + 1]) / 255.0 - mean[1]) / std[1]
            floats[2 * pixelCount + i] = (Float(rgba[base + 2]) / 255.0 - mean[2]) / std[2]
        }

        return floats.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func normalizeUpright(_ image: UIImage) -> UIImage {
        let pixelSize = CGSize(
            width: max(1, round(image.size.width * image.scale)),
            height: max(1, round(image.size.height * image.scale))
        )
        if image.imageOrientation == .up, image.scale == 1.0, image.cgImage != nil {
            return image
        }
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        return UIGraphicsImageRenderer(size: pixelSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: pixelSize))
        }
    }

    private func buildResult(fromProbs probs: [Float], threshold: Float) throws -> TextDetectionResult? {
        let w = inputSide
        let h = inputSide
        let count = w * h

        var binary = [UInt8](repeating: 0, count: count)
        var rgba = [UInt8](repeating: 0, count: count * 4)
        var minX = w, maxX = -1, minY = h, maxY = -1
        var activeCount = 0

        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                if probs[idx] >= threshold {
                    binary[idx] = 1
                    let base = idx * 4
                    rgba[base] = 255
                    rgba[base + 1] = 255
                    rgba[base + 2] = 255
                    rgba[base + 3] = 255

                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
                    activeCount += 1
                }
            }
        }

        guard activeCount >= 12, maxX >= minX, maxY >= minY else {
            return nil
        }

        let boxes = extractConnectedBoxes(binary: binary, width: w, height: h)

        let outData = Data(rgba)
        guard let provider = CGDataProvider(data: outData as CFData) else {
            throw InpainterError.imageProcessingFailed
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        guard let cgImage = CGImage(
            width: w,
            height: h,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: w * 4,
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
            x: CGFloat(minX) / CGFloat(w),
            y: CGFloat(minY) / CGFloat(h),
            width: CGFloat(maxX - minX + 1) / CGFloat(w),
            height: CGFloat(maxY - minY + 1) / CGFloat(h)
        )

        let mask = DetectedObjectMask(maskImage: UIImage(cgImage: cgImage), normalizedBounds: bounds)
        return TextDetectionResult(mask: mask, componentBoxes: boxes)
    }

    private func extractConnectedBoxes(binary: [UInt8], width: Int, height: Int) -> [CGRect] {
        var visited = [UInt8](repeating: 0, count: width * height)
        var results: [(area: Int, rect: CGRect)] = []
        var queue: [Int] = []

        for startIdx in 0..<(width * height) {
            if binary[startIdx] == 0 || visited[startIdx] == 1 { continue }
            visited[startIdx] = 1
            queue.removeAll(keepingCapacity: true)
            queue.append(startIdx)

            var head = 0
            var minX = width, maxX = -1, minY = height, maxY = -1
            var area = 0

            while head < queue.count {
                let idx = queue[head]
                head += 1
                let x = idx % width
                let y = idx / width

                minX = min(minX, x)
                maxX = max(maxX, x)
                minY = min(minY, y)
                maxY = max(maxY, y)
                area += 1

                let neighbors = [
                    x > 0 ? idx - 1 : -1,
                    x + 1 < width ? idx + 1 : -1,
                    y > 0 ? idx - width : -1,
                    y + 1 < height ? idx + width : -1
                ]

                for nIdx in neighbors where nIdx >= 0 {
                    if binary[nIdx] == 1 && visited[nIdx] == 0 {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                    }
                }
            }

            if area >= 16 {
                let rect = CGRect(
                    x: CGFloat(minX) / CGFloat(width),
                    y: CGFloat(minY) / CGFloat(height),
                    width: CGFloat(maxX - minX + 1) / CGFloat(width),
                    height: CGFloat(maxY - minY + 1) / CGFloat(height)
                )
                results.append((area, rect))
            }
        }

        return results.sorted { $0.area > $1.area }.prefix(3).map { $0.rect }
    }
}