import Foundation
import SwiftUI
import UIKit

private final class FileDownloadDelegate: NSObject, URLSessionDownloadDelegate {
    private var onProgress: (@Sendable (Int64) -> Void)?
    private var continuation: CheckedContinuation<URL, Error>?

    func download(
        from url: URL,
        sessionConfig: URLSessionConfiguration,
        onProgress: @escaping @Sendable (Int64) -> Void
    ) async throws -> URL {
        self.onProgress = onProgress
        let session = URLSession(
            configuration: sessionConfig,
            delegate: self,
            delegateQueue: nil
        )
        defer { session.finishTasksAndInvalidate() }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                self.continuation = cont
                let task = session.downloadTask(with: url)
                task.resume()
            }
        } onCancel: {
            session.invalidateAndCancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        onProgress?(totalBytesWritten)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        if let http = downloadTask.response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            continuation?.resume(throwing: URLError(.badServerResponse))
            continuation = nil
            return
        }

        let safeTemp = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".tmp")
        do {
            if FileManager.default.fileExists(atPath: safeTemp.path) {
                try FileManager.default.removeItem(at: safeTemp)
            }
            try FileManager.default.moveItem(at: location, to: safeTemp)
            continuation?.resume(returning: safeTemp)
        } catch {
            continuation?.resume(throwing: error)
        }
        continuation = nil
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        if let error {
            continuation?.resume(throwing: error)
            continuation = nil
        }
    }
}

@MainActor
final class SDModelManager: ObservableObject {
    @Published var isInstalled: Bool = false
    @Published var isDownloading: Bool = false
    @Published var progress: Double = 0
    @Published var statusText: String = ""
    @Published var errorMessage: String?

    @AppStorage("sd_compute_preference")
    var computePreferenceRaw: String = SDComputePreference.neuralEngine.rawValue

    var computePreference: SDComputePreference {
        get { SDComputePreference(rawValue: computePreferenceRaw) ?? .neuralEngine }
        set { computePreferenceRaw = newValue.rawValue }
    }

    private var downloadTask: Task<Void, Never>?

    private let repoID = "apple/coreml-stable-diffusion-v1-5"
    private let subPath = "split_einsum/compiled"

    var documentsModelURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("SDModel", isDirectory: true)
    }

    var activeModelURL: URL? {
        if Self.isValidModelDirectory(documentsModelURL) {
            return documentsModelURL
        }
        if let bundleURL = Bundle.main.url(forResource: "SDModel", withExtension: nil),
           Self.isValidModelDirectory(bundleURL) {
            return bundleURL
        }
        return nil
    }

    init() {
        refreshStatus()
    }

    func refreshStatus() {
        isInstalled = activeModelURL != nil
    }

    static func isValidModelDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        let required = [
            "TextEncoder.mlmodelc",
            "VAEDecoder.mlmodelc",
            "VAEEncoder.mlmodelc",
            "vocab.json",
            "merges.txt"
        ]
        for item in required {
            if !fm.fileExists(atPath: url.appendingPathComponent(item).path) {
                return false
            }
        }
        let hasSingleUnet = fm.fileExists(
            atPath: url.appendingPathComponent("Unet.mlmodelc").path
        )
        let hasChunkedUnet = fm.fileExists(
            atPath: url.appendingPathComponent("UnetChunk1.mlmodelc").path
        ) && fm.fileExists(
            atPath: url.appendingPathComponent("UnetChunk2.mlmodelc").path
        )
        return hasSingleUnet || hasChunkedUnet
    }

    private func pruneUnneededFiles(in directory: URL) {
        let fm = FileManager.default
        let hasChunks = fm.fileExists(
            atPath: directory.appendingPathComponent("UnetChunk1.mlmodelc").path
        ) && fm.fileExists(
            atPath: directory.appendingPathComponent("UnetChunk2.mlmodelc").path
        )

        if hasChunks {
            let unchunked = directory.appendingPathComponent("Unet.mlmodelc")
            if fm.fileExists(atPath: unchunked.path) {
                try? fm.removeItem(at: unchunked)
            }
        }

        let safety = directory.appendingPathComponent("SafetyChecker.mlmodelc")
        if fm.fileExists(atPath: safety.path) {
            try? fm.removeItem(at: safety)
        }
    }

    func importFolder(from securityScopedURL: URL) {
        errorMessage = nil
        let accessed = securityScopedURL.startAccessingSecurityScopedResource()
        defer {
            if accessed { securityScopedURL.stopAccessingSecurityScopedResource() }
        }

        do {
            guard Self.isValidModelDirectory(securityScopedURL) else {
                errorMessage =
                    "Thư mục không hợp lệ. Cần chứa TextEncoder.mlmodelc, " +
                    "Unet(Chunk1&2).mlmodelc, VAEEncoder.mlmodelc, " +
                    "VAEDecoder.mlmodelc, vocab.json, merges.txt."
                return
            }

            let fm = FileManager.default
            if fm.fileExists(atPath: documentsModelURL.path) {
                try fm.removeItem(at: documentsModelURL)
            }
            try fm.copyItem(at: securityScopedURL, to: documentsModelURL)
            pruneUnneededFiles(in: documentsModelURL)
            refreshStatus()
            statusText = "Đã nhập model offline thành công!"
        } catch {
            errorMessage = "Lỗi nhập thư mục: \(error.localizedDescription)"
        }
    }

    func deleteModel() {
        do {
            if FileManager.default.fileExists(atPath: documentsModelURL.path) {
                try FileManager.default.removeItem(at: documentsModelURL)
            }
            refreshStatus()
            statusText = "Đã xóa model để giải phóng bộ nhớ."
        } catch {
            errorMessage = "Không thể xóa model: \(error.localizedDescription)"
        }
    }

    func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        isDownloading = false
        UIApplication.shared.isIdleTimerDisabled = false
        statusText = "Đã hủy tải."
    }

    func startDownload() {
        guard !isDownloading else { return }
        errorMessage = nil
        isDownloading = true
        progress = 0
        statusText = "Đang lấy danh sách file từ Hugging Face..."
        UIApplication.shared.isIdleTimerDisabled = true

        downloadTask = Task {
            defer {
                UIApplication.shared.isIdleTimerDisabled = false
            }

            do {
                let apiString =
                    "https://huggingface.co/api/models/\(repoID)/tree/main/\(subPath)?recursive=true"
                guard let apiURL = URL(string: apiString) else {
                    throw URLError(.badURL)
                }

                let (jsonData, response) = try await URLSession.shared.data(from: apiURL)
                guard let http = response as? HTTPURLResponse,
                      (200..<300).contains(http.statusCode) else {
                    throw URLError(.badServerResponse)
                }

                struct HFEntry: Decodable {
                    let type: String
                    let path: String
                    let size: Int64?
                }

                let entries = try JSONDecoder().decode([HFEntry].self, from: jsonData)
                let allFiles = entries.filter { $0.type == "file" }
                let prefix = subPath + "/"

                let hasChunkedUnet =
                    allFiles.contains { $0.path.contains("UnetChunk1.mlmodelc/") } &&
                    allFiles.contains { $0.path.contains("UnetChunk2.mlmodelc/") }

                let files = allFiles.filter { entry in
                    let rel = entry.path.hasPrefix(prefix)
                        ? String(entry.path.dropFirst(prefix.count))
                        : entry.path
                    if rel.hasPrefix("SafetyChecker.mlmodelc/") { return false }
                    if rel.hasSuffix(".DS_Store") || rel.hasSuffix(".gitattributes") { return false }
                    if hasChunkedUnet && rel.hasPrefix("Unet.mlmodelc/") { return false }
                    return true
                }

                let totalBytes = max(1, files.reduce(Int64(0)) { $0 + ($1.size ?? 0) })
                let totalGBText = String(
                    format: "%.2f GB",
                    Double(totalBytes) / (1024 * 1024 * 1024)
                )

                let fm = FileManager.default
                let tempRoot = fm.temporaryDirectory
                    .appendingPathComponent("SDModelDownload", isDirectory: true)
                if fm.fileExists(atPath: tempRoot.path) {
                    try fm.removeItem(at: tempRoot)
                }
                try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)

                let sessionConfig = URLSessionConfiguration.default
                sessionConfig.timeoutIntervalForRequest = 60
                sessionConfig.timeoutIntervalForResource = 3600
                sessionConfig.waitsForConnectivity = true

                var completedBytes: Int64 = 0
                let totalFileCount = files.count

                for (index, entry) in files.enumerated() {
                    try Task.checkCancellation()

                    let relativePath = entry.path.hasPrefix(prefix)
                        ? String(entry.path.dropFirst(prefix.count))
                        : entry.path
                    let fileName = URL(fileURLWithPath: relativePath).lastPathComponent
                    let baseCompleted = completedBytes

                    let encodedPath = entry.path.addingPercentEncoding(
                        withAllowedCharacters: .urlPathAllowed
                    ) ?? entry.path
                    let urlString = "https://huggingface.co/\(repoID)/resolve/main/\(encodedPath)"
                    guard let fileURL = URL(string: urlString) else { continue }

                    let downloader = FileDownloadDelegate()
                    let downloadedTmp = try await downloader.download(
                        from: fileURL,
                        sessionConfig: sessionConfig
                    ) { [weak self] written in
                        Task { @MainActor in
                            guard let self else { return }
                            let currentTotal = baseCompleted + written
                            self.progress = min(1.0, Double(currentTotal) / Double(totalBytes))
                            let currentMB = Double(currentTotal) / (1024 * 1024)
                            self.statusText = String(
                                format: "Đang tải (%d/%d): %@ • %.0f MB / %@",
                                index + 1,
                                totalFileCount,
                                fileName,
                                currentMB,
                                totalGBText
                            )
                        }
                    }

                    let destFile = tempRoot.appendingPathComponent(relativePath)
                    try fm.createDirectory(
                        at: destFile.deletingLastPathComponent(),
                        withIntermediateDirectories: true
                    )
                    if fm.fileExists(atPath: destFile.path) {
                        try fm.removeItem(at: destFile)
                    }
                    try fm.moveItem(at: downloadedTmp, to: destFile)

                    completedBytes += entry.size ?? 0
                    progress = min(1.0, Double(completedBytes) / Double(totalBytes))
                }

                pruneUnneededFiles(in: tempRoot)

                if fm.fileExists(atPath: documentsModelURL.path) {
                    try fm.removeItem(at: documentsModelURL)
                }
                try fm.moveItem(at: tempRoot, to: documentsModelURL)

                isDownloading = false
                refreshStatus()
                statusText = "Đã cài xong! Có thể Thêm vật thể 100% offline."
            } catch is CancellationError {
                isDownloading = false
            } catch {
                isDownloading = false
                errorMessage = "Lỗi tải model: \(error.localizedDescription)"
            }
        }
    }
}
