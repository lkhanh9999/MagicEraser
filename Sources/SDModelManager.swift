import Foundation
import SwiftUI

@MainActor
final class SDModelManager: ObservableObject {
    @Published var isInstalled: Bool = false
    @Published var isDownloading: Bool = false
    @Published var progress: Double = 0
    @Published var statusText: String = ""
    @Published var errorMessage: String?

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
        let required = ["TextEncoder.mlmodelc", "VAEDecoder.mlmodelc", "VAEEncoder.mlmodelc", "vocab.json", "merges.txt"]
        for item in required {
            if !fm.fileExists(atPath: url.appendingPathComponent(item).path) {
                return false
            }
        }
        let hasSingleUnet = fm.fileExists(atPath: url.appendingPathComponent("Unet.mlmodelc").path)
        let hasChunkedUnet = fm.fileExists(atPath: url.appendingPathComponent("UnetChunk1.mlmodelc").path)
            && fm.fileExists(atPath: url.appendingPathComponent("UnetChunk2.mlmodelc").path)
        return hasSingleUnet || hasChunkedUnet
    }

    func importFolder(from securityScopedURL: URL) {
        errorMessage = nil
        let accessed = securityScopedURL.startAccessingSecurityScopedResource()
        defer {
            if accessed { securityScopedURL.stopAccessingSecurityScopedResource() }
        }

        do {
            guard Self.isValidModelDirectory(securityScopedURL) else {
                errorMessage = "Thư mục không hợp lệ. Cần chứa TextEncoder.mlmodelc, Unet(.mlmodelc/Chunk), VAEEncoder.mlmodelc, VAEDecoder.mlmodelc, vocab.json, merges.txt."
                return
            }

            let fm = FileManager.default
            if fm.fileExists(atPath: documentsModelURL.path) {
                try fm.removeItem(at: documentsModelURL)
            }
            try fm.copyItem(at: securityScopedURL, to: documentsModelURL)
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
        statusText = "Đã hủy tải."
    }

    func startDownload() {
        guard !isDownloading else { return }
        errorMessage = nil
        isDownloading = true
        progress = 0
        statusText = "Đang lấy danh sách file từ Hugging Face..."

        downloadTask = Task {
            do {
                let apiString = "https://huggingface.co/api/models/\(repoID)/tree/main/\(subPath)?recursive=true"
                guard let apiURL = URL(string: apiString) else {
                    throw URLError(.badURL)
                }

                let (jsonData, response) = try await URLSession.shared.data(from: apiURL)
                guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    throw URLError(.badServerResponse)
                }

                struct HFEntry: Decodable {
                    let type: String
                    let path: String
                    let size: Int64?
                }

                let entries = try JSONDecoder().decode([HFEntry].self, from: jsonData)
                let files = entries.filter { $0.type == "file" }
                let totalBytes = max(1, files.reduce(Int64(0)) { $0 + ($1.size ?? 0) })

                let fm = FileManager.default
                let tempRoot = fm.temporaryDirectory.appendingPathComponent("SDModelDownload", isDirectory: true)
                if fm.fileExists(atPath: tempRoot.path) {
                    try fm.removeItem(at: tempRoot)
                }
                try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)

                var downloadedBytes: Int64 = 0
                let prefix = subPath + "/"

                for (index, entry) in files.enumerated() {
                    try Task.checkCancellation()

                    let relativePath = entry.path.hasPrefix(prefix)
                        ? String(entry.path.dropFirst(prefix.count))
                        : entry.path

                    statusText = "Đang tải (\(index + 1)/\(files.count)): \(URL(fileURLWithPath: relativePath).lastPathComponent)"

                    let encodedPath = entry.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? entry.path
                    guard let fileURL = URL(string: "https://huggingface.co/\(repoID)/resolve/main/\(encodedPath)") else {
                        continue
                    }

                    let (tmpFile, fileResp) = try await URLSession.shared.download(from: fileURL)
                    guard let fHttp = fileResp as? HTTPURLResponse, (200..<300).contains(fHttp.statusCode) else {
                        throw URLError(.badServerResponse)
                    }

                    let destFile = tempRoot.appendingPathComponent(relativePath)
                    try fm.createDirectory(at: destFile.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if fm.fileExists(atPath: destFile.path) {
                        try fm.removeItem(at: destFile)
                    }
                    try fm.moveItem(at: tmpFile, to: destFile)

                    downloadedBytes += entry.size ?? 0
                    progress = min(1.0, Double(downloadedBytes) / Double(totalBytes))
                }

                if fm.fileExists(atPath: documentsModelURL.path) {
                    try fm.removeItem(at: documentsModelURL)
                }
                try fm.moveItem(at: tempRoot, to: documentsModelURL)

                isDownloading = false
                refreshStatus()
                statusText = "Đã cài xong! Hiện có thể Thêm vật thể 100% offline."
            } catch is CancellationError {
                isDownloading = false
            } catch {
                isDownloading = false
                errorMessage = "Lỗi tải model: \(error.localizedDescription)"
            }
        }
    }
}