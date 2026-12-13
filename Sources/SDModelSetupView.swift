import SwiftUI
import UniformTypeIdentifiers

struct SDModelSetupView: View {
    @ObservedObject var manager: SDModelManager
    @Environment(\.dismiss) private var dismiss
    @State private var showFolderPicker = false
    @State private var availableRAM: Int = GenerativeObjectAdder.availableMemoryMB()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Label(
                            "Thêm vật thể bằng AI Offline",
                            systemImage: "wand.and.stars.inverse"
                        )
                        .font(.headline)

                        Text(
                            "Sử dụng Stable Diffusion 1.5 (Core ML bản chia Chunk) " +
                            "chạy trực tiếp trên iPhone, không cần mạng sau khi tải (~1.7 GB)."
                        )
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 4)
                }

                Section("Tối ưu cho iPhone 11 Pro Max (4GB RAM / iOS 16.6.1)") {
                    HStack {
                        Text("RAM khả dụng hiện tại")
                        Spacer()
                        Text(availableRAM > 0 ? "\(availableRAM) MB" : "Không rõ")
                            .fontWeight(.semibold)
                            .foregroundStyle(availableRAM >= 900 ? .green : .orange)
                    }

                    Picker("Bộ xử lý AI", selection: $manager.computePreferenceRaw) {
                        ForEach(SDComputePreference.allCases) { option in
                            Text(option.title).tag(option.rawValue)
                        }
                    }

                    Text(
                        "• Tự động giải phóng SAM, CLIPSeg, LaMa & MI-GAN trước khi vẽ.\n" +
                        "• Nếu Neural Engine bị văng khi RAM đầy, hãy chuyển sang CPU + GPU.\n" +
                        "• Thời gian tạo mỗi ảnh khoảng 35–70 giây trên chip A13."
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }

                Section("Trạng thái gói Model") {
                    HStack {
                        Text("Trạng thái")
                        Spacer()
                        Text(manager.isInstalled ? "Đã sẵn sàng (Offline)" : "Chưa cài đặt")
                            .foregroundStyle(manager.isInstalled ? .green : .orange)
                            .fontWeight(.semibold)
                    }

                    if manager.isDownloading {
                        VStack(alignment: .leading, spacing: 8) {
                            ProgressView(value: manager.progress)
                            Text(manager.statusText)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Button("Hủy tải", role: .destructive) {
                                manager.cancelDownload()
                            }
                        }
                        .padding(.vertical, 4)
                    } else {
                        Button {
                            manager.startDownload()
                        } label: {
                            Label(
                                manager.isInstalled
                                    ? "Tải lại từ Hugging Face (~1.7 GB)"
                                    : "Tải gói Core ML SD 1.5 (~1.7 GB)",
                                systemImage: "icloud.and.arrow.down"
                            )
                        }

                        Button {
                            showFolderPicker = true
                        } label: {
                            Label(
                                "Chọn thư mục SDModel từ ứng dụng Tệp",
                                systemImage: "folder"
                            )
                        }

                        if manager.isInstalled {
                            Button(role: .destructive) {
                                manager.deleteModel()
                            } label: {
                                Label("Xóa gói model khỏi máy", systemImage: "trash")
                            }
                        }
                    }

                    if let err = manager.errorMessage {
                        Text(err)
                            .font(.caption)
                            .foregroundStyle(.red)
                    } else if !manager.statusText.isEmpty && !manager.isDownloading {
                        Text(manager.statusText)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("Model Tạo Vật Thể")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Đóng") { dismiss() }
                }
            }
            .onAppear {
                availableRAM = GenerativeObjectAdder.availableMemoryMB()
            }
            .fileImporter(
                isPresented: $showFolderPicker,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    manager.importFolder(from: url)
                }
            }
        }
    }
}
