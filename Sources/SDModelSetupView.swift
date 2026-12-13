import SwiftUI
import UniformTypeIdentifiers

struct SDModelSetupView: View {
    @ObservedObject var manager: SDModelManager
    @Environment(\.dismiss) private var dismiss
    @State private var showFolderPicker = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Label("Thêm vật thể bằng AI Offline", systemImage: "wand.and.stars.inverse")
                            .font(.headline)
                        Text("Tính năng này sử dụng Stable Diffusion 1.5 (Core ML) chạy trực tiếp trên iPhone, không cần mạng sau khi tải gói model (~1.7 GB).")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 4)
                }

                Section("Lưu ý cho iPhone 11 Pro Max (4GB RAM / iOS 16)") {
                    Text("• Hệ thống tự động giải phóng SAM, CLIPSeg & LaMa trước khi chạy để tránh tràn RAM.\n• Nên giữ máy mát, đóng app chạy ngầm khác trước khi thêm vật thể.\n• Thời gian tạo mỗi ảnh khoảng 45–90 giây trên chip A13.")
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
                                manager.isInstalled ? "Tải lại từ Hugging Face (~1.7 GB)" : "Tải gói Core ML SD 1.5 (~1.7 GB)",
                                systemImage: "icloud.and.arrow.down"
                            )
                        }

                        Button {
                            showFolderPicker = true
                        } label: {
                            Label("Chọn thư mục SDModel từ ứng dụng Tệp", systemImage: "folder")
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