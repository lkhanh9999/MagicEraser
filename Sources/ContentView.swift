import SwiftUI
import UIKit
import PhotosUI
import Photos
import UniformTypeIdentifiers
import ImageIO

private enum MaskEditType {
    case stroke
    case objectMask
}

private enum TextActionMode: String, CaseIterable, Identifiable {
    case removeByText
    case addByText

    var id: String { rawValue }
    var title: String {
        switch self {
        case .removeByText: return "Xoá bằng chữ"
        case .addByText: return "Thêm bằng chữ"
        }
    }
}

struct ContentView: View {
    @State private var selectedItem: PhotosPickerItem?
    @State private var originalImage: UIImage?
    @State private var isSourcePNG: Bool = false
    @State private var imageHistory: [UIImage] = []
    @State private var historyIndex: Int = -1
    @State private var currentImageToken: UUID = UUID()

    @State private var strokes: [EraseStroke] = []
    @State private var redoStrokes: [EraseStroke] = []
    @State private var detectedMasks: [DetectedObjectMask] = []
    @State private var redoDetectedMasks: [DetectedObjectMask] = []
    @State private var undoStack: [MaskEditType] = []
    @State private var redoStack: [MaskEditType] = []

    @State private var selectedModel: InpaintingModel = .migan
    @State private var editorMode: EditorMode = .brush
    @State private var brushSizeRatio: CGFloat = 0.045
    @State private var zoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var showOriginalPreview: Bool = false

    @State private var showTextBar: Bool = false
    @State private var textActionMode: TextActionMode = .removeByText
    @State private var vietnamesePrompt: String = ""
    @State private var useSAMRefine: Bool = true
    @State private var sdCreativity: SDGenerationCreativity = .balanced
    @State private var showSDSetupSheet: Bool = false
    @State private var activeCancelToken: SDGenerationCancelToken?
    @FocusState private var isPromptFocused: Bool

    @StateObject private var sdModelManager = SDModelManager()

    @State private var isProcessing: Bool = false
    @State private var processingMessage: String = ""
    @State private var alertMessage: String?

    private let inpainter = MIGANInpainter()
    private let objectDetector = SAMObjectDetector()
    private let textMaskDetector = TextMaskDetector()
    private let objectAdder = GenerativeObjectAdder()
    private let maxHistoryCount = 5

    private let quickAddSuggestions = [
        "Con mèo trắng",
        "Ly cà phê",
        "Bó hoa hồng",
        "Chó corgi",
        "Đèn lồng",
        "Kính râm"
    ]

    private var currentImage: UIImage? {
        guard historyIndex >= 0, historyIndex < imageHistory.count else { return nil }
        return imageHistory[historyIndex]
    }

    private var hasAnyMask: Bool {
        !strokes.isEmpty || !detectedMasks.isEmpty
    }

    private var canUndo: Bool {
        !undoStack.isEmpty || historyIndex > 0
    }

    private var canRedo: Bool {
        !redoStack.isEmpty || historyIndex < imageHistory.count - 1
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if let activeImage = currentImage {
                    ZStack {
                        MaskCanvasView(
                            image: showOriginalPreview
                                ? (originalImage ?? activeImage)
                                : activeImage,
                            strokes: $strokes,
                            detectedMasks: detectedMasks,
                            brushSizeRatio: brushSizeRatio,
                            editorMode: editorMode,
                            zoomScale: $zoomScale,
                            panOffset: $panOffset,
                            onCommitStroke: { finishedStroke in
                                strokes.append(finishedStroke)
                                undoStack.append(.stroke)
                                clearRedoHistory()
                            },
                            onTapDetectObject: { normPoint in
                                detectObject(at: normPoint)
                            },
                            onBoxDetectObject: { normBox in
                                detectObject(in: normBox)
                            }
                        )
                        .allowsHitTesting(!isProcessing)

                        if isProcessing {
                            Color.black.opacity(0.48)
                            VStack(spacing: 14) {
                                ProgressView()
                                    .tint(.white)
                                    .scaleEffect(1.3)
                                Text(processingMessage)
                                    .font(.subheadline.weight(.medium))
                                    .foregroundColor(.white)
                                    .multilineTextAlignment(.center)

                                if let token = activeCancelToken {
                                    Button(role: .destructive) {
                                        token.cancel()
                                        processingMessage = "Đang hủy..."
                                    } label: {
                                        Text("Hủy tạo")
                                            .font(.caption.weight(.semibold))
                                            .padding(.horizontal, 16)
                                            .padding(.vertical, 8)
                                            .background(
                                                Color.red.opacity(0.85),
                                                in: Capsule()
                                            )
                                            .foregroundColor(.white)
                                    }
                                }
                            }
                            .padding(24)
                            .background(
                                .ultraThinMaterial,
                                in: RoundedRectangle(cornerRadius: 16)
                            )
                        }

                        VStack {
                            HStack {
                                if zoomScale > 1.02 {
                                    Button {
                                        withAnimation(.easeOut(duration: 0.2)) {
                                            zoomScale = 1.0
                                            panOffset = .zero
                                        }
                                    } label: {
                                        Label(
                                            "Thu gọn",
                                            systemImage: "arrow.down.right.and.arrow.up.left"
                                        )
                                        .font(.caption.weight(.semibold))
                                        .padding(.horizontal, 12)
                                        .padding(.vertical, 8)
                                        .background(.ultraThinMaterial, in: Capsule())
                                    }
                                    .disabled(isProcessing)
                                }

                                Spacer()

                                if historyIndex > 0 {
                                    Label("Giữ để xem ảnh gốc", systemImage: "eye")
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(showOriginalPreview ? .blue : .primary)
                                        .padding(.horizontal, 12)
                                        .padding(.vertical, 8)
                                        .background(.ultraThinMaterial, in: Capsule())
                                        .contentShape(Capsule())
                                        .gesture(
                                            DragGesture(minimumDistance: 0)
                                                .onChanged { _ in
                                                    if !showOriginalPreview {
                                                        showOriginalPreview = true
                                                    }
                                                }
                                                .onEnded { _ in
                                                    showOriginalPreview = false
                                                }
                                        )
                                }
                            }
                            .padding()
                            Spacer()
                        }
                    }

                    controlsPanel
                } else {
                    emptyStateView
                }
            }
            .navigationTitle("Magic Eraser")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    PhotosPicker(selection: $selectedItem, matching: .images) {
                        Label("Chọn ảnh", systemImage: "photo.on.rectangle")
                    }
                    .disabled(isProcessing)
                }

                if let activeImage = currentImage {
                    ToolbarItemGroup(placement: .topBarTrailing) {
                        Button {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                showTextBar.toggle()
                                if !showTextBar { isPromptFocused = false }
                            }
                        } label: {
                            Image(
                                systemName: showTextBar
                                    ? "text.bubble.fill"
                                    : "text.bubble"
                            )
                        }
                        .disabled(isProcessing)

                        ShareLink(
                            item: Image(uiImage: activeImage),
                            preview: SharePreview(
                                "Ảnh đã chỉnh sửa",
                                image: Image(uiImage: activeImage)
                            )
                        ) {
                            Image(systemName: "square.and.arrow.up")
                        }
                        .disabled(isProcessing)

                        Button {
                            saveToPhotoLibrary(activeImage)
                        } label: {
                            Image(systemName: "square.and.arrow.down")
                        }
                        .disabled(isProcessing)
                    }
                }
            }
            .onChange(of: selectedItem) { newItem in
                loadSelectedPhoto(newItem)
            }
            .sheet(isPresented: $showSDSetupSheet) {
                SDModelSetupView(manager: sdModelManager)
            }
            .alert(
                "Thông báo",
                isPresented: Binding(
                    get: { alertMessage != nil },
                    set: { if !$0 { alertMessage = nil } }
                )
            ) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(alertMessage ?? "")
            }
        }
    }

    private var emptyStateView: some View {
        VStack(spacing: 18) {
            Spacer()
            Image(systemName: "wand.and.stars")
                .font(.system(size: 56))
                .foregroundStyle(.blue)
            Text("Chọn một bức ảnh để bắt đầu")
                .font(.headline)

            PhotosPicker(selection: $selectedItem, matching: .images) {
                Text("Mở Thư viện ảnh")
                    .font(.headline)
                    .padding(.horizontal, 24)
                    .padding(.vertical, 12)
                    .background(Color.blue, in: Capsule())
                    .foregroundColor(.white)
            }
            Spacer()
        }
    }

    private var controlsPanel: some View {
        VStack(spacing: 10) {
            if showTextBar {
                vietnamesePromptPanel
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            Picker("Mô hình AI", selection: $selectedModel) {
                ForEach(InpaintingModel.allCases) { model in
                    Text(model.displayName).tag(model)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal)

            Picker("Chế độ", selection: $editorMode) {
                ForEach(EditorMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal)

            Group {
                switch editorMode {
                case .brush:
                    HStack(spacing: 12) {
                        Image(systemName: "circle.fill")
                            .font(.system(size: 8))
                        Slider(value: $brushSizeRatio, in: 0.01...0.12)
                        Image(systemName: "circle.fill")
                            .font(.system(size: 20))
                    }
                    .padding(.horizontal)
                case .objectTap:
                    Text("Khoanh tròn hoặc chạm vào vật thể để AI tự tách vùng")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                case .zoom:
                    Text("Kéo 1 ngón để di chuyển • Chụm 2 ngón để phóng to")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
            }

            HStack(spacing: 12) {
                Button {
                    undoAction()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: "arrow.uturn.backward")
                            .font(.system(size: 16))
                        Text("Hoàn tác")
                            .font(.caption2)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                }
                .disabled(!canUndo)

                Button {
                    redoAction()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: "arrow.uturn.forward")
                            .font(.system(size: 16))
                        Text("Làm lại")
                            .font(.caption2)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                }
                .disabled(!canRedo)

                Button {
                    clearAllSelections()
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: "trash")
                            .font(.system(size: 16))
                        Text("Xóa vùng")
                            .font(.caption2)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                }
                .disabled(!hasAnyMask)

                Spacer(minLength: 4)

                Button {
                    runErase()
                } label: {
                    Label("Xóa ngay", systemImage: "sparkles")
                        .font(.subheadline.weight(.semibold))
                        .lineLimit(1)
                        .fixedSize()
                        .padding(.horizontal, 16)
                        .padding(.vertical, 10)
                        .background(
                            hasAnyMask ? Color.blue : Color.gray.opacity(0.4),
                            in: Capsule()
                        )
                        .foregroundColor(.white)
                }
                .disabled(!hasAnyMask || isProcessing)
            }
            .padding(.horizontal)
        }
        .padding(.vertical, 10)
        .background(.bar)
        .disabled(isProcessing)
    }

    private var vietnamesePromptPanel: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Picker("Hành động văn bản", selection: $textActionMode) {
                    ForEach(TextActionMode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)

                if textActionMode == .removeByText {
                    Toggle("SAM", isOn: $useSAMRefine)
                        .toggleStyle(.button)
                        .font(.caption.weight(.semibold))
                } else {
                    Button {
                        showSDSetupSheet = true
                    } label: {
                        Image(
                            systemName: sdModelManager.isInstalled
                                ? "gearshape.circle.fill"
                                : "arrow.down.circle.fill"
                        )
                        .font(.title3)
                        .foregroundStyle(sdModelManager.isInstalled ? .green : .orange)
                    }
                }
            }

            if textActionMode == .addByText {
                Picker("Mức độ vẽ", selection: $sdCreativity) {
                    ForEach(SDGenerationCreativity.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(quickAddSuggestions, id: \.self) { item in
                            Button {
                                vietnamesePrompt = item
                            } label: {
                                Text(item)
                                    .font(.caption2.weight(.medium))
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(Color.purple.opacity(0.14), in: Capsule())
                                    .foregroundStyle(.purple)
                            }
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                TextField(
                    textActionMode == .removeByText
                        ? "VD: người, xe máy, cột điện..."
                        : (hasAnyMask
                            ? "VD: con mèo trắng, ly cà phê..."
                            : "Hãy tô vùng muốn thêm trước..."),
                    text: $vietnamesePrompt
                )
                .textFieldStyle(.roundedBorder)
                .submitLabel(.go)
                .focused($isPromptFocused)
                .onSubmit {
                    executeTextAction()
                }

                if isPromptFocused {
                    Button {
                        isPromptFocused = false
                    } label: {
                        Image(systemName: "keyboard.chevron.compact.down")
                            .padding(8)
                            .background(Color.secondary.opacity(0.15), in: Circle())
                    }
                }

                Button {
                    executeTextAction()
                } label: {
                    let activeColor: Color = textActionMode == .removeByText ? .orange : .purple
                    Text(textActionMode == .removeByText ? "Tìm vùng" : "Thêm vào")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            canRunTextAction ? activeColor : Color.gray.opacity(0.4),
                            in: Capsule()
                        )
                        .foregroundColor(.white)
                }
                .disabled(!canRunTextAction)
            }
        }
        .padding(.horizontal)
        .padding(.top, 4)
    }

    private var canRunTextAction: Bool {
        let trimmed = vietnamesePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return !trimmed.isEmpty && !isProcessing
    }

    private func executeTextAction() {
        isPromptFocused = false
        switch textActionMode {
        case .removeByText:
            detectObjectsByVietnameseText()
        case .addByText:
            runAddObjectByVietnameseText()
        }
    }

    private func detectObjectsByVietnameseText() {
        guard let activeImage = currentImage, !isProcessing else { return }
        let phrases = ViToEnTranslator.translateForDetection(vietnamesePrompt)
        guard !phrases.isEmpty else {
            alertMessage =
                "Vui lòng nhập tên vật thể muốn tìm hoặc xoá " +
                "(ví dụ: người, xe máy, cột điện)."
            return
        }

        let token = currentImageToken
        let sessionOriginal = originalImage
        let refineWithSAM = useSAMRefine

        processingMessage = "Đang tìm \"\(vietnamesePrompt)\"..."
        isProcessing = true

        Task {
            do {
                let detection = try await textMaskDetector.detectMask(
                    in: activeImage,
                    phrases: phrases
                )
                await textMaskDetector.releaseSession()

                guard let detection else {
                    await MainActor.run {
                        isProcessing = false
                        alertMessage =
                            "Không tìm thấy \"\(vietnamesePrompt)\" trong ảnh. " +
                            "Hãy thử mô tả đơn giản hơn (vd: người, xe, cây, túi)."
                    }
                    return
                }

                var finalMasks: [DetectedObjectMask] = []

                if refineWithSAM && !detection.componentBoxes.isEmpty {
                    for box in detection.componentBoxes {
                        if let samMask = try await objectDetector.detectObject(
                            in: activeImage,
                            imageID: token,
                            inNormalizedBox: box
                        ) {
                            finalMasks.append(samMask)
                        }
                    }
                }

                if finalMasks.isEmpty {
                    finalMasks = [detection.mask]
                }

                await MainActor.run {
                    isProcessing = false
                    guard sessionOriginal === originalImage,
                          token == currentImageToken else { return }
                    for m in finalMasks {
                        detectedMasks.append(m)
                        undoStack.append(.objectMask)
                    }
                    clearRedoHistory()
                }
            } catch {
                await textMaskDetector.releaseSession()
                await MainActor.run {
                    isProcessing = false
                    alertMessage = error.localizedDescription
                }
            }
        }
    }

    private func runAddObjectByVietnameseText() {
        guard let activeImage = currentImage, !isProcessing else { return }
        guard hasAnyMask else {
            alertMessage =
                "Hãy dùng Tô nét hoặc Khoanh vùng vị trí bạn muốn thêm vật thể trước."
            return
        }

        guard let modelURL = sdModelManager.activeModelURL else {
            showSDSetupSheet = true
            return
        }

        let promptEn = ViToEnTranslator.translateForGeneration(vietnamesePrompt)
        guard !promptEn.isEmpty else {
            alertMessage =
                "Vui lòng nhập mô tả vật thể cần thêm (ví dụ: con mèo trắng, ly cà phê)."
            return
        }

        let strokesToApply = strokes
        let masksToApply = detectedMasks
        let sessionOriginal = originalImage
        let creativity = sdCreativity
        let computePref = sdModelManager.computePreference
        let cancelToken = SDGenerationCancelToken()
        activeCancelToken = cancelToken

        processingMessage = "Đang giải phóng RAM & nạp AI..."
        isProcessing = true
        UIApplication.shared.isIdleTimerDisabled = true

        Task {
            do {
                await objectDetector.releaseSessions()
                await objectDetector.invalidateCache()
                await textMaskDetector.releaseSession()
                await inpainter.releaseSession()

                let result = try await objectAdder.addObject(
                    to: activeImage,
                    strokes: strokesToApply,
                    objectMasks: masksToApply,
                    englishPrompt: promptEn,
                    modelDirectoryURL: modelURL,
                    creativity: creativity,
                    computePreference: computePref,
                    cancelToken: cancelToken
                ) { step, total in
                    Task { @MainActor in
                        processingMessage = "Đang vẽ vật thể (\(step + 1)/\(total))..."
                    }
                }

                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    activeCancelToken = nil
                    guard sessionOriginal === originalImage else {
                        isProcessing = false
                        return
                    }
                    if historyIndex < imageHistory.count - 1 {
                        imageHistory = Array(imageHistory.prefix(historyIndex + 1))
                    }
                    imageHistory.append(result)
                    if imageHistory.count > maxHistoryCount {
                        imageHistory.removeFirst()
                    }
                    historyIndex = imageHistory.count - 1
                    currentImageToken = UUID()
                    clearAllSelections()
                    isProcessing = false
                }
            } catch {
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    activeCancelToken = nil
                    isProcessing = false
                    if case SDAdderError.cancelled = error {
                        return
                    }
                    alertMessage = "Lỗi tạo vật thể: \(error.localizedDescription)"
                }
            }
        }
    }

    private func loadSelectedPhoto(_ item: PhotosPickerItem?) {
        guard let item else { return }
        Task {
            do {
                guard let data = try await item.loadTransferable(type: Data.self),
                      let uiImage = UIImage(data: data) else {
                    await MainActor.run {
                        alertMessage =
                            "Không thể đọc dữ liệu ảnh. Nếu ảnh nằm trên iCloud, " +
                            "hãy kiểm tra kết nối mạng."
                    }
                    return
                }

                let pngMagic: [UInt8] = [0x89, 0x50, 0x4E, 0x47]
                let detectedPNG = data.count >= 4 && Array(data.prefix(4)) == pngMagic

                await objectDetector.invalidateCache()
                await MainActor.run {
                    originalImage = uiImage
                    isSourcePNG = detectedPNG
                    imageHistory = [uiImage]
                    historyIndex = 0
                    currentImageToken = UUID()
                    clearAllSelections()
                    zoomScale = 1.0
                    panOffset = .zero
                    editorMode = .brush
                    showOriginalPreview = false
                }
            } catch {
                await MainActor.run {
                    alertMessage = "Lỗi tải ảnh: \(error.localizedDescription)"
                }
            }
        }
    }

    private func clearRedoHistory() {
        redoStrokes.removeAll()
        redoDetectedMasks.removeAll()
        redoStack.removeAll()
    }

    private func clearAllSelections() {
        strokes.removeAll()
        detectedMasks.removeAll()
        undoStack.removeAll()
        clearRedoHistory()
    }

    private func undoAction() {
        if let lastType = undoStack.popLast() {
            switch lastType {
            case .stroke:
                if let lastStroke = strokes.popLast() {
                    redoStrokes.append(lastStroke)
                    redoStack.append(.stroke)
                }
            case .objectMask:
                if let lastMask = detectedMasks.popLast() {
                    redoDetectedMasks.append(lastMask)
                    redoStack.append(.objectMask)
                }
            }
        } else if historyIndex > 0 {
            historyIndex -= 1
            currentImageToken = UUID()
        }
    }

    private func redoAction() {
        if let nextType = redoStack.popLast() {
            switch nextType {
            case .stroke:
                if let stroke = redoStrokes.popLast() {
                    strokes.append(stroke)
                    undoStack.append(.stroke)
                }
            case .objectMask:
                if let mask = redoDetectedMasks.popLast() {
                    detectedMasks.append(mask)
                    undoStack.append(.objectMask)
                }
            }
        } else if historyIndex < imageHistory.count - 1 {
            historyIndex += 1
            currentImageToken = UUID()
        }
    }

    private func detectObject(at normPoint: CGPoint) {
        guard let activeImage = currentImage, !isProcessing else { return }
        let token = currentImageToken
        let sessionOriginal = originalImage

        processingMessage = "Đang nhận diện vật thể..."
        isProcessing = true

        Task {
            do {
                let detected = try await objectDetector.detectObject(
                    in: activeImage,
                    imageID: token,
                    atNormalizedPoint: normPoint
                )
                await MainActor.run {
                    isProcessing = false
                    guard sessionOriginal === originalImage,
                          token == currentImageToken else { return }
                    if let detected {
                        detectedMasks.append(detected)
                        undoStack.append(.objectMask)
                        clearRedoHistory()
                    } else {
                        alertMessage =
                            "Không tách được vật thể tại điểm này. " +
                            "Hãy thử khoanh tròn hoặc chuyển sang Tô nét."
                    }
                }
            } catch {
                await MainActor.run {
                    isProcessing = false
                    alertMessage = error.localizedDescription
                }
            }
        }
    }

    private func detectObject(in normBox: CGRect) {
        guard let activeImage = currentImage, !isProcessing else { return }
        let token = currentImageToken
        let sessionOriginal = originalImage

        processingMessage = "Đang khoanh vùng vật thể..."
        isProcessing = true

        Task {
            do {
                let detected = try await objectDetector.detectObject(
                    in: activeImage,
                    imageID: token,
                    inNormalizedBox: normBox
                )
                await MainActor.run {
                    isProcessing = false
                    guard sessionOriginal === originalImage,
                          token == currentImageToken else { return }
                    if let detected {
                        detectedMasks.append(detected)
                        undoStack.append(.objectMask)
                        clearRedoHistory()
                    } else {
                        alertMessage =
                            "Không tách được vật thể trong vùng khoanh. " +
                            "Hãy thử khoanh gọn lại hoặc chuyển sang Tô nét."
                    }
                }
            } catch {
                await MainActor.run {
                    isProcessing = false
                    alertMessage = error.localizedDescription
                }
            }
        }
    }

    private func runErase() {
        guard let activeImage = currentImage, hasAnyMask else { return }
        let strokesToApply = strokes
        let masksToApply = detectedMasks
        let sessionOriginal = originalImage
        let modelToUse = selectedModel

        processingMessage = "\(modelToUse.shortName) đang xóa vật thể..."
        isProcessing = true

        Task {
            do {
                await objectDetector.releaseSessions()
                await textMaskDetector.releaseSession()
                let result = try await inpainter.inpaint(
                    image: activeImage,
                    strokes: strokesToApply,
                    objectMasks: masksToApply,
                    model: modelToUse
                )
                await MainActor.run {
                    guard sessionOriginal === originalImage else {
                        isProcessing = false
                        return
                    }
                    if historyIndex < imageHistory.count - 1 {
                        imageHistory = Array(imageHistory.prefix(historyIndex + 1))
                    }
                    imageHistory.append(result)
                    if imageHistory.count > maxHistoryCount {
                        imageHistory.removeFirst()
                    }
                    historyIndex = imageHistory.count - 1
                    currentImageToken = UUID()
                    clearAllSelections()
                    isProcessing = false
                }
            } catch {
                await MainActor.run {
                    isProcessing = false
                    alertMessage = error.localizedDescription
                }
            }
        }
    }

    private func saveToPhotoLibrary(_ image: UIImage) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    alertMessage = "Vui lòng cấp quyền lưu ảnh trong Cài đặt > Magic Eraser."
                }
                return
            }

            let exportData: Data? = isSourcePNG
                ? makePNGData(from: image)
                : makeHEICData(from: image, quality: 0.95)

            PHPhotoLibrary.shared().performChanges {
                if let exportData {
                    let request = PHAssetCreationRequest.forAsset()
                    request.addResource(with: .photo, data: exportData, options: nil)
                } else {
                    PHAssetChangeRequest.creationRequestForAsset(from: image)
                }
            } completionHandler: { success, error in
                DispatchQueue.main.async {
                    if success {
                        alertMessage = "Đã lưu ảnh vào Thư viện!"
                    } else {
                        let desc = error?.localizedDescription ?? "Không xác định"
                        alertMessage = "Lỗi lưu ảnh: \(desc)"
                    }
                }
            }
        }
    }

    private func normalizeUpright(_ image: UIImage) -> UIImage {
        if image.imageOrientation == .up, image.scale == 1.0 {
            return image
        }
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        let size = CGSize(
            width: image.size.width * image.scale,
            height: image.size.height * image.scale
        )
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
    }

    private func makePNGData(from image: UIImage) -> Data? {
        return normalizeUpright(image).pngData()
    }

    private func makeHEICData(from image: UIImage, quality: CGFloat = 0.95) -> Data? {
        let normalized = normalizeUpright(image)
        guard let cgImage = normalized.cgImage else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data,
            UTType.heic.identifier as CFString,
            1,
            nil
        ) else { return nil }

        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: quality
        ]
        CGImageDestinationAddImage(destination, cgImage, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}
