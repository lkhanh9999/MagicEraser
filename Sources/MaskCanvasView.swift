import SwiftUI

enum EditorMode: String, CaseIterable, Identifiable {
    case brush
    case objectTap
    case zoom

    var id: String { rawValue }

    var title: String {
        switch self {
        case .brush: return "Tô nét"
        case .objectTap: return "Khoanh / Chạm"
        case .zoom: return "Zoom"
        }
    }
}

struct MaskCanvasView: View {
    let image: UIImage
    @Binding var strokes: [EraseStroke]
    let detectedMasks: [DetectedObjectMask]
    let brushSizeRatio: CGFloat
    let editorMode: EditorMode
    @Binding var zoomScale: CGFloat
    @Binding var panOffset: CGSize
    let onCommitStroke: (EraseStroke) -> Void
    let onTapDetectObject: (CGPoint) -> Void
    let onBoxDetectObject: (CGRect) -> Void

    @State private var currentStroke: EraseStroke?
    @State private var lassoPoints: [CGPoint] = []
    @State private var activeTouchNormPoint: CGPoint?
    @State private var lastZoomScale: CGFloat = 1.0
    @State private var lastPanOffset: CGSize = .zero

    private let loupeSize: CGFloat = 118

    var body: some View {
        GeometryReader { geo in
            let fittedSize = aspectFitSize(for: image.size, inside: geo.size)

            ZStack {
                Color.black.opacity(0.92)

                ZStack {
                    Image(uiImage: image)
                        .resizable()
                        .frame(width: fittedSize.width, height: fittedSize.height)

                    ForEach(detectedMasks) { item in
                        Image(uiImage: item.maskImage)
                            .renderingMode(.template)
                            .resizable()
                            .frame(width: fittedSize.width, height: fittedSize.height)
                            .foregroundStyle(Color.red.opacity(0.55))
                            .allowsHitTesting(false)
                    }

                    Canvas { context, size in
                        let allStrokes = strokes + (currentStroke.map { [$0] } ?? [])
                        for stroke in allStrokes {
                            drawStroke(stroke, in: &context, canvasSize: size)
                        }

                        if lassoPoints.count > 1 {
                            drawGlowingLasso(points: lassoPoints, in: &context, canvasSize: size)
                        }
                    }
                    .frame(width: fittedSize.width, height: fittedSize.height)
                    .allowsHitTesting(false)
                }
                .contentShape(Rectangle())
                .gesture(
                    canvasTouchGesture(canvasSize: fittedSize),
                    including: editorMode == .zoom ? .none : .all
                )
                .scaleEffect(zoomScale)
                .offset(panOffset)

                if editorMode == .brush,
                   let normPt = activeTouchNormPoint,
                   fittedSize.width > 0, fittedSize.height > 0 {
                    loupeOverlay(
                        normPoint: normPt,
                        fittedSize: fittedSize,
                        containerSize: geo.size
                    )
                    .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .gesture(panGesture(), including: editorMode == .zoom ? .gesture : .subviews)
            .simultaneousGesture(magnifyGesture())
            .clipped()
            .onChange(of: zoomScale) { newValue in
                if newValue == 1.0 {
                    lastZoomScale = 1.0
                    lastPanOffset = .zero
                }
            }
            .onChange(of: panOffset) { newValue in
                if newValue == .zero {
                    lastPanOffset = .zero
                }
            }
            .onChange(of: editorMode) { newMode in
                if newMode != .brush {
                    activeTouchNormPoint = nil
                    currentStroke = nil
                }
                if newMode != .objectTap {
                    lassoPoints.removeAll()
                }
            }
        }
    }

    @ViewBuilder
    private func loupeOverlay(normPoint: CGPoint, fittedSize: CGSize, containerSize: CGSize) -> some View {
        let localX = normPoint.x * fittedSize.width
        let localY = normPoint.y * fittedSize.height

        let screenX = containerSize.width / 2 + (localX - fittedSize.width / 2) * zoomScale + panOffset.width
        let screenY = containerSize.height / 2 + (localY - fittedSize.height / 2) * zoomScale + panOffset.height

        let half = loupeSize / 2
        let loupeScale = max(2.4, zoomScale * 1.8)
        let cursorDiameter = max(6, brushSizeRatio * fittedSize.width) * loupeScale

        let isNearTop = screenY < 175
        let posX: CGFloat = {
            if isNearTop {
                return screenX < containerSize.width / 2
                    ? (containerSize.width - half - 16)
                    : (half + 16)
            } else {
                return min(max(screenX, half + 12), max(half + 12, containerSize.width - half - 12))
            }
        }()
        let posY: CGFloat = isNearTop ? (half + 64) : (screenY - 108)

        ZStack {
            Color.black

            ZStack {
                Image(uiImage: image)
                    .resizable()
                    .frame(width: fittedSize.width, height: fittedSize.height)

                ForEach(detectedMasks) { item in
                    Image(uiImage: item.maskImage)
                        .renderingMode(.template)
                        .resizable()
                        .frame(width: fittedSize.width, height: fittedSize.height)
                        .foregroundStyle(Color.red.opacity(0.55))
                }

                Canvas { context, size in
                    let allStrokes = strokes + (currentStroke.map { [$0] } ?? [])
                    for stroke in allStrokes {
                        drawStroke(stroke, in: &context, canvasSize: size)
                    }
                }
                .frame(width: fittedSize.width, height: fittedSize.height)
            }
            .offset(
                x: (0.5 - normPoint.x) * fittedSize.width,
                y: (0.5 - normPoint.y) * fittedSize.height
            )
            .scaleEffect(loupeScale)

            Circle()
                .fill(Color.red.opacity(0.18))
                .overlay(
                    Circle()
                        .stroke(Color.white.opacity(0.95), lineWidth: 1.5)
                        .shadow(color: .black.opacity(0.6), radius: 1)
                )
                .frame(width: cursorDiameter, height: cursorDiameter)

            Image(systemName: "plus")
                .font(.system(size: 11, weight: .bold))
                .foregroundStyle(.white)
                .shadow(color: .black.opacity(0.85), radius: 1.5)
        }
        .frame(width: loupeSize, height: loupeSize)
        .clipShape(Circle())
        .overlay(
            Circle()
                .strokeBorder(Color.white, lineWidth: 2.5)
        )
        .shadow(color: .black.opacity(0.5), radius: 8, x: 0, y: 4)
        .position(x: posX, y: posY)
    }

    private func drawGlowingLasso(points: [CGPoint], in context: inout GraphicsContext, canvasSize: CGSize) {
        guard points.count > 1 else { return }
        var path = Path()
        path.move(to: CGPoint(x: points[0].x * canvasSize.width, y: points[0].y * canvasSize.height))
        for pt in points.dropFirst() {
            path.addLine(to: CGPoint(x: pt.x * canvasSize.width, y: pt.y * canvasSize.height))
        }

        let glowWidth = max(7.0, 10.0 / max(1.0, zoomScale))
        let coreWidth = max(2.5, 3.5 / max(1.0, zoomScale))

        context.stroke(
            path,
            with: .color(Color.cyan.opacity(0.45)),
            style: StrokeStyle(lineWidth: glowWidth, lineCap: .round, lineJoin: .round)
        )
        context.stroke(
            path,
            with: .color(Color.white.opacity(0.95)),
            style: StrokeStyle(lineWidth: coreWidth, lineCap: .round, lineJoin: .round)
        )
    }

    private func drawStroke(_ stroke: EraseStroke, in context: inout GraphicsContext, canvasSize: CGSize) {
        guard !stroke.normalizedPoints.isEmpty else { return }
        let lineWidth = max(4, stroke.normalizedLineWidth * canvasSize.width)
        let color = Color.red.opacity(0.55)

        if stroke.normalizedPoints.count == 1 {
            let p = CGPoint(
                x: stroke.normalizedPoints[0].x * canvasSize.width,
                y: stroke.normalizedPoints[0].y * canvasSize.height
            )
            let rect = CGRect(x: p.x - lineWidth / 2, y: p.y - lineWidth / 2, width: lineWidth, height: lineWidth)
            context.fill(Path(ellipseIn: rect), with: .color(color))
        } else {
            var path = Path()
            let first = CGPoint(
                x: stroke.normalizedPoints[0].x * canvasSize.width,
                y: stroke.normalizedPoints[0].y * canvasSize.height
            )
            path.move(to: first)
            for pt in stroke.normalizedPoints.dropFirst() {
                path.addLine(to: CGPoint(
                    x: pt.x * canvasSize.width,
                    y: pt.y * canvasSize.height
                ))
            }
            context.stroke(
                path,
                with: .color(color),
                style: StrokeStyle(lineWidth: lineWidth, lineCap: .round, lineJoin: .round)
            )
        }
    }

    private func canvasTouchGesture(canvasSize: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                guard canvasSize.width > 0, canvasSize.height > 0 else { return }
                let normX = min(max(value.location.x / canvasSize.width, 0), 1)
                let normY = min(max(value.location.y / canvasSize.height, 0), 1)
                let pt = CGPoint(x: normX, y: normY)

                if editorMode == .brush {
                    activeTouchNormPoint = pt
                    if currentStroke == nil {
                        currentStroke = EraseStroke(
                            normalizedPoints: [pt],
                            normalizedLineWidth: brushSizeRatio
                        )
                    } else {
                        currentStroke?.normalizedPoints.append(pt)
                    }
                } else if editorMode == .objectTap {
                    lassoPoints.append(pt)
                }
            }
            .onEnded { value in
                activeTouchNormPoint = nil
                guard canvasSize.width > 0, canvasSize.height > 0 else {
                    currentStroke = nil
                    lassoPoints.removeAll()
                    return
                }

                if editorMode == .brush {
                    if let finished = currentStroke {
                        onCommitStroke(finished)
                    }
                    currentStroke = nil
                } else if editorMode == .objectTap {
                    let drawn = lassoPoints
                    lassoPoints.removeAll()

                    let normX = min(max(value.location.x / canvasSize.width, 0), 1)
                    let normY = min(max(value.location.y / canvasSize.height, 0), 1)
                    let endPt = CGPoint(x: normX, y: normY)

                    guard !drawn.isEmpty else {
                        onTapDetectObject(endPt)
                        return
                    }

                    let xs = drawn.map(\.x)
                    let ys = drawn.map(\.y)
                    let minX = xs.min() ?? normX
                    let maxX = xs.max() ?? normX
                    let minY = ys.min() ?? normY
                    let maxY = ys.max() ?? normY

                    let boxW = (maxX - minX) * canvasSize.width * zoomScale
                    let boxH = (maxY - minY) * canvasSize.height * zoomScale

                    if max(boxW, boxH) >= 22 {
                        let box = CGRect(
                            x: minX,
                            y: minY,
                            width: max(0.01, maxX - minX),
                            height: max(0.01, maxY - minY)
                        )
                        onBoxDetectObject(box)
                    } else {
                        onTapDetectObject(endPt)
                    }
                }
            }
    }

    private func panGesture() -> some Gesture {
        DragGesture()
            .onChanged { value in
                guard editorMode == .zoom else { return }
                panOffset = CGSize(
                    width: lastPanOffset.width + value.translation.width,
                    height: lastPanOffset.height + value.translation.height
                )
            }
            .onEnded { _ in
                lastPanOffset = panOffset
            }
    }

    private func magnifyGesture() -> some Gesture {
        MagnificationGesture()
            .onChanged { value in
                let newScale = lastZoomScale * value
                zoomScale = min(max(newScale, 1.0), 6.0)
            }
            .onEnded { _ in
                lastZoomScale = zoomScale
                if zoomScale <= 1.02 {
                    withAnimation(.easeOut(duration: 0.2)) {
                        zoomScale = 1.0
                        panOffset = .zero
                        lastPanOffset = .zero
                    }
                    lastZoomScale = 1.0
                }
            }
    }

    private func aspectFitSize(for imageSize: CGSize, inside container: CGSize) -> CGSize {
        guard imageSize.width > 0, imageSize.height > 0,
              container.width > 0, container.height > 0 else { return .zero }
        let ratio = min(container.width / imageSize.width, container.height / imageSize.height)
        return CGSize(width: imageSize.width * ratio, height: imageSize.height * ratio)
    }
}