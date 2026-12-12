import SwiftUI

struct MaskCanvasView: View {
    let image: UIImage
    @Binding var strokes: [EraseStroke]
    @Binding var redoStrokes: [EraseStroke]
    let brushSizeRatio: CGFloat
    let isZoomMode: Bool
    @Binding var zoomScale: CGFloat
    @Binding var panOffset: CGSize

    @State private var currentStroke: EraseStroke?
    @State private var lastZoomScale: CGFloat = 1.0
    @State private var lastPanOffset: CGSize = .zero

    var body: some View {
        GeometryReader { geo in
            let fittedSize = aspectFitSize(for: image.size, inside: geo.size)

            ZStack {
                Color.black.opacity(0.92)

                ZStack {
                    Image(uiImage: image)
                        .resizable()
                        .frame(width: fittedSize.width, height: fittedSize.height)

                    Canvas { context, size in
                        let allStrokes = strokes + (currentStroke.map { [$0] } ?? [])
                        for stroke in allStrokes {
                            drawStroke(stroke, in: &context, canvasSize: size)
                        }
                    }
                    .frame(width: fittedSize.width, height: fittedSize.height)
                    .allowsHitTesting(false)
                }
                .contentShape(Rectangle())
                .gesture(drawGesture(canvasSize: fittedSize), including: isZoomMode ? .none : .all)
                .scaleEffect(zoomScale)
                .offset(panOffset)
            }
            .contentShape(Rectangle())
            .gesture(panGesture(), including: isZoomMode ? .gesture : .subviews)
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
        }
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

    private func drawGesture(canvasSize: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                guard !isZoomMode, canvasSize.width > 0, canvasSize.height > 0 else { return }
                let normX = min(max(value.location.x / canvasSize.width, 0), 1)
                let normY = min(max(value.location.y / canvasSize.height, 0), 1)
                let pt = CGPoint(x: normX, y: normY)

                if currentStroke == nil {
                    currentStroke = EraseStroke(
                        normalizedPoints: [pt],
                        normalizedLineWidth: brushSizeRatio
                    )
                } else {
                    currentStroke?.normalizedPoints.append(pt)
                }
            }
            .onEnded { _ in
                guard !isZoomMode else {
                    currentStroke = nil
                    return
                }
                if let finished = currentStroke {
                    strokes.append(finished)
                    redoStrokes.removeAll()
                }
                currentStroke = nil
            }
    }

    private func panGesture() -> some Gesture {
        DragGesture()
            .onChanged { value in
                guard isZoomMode else { return }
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