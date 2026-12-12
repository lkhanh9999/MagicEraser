import SwiftUI

struct EraseStroke: Identifiable {
    let id = UUID()
    var normalizedPoints: [CGPoint]
    var normalizedLineWidth: CGFloat
}