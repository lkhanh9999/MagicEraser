import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

let fm = FileManager.default
let root = URL(fileURLWithPath: fm.currentDirectoryPath)
let assetsDir = root.appendingPathComponent("Assets.xcassets", isDirectory: true)
let iconSetDir = assetsDir.appendingPathComponent("AppIcon.appiconset", isDirectory: true)

try fm.createDirectory(at: iconSetDir, withIntermediateDirectories: true)

let assetsContents = """
{
  "info" : {
    "author" : "xcode",
    "version" : 1
  }
}
"""
try assetsContents.write(
    to: assetsDir.appendingPathComponent("Contents.json"),
    atomically: true,
    encoding: .utf8
)

let appIconContents = """
{
  "images" : [
    {
      "filename" : "AppIcon.png",
      "idiom" : "universal",
      "platform" : "ios",
      "size" : "1024x1024"
    }
  ],
  "info" : {
    "author" : "xcode",
    "version" : 1
  }
}
"""
try appIconContents.write(
    to: iconSetDir.appendingPathComponent("Contents.json"),
    atomically: true,
    encoding: .utf8
)

let side = 1024
let size = CGFloat(side)
let colorSpace = CGColorSpaceCreateDeviceRGB()
let bitmapInfo =
    CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

guard let ctx = CGContext(
    data: nil,
    width: side,
    height: side,
    bitsPerComponent: 8,
    bytesPerRow: side * 4,
    space: colorSpace,
    bitmapInfo: bitmapInfo
) else {
    fatalError("Cannot create CGContext")
}

ctx.translateBy(x: 0, y: size)
ctx.scaleBy(x: 1, y: -1)

let bgColors = [
    CGColor(red: 0.09, green: 0.25, blue: 0.68, alpha: 1.0),
    CGColor(red: 0.23, green: 0.35, blue: 0.90, alpha: 1.0),
    CGColor(red: 0.52, green: 0.22, blue: 0.85, alpha: 1.0)
] as CFArray

if let bgGradient = CGGradient(
    colorsSpace: colorSpace,
    colors: bgColors,
    locations: [0.0, 0.5, 1.0]
) {
    ctx.drawLinearGradient(
        bgGradient,
        start: CGPoint(x: 0, y: 0),
        end: CGPoint(x: size, y: size),
        options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
    )
}

let glowColors = [
    CGColor(red: 0.55, green: 0.92, blue: 1.0, alpha: 0.42),
    CGColor(red: 0.55, green: 0.92, blue: 1.0, alpha: 0.0)
] as CFArray

if let glowGradient = CGGradient(
    colorsSpace: colorSpace,
    colors: glowColors,
    locations: [0.0, 1.0]
) {
    let glowCenter = CGPoint(x: 660, y: 350)
    ctx.drawRadialGradient(
        glowGradient,
        startCenter: glowCenter,
        startRadius: 10,
        endCenter: glowCenter,
        endRadius: 360,
        options: []
    )
}

ctx.saveGState()
ctx.setShadow(
    offset: CGSize(width: 0, height: 12),
    blur: 28,
    color: CGColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.28)
)
ctx.setLineCap(.round)
ctx.setLineWidth(82)
ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0))
ctx.beginPath()
ctx.move(to: CGPoint(x: 245, y: 780))
ctx.addLine(to: CGPoint(x: 605, y: 420))
ctx.strokePath()
ctx.restoreGState()

ctx.saveGState()
ctx.setLineCap(.round)
ctx.setLineWidth(82)
ctx.setStrokeColor(CGColor(red: 0.99, green: 0.83, blue: 0.30, alpha: 1.0))
ctx.beginPath()
ctx.move(to: CGPoint(x: 530, y: 495))
ctx.addLine(to: CGPoint(x: 605, y: 420))
ctx.strokePath()
ctx.restoreGState()

func drawSparkle(cx: CGFloat, cy: CGFloat, radius: CGFloat, color: CGColor) {
    let c = radius * 0.11
    ctx.saveGState()
    ctx.setShadow(
        offset: CGSize(width: 0, height: 6),
        blur: 18,
        color: CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.35)
    )
    ctx.setFillColor(color)
    ctx.beginPath()
    ctx.move(to: CGPoint(x: cx, y: cy - radius))
    ctx.addQuadCurve(
        to: CGPoint(x: cx + radius, y: cy),
        control: CGPoint(x: cx + c, y: cy - c)
    )
    ctx.addQuadCurve(
        to: CGPoint(x: cx, y: cy + radius),
        control: CGPoint(x: cx + c, y: cy + c)
    )
    ctx.addQuadCurve(
        to: CGPoint(x: cx - radius, y: cy),
        control: CGPoint(x: cx - c, y: cy + c)
    )
    ctx.addQuadCurve(
        to: CGPoint(x: cx, y: cy - radius),
        control: CGPoint(x: cx - c, y: cy - c)
    )
    ctx.closePath()
    ctx.fillPath()
    ctx.restoreGState()
}

let white = CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
let softGold = CGColor(red: 1.0, green: 0.93, blue: 0.55, alpha: 1.0)

drawSparkle(cx: 695, cy: 315, radius: 135, color: white)
drawSparkle(cx: 430, cy: 290, radius: 70, color: softGold)
drawSparkle(cx: 760, cy: 560, radius: 58, color: white)

let outputURL = iconSetDir.appendingPathComponent("AppIcon.png")
guard let cgImage = ctx.makeImage(),
      let dest = CGImageDestinationCreateWithURL(
          outputURL as CFURL,
          UTType.png.identifier as CFString,
          1,
          nil
      ) else {
    fatalError("Cannot write AppIcon.png")
}

CGImageDestinationAddImage(dest, cgImage, nil)
guard CGImageDestinationFinalize(dest) else {
    fatalError("Failed to finalize AppIcon.png")
}
print("Generated AppIcon at \(outputURL.path)")
