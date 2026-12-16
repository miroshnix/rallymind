// The body's joints in every frame of the swiftTT video, by macOS's own Vision: the 2D skeleton
// (19 points with confidence), the 3D pose (17 joints, metres, relative to the hips, and where each
// falls in the frame) and both hands (21 points each). Pixel coordinates from the frame's top left.
//
//   swiftc -O scripts/mocap/keypoints.swift -o video/work/keypoints
//   video/work/keypoints video/frames 330 video/work/keypoints.json [x0 y0 x1 y1 [scale [first]]]
//
// The optional box (pixels) is the part of the frame Vision looks at, scaled by `scale` first
// (default 2; below 1 it is blurred down, which helps Vision with the body's white grid lines).
import CoreGraphics
import Foundation
import ImageIO
import Vision

func loadImage(_ path: String) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func scaled(_ img: CGImage, _ s: CGFloat) -> CGImage {
    let w = Int(CGFloat(img.width) * s), h = Int(CGFloat(img.height) * s)
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.interpolationQuality = .high
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    return ctx.makeImage()!
}

typealias J3 = VNHumanBodyPose3DObservation.JointName
let joints3D: [J3] = [.root, .spine, .centerShoulder, .centerHead, .topHead, .rightShoulder, .rightElbow,
                      .rightWrist, .leftShoulder, .leftElbow, .leftWrist, .rightHip, .rightKnee, .rightAnkle,
                      .leftHip, .leftKnee, .leftAnkle]

let args = CommandLine.arguments
let dir = args[1], n = Int(args[2])!, out = args[3]
var box: CGRect? = nil
if args.count >= 8 {
    let v = args[4...7].map { CGFloat(Double($0)!) }
    box = CGRect(x: v[0], y: v[1], width: v[2] - v[0], height: v[3] - v[1])
}
let S: CGFloat = args.count >= 9 ? CGFloat(Double(args[8])!) : 2
let first = args.count >= 10 ? Int(args[9])! : 0
var frames: [[String: Any]] = []
for i in first ..< n {
    let path = String(format: "%@/frame_%03d.jpg", dir, i)
    guard let full = loadImage(path) else { continue }
    let W = CGFloat(full.width), H = CGFloat(full.height)
    let crop = box ?? CGRect(x: 0, y: 0, width: W, height: H)
    let img = scaled(full.cropping(to: crop)!, box == nil ? 1 : S)
    // normalised Vision point (origin bottom left of the crop) to frame pixels (origin top left)
    func px(_ x: CGFloat, _ y: CGFloat) -> [Double] {
        [Double(crop.minX + x * crop.width), Double(crop.minY + (1 - y) * crop.height)]
    }
    let body = VNDetectHumanBodyPoseRequest(), body3 = VNDetectHumanBodyPose3DRequest(), hands = VNDetectHumanHandPoseRequest()
    hands.maximumHandCount = 2
    do { try VNImageRequestHandler(cgImage: img, options: [:]).perform([body, body3, hands]) } catch {
        print("frame", i, "failed:", error); continue
    }
    var e: [String: Any] = ["i": i]
    // every person found, the largest first (the player near the camera, not people behind)
    var people: [[String: [Double]]] = []
    for o in body.results ?? [] {
        guard let pts = try? o.recognizedPoints(.all) else { continue }
        var d: [String: [Double]] = [:]
        for (k, v) in pts where v.confidence > 0 { d[k.rawValue.rawValue] = px(v.location.x, v.location.y) + [Double(v.confidence)] }
        people.append(d)
    }
    func height(_ d: [String: [Double]]) -> Double {
        let ys = d.values.filter { $0[2] > 0.1 }.map { $0[1] }
        return (ys.max() ?? 0) - (ys.min() ?? 0)
    }
    people.sort { height($0) > height($1) }
    if let first = people.first { e["body2d"] = first }
    e["body2d_all"] = people
    // the 3D pose of the person whose joints fall where the largest 2D skeleton is
    let all3 = body3.results ?? []
    e["body3d_n"] = all3.count
    func score3(_ o: VNHumanBodyPose3DObservation) -> Double {
        guard let b = people.first, let r = b["root"], let q = try? o.pointInImage(.root) else { return 1e9 }
        let p = px(q.location.x, q.location.y)
        return hypot(p[0] - r[0], p[1] - r[1])
    }
    if let o = all3.min(by: { score3($0) < score3($1) }) {
        var d: [String: [Double]] = [:], m: [String: [Double]] = [:]
        for j in joints3D {
            if let p = try? o.recognizedPoint(j) { let t = p.position.columns.3; d[j.rawValue.rawValue] = [Double(t.x), Double(t.y), Double(t.z)] }
            if let q = try? o.pointInImage(j) { m[j.rawValue.rawValue] = px(q.location.x, q.location.y) }
        }
        e["body3d"] = d
        e["body3d_img"] = m
        let c = o.cameraOriginMatrix
        e["camera3d"] = [c.columns.0, c.columns.1, c.columns.2, c.columns.3].map { [Double($0.x), Double($0.y), Double($0.z), Double($0.w)] }
        e["height"] = Double(o.bodyHeight)
    }
    if let hs = hands.results {
        var list: [[String: Any]] = []
        for h in hs {
            var d: [String: [Double]] = [:]
            if let pts = try? h.recognizedPoints(.all) {
                for (k, v) in pts where v.confidence > 0 { d[k.rawValue.rawValue] = px(v.location.x, v.location.y) + [Double(v.confidence)] }
            }
            list.append(["chirality": h.chirality == .left ? "left" : (h.chirality == .right ? "right" : "unknown"), "points": d])
        }
        e["hands"] = list
    }
    frames.append(e)
    if i % 30 == 0 { print("frame", i, "2D:", (e["body2d"] as? [String: [Double]])?.count ?? 0, "3D:", (e["body3d"] as? [String: [Double]])?.count ?? 0, "hands:", (e["hands"] as? [Any])?.count ?? 0) }
}
let data = try JSONSerialization.data(withJSONObject: ["frames": frames, "box": box.map { [$0.minX, $0.minY, $0.maxX, $0.maxY] } ?? []], options: [.sortedKeys])
try data.write(to: URL(fileURLWithPath: out))
print("wrote", frames.count, "frames to", out)
