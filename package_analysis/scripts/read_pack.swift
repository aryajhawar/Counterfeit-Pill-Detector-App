import Foundation
import Vision

// The long axis of a box may be perpendicular to the text.
func recognize(_ path: String, _ orientation: CGImagePropertyOrientation) throws -> ([String], Double, [String]) {
    let text = VNRecognizeTextRequest()
    text.recognitionLevel = CommandLine.arguments.contains("--accurate") ? .accurate : .fast
    text.usesLanguageCorrection = false
    let codes = VNDetectBarcodesRequest()
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), orientation: orientation)
    try handler.perform([text, codes])
    var quality = 0.0
    let lines = (text.results ?? []).compactMap { obs -> String? in
        guard let best = obs.topCandidates(1).first, best.confidence >= 0.35 else { return nil }
        quality += Double(best.confidence) * Double(best.string.filter { $0.isLetter || $0.isNumber }.count)
        return best.string
    }
    return (lines, quality, (codes.results ?? []).compactMap { $0.payloadStringValue })
}

while let path = readLine() {
    autoreleasepool {
        do {
            let a = try recognize(path, .up)
            let b = try recognize(path, .down)
            let c = try recognize(path, .left)
            let d = try recognize(path, .right)
            let best = [a,b,c,d].max { $0.1 < $1.1 }!
            let result = ["text": best.0, "codes": Set(a.2 + b.2 + c.2 + d.2).sorted()]
            let data = try JSONSerialization.data(withJSONObject: result)
            print(String(decoding: data, as: UTF8.self))
            fflush(stdout)
        } catch {
            fputs("\(path) \(error)\n", stderr)
            exit(1)
        }
    }
}
