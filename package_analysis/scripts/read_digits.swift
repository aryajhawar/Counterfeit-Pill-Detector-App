import Foundation
import Vision

// One in-memory panel of number crops per line. Never pass the expected number.
while let input = readLine() {
    autoreleasepool {
        guard let data = Data(base64Encoded: input) else { print("[]"); return }
        do {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = false
            request.recognitionLanguages = ["en-US"]
            let handler = VNImageRequestHandler(data: data, orientation: .up)
            try handler.perform([request])
            let values: [[String: Any]] = (request.results ?? []).compactMap { obs in
                guard let best = obs.topCandidates(1).first else { return nil }
                return ["text": best.string, "confidence": best.confidence,
                        "y": 1 - obs.boundingBox.midY]
            }
            let result = try JSONSerialization.data(withJSONObject: values)
            print(String(decoding: result, as: UTF8.self))
        } catch {
            fputs("Vision OCR failed: \(error)\n", stderr)
            exit(1)
        }
        fflush(stdout)
    }
}
