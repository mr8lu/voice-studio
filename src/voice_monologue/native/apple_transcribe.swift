import AVFAudio
import CoreMedia
import Foundation
import Speech

struct TranscriptSegment: Codable {
    let text: String
    let start_sec: Double
    let end_sec: Double
}

struct TranscriptResult: Codable {
    let text: String
    let locale: String
    let engine: String
    let duration_sec: Double
    let segments: [TranscriptSegment]
}

struct CheckResult: Codable {
    let available: Bool
    let engine: String
    let locale: String
    let status: String
}

private func roundMs(_ seconds: Double) -> Double {
    guard seconds.isFinite && seconds >= 0 else { return 0.0 }
    return (seconds * 1000.0).rounded() / 1000.0
}

@main
struct AppleTranscribeCLI {
    static func main() async {
        let args = CommandLine.arguments

        if #available(macOS 26.0, *) {
            await runMacOS26(args: args)
        } else {
            fputs("Apple SpeechAnalyzer requires macOS 26.0 or newer.\n", stderr)
            exit(3)
        }
    }

    @available(macOS 26.0, *)
    static func runMacOS26(args: [String]) async {
        if args.count >= 2 && args[1] == "--check" {
            let requestedLocaleId = args.count >= 3 ? args[2] : "en-US"
            let available = SpeechTranscriber.isAvailable
            let requestedLocale = Locale(identifier: requestedLocaleId)
            let resolvedLocale = await SpeechTranscriber.supportedLocale(equivalentTo: requestedLocale) ?? requestedLocale
            var statusLabel = "unavailable"
            if available {
                let probe = SpeechTranscriber(
                    locale: resolvedLocale,
                    transcriptionOptions: [],
                    reportingOptions: [],
                    attributeOptions: [.audioTimeRange]
                )
                let inv = await AssetInventory.status(forModules: [probe])
                switch inv {
                case .installed: statusLabel = "installed"
                case .supported: statusLabel = "downloadable"
                case .downloading: statusLabel = "downloading"
                case .unsupported: statusLabel = "unsupported"
                @unknown default: statusLabel = "unknown"
                }
            }
            let payload = CheckResult(
                available: available && statusLabel != "unsupported",
                engine: "apple_speech_analyzer",
                locale: resolvedLocale.identifier,
                status: statusLabel
            )
            if let data = try? JSONEncoder().encode(payload), let json = String(data: data, encoding: .utf8) {
                print(json)
                exit(0)
            }
            exit(1)
        }

        guard args.count >= 2 else {
            fputs("Usage: apple_transcribe <audio_path> [locale] | --check [locale]\n", stderr)
            exit(2)
        }

        let audioPath = args[1]
        let requestedLocaleId = args.count >= 3 ? args[2] : "en-US"

        do {
            guard SpeechTranscriber.isAvailable else {
                fputs("Apple SpeechTranscriber is not available on this Mac.\n", stderr)
                exit(3)
            }

            let requestedLocale = Locale(identifier: requestedLocaleId)
            let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requestedLocale) ?? requestedLocale

            let transcriber = SpeechTranscriber(
                locale: locale,
                transcriptionOptions: [],
                reportingOptions: [],
                attributeOptions: [.audioTimeRange]
            )

            let status = await AssetInventory.status(forModules: [transcriber])
            if status == .unsupported {
                fputs("Locale '\(locale.identifier)' is not supported by Apple SpeechTranscriber.\n", stderr)
                exit(4)
            }
            if status != .installed {
                if let req = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                    try await req.downloadAndInstall()
                }
            }

            let fileURL = URL(fileURLWithPath: audioPath)
            let audioFile = try AVAudioFile(forReading: fileURL)
            let sampleRate = audioFile.processingFormat.sampleRate
            let durationSec = sampleRate > 0 ? Double(audioFile.length) / sampleRate : 0.0

            let analyzer = SpeechAnalyzer(modules: [transcriber])

            let collectTask = Task<([String], [TranscriptSegment]), Error> {
                var fullPieces: [String] = []
                var segments: [TranscriptSegment] = []

                for try await result in transcriber.results {
                    let attrText = result.text
                    let chunkStr = String(attrText.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !chunkStr.isEmpty {
                        fullPieces.append(chunkStr)
                    }

                    var foundRuns = false
                    for run in attrText.runs {
                        let piece = String(attrText[run.range].characters)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        if piece.isEmpty { continue }
                        if let timeRange = run.audioTimeRange {
                            let s = CMTimeGetSeconds(timeRange.start)
                            let e = CMTimeGetSeconds(timeRange.end)
                            if s.isFinite && e.isFinite && e > s {
                                segments.append(
                                    TranscriptSegment(
                                        text: piece,
                                        start_sec: roundMs(s),
                                        end_sec: roundMs(e)
                                    )
                                )
                                foundRuns = true
                            }
                        }
                    }

                    if !foundRuns && !chunkStr.isEmpty {
                        let s = CMTimeGetSeconds(result.range.start)
                        let e = CMTimeGetSeconds(result.range.end)
                        segments.append(
                            TranscriptSegment(
                                text: chunkStr,
                                start_sec: roundMs(s),
                                end_sec: roundMs(e)
                            )
                        )
                    }
                }
                return (fullPieces, segments)
            }

            if let lastSample = try await analyzer.analyzeSequence(from: audioFile) {
                try await analyzer.finalizeAndFinish(through: lastSample)
            } else {
                await analyzer.cancelAndFinishNow()
            }

            let (fullPieces, segments) = try await collectTask.value
            let rawJoined = fullPieces.isEmpty
                ? segments.map { $0.text }.joined(separator: " ")
                : fullPieces.joined(separator: " ")
            let normalizedText = rawJoined
                .components(separatedBy: .whitespacesAndNewlines)
                .filter { !$0.isEmpty }
                .joined(separator: " ")

            let out = TranscriptResult(
                text: normalizedText,
                locale: locale.identifier,
                engine: "apple_speech_analyzer",
                duration_sec: roundMs(durationSec),
                segments: segments
            )

            let data = try JSONEncoder().encode(out)
            if let json = String(data: data, encoding: .utf8) {
                print(json)
            }
        } catch {
            fputs("Apple SpeechAnalyzer error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
