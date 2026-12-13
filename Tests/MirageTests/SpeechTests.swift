import Foundation
import XCTest
@testable import Mirage

final class MirageSpeechTests: XCTestCase {
    func testStopIsRequestLocalAndWorksOffTask() {
        let stopped = SpeechRelay { _ in XCTFail("Stop must block delivery"); return true }
        let other = SpeechRelay { _ in false }
        let sample: [Float] = [0.5]
        stopped.stop()
        DispatchQueue.global().sync {
            XCTAssertFalse(stopped.deliver(sample, count: 1))
            XCTAssertFalse(other.isStopped)
            XCTAssertFalse(other.deliver(sample, count: 1))
            XCTAssertTrue(other.isStopped)
        }
    }

    /// Real streaming with a synthetic phrase. Samples stay in memory, never
    /// play, and are discarded immediately after measuring signal and length.
    func testCustomVoiceStreamingCancellationAndReuse() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let dir = environment["MIRAGE_TEST_SPEECH_DIR"] else {
            throw XCTSkip("Set MIRAGE_TEST_SPEECH_DIR to a Qwen3-TTS bundle")
        }
        let folder = URL(fileURLWithPath: dir)
        let talker = environment["MIRAGE_TEST_TALKER"] ?? "qwen-talker-0.6b-customvoice-Q8_0.gguf"
        let engine = try SpeechEngine(talker: folder.appendingPathComponent(talker),
                                      codec: folder.appendingPathComponent("qwen-tokenizer-12hz-Q8_0.gguf"))
        XCTAssertEqual(SpeechEngine.sampleRate, 24_000)
        XCTAssertEqual(Set(engine.speakers.map { $0.lowercased() }),
                       ["ryan", "aiden", "vivian", "serena", "uncle_fu", "dylan", "eric", "ono_anna", "sohee"])
        let first = expectation(description: "First chunk ready")
        first.assertForOverFulfill = false
        let task = Task {
            try await engine.synthesize("A green frog is sleeping on a leaf. The birds are singing outside.",
                                        speaker: "ryan", seed: 42) { _ in
                first.fulfill()
                return true
            }
        }
        await fulfillment(of: [first], timeout: 180)
        task.cancel()
        do {
            try await task.value
            XCTFail("Cancelled utterance completed")
        } catch is CancellationError {}

        let result = Samples()
        try await engine.synthesize("A green frog is sleeping on a leaf.", speaker: "ryan", seed: 42) {
            result.consume($0)
        }
        let stats = result.stats
        print("Speech samples \(stats.count), chunks \(stats.chunks), peak \(stats.peak), first chunk \(stats.first) s")
        XCTAssertGreaterThan(stats.count, 12_000)
        XCTAssertLessThan(stats.count, 24_000 * 30)
        XCTAssertGreaterThan(stats.peak, 0.001)
        XCTAssertGreaterThan(stats.chunks, 1)
    }

    private final class Samples: @unchecked Sendable {
        private let lock = NSLock()
        private let start = ProcessInfo.processInfo.systemUptime
        private var values = (count: 0, chunks: 0, peak: Float(0), first: 0.0)
        var stats: (count: Int, chunks: Int, peak: Float, first: Double) { lock.withLock { values } }

        func consume(_ samples: [Float]) -> Bool {
            guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else { return false }
            return lock.withLock {
                if values.chunks == 0 { values.first = ProcessInfo.processInfo.systemUptime - start }
                values.count += samples.count
                values.chunks += 1
                values.peak = samples.reduce(values.peak) { max($0, abs($1)) }
                return true
            }
        }
    }
}
