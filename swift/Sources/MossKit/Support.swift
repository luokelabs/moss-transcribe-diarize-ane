// Shared odds and ends: the error type and reading any audio file as 16 kHz mono.
import AVFoundation
import Foundation

public let speakerSlots = 8

public struct MossError: LocalizedError {
    public let errorDescription: String?
    public init(_ s: String) { errorDescription = s }
}

public let modelFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!

/// Streaming converter to 16 kHz mono; keeps its resampler state between buffers.
public final class Resampler: @unchecked Sendable {
    private let converter: AVAudioConverter
    public init(from format: AVAudioFormat) throws {
        guard let c = AVAudioConverter(from: format, to: modelFormat) else { throw MossError("Unsupported audio format") }
        converter = c
    }
    public func convert(_ input: AVAudioPCMBuffer?) throws -> [Float] {
        let inRate = converter.inputFormat.sampleRate
        let cap = AVAudioFrameCount(Double(input?.frameLength ?? 0) * 16000 / inRate) + 1024
        guard let out = AVAudioPCMBuffer(pcmFormat: modelFormat, frameCapacity: cap) else { return [] }
        var pending = input
        var err: NSError?
        let status = converter.convert(to: out, error: &err) { _, s in
            if let b = pending { pending = nil; s.pointee = .haveData; return b }
            s.pointee = input == nil ? .endOfStream : .noDataNow
            return nil
        }
        if status == .error { throw err ?? MossError("Audio conversion failed") }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }
}

public func loadSamples(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url)
    let rs = try Resampler(from: file.processingFormat)
    var out: [Float] = []
    while file.framePosition < file.length {
        guard let b = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 65536) else { break }
        try file.read(into: b)
        if b.frameLength == 0 { break }
        out += try rs.convert(b)
    }
    return out + (try rs.convert(nil))
}
