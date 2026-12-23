// MOSS-Transcribe-Diarize (0.9B) on the GPU of a Mac or iPhone: one model writes who said what, "[start][S01]text[end]". Whisper-medium
// encoder and Qwen3-0.6B decoder, both in MLX (8-bit). Every update runs on all
// audio of the current window with the previous answer as the draft. MOSS often gives a returning speaker a new number, so
// People (Voice.swift) decides who it is by voice. That also lets the window move: after `maxWindow` seconds the finished part is
// frozen and MOSS starts afresh behind it, so updates do not get slower and there is no limit on the length.
import Foundation
import MLX
import NaturalLanguage
import Synchronization

/// The previous answer, proposed for verification. Timestamps shift between answers, so after a mismatch the last 24 tokens are aligned
/// with the draft (edit distance, free start). Only speed depends on it.
struct AlignedDraft {
    let g: [Int]
    private var j = 0, n = 0
    init(_ g: [Int]) { self.g = g }
    mutating func propose(_ out: [Int], _ count: Int) -> [Int] {
        j += out.count - n; n = out.count
        guard !g.isEmpty, count > 0 else { return [] }
        let k = min(8, out.count)
        if j > g.count || Array(g[max(0, j - k)..<j]) != Array(out.suffix(k)) {
            let q = Array(out.suffix(24)), lo = min(g.count, max(0, j - q.count - 60)), hi = min(g.count, max(lo, j + 60)), w = Array(g[lo..<hi])
            var d = out.count > 24 || lo > 0 ? [Int](repeating: 0, count: w.count + 1) : Array(0...w.count)
            for (i, x) in q.enumerated() {
                var p = d[0]; d[0] = i + 1
                for c in 0..<w.count { let old = d[c + 1]; d[c + 1] = min(old + 1, d[c] + 1, p + (x == w[c] ? 0 : 1)); p = old }
            }
            let m = d.min()!
            j = d.indices.filter { d[$0] == m }.map { lo + $0 }.min { abs($0 - j) < abs($1 - j) }!
        }
        return j < g.count ? Array(g[j..<min(g.count, j + count)]) : []
    }
}

public struct MossUpdate: Sendable {
    /// Everything since the start of the stream, in time order.
    public let segments: [MossSegment]
    /// How many of them no longer change.
    public let frozen: Int
    public let ms: Double, window: Double, encoderMs: Double, calls: Int, tokens: Int       // tokens: prompt + answer
}

public actor MossTranscriber {
    private static let chunk = 480_000, dim = 1024, audioID = 151671, verify = 64
    private let head = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 151669]
    // The model's own instruction (transcribe; start time, speaker number, text, end time), in Chinese as it was trained.
    private let tail = [151670, 198, 14880, 44063, 111268, 46670, 61443, 17714, 108704, 3837, 73157, 104383, 58362, 23031, 71618, 26606, 20450, 111420, 33108, 104283, 17340, 72640, 9909, 58, 50, 15, 16, 60, 5373, 58, 50, 15, 17, 60, 5373, 58, 50, 15, 18, 60, 1940, 7552, 111749, 3837, 110644, 17714, 110019, 105761, 43815, 90395, 18493, 37474, 100072, 111066, 80565, 20450, 111420, 3837, 23031, 104542, 117932, 75882, 37474, 105761, 101121, 1773, 151645, 198, 151644, 77091, 198]
    private let eos: Set<Int> = [151643, 151645]
    private let mel = LogMel(bins: 80), gpu: (encoder: MossEncoder, decoder: MLXDecoder)?, ane: MossAne?, voice: VoicePrint, vocab: [Int: [UInt8]]
    private let maxWindow: Double, keepBack = 15.0, hold: Double

    private enum Rows { case gpu(MLXArray), ane([Float16]) }
    private var busy = false

    /// While true no more work goes to the GPU: the update under way fails.
    public nonisolated let paused = Mutex(false)

    private var audio: [Float] = [], base = 0            // audio from sample `base` of the stream: the current window
    private var chunkRows: [Rows] = [], stable = 0  // encoder rows of finished 30 s chunks, prompt rows whose KV stays valid
    private var draft: [Int] = [], lastTokens = 0
    private var frozen: [MossSegment] = [], people: People
    private var prints: [String: [Float]] = [:]
    private var last: [MossSegment] = [], carried: [MossSegment] = []       // carried: what the window before this one had at its end
    private var reheard: [(start: Double, end: Double, text: String?)] = []      // finished runs heard once more on their own

    /// What was said more than `hold` seconds ago is kept as written, so an update writes only the newest part;
    /// before text is frozen for good the whole window is written once more.
    /// `directory` holds encoder.safetensors, decoder.safetensors, quant.json, vocab.json and speaker.mlmodelc.
    /// `ane`: the Neural Engine files instead (see MossAne) with a shorter window, see `cap` there.
    public init(directory: URL, ane useANE: Bool = false, maxWindow: Double? = nil, hold: Double = 25, speakers: Int = speakerSlots) async throws {
        self.maxWindow = maxWindow ?? (useANE ? 75 : 120); self.hold = hold; people = People(limit: speakers)
        if useANE { gpu = nil; ane = try await MossAne(directory: directory) } else {
            ane = nil
            let e = try MossEncoder(url: directory.appendingPathComponent("encoder.safetensors"))
            Memory.cacheLimit = 256 << 20
            gpu = (e, try MLXDecoder(url: directory.appendingPathComponent("decoder.safetensors"), cap: 4608))
        }
        voice = try VoicePrint(url: directory.appendingPathComponent("speaker.mlmodelc"))
        let words = try JSONDecoder().decode([String: Int].self, from: Data(contentsOf: directory.appendingPathComponent("vocab.json")))
        vocab = Dictionary(uniqueKeysWithValues: words.map { w, id in (id, w.unicodeScalars.compactMap { byteAlphabet[$0] }) })
    }

    /// The Neural Engine calls suspend, so a stopped stream may still be finishing its last update when the next one starts.
    private func waitTurn() async { while busy { try? await Task.sleep(for: .milliseconds(10)) } }

    public func reset() async { await waitTurn(); audio = []; base = 0; restartWindow(); frozen = []; people = People(limit: people.limit); prints = [:]; last = []; carried = []; reheard = [] }
    private func restartWindow() { chunkRows = []; stable = 0; draft = []; lastTokens = 0 }

    /// Adds audio and transcribes the window again. `final`: the stream has ended, decide everything.
    public func update(_ samples: [Float], final: Bool = false) async throws -> MossUpdate {
        await waitTurn(); busy = true; defer { busy = false }
        let t0 = nowMs()
        audio += samples
        let secs = Double(audio.count) / 16000
        var encMs = 0.0, calls = 0, tokens = 0
        if audio.count >= 8000 {
            // Fast speech can fill the decoder's memory before the window is that long.
            let crowded = lastTokens > (ane?.cap ?? gpu!.decoder.cap) - 350
            let r = try await answer(whole: final || crowded || secs > maxWindow); encMs = r.encMs; calls = r.calls; tokens = r.tokens; lastTokens = tokens; draft = r.ids
            var segs = parse(String(decoding: r.ids.flatMap { vocab[$0] ?? [] }, as: UTF8.self))
            try await fixScript(&segs, final: final)
            if crowded || secs > maxWindow, !final, let cut = cutPoint(segs, now: crowded) {
                var done = segs.filter { $0.end <= cut + 0.001 }
                let known = people.sums.count
                people.assign(&done, settle: true, carried: carried) { self.print(of: $0) }
                people.keepNumbers(&done, as: last, fixed: known)
                frozen += done
                let drop = Int(cut * 16000) - base
                segs = segs.filter { $0.end > cut + 0.001 }
                carried = segs.compactMap { s in done.last { $0.label == s.label }.map { MossSegment(start: s.start, end: s.end, label: s.label, text: s.text, person: $0.person) } }
                label(&segs, settle: false); last = segs          // still from the old window's audio
                audio.removeFirst(max(0, min(drop, audio.count))); base += drop
                restartWindow(); prints = [:]; draft = rebase(r.ids, by: Double(drop) / 16000)
            } else { label(&segs, settle: final); last = segs }
        }
        return MossUpdate(segments: frozen + last, frozen: final ? frozen.count + last.count : frozen.count, ms: nowMs() - t0, window: secs, encoderMs: encMs, calls: calls, tokens: tokens)
    }

    /// After a language in Latin letters MOSS goes on in Latin letters, also for Japanese or Korean ("Konnichiwa"); heard alone, the same
    /// words come out right. So a finished run that does not read like a common Latin-letter language is heard once more by itself, and
    /// the new text is taken only if it is in another script.
    private func fixScript(_ s: inout [MossSegment], final: Bool) async throws {
        let now = Double(base + audio.count) / 16000
        var i = 0
        while i < s.count {
            var e = i; while e + 1 < s.count, s[e + 1].label == s[i].label, s[e + 1].start - s[e].end < 1 { e += 1 }
            let run = s[i...e], from = run.first!.start, to = run.map(\.end).max()!, text = run.map(\.text).joined(separator: " ")
            defer { i += 1 }
            guard readsOdd(text) else { i = e; continue }
            var new = reheard.first { min($0.end, to) - max($0.start, from) > 0.8 * max($0.end - $0.start, to - from) }
            if new == nil, final || to < now - 1, to - from >= 1, to - from <= 29 {
                new = (from, to, try await hearAlone(from, to, instead: text)); reheard.append(new!)
            }
            guard let better = new?.text else { i = e; continue }
            s.replaceSubrange(i...e, with: [MossSegment(start: from, end: to, label: run.first!.label, text: better, person: nil)])
        }
    }

    private func hearAlone(_ from: Double, _ to: Double, instead old: String) async throws -> String? {
        let lo = max(0, Int((from - 0.1) * 16000) - base), hi = min(audio.count, Int((to + 0.1) * 16000) - base)
        guard hi - lo >= 16000 else { return nil }
        let kept = (audio, chunkRows, draft)
        audio = Array(audio[lo..<hi]); restartWindow()
        defer { (audio, chunkRows, draft) = kept; stable = 0 }      // the decoder's memory was overwritten: the next update refills it
        let heard = try await answer().ids
        let new = parse(String(decoding: heard.flatMap { vocab[$0] ?? [] }, as: UTF8.self)).map(\.text).filter { otherScript($0) * 2 > $0.filter(\.isLetter).count }.joined(separator: " ")
        return otherScript(new) * 5 >= old.filter(\.isLetter).count ? new : nil      // a character stands for up to about 4 letters
    }

    /// Works on a copy of the known people: the window is judged again with every update.
    private func label(_ segs: inout [MossSegment], settle: Bool) {
        var p = people
        p.assign(&segs, settle: settle, carried: carried) { self.print(of: $0) }
        p.keepNumbers(&segs, as: last, fixed: people.sums.count)
    }

    private func print(of pieces: [(Double, Double)]) -> [Float]? {
        let key = pieces.map { String(format: "%.1f-%.1f", $0.0, $0.1) }.joined(separator: ",")
        if let v = prints[key] { return v }
        var x: [Float] = []
        for (a, b) in pieces where x.count < 160_000 { let lo = max(0, Int(a * 16000) - base), hi = min(audio.count, Int(b * 16000) - base); if lo < hi { x += audio[lo..<hi] } }
        guard let v = voice(Array(x.prefix(160_000))) else { return nil }
        prints[key] = v; return v
    }

    /// The end of the last segment that nobody talks across and that leaves some context behind it.
    private func cutPoint(_ s: [MossSegment], now force: Bool) -> Double? {
        let now = Double(base + audio.count) / 16000, from = Double(base) / 16000
        let ok = s.map(\.end).filter { e in e - from >= 10 && s.allSatisfy { $0.end <= e || $0.start >= e - 0.001 } }
        return ok.filter { now - $0 >= keepBack }.max() ?? (force || now - from > maxWindow * 1.5 ? ok.max() ?? now : nil)
    }

    /// The part of an answer after the cut as a draft for the new window: times start from zero and speakers count from S01 again.
    private func rebase(_ ids: [Int], by shift: Double) -> [Int] {
        let digit = 15...24, dot = 13
        var out: [Int] = [], names: [Int: Int] = [:], i = 0, times = 0, on = false
        while i < ids.count {
            guard digit.contains(ids[i]) || ids[i] == dot, i > 0 else { if on { out.append(ids[i]) }; i += 1; continue }
            var e = i; while e < ids.count, digit.contains(ids[e]) || ids[e] == dot { e += 1 }
            let run = Array(ids[i..<e]), before = ids[i - 1]
            if before == 58 || before == 1457, let t = Double(run.map { $0 == dot ? "." : String($0 - 15) }.joined()), run.contains(dot) {   // "[" or "]["
                if !on, times % 2 == 0, t >= shift - 0.001 { on = true; out = [58] }
                times += 1
                if on { out += String(format: "%.2f", max(0, t - shift)).unicodeScalars.map { $0 == "." ? dot : Int($0.value) - 48 + 15 } }
            } else if on, before == 50, run.count == 2, i > 1, ids[i - 2] == 1457 {                                                        // "][S" + two digits
                let old = (run[0] - 15) * 10 + run[1] - 15, new = names[old] ?? names.count + 1; names[old] = new
                out += [15 + new / 10, 15 + new % 10]
            } else if on { out += run }
            i = e
        }
        return out
    }

    private func parse(_ text: String) -> [MossSegment] {
        let from = Double(base) / 16000, t = text as NSString
        return Self.line.matches(in: text, range: NSRange(location: 0, length: t.length)).compactMap { m in
            guard let a = Double(t.substring(with: m.range(at: 1))), let b = Double(t.substring(with: m.range(at: 4))) else { return nil }
            let words = t.substring(with: m.range(at: 3)).trimmingCharacters(in: .whitespacesAndNewlines)
            return words.isEmpty ? nil : MossSegment(start: from + a, end: from + max(a, b), label: t.substring(with: m.range(at: 2)), text: words, person: nil)
        }
    }
    private static let line = try! NSRegularExpression(pattern: #"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]"#, options: .dotMatchesLineSeparators)

    // MARK: model

    private func encode(_ x: ArraySlice<Float>) throws -> Rows {
        let (m, frames) = mel(Array(x) + [Float](repeating: 0, count: Self.chunk - x.count)), valid = (x.count - 1) / 1280 + 1
        if let ane { return .ane(try ane.encode(mel: m, frames: frames, valid: valid)) }
        return .gpu(gpu!.encoder(mel: m, frames: frames, valid: valid))
    }

    private func embed(_ ids: [Int]) -> MLXArray {
        let i = MLXArray(ids.map(Int32.init)), h = gpu!.decoder.head
        return dequantized(h.w[i], scales: h.s[i], biases: h.b[i], groupSize: 64, bits: h.bits).reshaped(1, ids.count, Self.dim).asType(.float16)
    }

    /// The start of the last answer up to the last end time that is more than `hold` seconds old. Without this every update writes the
    /// whole window again, and each timestamp that comes out 0.01 s different costs a call.
    private func settledDraft() -> [Int] {
        let limit = Double(audio.count) / 16000 - hold, digit = 15...24, dot = 13
        var i = 1, times = 0, keep = 0
        while i < draft.count {
            guard digit.contains(draft[i]), draft[i - 1] == 58 || draft[i - 1] == 1457 else { i += 1; continue }      // "[" or "]["
            var e = i; while e < draft.count, digit.contains(draft[e]) || draft[e] == dot { e += 1 }
            if draft[i..<e].contains(dot), let t = Double(draft[i..<e].map { $0 == dot ? "." : String($0 - 15) }.joined()) {
                times += 1
                if t > limit { break }
                if times % 2 == 0, e < draft.count { keep = e }
            }
            i = e
        }
        return Array(draft[..<keep])
    }

    private func checkGPU() throws { if paused.withLock({ $0 }) { throw MossError("MOSS is paused in the background") } }

    /// `whole`: write the window from its start, for text that will not change any more.
    private func answer(whole: Bool = false) async throws -> (ids: [Int], encMs: Double, calls: Int, tokens: Int) {
        try checkGPU()
        let t0 = nowMs(), full = audio.count / Self.chunk
        while chunkRows.count < full { let c = chunkRows.count * Self.chunk; chunkRows.append(try encode(audio[c..<(c + Self.chunk)])) }
        var parts = chunkRows
        if audio.count > full * Self.chunk { parts.append(try encode(audio[(full * Self.chunk)...])) }
        let encMs = nowMs() - t0, n = parts.reduce(0) { switch $1 { case .gpu(let a): $0 + a.dim(0); case .ane(let a): $0 + a.count / Self.dim } }
        // 12.5 audio rows per second, with the elapsed seconds written in digits every 5 s.
        var ids = head, pos: [Int] = [], used = 0
        for sec in stride(from: 5, through: Int(Double(n) / 12.5), by: 5) {
            let upTo = sec / 5 * 62
            while used < upTo { pos.append(ids.count); ids.append(Self.audioID); used += 1 }
            ids += String(sec).unicodeScalars.map { Int($0.value) - 48 + 15 }
        }
        while used < n { pos.append(ids.count); ids.append(Self.audioID); used += 1 }
        let settled = full > 0 ? pos[full * 375 - 1] + 1 : 0
        ids += tail
        let prefix = whole ? [] : settledDraft()
        if let ane {
            let r = try await ane.generate(ids, audio: parts.flatMap { part -> [Float16] in if case .ane(let a) = part { return a }; return [] }, at: pos, prefix: prefix, reuse: stable, draft: draft, eos: eos)
            stable = settled
            return (r.ids, encMs, r.calls, ids.count + r.ids.count)
        }
        let decoder = gpu!.decoder, emb = embed(ids + prefix)
        emb[0, MLXArray(pos.map(Int32.init))] = concatenated(parts.compactMap { part -> MLXArray? in if case .gpu(let a) = part { return a }; return nil }, axis: 0)
        try checkGPU()
        if settled > stable { _ = decoder.forward(emb[0..., stable..<settled, 0...], start: stable, allRows: false); stable = settled }
        var next = decoder.forward(emb[0..., stable..., 0...], start: stable, allRows: false)[0]
        var out = prefix, d = AlignedDraft(draft), calls = 0
        let limit = decoder.cap - ids.count - Self.verify
        while !eos.contains(next), out.count < limit {
            out.append(next)
            try checkGPU()
            let guess = d.propose(out, Self.verify - 1), am = decoder.forward(embed([next] + guess), start: ids.count + out.count - 1, allRows: !guess.isEmpty)
            calls += 1; next = am[0]
            var i = 0
            while i < guess.count, next == guess[i], !eos.contains(next) { out.append(next); i += 1; next = am[i] }
        }
        return (out, encMs, calls, ids.count + out.count)
    }
}

/// MOSS does not say which language it heard, so it is read off the words (Apple's on-device recognizer); "" while there are too few
/// to tell. On growing pieces of the test sentences nothing was wrong from 10 letters on (shorter ones were, at times).
func writtenLanguage(_ text: String) -> String {
    guard let l = guessLanguage(text) else { return "" }
    return Locale(identifier: "en").localizedString(forLanguageCode: String(l.rawValue.prefix { $0 != "-" })) ?? ""
}

private func guessLanguage(_ text: String) -> NLLanguage? {
    // Chinese characters without kana or hangul are Chinese, however short, unless most of the words are in Latin letters.
    let han = text.unicodeScalars.filter { (0x4E00...0x9FFF).contains($0.value) }.count
    if han >= 2, !text.unicodeScalars.contains(where: { (0x3040...0x30FF).contains($0.value) || (0xAC00...0xD7AF).contains($0.value) }) {
        let words = text.split { !($0.isLetter && $0.isASCII) && $0 != "'" }.filter { $0.contains(where: \.isLetter) }.count
        if han >= words { return .simplifiedChinese }
    }
    guard otherScript(text) > 0 || text.filter(\.isLetter).count >= 10 else { return nil }
    let r = NLLanguageRecognizer(); r.processString(text)
    guard let (l, p) = r.languageHypotheses(withMaximum: 1).first, p >= 0.8 else { return nil }
    return l
}

/// How many letters are not Latin ones (accents and all).
private func otherScript(_ text: String) -> Int { text.unicodeScalars.reduce(0) { $0 + ($1.properties.isAlphabetic && $1.value > 0x24F && !(0x1E00...0x1EFF).contains($1.value) ? 1 : 0) } }

/// Latin letters, enough of them, and none of the common languages: perhaps another script spelled out.
func readsOdd(_ text: String) -> Bool {
    guard otherScript(text) == 0, text.filter(\.isLetter).count >= 10 else { return false }
    guard let l = guessLanguage(text) else { return true }
    return ![.english, .french, .german, .spanish, .italian, .portuguese].contains(l)
}

/// GPT-2 byte alphabet: printable bytes stand for themselves, the rest are shifted to U+0100 up.
private let byteAlphabet: [Unicode.Scalar: UInt8] = {
    var byte: [Unicode.Scalar: UInt8] = [:], extra: UInt32 = 256
    for b in 0..<256 as Range<UInt32> {
        if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { byte[Unicode.Scalar(b)!] = UInt8(b) }
        else { byte[Unicode.Scalar(extra)!] = UInt8(b); extra += 1 }
    }
    return byte
}()
