// The Qwen3-0.6B decoder on the GPU with MLX Swift: 8-bit, group 64. The caller owns the loop (Moss.swift).
import Foundation
import MLX
import MLXNN

private let HD = 128

final class MLXDecoder {
    struct QL { let w: MLXArray, s: MLXArray, b: MLXArray, bits: Int
        func callAsFunction(_ x: MLXArray) -> MLXArray { quantizedMM(x, w, scales: s, biases: b, transpose: true, groupSize: 64, bits: bits) }
    }
    struct Layer { let q, k, v, o, gate, up, down: QL; let qn, kn, inN, postN: MLXArray }
    let layers: [Layer]; let norm: MLXArray; let head: QL
    let NL = 28, NH = 16, NKVh = 8
    private(set) var cap: Int
    var kc: [MLXArray] = [], vc: [MLXArray] = []
    private var other: (cap: Int, kc: [MLXArray], vc: [MLXArray])?

    init(url: URL, cap: Int) throws {
        self.cap = cap
        let w = try loadArrays(url: url)
        let q = try JSONSerialization.jsonObject(with: Data(contentsOf: url.deletingLastPathComponent().appendingPathComponent("quant.json"))) as! [String: Any]
        let bits = q["bits"] as! [String: Int]
        func ql(_ n: String) throws -> QL {
            guard let a = w[n + ".weight"], let s = w[n + ".scales"], let b = w[n + ".biases"], let nb = bits[n] else { throw MossError("decoder: missing \(n)") }
            return QL(w: a, s: s, b: b, bits: nb)
        }
        func t(_ n: String) throws -> MLXArray { guard let a = w[n] else { throw MossError("decoder: missing \(n)") }; return a }
        var ls: [Layer] = []
        for i in 0..<28 {
            let p = "model.layers.\(i)."
            ls.append(Layer(q: try ql(p + "self_attn.q_proj"), k: try ql(p + "self_attn.k_proj"), v: try ql(p + "self_attn.v_proj"),
                            o: try ql(p + "self_attn.o_proj"), gate: try ql(p + "mlp.gate_proj"), up: try ql(p + "mlp.up_proj"),
                            down: try ql(p + "mlp.down_proj"), qn: try t(p + "self_attn.q_norm.weight"), kn: try t(p + "self_attn.k_norm.weight"),
                            inN: try t(p + "input_layernorm.weight"), postN: try t(p + "post_attention_layernorm.weight")))
        }
        layers = ls; norm = try t("model.norm.weight"); head = try ql("model.embed_tokens")
        eval(w.values.map { $0 })
        kc = (0..<NL).map { _ in MLXArray.zeros([1, NKVh, cap, HD], dtype: .float16) }
        vc = (0..<NL).map { _ in MLXArray.zeros([1, NKVh, cap, HD], dtype: .float16) }
        eval(kc + vc)
    }

    /// Changes to a second, small memory for one line on its own, and back.
    func swap() {
        let o = other ?? { () -> (cap: Int, kc: [MLXArray], vc: [MLXArray]) in
            let make = { (0..<self.NL).map { _ in MLXArray.zeros([1, self.NKVh, 1024, HD], dtype: .float16) } }
            return (1024, make(), make())
        }()
        other = (cap, kc, vc); (cap, kc, vc) = o
    }

    /// x: [1, L, D] at positions start..<start+L. Returns argmax of the last row, or of every row.
    func forward(_ xIn: MLXArray, start: Int, allRows: Bool) -> [Int] {
        let L = xIn.dim(1), end = start + L
        var x = xIn
        let mask: MLXArray? = L > 1 ? {
            let i = MLXArray(0 ..< Int32(L)).reshaped(L, 1), j = MLXArray(0 ..< Int32(end)).reshaped(1, end)
            return MLX.where(j .<= (i + Int32(start)), MLXArray(Float16(0)), MLXArray(Float16(-30000)))
        }() : nil
        for (li, l) in layers.enumerated() {
            let h = MLXFast.rmsNorm(x, weight: l.inN, eps: 1e-6)
            var q = l.q(h).reshaped(1, L, NH, HD), k = l.k(h).reshaped(1, L, NKVh, HD)
            let v = l.v(h).reshaped(1, L, NKVh, HD).transposed(0, 2, 1, 3)
            q = MLXFast.rmsNorm(q, weight: l.qn, eps: 1e-6).transposed(0, 2, 1, 3)
            k = MLXFast.rmsNorm(k, weight: l.kn, eps: 1e-6).transposed(0, 2, 1, 3)
            q = MLXFast.RoPE(q, dimensions: HD, traditional: false, base: 1_000_000, scale: 1, offset: start)
            k = MLXFast.RoPE(k, dimensions: HD, traditional: false, base: 1_000_000, scale: 1, offset: start)
            kc[li][0..., 0..., start ..< end, 0...] = k
            vc[li][0..., 0..., start ..< end, 0...] = v
            let keys = kc[li][0..., 0..., ..<end, 0...], vals = vc[li][0..., 0..., ..<end, 0...]
            let a = MLXFast.scaledDotProductAttention(queries: q, keys: keys, values: vals, scale: 1 / Float(HD).squareRoot(), mask: mask)
            x = x + l.o(a.transposed(0, 2, 1, 3).reshaped(1, L, NH * HD))
            let h2 = MLXFast.rmsNorm(x, weight: l.postN, eps: 1e-6)
            x = x + l.down(silu(l.gate(h2)) * l.up(h2))
        }
        let rows = allRows ? x : x[0..., (L - 1) ..< L, 0...]
        let am = argMax(head(MLXFast.rmsNorm(rows, weight: norm, eps: 1e-6)), axis: -1).reshaped(-1)
        return am.asArray(Int32.self).map { Int($0) }
    }
}
