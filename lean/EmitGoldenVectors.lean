/-
  CertFlow Golden-Vector Emitter (`EmitGoldenVectors.lean`)
  Executes the proved Pure-Init Lean 4.37.0 exact-rational certifier engine on
  all 10 canonical Cohort A networks (IBP, DeepPoly crossing ReLU, RelLens skip
  cancellation, RelLens ResNet block, Conv1D, LeakyReLU, Q4_0, Q8_0,
  EZ_LATTICE_E8 + SPHERELUT_K4, and non-multiple AVX-512 H=120 tail) and writes:
    - artifacts/golden_vectors.json
    - artifacts/golden_vectors.sha256

  Run via: `lake -d lean env lean --run lean/EmitGoldenVectors.lean`
-/

import CertFlow

open CertFlow

/-! ### Minimal Pure-Init SHA-256 (RFC 6234) for Self-Contained Golden-Vector Digest -/

namespace PureSha256

private def rotr (x : UInt32) (n : UInt32) : UInt32 :=
  (x >>> n) ||| (x <<< (32 - n))

private def kTable : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]

private def hexDigit (n : UInt32) : Char :=
  match n.toNat with
  | 0 => '0' | 1 => '1' | 2 => '2' | 3 => '3'
  | 4 => '4' | 5 => '5' | 6 => '6' | 7 => '7'
  | 8 => '8' | 9 => '9' | 10 => 'a' | 11 => 'b'
  | 12 => 'c' | 13 => 'd' | 14 => 'e' | _ => 'f'

private def u32ToHex (x : UInt32) : String :=
  String.ofList [
    hexDigit ((x >>> 28) &&& 0xf),
    hexDigit ((x >>> 24) &&& 0xf),
    hexDigit ((x >>> 20) &&& 0xf),
    hexDigit ((x >>> 16) &&& 0xf),
    hexDigit ((x >>> 12) &&& 0xf),
    hexDigit ((x >>> 8) &&& 0xf),
    hexDigit ((x >>> 4) &&& 0xf),
    hexDigit (x &&& 0xf)
  ]

def sha256Hex (msg : ByteArray) : String := Id.run do
  let bitLen : UInt64 := msg.size.toUInt64 * 8
  let mut padded := msg.push 0x80
  while (padded.size % 64) != 56 do
    padded := padded.push 0x00
  for i in [0:8] do
    let shift : UInt64 := ((7 - i) * 8).toUInt64
    padded := padded.push ((bitLen >>> shift) &&& 0xff).toUInt8
  let mut h0 : UInt32 := 0x6a09e667
  let mut h1 : UInt32 := 0xbb67ae85
  let mut h2 : UInt32 := 0x3c6ef372
  let mut h3 : UInt32 := 0xa54ff53a
  let mut h4 : UInt32 := 0x510e527f
  let mut h5 : UInt32 := 0x9b05688c
  let mut h6 : UInt32 := 0x1f83d9ab
  let mut h7 : UInt32 := 0x5be0cd19
  let numBlocks := padded.size / 64
  for b in [0:numBlocks] do
    let base := b * 64
    let mut w : Array UInt32 := Array.replicate 64 0
    for i in [0:16] do
      let idx := base + i * 4
      let b0 := (padded.get! idx).toUInt32
      let b1 := (padded.get! (idx + 1)).toUInt32
      let b2 := (padded.get! (idx + 2)).toUInt32
      let b3 := (padded.get! (idx + 3)).toUInt32
      w := w.set! i ((b0 <<< 24) ||| (b1 <<< 16) ||| (b2 <<< 8) ||| b3)
    for i in [16:64] do
      let w15 := w.getD (i - 15) 0
      let w2 := w.getD (i - 2) 0
      let s0 := (rotr w15 7) ^^^ (rotr w15 18) ^^^ (w15 >>> 3)
      let s1 := (rotr w2 17) ^^^ (rotr w2 19) ^^^ (w2 >>> 10)
      w := w.set! i ((w.getD (i - 16) 0) + s0 + (w.getD (i - 7) 0) + s1)
    let mut a := h0
    let mut bb := h1
    let mut c := h2
    let mut d := h3
    let mut e := h4
    let mut f := h5
    let mut g := h6
    let mut hh := h7
    for i in [0:64] do
      let s1 := (rotr e 6) ^^^ (rotr e 11) ^^^ (rotr e 25)
      let ch := (e &&& f) ^^^ ((~~~e) &&& g)
      let temp1 := hh + s1 + ch + (kTable.getD i 0) + (w.getD i 0)
      let s0 := (rotr a 2) ^^^ (rotr a 13) ^^^ (rotr a 22)
      let maj := (a &&& bb) ^^^ (a &&& c) ^^^ (bb &&& c)
      let temp2 := s0 + maj
      hh := g
      g := f
      f := e
      e := d + temp1
      d := c
      c := bb
      bb := a
      a := temp1 + temp2
    h0 := h0 + a
    h1 := h1 + bb
    h2 := h2 + c
    h3 := h3 + d
    h4 := h4 + e
    h5 := h5 + f
    h6 := h6 + g
    h7 := h7 + hh
  u32ToHex h0 ++ u32ToHex h1 ++ u32ToHex h2 ++ u32ToHex h3 ++
  u32ToHex h4 ++ u32ToHex h5 ++ u32ToHex h6 ++ u32ToHex h7

end PureSha256

/-! ### Exact Dyadic Rational Constructors & JSON Formatting -/

private def q (n : Int) (d : Nat) (hd : 0 < d := by decide) : Q :=
  Q.reduce ⟨n, d, hd⟩

private def qJson (x : Q) : String :=
  let r := Q.reduce x
  "[" ++ toString r.num ++ "," ++ toString r.den ++ "]"

private def listJson (f : α → String) (xs : List α) : String :=
  "[" ++ String.intercalate "," (xs.map f) ++ "]"

private def qListJson (xs : List Q) : String := listJson qJson xs

private def matJson (rows : List (List Q)) : String := listJson qListJson rows

private def ivJson (ivs : List RatInterval) : String :=
  "{\"lo\":" ++ qListJson (ivs.map (fun iv => Q.reduce iv.lo)) ++
  ",\"hi\":" ++ qListJson (ivs.map (fun iv => Q.reduce iv.hi)) ++ "}"

private def mkRows (w : List (List Q)) (b : List Q) : List (List Q × Q) :=
  w.zip b

private def mkQuantRows (wh dq : List (List Q)) (bh bdq : List Q) :
    List (List Q × List Q × Q × Q) :=
  ((wh.zip dq).zip (bh.zip bdq)).map (fun ((rwh, rdq), (rbh, rbdq)) => (rwh, rdq, rbh, rbdq))

private def mkBox (lo hi : List Q) : List RatInterval :=
  (lo.zip hi).map (fun (l, u) => ⟨l, u⟩)

/-- Deterministic dyadic matrix generator for `H = 120` non-multiple AVX-512 tail network. -/
private def h120W1 : List (List Q) :=
  (List.range 120).map (fun i =>
    (List.range 16).map (fun j =>
      let raw : Int := (((i * 7 + j * 11 + 3) % 9 : Nat) : Int) - 4
      q raw 32))

private def h120B1 : List Q :=
  (List.range 120).map (fun i =>
    let raw : Int := (((i * 5 + 1) % 7 : Nat) : Int) - 3
    q raw 16)

private def h120W2 : List (List Q) :=
  [ (List.range 120).map (fun j =>
      let raw : Int := if j % 3 == 0 then 3 else if j % 3 == 1 then 1 else -1
      q raw 64),
    (List.range 120).map (fun j =>
      let raw : Int := if j % 4 == 0 then -2 else if j % 2 == 0 then 1 else -1
      q raw 64) ]

private def h120B2 : List Q := [q 1 2, q (-1) 4]

private def h120XLo : List Q :=
  (List.range 16).map (fun j => q ((j % 5 : Nat) : Int) 8)

private def h120XHi : List Q :=
  (List.range 16).map (fun j => q (((j % 5 : Nat) : Int) + 1) 8)

private def h120XTrue : List Q :=
  (List.range 16).map (fun j => q (2 * ((j % 5 : Nat) : Int) + 1) 16)

/-! ### 10 Canonical Benchmark Networks (`Cohort A`) -/

private def emitNet01 : String :=
  -- net01_ibp_mlp_small: Linear(3->4) -> ReLU -> Linear(4->2), IBP
  let xLo := [q 1 2, q (-1) 4, q 1 4]
  let xHi := [q 1 1, q 1 4, q 3 4]
  let xTrue := [q 3 4, q 0 1, q 1 2]
  let w1 := [
    [q 1 1, q 1 2, q (-1) 4],
    [q (-1) 2, q 1 1, q 1 2],
    [q 3 4, q (-1) 2, q 1 1],
    [q (-1) 4, q (-1) 2, q 1 2]
  ]
  let b1 := [q 1 4, q 1 8, q (-1) 8, q 1 4]
  let w2 := [
    [q 1 1, q 1 4, q 3 4, q (-1) 4],
    [q (-1) 2, q 1 2, q (-1) 4, q 1 2]
  ]
  let b2 := [q 1 2, q (-1) 4]
  let iv0 := mkBox xLo xHi
  let iv1 := ibpLinear (mkRows w1 b1) iv0
  let iv2 := iv1.map reluIBP
  let iv3 := ibpLinear (mkRows w2 b2) iv2
  let y1 := evalLinear (mkRows w1 b1) xTrue
  let y2 := y1.map reluQ
  let y3 := evalLinear (mkRows w2 b2) y2
  "{\"id\":\"net01_ibp_mlp_small\",\"method\":\"IBP\",\"architecture\":\"mlp_relu\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w1 ++ ",\"b\":" ++ qListJson b1 ++ "}," ++
    "{\"type\":\"relu\"}," ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w2 ++ ",\"b\":" ++ qListJson b2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson iv3 ++ ",\"true_output\":" ++ qListJson y3 ++ "}"

private def emitNet02 : String :=
  -- net02_deeppoly_crossing_relu: crossing neurons with non-dyadic slopes 1/3, 2/3, 1/2!
  let xLo := [q (-1) 1, q (-1) 2]
  let xHi := [q 1 1, q 1 2]
  let xTrue := [q 1 4, q (-1) 4]
  let w1 := [
    [q 1 1, q 1 1],
    [q 1 1, q (-1) 1],
    [q (-1) 1, q 1 1]
  ]
  let b1 := [q (-1) 2, q 1 2, q 0 1]
  let w2 := [
    [q 1 1, q 1 2, q (-1) 2],
    [q (-1) 2, q (-1) 4, q 1 1]
  ]
  let b2 := [q 1 2, q 0 1]
  let iv0 := mkBox xLo xHi
  let s0 := identitySymLayer 2
  let s1 := symLinear (mkRows w1 b1) s0 2
  let s2 := symReLU s1 iv0 2
  let s3 := symLinear (mkRows w2 b2) s2 2
  let outIv := concretizeSymLayer s3 iv0
  let y1 := evalLinear (mkRows w1 b1) xTrue
  let y2 := y1.map reluQ
  let y3 := evalLinear (mkRows w2 b2) y2
  "{\"id\":\"net02_deeppoly_crossing_relu\",\"method\":\"DeepPoly\",\"architecture\":\"mlp_relu\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w1 ++ ",\"b\":" ++ qListJson b1 ++ "}," ++
    "{\"type\":\"relu\"}," ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w2 ++ ",\"b\":" ++ qListJson b2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson outIv ++ ",\"true_output\":" ++ qListJson y3 ++ "}"

private def emitNet03 : String :=
  -- net03_rellens_skip_cancel: y = x - x over [-1, 1]^4 -> exact [0, 0]^4!
  let xLo := [q (-1) 1, q (-1) 1, q (-3) 2, q (-1) 2]
  let xHi := [q 1 1, q 1 1, q 3 2, q 1 2]
  let xTrue := [q 1 2, q (-1) 4, q 3 4, q (-1) 8]
  let iv0 := mkBox xLo xHi
  let s0 := identitySymLayer 4
  let sDiff := symSub s0 s0
  let outIv := concretizeSymLayer sDiff iv0
  let yTrue := vecSub xTrue xTrue
  "{\"id\":\"net03_rellens_skip_cancel\",\"method\":\"RelLens\",\"architecture\":\"skip_cancel\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[{\"type\":\"skip_sub_identity\"}]," ++
  "\"lean_bounds\":" ++ ivJson outIv ++ ",\"true_output\":" ++ qListJson yTrue ++ "}"

private def emitNet04 : String :=
  -- net04_rellens_resnet_block: y = x + W2 * ReLU(W1 * x + b1) + b2
  let xLo := [q 0 1, q (-1) 2, q (-1) 4]
  let xHi := [q 1 1, q 1 2, q 3 4]
  let xTrue := [q 1 2, q 1 4, q 1 4]
  let w1 := [
    [q 1 2, q (-1) 2, q 1 4],
    [q (-1) 2, q 1 2, q 1 2],
    [q 1 4, q 1 4, q (-1) 2],
    [q 1 2, q 1 4, q 1 4]
  ]
  let b1 := [q 1 8, q (-1) 8, q 1 4, q (-1) 4]
  let w2 := [
    [q 1 2, q (-1) 4, q 1 4, q 1 2],
    [q (-1) 4, q 1 2, q (-1) 4, q 1 4],
    [q 1 4, q 1 4, q 1 2, q (-1) 4]
  ]
  let b2 := [q 1 2, q (-1) 4, q 0 1]
  let iv0 := mkBox xLo xHi
  let s0 := identitySymLayer 3
  let s1 := symLinear (mkRows w1 b1) s0 3
  let s2 := symReLU s1 iv0 3
  let s3 := symLinear (mkRows w2 b2) s2 3
  let sRes := symAdd s0 s3
  let outIv := concretizeSymLayer sRes iv0
  let y1 := evalLinear (mkRows w1 b1) xTrue
  let y2 := y1.map reluQ
  let y3 := evalLinear (mkRows w2 b2) y2
  let yRes := vecAdd xTrue y3
  "{\"id\":\"net04_rellens_resnet_block\",\"method\":\"RelLens\",\"architecture\":\"resnet_block\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"residual_mlp\",\"W1\":" ++ matJson w1 ++ ",\"b1\":" ++ qListJson b1 ++
    ",\"W2\":" ++ matJson w2 ++ ",\"b2\":" ++ qListJson b2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson outIv ++ ",\"true_output\":" ++ qListJson yRes ++ "}"

private def emitNet05 : String :=
  -- net05_conv1d_relu: Conv1D(in=6, k=3 -> out=4) -> ReLU -> Linear(4->2), DeepPoly
  let xLo := [q 0 1, q (-1) 4, q 1 4, q (-1) 2, q 0 1, q 1 4]
  let xHi := [q 1 2, q 1 2, q 3 4, q 1 4, q 1 2, q 3 4]
  let xTrue := [q 1 4, q 1 8, q 1 2, q (-1) 8, q 1 4, q 1 2]
  let kernel := [q 1 2, q (-1) 4, q 3 4]
  let convBias := q 1 8
  let w2 := [
    [q 1 1, q 1 2, q 1 2, q 1 4],
    [q (-1) 2, q 1 4, q (-1) 2, q (-1) 4]
  ]
  let b2 := [q 1 4, q (-1) 4]
  let iv0 := mkBox xLo xHi
  let convRows := conv1dToRows kernel convBias 6
  let s0 := identitySymLayer 6
  let s1 := symLinear convRows s0 6
  let s2 := symReLU s1 iv0 6
  let s3 := symLinear (mkRows w2 b2) s2 6
  let outIv := concretizeSymLayer s3 iv0
  let c1 := evalConv1D kernel convBias xTrue
  let c2 := c1.map reluQ
  let yOut := evalLinear (mkRows w2 b2) c2
  "{\"id\":\"net05_conv1d_relu\",\"method\":\"DeepPoly\",\"architecture\":\"conv1d_relu\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"conv1d\",\"kernel\":" ++ qListJson kernel ++ ",\"bias\":" ++ qJson convBias ++ "}," ++
    "{\"type\":\"relu\"}," ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w2 ++ ",\"b\":" ++ qListJson b2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson outIv ++ ",\"true_output\":" ++ qListJson yOut ++ "}"

private def emitNet06 : String :=
  -- net06_leaky_relu_mlp: Linear(3->4) -> LeakyReLU(beta=1/4) -> Linear(4->2), DeepPoly
  let xLo := [q (-1) 2, q (-1) 2, q 0 1]
  let xHi := [q 1 2, q 1 2, q 1 1]
  let xTrue := [q 1 4, q (-1) 4, q 1 2]
  let beta := q 1 4
  let w1 := [
    [q 1 1, q (-1) 2, q 1 2],
    [q (-1) 2, q 1 1, q (-1) 4],
    [q 1 2, q 1 2, q (-1) 2],
    [q (-1) 4, q (-1) 2, q 1 1]
  ]
  let b1 := [q (-1) 8, q 1 8, q 0 1, q (-1) 4]
  let w2 := [
    [q 1 1, q 1 2, q 1 4, q 1 2],
    [q (-1) 2, q (-1) 4, q 1 2, q (-1) 2]
  ]
  let b2 := [q 1 2, q (-1) 4]
  let iv0 := mkBox xLo xHi
  let s0 := identitySymLayer 3
  let s1 := symLinear (mkRows w1 b1) s0 3
  let s2 := symLeakyReLU beta s1 iv0
  let s3 := symLinear (mkRows w2 b2) s2 3
  let outIv := concretizeSymLayer s3 iv0
  let y1 := evalLinear (mkRows w1 b1) xTrue
  let y2 := y1.map (leakyReluQ beta)
  let y3 := evalLinear (mkRows w2 b2) y2
  "{\"id\":\"net06_leaky_relu_mlp\",\"method\":\"DeepPoly\",\"architecture\":\"mlp_leaky_relu\"," ++
  "\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w1 ++ ",\"b\":" ++ qListJson b1 ++ "}," ++
    "{\"type\":\"leaky_relu\",\"beta\":" ++ qJson beta ++ "}," ++
    "{\"type\":\"linear\",\"W\":" ++ matJson w2 ++ ",\"b\":" ++ qListJson b2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson outIv ++ ",\"true_output\":" ++ qListJson y3 ++ "}"

private def emitQuantNet (id schemeName : String) (scale1 scale2 : Q)
    (s1 s2 : QuantScheme) (wTrue1 wHat1 : List (List Q)) (b1 : List Q)
    (wTrue2 wHat2 : List (List Q)) (b2 : List Q)
    (xLo xHi xTrue : List Q) : String :=
  let r1 := Q.reduce (schemeRadius s1 scale1)
  let r2 := Q.reduce (schemeRadius s2 scale2)
  let dq1 := wHat1.map (fun row => row.map (fun _ => r1))
  let dq2 := wHat2.map (fun row => row.map (fun _ => r2))
  let bdq1 := b1.map (fun _ => q 0 1)
  let bdq2 := b2.map (fun _ => q 0 1)
  let iv0 := mkBox xLo xHi
  let iv1 := ibpQuantLinear (mkQuantRows wHat1 dq1 b1 bdq1) iv0
  let iv2 := iv1.map reluIBP
  let iv3 := ibpQuantLinear (mkQuantRows wHat2 dq2 b2 bdq2) iv2
  let y1 := evalLinear (mkRows wTrue1 b1) xTrue
  let y2 := y1.map reluQ
  let y3 := evalLinear (mkRows wTrue2 b2) y2
  "{\"id\":\"" ++ id ++ "\",\"method\":\"QuantIBP\",\"architecture\":\"quant_mlp_relu\"," ++
  "\"quant_scheme\":\"" ++ schemeName ++ "\",\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson xLo ++ ",\"x_hi\":" ++ qListJson xHi ++ ",\"x_true\":" ++ qListJson xTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"quant_linear\",\"W_hat\":" ++ matJson wHat1 ++ ",\"W_true\":" ++ matJson wTrue1 ++
    ",\"delta_q\":" ++ matJson dq1 ++ ",\"b\":" ++ qListJson b1 ++ ",\"b_dq\":" ++ qListJson bdq1 ++ "}," ++
    "{\"type\":\"relu\"}," ++
    "{\"type\":\"quant_linear\",\"W_hat\":" ++ matJson wHat2 ++ ",\"W_true\":" ++ matJson wTrue2 ++
    ",\"delta_q\":" ++ matJson dq2 ++ ",\"b\":" ++ qListJson b2 ++ ",\"b_dq\":" ++ qListJson bdq2 ++ "}" ++
  "]," ++
  "\"lean_bounds\":" ++ ivJson iv3 ++ ",\"true_output\":" ++ qListJson y3 ++ "}"

private def emitNet07 : String :=
  -- Q4_0: scale = 1/16 -> delta_q = 1/32
  let xLo := [q 1 2, q (-1) 4, q 1 4]
  let xHi := [q 1 1, q 1 4, q 3 4]
  let xTrue := [q 3 4, q 1 8, q 1 2]
  let wHat1 := [
    [q 1 1, q 1 2, q (-1) 4],
    [q (-1) 2, q 3 4, q 1 2],
    [q 3 4, q (-1) 4, q 1 1]
  ]
  -- True weights perturbed by ±1/64 (strictly within delta_q = 1/32)
  let wTrue1 := [
    [q 63 64, q 33 64, q (-17) 64],
    [q (-31) 64, q 47 64, q 33 64],
    [q 49 64, q (-15) 64, q 63 64]
  ]
  let b1 := [q 1 4, q 1 8, q 1 8]
  let wHat2 := [
    [q 1 1, q 1 2, q 3 4],
    [q (-1) 2, q 1 4, q (-1) 2]
  ]
  let wTrue2 := [
    [q 63 64, q 33 64, q 47 64],
    [q (-31) 64, q 17 64, q (-33) 64]
  ]
  let b2 := [q 1 2, q (-1) 4]
  emitQuantNet "net07_quant_q4_0" "Q4_0" (q 1 16) (q 1 16)
    QuantScheme.Q4_0 QuantScheme.Q4_0 wTrue1 wHat1 b1 wTrue2 wHat2 b2 xLo xHi xTrue

private def emitNet08 : String :=
  -- Q8_0: scale = 1/128 -> delta_q = 1/256
  let xLo := [q 1 2, q (-1) 4, q 1 4]
  let xHi := [q 1 1, q 1 4, q 3 4]
  let xTrue := [q 3 4, q 1 8, q 1 2]
  let wHat1 := [
    [q 1 1, q 1 2, q (-1) 4],
    [q (-1) 2, q 3 4, q 1 2],
    [q 3 4, q (-1) 4, q 1 1]
  ]
  let wTrue1 := [
    [q 511 512, q 257 512, q (-129) 512],
    [q (-255) 512, q 383 512, q 257 512],
    [q 385 512, q (-127) 512, q 511 512]
  ]
  let b1 := [q 1 4, q 1 8, q 1 8]
  let wHat2 := [
    [q 1 1, q 1 2, q 3 4],
    [q (-1) 2, q 1 4, q (-1) 2]
  ]
  let wTrue2 := [
    [q 511 512, q 257 512, q 383 512],
    [q (-255) 512, q 129 512, q (-257) 512]
  ]
  let b2 := [q 1 2, q (-1) 4]
  emitQuantNet "net08_quant_q8_0" "Q8_0" (q 1 128) (q 1 128)
    QuantScheme.Q8_0 QuantScheme.Q8_0 wTrue1 wHat1 b1 wTrue2 wHat2 b2 xLo xHi xTrue

private def emitNet09 : String :=
  -- Hybrid Lattice: Layer 1 EZ_LATTICE_E8 (scale=1/64 -> dq=1/64), Layer 2 SPHERELUT_K4 (scale=1/32 -> dq=1/64)
  let xLo := [q 1 4, q (-1) 4, q 1 4, q 0 1]
  let xHi := [q 3 4, q 1 4, q 3 4, q 1 2]
  let xTrue := [q 1 2, q 0 1, q 1 2, q 1 4]
  let wHat1 := [
    [q 1 1, q 1 2, q (-1) 4, q 1 2],
    [q (-1) 4, q 1 1, q 1 2, q (-1) 4],
    [q 1 2, q (-1) 4, q 1 1, q 1 4],
    [q (-1) 2, q 1 4, q 1 4, q 3 4]
  ]
  let wTrue1 := [
    [q 127 128, q 65 128, q (-33) 128, q 63 128],
    [q (-31) 128, q 127 128, q 65 128, q (-33) 128],
    [q 65 128, q (-31) 128, q 127 128, q 33 128],
    [q (-63) 128, q 33 128, q 31 128, q 95 128]
  ]
  let b1 := [q 1 8, q 1 8, q 0 1, q 1 8]
  let wHat2 := [
    [q 3 4, q 1 2, q 3 4, q 1 4],
    [q (-1) 2, q (-1) 4, q (-1) 4, q 1 2]
  ]
  let wTrue2 := [
    [q 95 128, q 65 128, q 95 128, q 33 128],
    [q (-63) 128, q (-31) 128, q (-33) 128, q 65 128]
  ]
  let b2 := [q 1 2, q (-1) 4]
  emitQuantNet "net09_quant_e8_and_k4" "EZ_LATTICE_E8+SPHERELUT_K4" (q 1 64) (q 1 32)
    QuantScheme.EZ_LATTICE_E8 QuantScheme.SPHERELUT_K4
    wTrue1 wHat1 b1 wTrue2 wHat2 b2 xLo xHi xTrue

private def emitNet10 : String :=
  -- net10_avx512_h120_tail: Linear(16 -> 120) -> ReLU -> Linear(120 -> 2), non-multiple ZMM width 120 = 7*16 + 8!
  let iv0 := mkBox h120XLo h120XHi
  let iv1 := ibpLinear (mkRows h120W1 h120B1) iv0
  let iv2 := iv1.map reluIBP
  let iv3 := ibpLinear (mkRows h120W2 h120B2) iv2
  let y1 := evalLinear (mkRows h120W1 h120B1) h120XTrue
  let y2 := y1.map reluQ
  let y3 := evalLinear (mkRows h120W2 h120B2) y2
  "{\"id\":\"net10_avx512_h120_tail\",\"method\":\"IBP\",\"architecture\":\"mlp_relu_h120\"," ++
  "\"hidden_width\":120,\"target_class\":0," ++
  "\"x_lo\":" ++ qListJson h120XLo ++ ",\"x_hi\":" ++ qListJson h120XHi ++ ",\"x_true\":" ++ qListJson h120XTrue ++ "," ++
  "\"layers\":[" ++
    "{\"type\":\"linear\",\"W\":" ++ matJson h120W1 ++ ",\"b\":" ++ qListJson h120B1 ++ "}," ++
    "{\"type\":\"relu\"}," ++
    "{\"type\":\"linear\",\"W\":" ++ matJson h120W2 ++ ",\"b\":" ++ qListJson h120B2 ++ "}" ++
  "]," ++
  "\"hidden_lean_bounds\":" ++ ivJson iv2 ++ "," ++
  "\"lean_bounds\":" ++ ivJson iv3 ++ ",\"true_output\":" ++ qListJson y3 ++ "}"

def main : IO Unit := do
  let cwd ← IO.currentDir
  let inLeanDir ← System.FilePath.pathExists (cwd / "lakefile.toml")
  let artDir := if inLeanDir then cwd / ".." / "artifacts" else cwd / "artifacts"
  IO.FS.createDirAll artDir
  let nets := [
    emitNet01, emitNet02, emitNet03, emitNet04, emitNet05,
    emitNet06, emitNet07, emitNet08, emitNet09, emitNet10
  ]
  let payload :=
    "{\n" ++
    "  \"schema_version\": \"certflow-golden-v1.0.0\",\n" ++
    "  \"lean_toolchain\": \"leanprover/lean4:v4.37.0\",\n" ++
    "  \"network_count\": 10,\n" ++
    "  \"networks\": [\n    " ++
    String.intercalate ",\n    " nets ++
    "\n  ]\n" ++
    "}\n"
  let jsonPath := artDir / "golden_vectors.json"
  let shaPath := artDir / "golden_vectors.sha256"
  IO.FS.writeFile jsonPath payload
  let digest := PureSha256.sha256Hex payload.toUTF8
  IO.FS.writeFile shaPath (digest ++ "  golden_vectors.json\n")
  IO.println s!"Emitted {nets.length} canonical Lean golden networks -> {jsonPath}"
  IO.println s!"SHA-256: {digest}"
