<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="certflow-frontier — Verified Results Overview" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · `Neural & Tensor Compilers` · Related: [`reltaylor-fp`](https://github.com/inSeas0n/reltaylor-fp) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [`safebarrier-av`](https://github.com/inSeas0n/safebarrier-av) · [`einsumcert-frontier`](https://github.com/inSeas0n/einsumcert-frontier) · [Agent Index](llms.txt) · [Full Catalog](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

> **Preprint (7 pp, CC-BY-4.0):** [Monograph & BibTeX](https://jordanendres.com/papers/certflow-frontier) · [Preprint PDF](https://jordanendres.com/papers/certflow-frontier.pdf) · TeX in [`paper/`](paper/main.tex)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314303.svg)](https://doi.org/10.5281/zenodo.25314303)

# CertFlow v1.0.0

**Proof-Carrying Outward-Rounded & Quantized DNN Certifier Compiler** combining a 5-module Pure-`Init` Lean `4.37.0` proof tower, Z3 `QF_NRA` + IEEE-754 `FP(8, 24)` verification, zero-flush C++20 AVX-512F EVEX static directed-rounding (`{rd-sae}` / `{ru-sae}`) kernels, static zero-header `sm_89` PTX (`KernelGuard` `WF1`–`WF5`) schedule certification, and 3-way Lean ↔ AVX-512F ↔ Python `Fraction` soundness enclosure parity.

- **Author:** Jordan D. Endres (Independent Researcher, [ORCID 0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com))
- **License:** `MIT` (code — see [LICENSE](LICENSE)) & `CC0-1.0` (formal proofs, golden vectors, and benchmark artifacts — see [LICENSE-DATA-CC0](LICENSE-DATA-CC0))
- **AI Assistance Disclosure:** Authored and verified with assistance from Gemini 4 Neon xHigh; all formal theorems are machine-checked by the Lean `4.37.0` kernel, Z3 `5.5.0`, and live AVX-512F hardware differential tests.

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Core Architecture & Verified Gates

1. **5-Module Pure-`Init` Lean `4.37.0` Proof Tower (`lean/`):**
   - `CertFlow/OutwardInterval.lean`: Constructive exact rationals (`Q`), rational intervals (`RatInterval`), fail-closed `l > u` guards, and split-sign outward-rounded affine soundness (`CF1`, closing `BUG1`).
   - `CertFlow/DeepPolyAndRelLens.lean`: Crossing-ReLU & LeakyReLU triangle relaxation (`CF2`, closing `BUG2`), symbolic linear back-substitution, `RelLens` residual skip cancellation (`CF4`, closing `BUG4`), and `Conv1D` window lowering.
   - `CertFlow/QuantizedWeightBounds.lean`: Bilinear weight-perturbation enclosure (`CF3`, closing `BUG3`) instantiated for `Q4_0`, `Q8_0`, `EZ_LATTICE_E8`, and `SPHERELUT_K4`.
   - `CertFlow/MarginAndScheduleCert.lean`: Multi-layer inductive soundness, positive outward margin theorem (`CF5`), AVX-512 masked `H = 120` tail zero-garbage exactness (`120 = 7 * 16 + 8`, mask `0x00FF`), and static `KernelGuard` `WF1`–`WF5` `sm_89` PTX RAW+WAR barrier DRF soundness.
   - `CertFlow/InhabitationAndRefinement.lean`: Constructive non-vacuity inhabitation witnesses + executable exact-rational oracle shared directly with `EmitGoldenVectors.lean`.
   - **Axiom Audit (`lean/VerifyAxioms.lean`):** **62 / 62** public theorems verified with **0 `sorryAx`**, **0 `Lean.ofReduceBool`**, **0 `Lean.trustCompiler`**, **0 `Classical.choice`**, **0 `Quot.sound`**, and **0 Mathlib**.
   - **Negative Controls (`lean/neg/neg_01..neg_10.lean`):** **10 / 10** mathematically false claims fail strictly on Lean kernel elaboration (`rc = 1`).
2. **Z3 Symbolic & IEEE-754 `FPSort(8, 24)` Suite (`proofs/symbolic/verify_certflow_z3.py`):**
   - **12 / 12** checks pass (`CF1`–`CF5` `SAT` anti-vacuity + `UNSAT` negation, LeakyReLU/outward-slope soundness, `BUG1`–`BUG4` witnesses including Z3 `FP32` `RNE(2^24 - 0.5) - 2^24 = 0.0` false-safe vs `RTN = -1.0` sound and subnormal `2^-149 * 0.5` directed rounding).
3. **Zero-Flush C++20 AVX-512F EVEX Directed-Rounding Engine (`csrc/certflow_kernels.{h,cpp}`):**
   - Compiled via MSVC `/O2 /arch:AVX512 /fp:strict /std:c++20 /LD /W3` with `#pragma fp_contract(off)` + `#pragma fenv_access(on)`.
   - Disassembly audited (`dumpbin /disasm`): **64** `{rd-sae}` and **66** `{ru-sae}` EVEX vector instructions with **0** `{1to16}` broadcast miscompilations and zero MXCSR toggles in the hot path.
   - Masked non-multiple tail support (`_mm512_maskz_loadu_ps`) + single-pass fused IEEE-754 exponent `NaN`/`Inf` fail-closed guards + scoped `FTZ=0`/`DAZ=0` subnormal protection.
4. **Static Zero-Header `sm_89` PTX Emitter (`src/certflow/codegen_cuda.py`):**
   - Emits `artifacts/emitted/certflow_affine_sm89.cu` and `certflow_quant_affine_sm89.cu` with inline PTX `add.rm.f32`/`add.rp.f32`/`mul.rm.f32`/`mul.rp.f32` and `KernelGuard` `WF1`–`WF5` JSON schedule certificates statically (**0 GPU launches**, strictly `0 B` GPU).
5. **Drop-In Python API & `auto_LiRPA`-Compatible Shim (`src/certflow/shim.py`):**
   - `certflow.certify(...)`, `BoundedModule`, `PerturbationLpNorm`, `BoundedTensor`, and SHA-256 tamper-evident `RobustnessCert` (JSON + Pure-`Init` Lean `4.37.0` theorem export).

---

## Measured Results (`artifacts/phase1_report.json`, Strictly `0 B` GPU)

### Cohort A — 3-Way Soundness Enclosure Parity (`10 / 10` Networks)
- `lo_avx512 <= lo_lean <= true_output <= hi_lean <= hi_avx512` holds on **143 / 143** checked outputs (including all 120 hidden neurons of `net10_avx512_h120_tail`) with **0** inward-rounding violations and **100%** exact Lean ↔ Python `Fraction` rational parity.

### Cohort B — Quiescent Ryzen 7 9800X3D AVX-512F EVEX Speedup & Bound Tightness

| Layer Width (`H`) | AVX-512F EVEX (`us`) | vs. `fesetround` (row) | vs. `fesetround` (batched) | vs. NumPy Outward | vs. Python `Fraction` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `8.870` | `2.31×` | `1.77×` | `1.29×` | `1,019×` |
| `120` (masked tail) | `9.695` | `5.67×` | `6.76×` | `2.03×` | `3,265×` |
| `256` | `13.390` | `38.42×` | `36.69×` | `21.00×` | — |
| `512` | `30.433` | **`68.45×`** | **`66.06×`** | **`36.82×`** | — |
| `1024` | `120.150` | **`68.85×`** | **`67.03×`** | **`37.03×`** | — |

- **Quantized `CF3` AVX-512F EVEX vs. `fesetround`:** **`79.33×`** at `H = 120` (`14.133 us`) and **`411.63×`** at `H = 512` (`48.900 us`).
- **Bound Tightness:** Skip cancellation (`x - x`) width `4.0 -> 0.0` (`-100%`, `RelLens` vs. `IBP`); correlated crossing-ReLU MLP width `4.75 -> 1.375` (`-71.05%`, `DeepPoly` vs. `IBP`); ResNet block width `1.958 -> 1.577` (`-19.45%`, `RelLens` vs. `IBP`).
- **Quantized `CF3` Certified Margins (`16->32->2`):** `FP32 (+2.241)` > `Q8_0 (+2.191)` > `SPHERELUT_K4 (+1.916)` > `EZ_LATTICE_E8 (+1.612)` > `Q4_0 (+1.408)` (all `SAFE`, zero weight-flip leaks).

### Cohort C — Adversarial Red-Team Matrix (`12 / 12` Blocked Fail-Closed)
- All 12 attacks (`ATK-01` RNE false-safe, `ATK-02` dropped ReLU intercept, `ATK-03` invalid `alpha`, `ATK-04` missing `delta_q`, `ATK-05` IBP wrapping, `ATK-06` inverted box, `ATK-07` `NaN`/`Inf`, `ATK-08` `H = 120` tail poison, `ATK-09` subnormal underflow, `ATK-10` weight sign swap, `ATK-11` missing `sm_89` WAR barrier, `ATK-12` SHA-256 tamper) are blocked fail-closed.

---

## Reproducing All Checks (CPU-Only, `0 B` GPU)

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONUTF8 = '1'
uv sync

# 1. Sequential Pure-Init Lean 4.37.0 build, axiom audit, and golden-vector emission
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true -D linter.unusedSimpArgs=true -D linter.unusedVariables=true lean/VerifyAxioms.lean
lake -d lean env lean -D warningAsError=true -D warn.sorry=true -D linter.unusedSimpArgs=true -D linter.unusedVariables=true --run lean/EmitGoldenVectors.lean

# 2. Z3 symbolic + IEEE-754 FP(8,24) proof suite
uv run python proofs/symbolic/verify_certflow_z3.py

# 3. Compile AVX-512F EVEX DLL (VS 2022 BuildTools) and run all 3 cohorts
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cl /nologo /O2 /arch:AVX512 /fp:strict /std:c++20 /LD /W3 csrc\certflow_kernels.cpp /Fo:artifacts\build\certflow_kernels.obj /Fe:artifacts\build\certflow_kernels.dll'
uv run python -m bench.run_all_cohorts

# 4. Full pytest, ruff, and ty gates
uv run python -m pytest -v
uv run ruff check .
uv run ty check
```
