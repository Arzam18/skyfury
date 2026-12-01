# Skyfury Android ARM64 NEON + DotProd port

## Target

- Android NDK r27c (`27.2.12479018`)
- Android API 24
- `aarch64-linux-android`
- ARMv8.2-A NEON + DotProd (`-march=armv8.2-a+dotprod`)
- Cortex-A76 tuning (`-mtune=cortex-a76`)
- PIE executable with 16 KiB maximum ELF page size
- Static C++ runtime; no `libc++_shared.so` runtime dependency

## Network handling

The network is intentionally not included in this source ZIP. The Android workflow uses the network already stored in the user's repository at:

`nets/skyfury-net.npz`

The workflow fails early if this exact file is absent or empty. It does not download, replace, or modify the fork's network. The Makefile embeds this file into the engine through `src/embedded_net.S`, so the produced executable does not need a separate network file at runtime.

## Port implementation

- Added an AArch64 NEON backend in `src/nnue.h` for accumulator copying and updates, incremental perspective refresh, quantization, the sparse blocked-4 int8 layer, optional threat residual, and the floating-point output layers.
- Uses `vdotq_s32` when `__ARM_FEATURE_DOTPROD` is available, producing SDOT instructions for the packed int8 dot products. A NEON-only fallback is retained for AArch64 builds without DotProd.
- Kept the existing AVX2, AVX-VNNI, and AVX-512 implementations behind their original x86 feature guards.
- Removed the unconditional x86 intrinsic header from `src/types.h` on AArch64.
- Uses `posix_memalign` for 64-byte aligned allocations on Android.
- Added the `make android-neon` target and an Android GitHub Actions workflow.

No chess search, move-generation, UCI, or network-format changes are intended.

## Verification performed during porting

- Host x86-64-v3 compilation completed without compiler errors or warnings.
- Host perft suite passed: 598,496,743 nodes across the included positions.
- Host UCI handshake returned `uciok` and `readyok`; a search returned a legal `bestmove`.
- AArch64 Clang target compilation of the engine translation unit produced an ELF64 AArch64 object.
- AArch64 disassembly contained NEON vector instructions, FMLA, and SDOT.
- Workflow YAML and embedded shell scripts were syntax-checked.

## Not yet verified

The uploaded source archive does not contain `nets/skyfury-net.npz`, so full NNUE load/evaluation parity could not be exercised locally. A full Android NDK link and on-device run have not been performed in this environment. The GitHub Actions workflow must be run against the user's fork, where the network is present, to verify network embedding, full Android linking, ELF checks, host UCI tests with the actual network, and artifact generation.
