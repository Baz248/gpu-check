# Test record

Both days: torch 2.15.0+rocm10.2.0, AMD Radeon AI PRO R9700 (gfx1201), one card only (`HIP_VISIBLE_DEVICES=0`), 210 W cap.

## 2026-12-22: hipBLASLt on (torch's default), and two comparison runs with it off

Python 3.12. In a 2-second extra run of `op_loops.py gemm` in bf16 the hipBLASLt log (`HIPBLASLT_LOG_MASK=32`) shows every multiply.

"Off" means `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0`.

| Script | Command | hipBLASLt | Result | Run time |
|---|---|---|---|---|
| `op_loops.py gemm` bf16 | `--seconds 60 --cpu-check` | on | PASS: 238,817 repeats, 0 bad, CPU error 7.0e-3 | 60 s |
| `op_loops.py gemm` fp16 | `--seconds 60 --cpu-check` | on | PASS: 243,505 repeats, 0 bad, CPU error 8.6e-4 | 60 s |
| `op_loops.py conv` bf16 | `--seconds 60 --cpu-check` | on | PASS: 151,085 repeats, 0 bad, CPU error 3.2e-3 | 60 s |
| `tall_gemm.py` (old version, 8 row counts) | default: fp32 and bf16 | on | PASS: all 48 cases right | 116 s |
| `tall_gemm.py` (old version, 8 row counts) | default: fp32 and bf16 | off | FAIL: the same five cases as on 2026-12-14 | 126 s |
| `tall_gemm.py` (this version, 10 row counts) | `--dtypes float32 bfloat16 float16 float64 complex64` | on | FAIL: 12 of 150 cases wrong, all of them complex64 with more than 2^21 rows. fp32, bf16, fp16 and fp64: all 120 right | 413 s |
| `tall_gemm.py` (this version, 10 row counts) | the same | off | FAIL: 43 of 150 cases wrong, table below | 347 s |

The smallest row count that was wrong in the last two runs (2^19, 2^20, 2^21 and 2^22 rows and one row more were tried; most rows tried: 2^22 + 1). Every wrong case has relative error 1.0.

| Type | hipBLASLt on, any K | off, K = 3 | off, K = 64 | off, K = 256 |
|---|---|---|---|---|
| fp32 | none | 2^22 + 1 | 2^22 + 1 | 2^22 + 1 |
| bf16 | none | 2^22 + 1 | 2^22 + 1 | none |
| fp16 | none | 2^21 + 1 | 2^21 + 1 | 2^20 + 1 |
| fp64 | none | 2^21 + 1 | 2^21 + 1 | 2^21 + 1 |
| complex64 | 2^21 + 1 | 2^21 + 1 | 2^21 + 1 | 2^21 + 1 |

## 2026-12-14: hipBLASLt off

**Correction (2026-12-22):** our shell sets `TORCH_BLAS_PREFER_HIPBLASLT=0` and `ROCBLAS_USE_HIPBLASLT=0`, an old workaround. We did not
notice it and did not write it here. So this whole table was measured with rocBLAS (the logs say `blas _BlasBackend.Cublas`, and the five wrong
cases come only with both switches at 0). It says nothing about hipBLASLt; the table above does. `alloc_check.py` was not repeated with hipBLASLt on.

Python 3.14, after a clean reboot. Total GPU time about 9 minutes.

| Script | Command | Result | Run time |
|---|---|---|---|
| `op_loops.py gemm` bf16 | `--seconds 60 --cpu-check` | PASS, CPU error 7.0e-3 | 62 s |
| `op_loops.py gemm` fp16 | `--seconds 60 --cpu-check` | PASS, CPU error 8.6e-4 | 62 s |
| `op_loops.py conv` bf16 | `--seconds 60 --cpu-check` | PASS, CPU error 3.2e-3 | 63 s |
| `tall_gemm.py` | default | FAIL (only with hipBLASLt off, see above): rows = 4,194,305 (2^22 + 1) wrong, relative error 1.0, for fp32 K=3/64/256 and bf16 K=3/64; all smaller row counts ok | 49 s |
| `alloc_check.py` | `--dtype float32` | PASS: both arms ok (error 1.9e-6) | 19 s |
| `alloc_check.py` | `--dtype bfloat16` (now the default), 6 invocations | FAIL 6 of 6: True arm WRONG (error 1.0 of max) every time; False arm always ok (error 2.1e-2 to 2.6e-2, tolerance 0.1) | about 25 s each |

`run_all.sh --card 0` ran gemm/conv PASS, tall_gemm FAIL, alloc_check PASS. That run used the old fp32 default of `alloc_check.py`,
which does not show the fault. The default is now bfloat16, so `run_all.sh` now reports alloc_check FAIL on this build.

An earlier run on 2026-12-13 gave the same gemm/conv/tall_gemm results. It is not used here, because the machine had a kernel
memory fault during it (not caused by these tests).

## Reports from other cards

| Reported | Card | Torch | Command | Result |
|---|---|---|---|---|
| 2026-12 | Radeon RX 9060 XT, 8 GB (gfx1200) | 2.14.1+rocm7.2 | `op_loops.py gemm` bf16, hipBLASLt, CPU check; short runs, 30 s and 120 s | PASS: 249,960 repeats in the 120 s run, 0 bad, no hang |

This was reported to us by the card's owner. We did not run it ourselves, and the clock during the run is not known.

For comparison, the same loop on the same torch version on our two R9700 cards (gfx1201, about 3.3 GHz, 2026-12-01):

| Card | Repeats before the hang | Bad repeats | Hang after |
|---|---|---|---|
| 0 | 4,451 | 79 | 1.5 s |
| 1 | 38,972 | 161 | 7.9 s |

0 bad in 249,960 repeats means a rate below about 1 in 83,000 (95 %) on that card, under those conditions. It does not clear other cards.

Have you run these tests on another card? Open an issue with the card, the torch version, the command and the last `RESULT:` line.

