# Test record

Date: 2026-12-13. Torch 2.15.0+rocm10.2.0 (Python 3.14), card: AMD Radeon AI PRO R9700 (gfx1201), one card only
(`HIP_VISIBLE_DEVICES=0`), 210 W cap.
Total GPU time about 13 minutes.

| Script | Command | Result | Run time |
|---|---|---|---|
| `op_loops.py gemm` bf16 | `--seconds 60 --cpu-check` | PASS: 75,026 repeats, 0 bad, CPU error 7.0e-3 | 62 s |
| `op_loops.py gemm` fp16 | `--seconds 60 --cpu-check` | PASS: 85,899 repeats, 0 bad, CPU error 8.6e-4 | 62 s |
| `op_loops.py conv` bf16 | `--seconds 60 --cpu-check` | PASS: 62,150 repeats, 0 bad, CPU error 3.2e-3 | 62 s |
| `tall_gemm.py` | default | FAIL (expected on this build): rows = 4,194,305 (2^22 + 1) wrong, relative error 1.0, for fp32 K=3/64/256 and bf16 K=3/64; all smaller row counts ok | 51 s |
| `alloc_check.py` | `--dtype bfloat16` (twice), `--dtype float32` (default) | The readback showed `expandable_segments:True` / `:False` as asked (the startup file that forces False did not override a value set in the subprocess environment). True arm: WRONG in 3 of 5 invocations (error 1.0 to 1.2 of max, run-to-run difference up to 1.2). False arm: always ok (fp32 error 1.9e-6). Two invocations of the True arm were clean (PASS). | 20-25 s each |
| `run_all.sh --card 0` | default | gemm bf16 / gemm fp16 / conv bf16 PASS, tall_gemm FAIL, alloc_check PASS (True arm clean in that invocation) | 4 min 18 s |

Not re-run: `alloc_check.py` was edited once more after the last full run (the parent process no longer touches the GPU;
the device name is printed from the subprocess). It passes a syntax check only. Re-run it before relying on it.

An extra repeat of `alloc_check.py` stopped at 21:50 because the host machine had a kernel fault (a page fault in the
kernel while a Python process closed a file, then slow kernel threads). That was not a GPU error and not a test result.
