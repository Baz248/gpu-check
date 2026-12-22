# gpu-check

Small tests that look for "gross errors" on AMD Radeon GPUs with ROCm and PyTorch.

A gross error is a result that is plainly wrong: a block of garbage values, an inf or NaN, or a result that
changes from run to run. The program does not crash. The numbers are just wrong.

We found these on two Radeon AI PRO R9700 cards (gfx1201) while training a model for the
Vesuvius Challenge. Some of them need a particular PyTorch build, some need a particular card or clock, so a
clean result on one card does not clear another card.

Everything here is plain Python plus one shell script. MIT licence.

## What the tests catch

| Script | What it does | Catches |
|---|---|---|
| `op_loops.py` | Repeats one operation (gemm, mm or conv) many times. Compares every repeat bit for bit with a reference. With `--cpu-check` it also compares with a CPU fp32 result. | Results that change from run to run. With `--cpu-check`: results that repeat but are wrong. A hang (no repeat finishes in 20 s). |
| `tall_gemm.py` | Matmul `x @ w.T` with a very large number of rows and a small K and N, compared with a chunked CPU result. | Wrong values on tall matmuls (rows above a limit between 2^19 and 2^22; it depends on the type and the build). |
| `alloc_check.py` | A small 3-D conv forward and backward in fresh processes with `expandable_segments:True`, with `:False`, and on the CPU. Prints the allocator setting read back inside each process. | A PyTorch memory-allocator setting that gives wrong or changing results. |
| `run_all.sh` | Runs all of the above on one card. About 5 to 10 minutes. | |

## Install

You need a ROCm build of PyTorch. We tested with `torch 2.15.0+rocm10.2.0` from AMD's package index, not from pytorch.org.
The extra in square brackets names your GPU architecture.

For our R9700 (gfx1201):

    pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0"

Other cards need another name. The RX 9060 XT is gfx1200. Check AMD's index for your card.
To see your architecture:

    python -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName)"

If you use a different torch build, the tests still run. Say which build you used when you report a result.

## Run

Test one card at a time. Close other GPU programs first.

    ./run_all.sh --card 0 --python /path/to/python

Or one test at a time:

    HIP_VISIBLE_DEVICES=0 python op_loops.py gemm --dtype bfloat16 --seconds 120 --cpu-check
    HIP_VISIBLE_DEVICES=0 python op_loops.py conv --dtype bfloat16 --seconds 120 --cpu-check
    HIP_VISIBLE_DEVICES=0 python tall_gemm.py
    HIP_VISIBLE_DEVICES=0 python alloc_check.py

Each script prints a last line that starts with `RESULT:`. The exit code is 0 for PASS and not 0 for FAIL.
Files go to `./out/`. Each bad repeat is written to disk at once, so the record survives a crash.

### Longer soak

A short run only shows a fault that is frequent. For a rare fault run longer, one card at a time:

    HIP_VISIBLE_DEVICES=0 python op_loops.py gemm --dtype bfloat16 --seconds 3600 --cpu-check --tag soak_gemm_bf16
    HIP_VISIBLE_DEVICES=0 python op_loops.py gemm --dtype float16  --seconds 3600 --cpu-check --tag soak_gemm_fp16

Useful options of `op_loops.py`: `--lib rocblas` or `--lib hipblaslt` (choose the BLAS library torch prefers;
for rocBLAS's own kernels also set `ROCBLAS_USE_HIPBLASLT=0`),
`--sync_each` (one multiply at a time), `--m/--n/--k` (your own shape; use `mm` mode), `--hang_exit_s 0` (never exit on a hang).
Run the same test with the card at the clock and power limit you really use. Our fault depended on them (see below).

## How to read the output

- `RESULT: PASS`: no bad repeat, and (with `--cpu-check`) the result is within tolerance of the CPU.
- `BAD {...}` lines: a repeat that differs from the reference. `n` is how many values, `rows` and `cols` show where, `finite: false` means inf or NaN.
- `CPU check: max|gpu-cpu|/max|cpu| = ...`: the error relative to the largest CPU value. Normal rounding is about 1e-3 (bf16: 7e-3).
  A gross error is near 1. The default tolerances are 3e-2 (bf16), 1e-2 (fp16), 1e-4 (fp32).
- `HANG`: no repeat finished for 20 s. The program exits at once. The card may be stuck. See Safety.
- `alloc_check.py` prints `setting applied: True` when the readback inside the process shows the setting it asked for.
  If it says `INVALID`, something in your environment (for example a `.pth` startup file) changes the setting. Try `python -S alloc_check.py`.
  Small run-to-run differences in half-precision conv gradients are normal and only printed.
- `tall_gemm.py` prints one line per size. `WRONG` with `rel_err` near 1 means the GPU result is wrong.

## What we found (2 x Radeon AI PRO R9700, gfx1201)

1. **Wrong gradients and hangs from hipBLASLt half-precision matrix multiplies (old build).**
   With torch 2.14.1+rocm7.2 (ComfyUI used 2.11.0+rocm7.2), bf16 and fp16 matrix multiplies through hipBLASLt
   sometimes wrote blocks of garbage values (16x4, 16x16 or 32x32 values, up to inf) and sometimes never returned (a GPU hang).
   In a real training step (the weight gradient of one transposed conv, kernel solution 72139) at a 210 W power cap:
   card 0 had 23 wrong gradients in 8,350 steps, card 1 had 1 in 8,231.
   In a tight loop at about 3.3 GHz both cards went wrong within seconds and then hung.
   With hipBLASLt off the same step was bit-identical on both cards (about 2.8 times slower).
   At a forced low clock (0.49 GHz, low voltage and memory clock together) we saw 0 errors.
   So it depends on the card and on the clock. We do not know the cause (chip timing margin or a timing-dependent kernel defect).
   The hang part is in the public issue ROCm/TheRock#9279.
   **Not seen on an RX 9060 XT (gfx1200).** Another user ran `op_loops.py gemm` in bf16 with hipBLASLt on torch 2.14.1+rocm7.2,
   the same version that failed for us: 249,960 repeats in 120 s, no bad repeat, no hang, CPU check passed.
   On our two R9700 cards the same loop gave 79 bad repeats in 4,451 and 161 in 38,972, and both cards hung within 8 seconds.
   We do not know yet if the chip or the clock makes the difference.
2. **torch 2.15.0+rocm10.2.0 did not show it in our tests.** Same training step, both cards, hipBLASLt on, full speed:
   100,000 steps per card with 0 gross errors and no hang. Single-kernel loops: 0 wrong in millions of repeats.
   Caveats: this only shows a rate below about 1 in 33,000 steps per card. On this build the half-precision gradients are
   not bit-identical from run to run (some high-resolution layers vary by up to about 10 percent of their largest value),
   so `op_loops.py conv` is the better check there than a plain bit-for-bit training comparison.
   1,000 clean steps does not prove a card clean. One of our cards failed about 1 step in 360 and the other about 1 in 8,000.
3. **Tall matmuls.** `x @ w.T` with x (M, K), w (N, K) and small K and N gave wrong numbers silently.
   On torch 2.11 with hipBLASLt (default there): wrong for M above 2^19 = 524,288 (fp32, K and N up to 64).
   On torch 2.14 with rocBLAS: wrong for M above 2^22 = 4,194,304 for fp32 and bf16. fp16 (and bf16 with K = N = 256) was right at
   2^21 rows and already wrong at 2^22 - 1.
   On torch 2.15.0+rocm10.2.0 with default settings the real types (fp32, bf16, fp16, fp64) were right in all our tests: up to
   8,388,609 rows with K = N = 3, and up to 4,194,305 rows with K = 64 and K = 256.
   Complex types (complex64 in torch, complex128 in a direct rocBLAS call) are still wrong for M above 2^21 = 2,097,152, because
   hipBLASLt has no kernel for them.
   **Correction (December 2026):** we wrote here that `tall_gemm.py` fails on this build. For fp32 and bf16 it fails only when hipBLASLt is
   switched off, and our shell did that (`TORCH_BLAS_PREFER_HIPBLASLT=0` and `ROCBLAS_USE_HIPBLASLT=0`, set long ago as a workaround).
   With both switches at 0, fp32 is wrong for M above 2^22, and so is bf16 with K = 3 and 64 (with K = 256 bf16 was right at
   2^22 + 1 rows, the most we tried). fp16 and fp64 are wrong for M above 2^21, fp16 with K = 256 above 2^20.
   If you set these switches for an older build, remove them on this one. `tall_gemm.py` now prints both switches, and `run_all.sh`
   warns when one of them is 0.
   The cause is known: rocBLAS's own kernels cut the rows into tiles and number the tiles. On gfx12 cards like ours this number has only
   16 bits, so after 65,536 tiles it starts again at 0, and the rows of the later tiles are never written (ROCm/rocm-libraries#17127).
   The fix, pull request #16116, was approved but not merged on 2026-12-22. hipBLASLt had the same fault; ROCm 10.1 fixed it.
   Fix on our side: chunks of at most 2^19 rows (right in every case above).
4. **`expandable_segments:True` gave silent wrong results.** On torch 2.15.0+rocm10.2.0 we saw non-repeatable results
   (different numbers on every run, about half of the values off by more than 0.01, no error message) in a 3-D conv network.
   With `expandable_segments:False` the results were repeatable and matched the CPU. `alloc_check.py` shows this on a small conv.
   On one card with torch 2.15.0+rocm10.2.0, in bf16 (the default), the True arm was wrong in 6 of 6 invocations
   (error equal to the size of the result) and the False arm was always right. In fp32 (`--dtype float32`) both arms were right,
   so a clean fp32 run does not clear the setting. On an earlier run it was clean 2 times in 5, so run it several times.
   The runs of 2026-12-14 (6 in bf16, 1 in fp32) had hipBLASLt off (see `TESTED.md`). We have not repeated them with it on.
   Torch's default is False. Only an explicit True is dangerous. Torch takes the first name that is set of
   `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF`, `PYTORCH_ALLOC_CONF`, and some programs set the first one to True when it is unset,
   so exporting only `PYTORCH_ALLOC_CONF=expandable_segments:False` may not be enough.
   Check what you really get: `python -c "import torch; print(torch._C._accelerator_getAllocatorSettings())"`.
   We have not tested whether your card shows it too.
5. **Conv search can change results.** With an empty MIOpen find-db, MIOpen times the conv solvers and keeps the fastest.
   Close timings can flip between runs and move some uint8 outputs by one level. Pin a find-db copy if you need bit-for-bit repeats.

Honest limits: these numbers come from two cards of one model on one machine. Rates depended on clock and card.
A clean run proves less than it seems. A bad run on your card is a real finding, but tell us the build, card and clock.

## Safety

- Test one card at a time (`--card N` or `HIP_VISIBLE_DEVICES=N`). Do not run two cards at full load on a weak power supply.
- Watch temperature and fans (`rocm-smi`). A tight loop pushes the card to its full clock.
- A hang can need a GPU reset or a reboot. The loop exits by itself after 20 s without progress, but the card may stay stuck.
  Save your work first. Do not kill a hung job if you can wait: a kill resets the GPU and can end your desktop session.
- `tall_gemm.py` needs several GB of GPU memory and CPU RAM. Use `--max-m` to make it smaller.
- Nothing here changes a setting on your system. Each test sets its environment variables for its own process only.

## Links

- ROCm/TheRock#9279: hipBLASLt half-precision hangs (public issue).
- ROCm/TheRock#9299: R9700 hang at idle (public issue, a different fault: a power firmware hang, not wrong values).

## Licence

MIT. See `LICENSE`.
