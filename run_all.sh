#!/bin/bash
# Quick suite, about 5-10 minutes on one card. Usage:  ./run_all.sh [--card N] [--python PATH] [--seconds S]
#   --card N     card to test (sets HIP_VISIBLE_DEVICES=N). Default 0. Test ONE card at a time.
#   --python P   python with ROCm torch (default: python3)
#   --seconds S  length of each repeat loop (default 60)
# Longer soak: run op_loops.py by hand with --seconds 3600 (see README).
CARD=0; PY=python3; SEC=60
while [ $# -gt 0 ]; do case "$1" in
  --card) CARD=$2; shift 2;; --python) PY=$2; shift 2;; --seconds) SEC=$2; shift 2;;
  -h|--help) sed -n 2,7p "$0"; exit 0;; *) echo "unknown option $1"; exit 2;; esac; done
cd "$(dirname "$0")"; mkdir -p out
export HIP_VISIBLE_DEVICES=$CARD
LOG=out/run_all_$(date +%Y%m%d_%H%M%S).log
{
$PY -c "import torch;print('torch',torch.__version__,'| device',torch.cuda.get_device_name(0),'| HIP_VISIBLE_DEVICES',$CARD)" || exit 2
for v in TORCH_BLAS_PREFER_HIPBLASLT ROCBLAS_USE_HIPBLASLT; do
  [ "${!v}" = 0 ] && echo "NOTE: $v=0 is set in your shell. That is not torch's default. With both switches at 0 hipBLASLt is not used at all. Unset it to test the default."
done
declare -A R
run() { name=$1; shift; echo; echo "=== $name"; t=$(date +%s); "$@"; rc=$?; R[$name]="rc=$rc ($(( $(date +%s)-t )) s)"; }
run gemm_bf16   $PY op_loops.py gemm --dtype bfloat16 --seconds $SEC --cpu-check --tag gemm_bf16
run gemm_fp16   $PY op_loops.py gemm --dtype float16  --seconds $SEC --cpu-check --tag gemm_fp16
run conv_bf16   $PY op_loops.py conv --dtype bfloat16 --seconds $SEC --cpu-check --tag conv_bf16
run tall_gemm   $PY tall_gemm.py
run alloc_check $PY alloc_check.py
echo; echo "=== SUMMARY (rc 0 = PASS)"
for k in gemm_bf16 gemm_fp16 conv_bf16 tall_gemm alloc_check; do printf '%-12s %s\n' $k "${R[$k]}"; done
} 2>&1 | tee "$LOG"
echo "log: $LOG"
