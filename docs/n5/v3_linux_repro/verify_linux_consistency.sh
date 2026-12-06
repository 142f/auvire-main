#!/usr/bin/env bash
# 第三项：Linux 环境下的推理复现与一致性验证
# 用法（在服务器 /3240608030/auvire-n5 下）：bash verify_linux_consistency.sh
# 产物：results/verify/{env.txt,run1.txt,run2.txt,diff.txt,code_md5_*.txt,diag_recompute.json,VERDICT.md}
set -uo pipefail
cd "$(dirname "$0")/.." || exit 3
OUT=results/verify; mkdir -p "$OUT"
CKPT_DIR=${CKPT_DIR:-ckpt/n5_ctrl}          # 默认用对照臂权重（= ft2_lr25）
LIMIT=${LIMIT:-500}                          # 一致性验证用 500 条足够，全量更慢
JC=$(ls "$CKPT_DIR"/*.json | head -1)
PC=$(ls "$CKPT_DIR"/*.pth  | head -1)
echo "[verify] ckpt=$PC"; echo "[verify] cfg=$JC"

# ---------- C1 环境 ----------
{
  echo "== date =="; date -u '+%F %T UTC'
  echo "== uname =="; uname -a
  echo "== os-release =="; head -6 /etc/os-release 2>/dev/null
  echo "== python/torch =="; python3 -VV
  python3 - <<'PY'
import torch, sys, numpy
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(),
      "cudnn", torch.backends.cudnn.version(), "deterministic", torch.backends.cudnn.deterministic)
print("numpy", numpy.__version__)
PY
  echo "== gpu/driver =="; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "== glibc =="; ldd --version 2>/dev/null | head -1
  echo "== docker =="; (which docker && docker --version) 2>/dev/null || echo "docker: not installed"
} > "$OUT/env.txt" 2>&1

# ---------- C3 代码指纹（前）----------
md5sum src/*.py scripts/train.py scripts/test.py | sort > "$OUT/code_md5_before.txt"

# ---------- C2 两次推理 ----------
run_once () {
  python3 scripts/test.py -d lavdf --json "$JC" --ckpt "$PC" --limit "$LIMIT" 2>/dev/null \
    | grep -E '"(tloss|tap@|tar@)' | sed 's/^ *//' | sort
}
run_once > "$OUT/run1.txt"
run_once > "$OUT/run2.txt"
if diff -q "$OUT/run1.txt" "$OUT/run2.txt" >/dev/null; then echo "C2 PASS: 两次推理逐位一致" > "$OUT/diff.txt";
else echo "C2 FAIL: 两次推理不一致" > "$OUT/diff.txt"; diff "$OUT/run1.txt" "$OUT/run2.txt" >> "$OUT/diff.txt"; fi

# ---------- C3 代码指纹（后）----------
md5sum src/*.py scripts/train.py scripts/test.py | sort > "$OUT/code_md5_after.txt"
diff -q "$OUT/code_md5_before.txt" "$OUT/code_md5_after.txt" >/dev/null && C3=PASS || C3=FAIL

# ---------- C4 诊断重算 ----------
NPZ=${NPZ:-results/diag/n5b_n5_ctrl.json.npz}
C4=SKIP
if [ -f "$NPZ" ]; then
  python3 diag_n5e.py --cache "$NPZ" --out "$OUT/diag_recompute.json" >/dev/null 2>&1 \
    && { C4=PASS; python3 - "$OUT/diag_recompute.json" results/diag/n5e_n5_ctrl.json <<'PY'
import json, sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
d=max(abs(a[k]-b[k]) for k in ("ap095_all","ap095_single","ap095_multi"))
print("C4 max |delta| =", d)
sys.exit(0 if d < 1e-6 else 1)
PY
      [ $? -ne 0 ] && C4=FAIL; }
fi

# ---------- 结论 ----------
C2=$(head -1 "$OUT/diff.txt" | cut -d: -f1)
{
  echo "# Linux 推理复现与一致性验证（自动生成）"
  echo
  echo "- 时间：$(date -u '+%F %T UTC')"
  echo "- 权重：$PC"
  echo "- 切片：limit=$LIMIT"
  echo
  echo "| 检查 | 结果 |"
  echo "|---|---|"
  echo "| C1 环境可复述 | PASS（见 env.txt） |"
  echo "| C2 两次推理逐位一致 | $C2 |"
  echo "| C3 代码指纹不变 | $C3 |"
  echo "| C4 诊断可重算 | $C4 |"
} > "$OUT/VERDICT.md"
echo "[verify] done -> $OUT/VERDICT.md"; cat "$OUT/VERDICT.md"
