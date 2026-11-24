# S5-19 shared functions of the R_B launchers (geometry memo verification VB-G1..G3, and later the seed 100/200
# launcher). Sourced, never run. Report 330.2: before any GPU work, the CURRENT environment is recorded and compared
# with the J-1 baseline (a past match is not taken for a present one).
#
#   rb_env_gate RECORD   writes the environment record (the same sections as the phase 2 gate) to RECORD (a path
#                        relative to the repository root) and compares it with the J-1 log by
#                        stage5_s5_19_s19_8_check.py env; returns non-zero on any difference or failure.
# Needs PY (the environment python) and the repository root as the current directory.

RB_BASELINE=".tmp/log_261108_s216_j1.log"
RB_CHECK8="docs/stage5/s5-19/stage5_s5_19_s19_8_check.py"
RB_S7_LIB="docs/stage5/s5-19/stage5_s5_19_s19_7_lib.sh"

rb_env_record() {  # from Stage5/, as the phase 2 gate's env_record
  echo "== PointNeXt"
  git --no-optional-locks -C external/PointNeXt rev-parse HEAD || return 1
  git --no-optional-locks -C external/PointNeXt ls-tree HEAD openpoints || return 1
  git --no-optional-locks -C external/PointNeXt status --short || return 1
  echo "(end)"
  echo "== OpenPoints"
  git --no-optional-locks -C external/PointNeXt/openpoints rev-parse HEAD "HEAD^{tree}" || return 1
  git --no-optional-locks -C external/PointNeXt/openpoints status --short || return 1
  echo "(end)"
  echo "== python, torch, openpoints, native"
  env -i "${S7_ENV[@]}" CUDA_VISIBLE_DEVICES="" "${PY}" - <<"EOF" || return 1
import hashlib, sys
sys.path.insert(0, "external/PointNeXt")
import torch
import openpoints
import pointnet2_batch_cuda as native
print("python", sys.executable, sys.version.split()[0])
print("torch", torch.__version__, torch.__file__, "cuda_build", torch.version.cuda)
print("openpoints", openpoints.__file__)
print("native", native.__file__, hashlib.sha256(open(native.__file__, "rb").read()).hexdigest())
EOF
  echo "== done"
}

rb_env_gate() {
  local record="$1" stage5
  # shellcheck source=/dev/null
  source "${RB_S7_LIB}" || { echo "rb_env_gate: cannot read ${RB_S7_LIB}"; return 1; }
  stage5="$(pwd)/Stage5"
  s7_child_env "${PY}" "${stage5}" || return 1
  (cd Stage5 && rb_env_record) > "${record}" 2>&1 || { echo "rb_env_gate: environment record failed"; return 1; }
  (cd Stage5 && "${PY}" -I "../${RB_CHECK8}" env --record "../${record}" --baseline "../${RB_BASELINE}")
}
