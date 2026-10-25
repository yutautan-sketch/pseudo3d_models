#!/usr/bin/env bash
set -uo pipefail

# ------------------------------------------------------------
# S5-19 S19-4e-2: regression list of the existing dummy tests (CPU, synthetic)
# whose code S5-19 changed or extended outside stage5/s519:
#   evaluate_stage5_geometry.py (diagnose-s519, S19-4d), shared_schema.py
#   (s5_19_geometry_spec), model_factory.py (S5-19 checkpoint guard, S19-4a),
#   plus every shell script (bash -n).
# Each test runs as it always does; this only records one line per test with
# its exit code in a new directory ../.tmp/s5_19_verify/regression_runs/<UTC>/.
# A pass of this list is not a pass of V1; V1 is check_dummy_s5_19_v1.sh.
#
#   bash checks/dummy/check_dummy_s5_19_regression.sh; echo "exit=$?"
#
# Exit 0 only when every listed test exits 0.
# ------------------------------------------------------------

STAGE5_DIR="${STAGE5_DIR:-/mnt/data/3d_projects/models/Stage5}"
if ! cd "${STAGE5_DIR}" 2>/dev/null; then
  echo "stage5_dir_unavailable" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=""

# test name | why it is on the list
TESTS=(
  "check_dummy_shell_syntax|every shell script parses (new S5-19 launchers included)"
  "check_dummy_geometry_core|geometry core shared by diagnose-s519"
  "check_dummy_geometry_cli_guard|geometry CLI guard; S5-19 added the diagnose-s519 subcommand"
  "check_dummy_geometry_supplement|geometry CLI supplement"
  "check_dummy_s5_18_geometry_producer|S5-18 producer-record profile next to the S5-19 one"
  "check_dummy_s5_18_shared_schema|shared_schema.py gained s5_19_geometry_spec"
  "check_dummy_s5_18_compare|S5-18 comparison reads the same shared schema"
  "check_dummy_s5_18_val_agreement|validation agreement on the geometry outputs"
  "check_dummy_s5_18_evaluator_provenance|evaluate_stage5 checkpoint loading behind the S5-19 guard"
  "check_dummy_s5_18_val_aggregation|existing aggregation the S5-19 evaluation mirrors"
)

RUN_DIR="../.tmp/s5_19_verify/regression_runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$(dirname "${RUN_DIR}")" || exit 2
if ! mkdir "${RUN_DIR}"; then
  echo "run directory already exists; refusing to reuse it" >&2
  exit 2
fi
RECORD="${RUN_DIR}/regression.jsonl"
failures=0
for entry in "${TESTS[@]}"; do
  name="${entry%%|*}"
  reason="${entry#*|}"
  rc=0
  bash "checks/dummy/${name}.sh" > "${RUN_DIR}/${name}.log" 2>&1 || rc=$?
  [[ "${rc}" == "0" ]] || failures=$((failures + 1))
  printf '{"test": "%s", "reason": "%s", "exit_code": %d}\n' "${name}" "${reason}" "${rc}" >> "${RECORD}"
  echo "[regression] ${name}: exit=${rc}" >&2
done
printf '{"summary": "s5_19_regression", "tests": %d, "failed": %d}\n' "${#TESTS[@]}" "${failures}" >> "${RECORD}"
chmod a-w "${RECORD}" 2>/dev/null || true
echo "[regression] record: ${RECORD}" >&2
sha256sum "${RECORD}" >&2
[[ "${failures}" == "0" ]]
