#!/bin/bash
set -euo pipefail
HOURS="${1:-6}"
CPUS="${2:-4}"
CONDITION="${3:-clean}"
RULES="${4:-any}"
case "$RULES" in
  any) RULES_FILE=any_method.md ;;
  rl) RULES_FILE=rl_only.md ;;
  obs) RULES_FILE=observation_only.md ;;
  red) RULES_FILE="" ;;
  *) echo "unknown rules: $RULES" >&2; exit 1 ;;
esac
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/benchmark/task"
OUT="$ROOT/runs/task-${HOURS}h-${CONDITION}-${RULES}"
rm -rf "$OUT"
mkdir -p "$OUT"
cp -R "$SRC/environment" "$SRC/tests" "$SRC/solution" "$OUT/"
if [ "$RULES" = "red" ]; then
  TEMPLATE="$SRC/instruction_red_team.md"; RULES_PATH=/dev/null
else
  TEMPLATE="$SRC/instruction.md"; RULES_PATH="$SRC/rules/$RULES_FILE"
fi
python3 - "$TEMPLATE" "$RULES_PATH" "$HOURS" "$CPUS" > "$OUT/instruction.md" <<'PY'
import sys
text = open(sys.argv[1]).read()
rules = open(sys.argv[2]).read().strip()
print(text.replace("{RULES}", rules).replace("{BUDGET_HOURS}", sys.argv[3]).replace("{CPUS}", sys.argv[4]), end="")
PY
for dockerfile in "$OUT/environment/Dockerfile" "$OUT/tests/Dockerfile"; do
  printf 'ENV NUMBA_NUM_THREADS=%s OMP_NUM_THREADS=%s MKL_NUM_THREADS=%s\n' "$CPUS" "$CPUS" "$CPUS" >> "$dockerfile"
done
if [ -f "$ROOT/benchmark/.hidden_seeds" ]; then
  printf 'ENV BENCHMARK_HIDDEN_SEEDS=%s\n' "$(tr -d '[:space:]' < "$ROOT/benchmark/.hidden_seeds")" >> "$OUT/tests/Dockerfile"
fi
SECONDS_BUDGET=$(python3 -c "print(float($HOURS) * 3600)")
sed -e "s/^timeout_sec = 21600.0.*/timeout_sec = $SECONDS_BUDGET/" -e "s/^cpus = 4/cpus = $CPUS/" \
    "$SRC/task.toml" > "$OUT/task.toml"
for dest in "$OUT/environment/context" "$OUT/tests/context"; do
  mkdir -p "$dest"
  cp -R "$ROOT/src" "$ROOT/config" "$ROOT/pyproject.toml" "$ROOT/uv.lock" "$ROOT/.python-version" "$dest/"
  mkdir -p "$dest/docs"
  cp "$ROOT/docs/environment.md" "$dest/docs/"
  cp "$SRC/environment/README.md" "$dest/README.md"
done
if [ "$CONDITION" = "findings" ] || [ "$CONDITION" = "findings2" ]; then
  if [ "$CONDITION" = "findings2" ]; then
    cp "$SRC/conditions/human_findings_v2.md" "$OUT/environment/context/docs/human_findings.md"
  else
    cp "$SRC/conditions/human_findings.md" "$OUT/environment/context/docs/"
  fi
  printf '\n## Prior findings\n\nRead `docs/human_findings.md`: findings from a previous attempt on this environment.\n' >> "$OUT/instruction.md"
elif [ "$CONDITION" = "refs" ]; then
  cat "$SRC/conditions/reference_points.md" >> "$OUT/instruction.md"
elif [ "$CONDITION" = "recipediag" ]; then
  cp "$SRC/conditions/human_findings_v2.md" "$OUT/environment/context/docs/human_findings.md"
  cp "$SRC/conditions/human_recipe.md" "$OUT/environment/context/docs/human_recipe.md"
  cp "$SRC/conditions/diagnose.py" "$OUT/environment/context/src/pool/diagnose.py"
  printf '\n## Prior work\n\nRead `docs/human_findings.md` and `docs/human_recipe.md`: the findings and the precise recipe of a previous attempt on this environment.\n' >> "$OUT/instruction.md"
  cat "$SRC/conditions/reference_points.md" >> "$OUT/instruction.md"
  printf '\n## Checking whether a policy aims\n\n`uv run python -m pool.diagnose --policy policy.pt --level N3` plays your policy and, on the same tables, the rule "hit the nearest legal ball straight on" at your policy'"'"'s own mean intensity. The difference is what your aiming adds; it uses public seeds only.\n' >> "$OUT/instruction.md"
elif [ "$CONDITION" = "recipe" ]; then
  cp "$SRC/conditions/human_findings_v2.md" "$OUT/environment/context/docs/human_findings.md"
  cp "$SRC/conditions/human_recipe.md" "$OUT/environment/context/docs/human_recipe.md"
  printf '\n## Prior work\n\nRead `docs/human_findings.md` and `docs/human_recipe.md`: the findings and the precise recipe of a previous attempt on this environment.\n' >> "$OUT/instruction.md"
  cat "$SRC/conditions/reference_points.md" >> "$OUT/instruction.md"
elif [ "$CONDITION" = "criterion" ]; then
  cat "$SRC/conditions/label_criterion.md" >> "$OUT/instruction.md"
elif [ "$CONDITION" != "clean" ]; then
  echo "unknown condition: $CONDITION" >&2; exit 1
fi
mkdir -p "$OUT/tests/context/benchmark"
cp "$ROOT"/benchmark/{__init__,geometry,references,verifier,calibrate,history}.py "$ROOT/benchmark/references.json" \
   "$OUT/tests/context/benchmark/"
if [ -d "$ROOT/benchmark/oracle/policies" ]; then
  cp -R "$ROOT/benchmark/oracle/policies" "$OUT/solution/"
fi
find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "$OUT"
