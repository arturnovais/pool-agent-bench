#!/bin/bash
set -euo pipefail
find /logs/verifier -mindepth 1 -delete 2>/dev/null || true
cd /opt/bench
/opt/bench/.venv/bin/python -m benchmark.verifier --delivery /app/output --out /logs/verifier/reward.json
