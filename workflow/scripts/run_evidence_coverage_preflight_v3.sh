#!/usr/bin/env bash
# Running this fixed launcher makes technical preflight API calls.
set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
sha256sum --check --strict <<'HASHES'
596bdf48519d52ca8d5675a214679c61c522190c1093125c831451e3d092207b  scripts/run_evidence_coverage_api_v3.py
21dadaff6775be6f9965637e79bb23be431aedbc636bb2201f51224b13a291c0  scripts/run_memory_boundary_api.py
3ef0b3a3280bb7813948758e5a65399115431a0d341fce8fdab9223a6297f0bd  scripts/prepare_evidence_coverage_text.py
c97080db48632a383b981c95edabadc661aa43384bcf1f9844b8e3d95b992b6a  configs/evidence_coverage_v7_protocol_v3.json
HASHES
test ! -e runs/evidence_coverage_v7/api_v3/HALTED.json
exec python -X faulthandler scripts/run_evidence_coverage_api_v3.py preflight --requests runs/evidence_coverage_v7/prepared/development/requests.json --text runs/evidence_coverage_v7/text/development/text.json --scores runs/evidence_coverage_v7/scored/development/scores.json --checkpoint runs/evidence_coverage_v7/backend/cf.npz --protocol configs/evidence_coverage_v7_protocol_v3.json --output runs/evidence_coverage_v7/api_v3
