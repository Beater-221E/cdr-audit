#!/usr/bin/env python3
"""Independent analytic sanity checks; never reads supplementary model outputs.

The expected answers below come from hand-enumerated cluster draws and linear
identities, rather than a second implementation of the production bootstrap.
No reader result, rank, or current treatment effect is loaded by this audit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_memory_boundary_supplement_v1 as target


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/memory_boundary_supplement_v1/bootstrap_implementation_audit.json"


def near(actual, expected):
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise AssertionError(f"Expected {expected}; got {actual}")


class EnumeratedTwoClusterDraws:
    """A fixed, explicitly enumerated set of legal resamples of two clusters."""

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=int)
        self.calls = 0

    def multinomial(self, n, pvals, size):
        assert n == 2 and size == len(self.rows)
        near(pvals, [0.5, 0.5])
        assert np.all(self.rows.sum(axis=1) == 2)
        self.calls += 1
        return self.rows.copy()


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Refusing to overwrite audit: {OUTPUT}")
    checks = []

    # A single component cannot change when it is drawn once with replacement.
    actual = target.paired_bootstrap(
        [[0.2], [0.8]], ["one", "one"], ["d", "d"], ["single"],
        replicates=300, seed=17,
    )["single"]
    near(actual["estimate"], 0.5)
    near(actual["ci95"], [0.5, 0.5])
    near(actual["ci97_5"], [0.5, 0.5])
    checks.append({"name": "single_component_exact_mean", "passed": True})

    # Five users: two in domain A with value 1 and three in B with value 0.
    # Whatever components are resampled, fixed domain shares imply 2 / 5.
    actual = target.paired_bootstrap(
        [[1.0], [1.0], [0.0], [0.0], [0.0]],
        ["a0", "a1", "b0", "b0", "b1"], ["A", "A", "B", "B", "B"],
        ["fixed_share"], replicates=300, seed=91,
    )["fixed_share"]
    near(actual["estimate"], 0.4)
    near(actual["ci95"], [0.4, 0.4])
    near(actual["ci97_5"], [0.4, 0.4])
    checks.append({"name": "fixed_user_weighted_domain_shares", "passed": True})

    # Cluster A has one zero; cluster B has three ones. Legal ordered draws
    # AA, AB, BA, BB have means 0, 3/4, 3/4, 1, respectively. This catches
    # fixed-denominator and unweighted-cluster-mean alternatives.
    generator = EnumeratedTwoClusterDraws([[2, 0], [1, 1], [1, 1], [0, 2]])
    with patch.object(target.np.random, "default_rng", return_value=generator):
        actual = target.paired_bootstrap(
            [[0.0], [1.0], [1.0], [1.0]], ["A", "B", "B", "B"],
            ["d"] * 4, ["unequal"], replicates=4,
        )["unequal"]
    assert generator.calls == 1
    near(actual["estimate"], 0.75)
    # NumPy's documented default linear interpolation: index q * (n - 1).
    near(actual["ci95"], [0.05625, 0.98125])
    near(actual["ci97_5"], [0.028125, 0.990625])
    checks.append({"name": "unequal_component_denominator_exact_enumeration", "passed": True})

    # Two equally sized clusters have levels 0 and 1. These 200 legal draws
    # give sorted values: 3 zeros, 194 halves, 3 ones. Exact quantiles differ
    # between 95% and 97.5%, avoiding a test in which both intervals coincide.
    rows = [[2, 0]] * 3 + [[1, 1]] * 194 + [[0, 2]] * 3
    generator = EnumeratedTwoClusterDraws(rows)
    with patch.object(target.np.random, "default_rng", return_value=generator):
        actual = target.paired_bootstrap(
            [[0.0, 3.0], [1.0, 5.0]], ["A", "B"], ["d", "d"],
            ["x", "twice_x_plus_three"], replicates=200,
        )
    assert generator.calls == 1, "All contrast columns must share each draw"
    near(actual["x"]["ci95"], [0.5, 0.5])
    near(actual["x"]["ci97_5"], [0.24375, 0.75625])
    for field in ("estimate", "ci95", "ci97_5"):
        near(actual["twice_x_plus_three"][field],
             2 * np.asarray(actual["x"][field]) + 3)
    checks.append({"name": "exact_interval_levels_and_shared_resamples", "passed": True})

    # Hand-computed treatment and interaction signs, including both metrics.
    base = {
        "C": [0.4, 1.0], "original_L0": [0.3, 0.0],
        "original_LF": [0.5, 1.0], "original_LM": [0.45, 0.0],
        "current_L0": [0.2, 0.0], "current_LF": [0.4, 0.0],
        "current_LM": [0.5, 1.0],
    }
    actual = target.contrast_arrays({key: np.asarray([value]) for key, value in base.items()})
    expected = {
        "current_LM_minus_LF": [0.1, 1.0],
        "original_LM_minus_LF": [-0.05, -1.0],
        "interaction_LM_minus_LF": [0.15, 2.0],
        "interaction_LM_minus_L0": [0.15, 1.0],
        "interaction_LF_minus_L0": [0.0, -1.0],
        "current_minus_original_LM": [0.05, 1.0],
        "current_LM_minus_C": [0.1, 0.0],
    }
    for name, value in expected.items():
        near(actual[name][0], value)
    checks.append({"name": "hand_computed_contrast_and_interaction_signs", "passed": True})

    prepared_path = ROOT / "runs/cross_domain_memory_use_v1/prepared/confirmation.json"
    donors_path = ROOT / "runs/cross_domain_memory_use_v1/reader/confirmation/donors.json"
    rows, prepared = target.checked_prepared(prepared_path)
    components = target.checked_components(donors_path, prepared)
    donors = json.loads(donors_path.read_text())
    groups = defaultdict(list)
    for key, row in prepared.items():
        groups[(row["target_domain"], components[key])].append(key)
        other = donors[key]["donor_episode_key"]
        assert donors[other]["donor_episode_key"] == key, "Observed donor pairs must be reciprocal"
    checks.append({"name": "frozen_donor_component_validation_and_reciprocity", "passed": True})

    sources = [Path(target.__file__), prepared_path, donors_path,
               ROOT / "runs/memory_boundary_supplement_v1/protocol.json", Path(__file__)]
    report = {
        "audit_type": "independent_analytic_sanity_checks_and_code_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_current_p1_model_outputs": False,
        "read_current_p2_model_outputs": False,
        "called_models": False,
        "modified_frozen_inputs_or_scripts": False,
        "passed": True,
        "checks": checks,
        "frozen_population": {
            "users": len(rows),
            "target_domain_counts": dict(Counter(row["target_domain"] for row in rows)),
            "components": len(groups),
            "component_counts_by_domain": dict(Counter(domain for domain, _ in groups)),
            "component_size_distribution": dict(Counter(map(len, groups.values()))),
        },
        "implementation_findings": [
            "No implementation error identified in checked_components, paired_bootstrap, contrast_arrays, or analyze_subset.",
            "Resampling uses whole donor components within target domain, equal component sampling probabilities, fixed observed user-weighted domain shares, and sampled-user denominators.",
            "All contrast columns use the same resampling counts, preserving paired differences and difference-in-differences.",
            "Percentiles are 2.5/97.5 for ci95 and 1.25/98.75 for ci97_5; the latter provides approximate Bonferroni protection for the two prespecified primary contrasts only.",
            "Main population has 420 reciprocal pairs; restricted sensitivities can have singleton surviving components and correctly resample those observed subsets using their own domain shares.",
            "Common-valid selects users with all six outputs valid; no-summary-fallback excludes either own or donor fallback across all six records; these are selected populations, not unbiased replacements for the all-user main estimand.",
        ],
        "interpretation_constraints": [
            "Use ci97_5 when making a joint confirmatory claim about the two supplement primary contrasts; ci95 alone is marginal and explanatory elsewhere.",
            "An interval crossing zero is not proof of no effect. An upper endpoint below +0.01 excludes that magnitude of benefit at the reported confidence level but does not prove equivalence unless the full interval is inside [-0.01,+0.01].",
            "A negative interval excluding zero establishes direction under the bootstrap assumptions, not necessarily a loss exceeding 0.01; that requires an upper endpoint below -0.01.",
            "These follow-ups reuse the already analyzed cohort; intervals describe uncertainty under the sampling/bootstrap assumptions and do not turn this into independent-user replication.",
            "Strata and numerous secondary contrasts remain descriptive/explanatory; no multiplicity correction for all such comparisons is implemented or claimed.",
            "Finite-sample percentile bootstrap coverage is approximate; a correct implementation does not guarantee nominal coverage or eliminate sampling and model-family limitations.",
        ],
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(OUTPUT), "passed": True, "checks": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
