#!/usr/bin/env python3
"""Offline association audit of paired candidate inclusion changes.

This deliberately uses a transparent fixed-effects linear probability model,
not a mixed/conditional logistic model.  For the same candidate under LF and
LM, D = included(LM) - included(LF).  Regressing within-user centered D on
within-user centered candidate features estimates condition-by-feature
associations.  It does not identify mediation, preferences, or a causal
mechanism.  All candidates, rather than only target discordances, enter.

Only numpy/pandas and the standard library are needed.  No model or network
calls are made.  Bootstrap fits use donor-component sufficient statistics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


TERMS = (
    "condition_x_log_cf_rank",
    "condition_x_centered_similarity_difference",
    "condition_x_source_brand_overlap",
)
MIN_FEATURE_COMPLETE_USER_COVERAGE = 0.80
FEATURES = {
    TERMS[0]: "log_cf_rank",
    TERMS[1]: "similarity_difference",
    TERMS[2]: "source_brand_overlap",
}
UNITS = {
    TERMS[0]: "one natural-log CF-rank unit",
    TERMS[1]: "one unit of sim_to_M minus sim_to_F",
    TERMS[2]: "one unit of source_brand_overlap",
}
KEY = ["cohort", "user_id", "target_domain"]
NUMERIC = [
    "included_top10", "cf_rank", "cf_score", "sim_to_F", "sim_to_M",
    "source_brand_overlap", "target_flag",
]
SUMMARY_COLUMNS = [
    "population", "term", "status", "coefficient", "coefficient_per_sd",
    "within_user_predictor_sd", "ci95_low", "ci95_high", "ci98333_low",
    "ci98333_high", "ci_family_level", "coefficient_unit", "n_users",
    "n_candidates", "n_donor_components", "n_bootstrap_valid",
    "n_bootstrap_requested", "adjusted_for", "note",
]


def parse_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.replace({"True": "1", "False": "0", "true": "1", "false": "0"}),
        errors="coerce",
    )


def assert_finite_binary(series: pd.Series, name: str) -> None:
    if series.isna().any() or not series.isin([0, 1]).all():
        raise ValueError(f"{name} must contain finite zero/one values.")


def read_pairs(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(args.candidate_table, dtype=str)
    required = KEY + [
        "donor_component_id", "condition", "candidate_pool", "item_id",
        "included_top10", "cf_rank", "target_flag",
    ]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Candidate table lacks required columns: {missing}")
    total_rows = len(raw)
    selected = raw[
        raw["cohort"].str.casefold().eq(args.cohort.casefold())
        & raw["candidate_pool"].eq(args.candidate_pool)
        & raw["condition"].isin(["LF", "LM"])
    ].copy()
    if selected.empty:
        raise ValueError("No LF/LM rows match the requested cohort and candidate pool.")
    identifiers = KEY + ["donor_component_id", "item_id"]
    if selected[identifiers].isna().any().any():
        raise ValueError("Identifiers and donor_component_id must not be missing.")
    if selected[identifiers].apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Identifiers must not be empty strings.")
    for name in NUMERIC:
        selected[name] = parse_number(selected[name]) if name in selected else np.nan
    assert_finite_binary(selected["included_top10"], "included_top10")
    assert_finite_binary(selected["target_flag"], "target_flag")
    if selected.duplicated(KEY + ["item_id", "condition"]).any():
        raise ValueError("Duplicate user/candidate/condition rows; refusing to aggregate them.")
    lf = selected[selected.condition.eq("LF")]
    lm = selected[selected.condition.eq("LM")]
    pairs = lf.merge(
        lm, on=KEY + ["item_id"], how="outer", suffixes=("_F", "_M"),
        validate="one_to_one", indicator=True,
    )
    if not pairs["_merge"].eq("both").all():
        raise ValueError("LF and LM candidate universes differ; no incomplete pairs are discarded.")
    pairs = pairs.drop(columns="_merge")
    if not pairs.donor_component_id_F.eq(pairs.donor_component_id_M).all():
        raise ValueError("Donor component IDs differ between paired conditions.")
    pairs["donor_component_id"] = pairs.donor_component_id_F
    for name in ["cf_rank", "cf_score", "sim_to_F", "sim_to_M", "source_brand_overlap", "target_flag"]:
        a, b = pairs[f"{name}_F"], pairs[f"{name}_M"]
        both = a.notna() & b.notna()
        if both.any() and not np.allclose(a[both], b[both], rtol=1e-7, atol=1e-9):
            raise ValueError(f"Invariant feature {name} differs between LF and LM.")
        pairs[name] = a.combine_first(b)
    pairs["_user"] = pd.MultiIndex.from_frame(pairs[KEY]).factorize(sort=True)[0]
    groups = pairs.groupby("_user", sort=True)
    sizes = groups.size()
    if not sizes.eq(args.expected_candidates).all():
        counts = sizes.value_counts().sort_index().to_dict()
        raise ValueError(f"Expected complete pools of {args.expected_candidates}; observed {counts}.")
    for suffix in ["F", "M"]:
        if not groups[f"included_top10_{suffix}"].sum().eq(args.expected_included).all():
            raise ValueError(f"Condition {suffix} does not include exactly {args.expected_included} per user.")
    if not groups.target_flag.sum().eq(1).all():
        raise ValueError("Each user must have exactly one injected target.")
    if not groups.donor_component_id.nunique().eq(1).all():
        raise ValueError("A user has multiple donor component IDs.")
    ranks = pairs.cf_rank
    if (ranks.isna().any() or not np.isfinite(ranks).all()
            or not ranks.between(1, args.expected_candidates).all()
            or not np.equal(ranks, np.floor(ranks)).all()
            or not groups.cf_rank.nunique().eq(args.expected_candidates).all()):
        raise ValueError("CF ranks must be a complete permutation of the candidate-pool ranks.")
    pairs["delta_inclusion"] = pairs.included_top10_M - pairs.included_top10_F
    pairs["log_cf_rank"] = np.log(pairs.cf_rank)
    pairs["similarity_difference"] = pairs.sim_to_M - pairs.sim_to_F
    pairs["centered_similarity_difference"] = (
        pairs.similarity_difference
        - pairs.groupby("_user").similarity_difference.transform("mean")
    )
    diagnostic = {
        "input_rows": int(total_rows),
        "selected_input_rows": int(len(selected)),
        "paired_users": int(pairs._user.nunique()),
        "paired_candidates": int(len(pairs)),
        "cohort": args.cohort,
        "candidate_pool": args.candidate_pool,
        "conditions": ["LF", "LM"],
        "expected_candidates_per_user": args.expected_candidates,
        "expected_included_per_condition": args.expected_included,
        "candidate_universes_match": True,
        "target_discordances": int(((pairs.target_flag == 1) & pairs.delta_inclusion.ne(0)).sum()),
        "all_candidate_discordances": int(pairs.delta_inclusion.ne(0).sum()),
        "missing_feature_candidates": {
            name: int((~np.isfinite(pairs[name])).sum())
            for name in FEATURES.values()
        },
    }
    return pairs, diagnostic


def strata_table(pairs: pd.DataFrame) -> pd.DataFrame:
    work = pairs.copy()
    work["cf_rank_bin"] = pd.cut(
        work.cf_rank, bins=[0, 5, 10, 20, 50],
        labels=["1-5", "6-10", "11-20", "21-50"],
    ).astype("string").fillna("outside_prespecified_bins")
    brand = work.source_brand_overlap
    work["brand_overlap_stratum"] = np.where(
        ~np.isfinite(brand), "missing", np.where(brand > 0, "positive", "zero_or_negative"),
    )
    diff = work.centered_similarity_difference
    work["centered_similarity_sign"] = np.where(
        ~np.isfinite(diff), "missing",
        np.where(diff > 0, "positive", np.where(diff < 0, "negative", "zero")),
    )
    rows = []
    populations = [("ALL", work)] + [(str(k), v) for k, v in work.groupby("target_domain", sort=True)]
    for population, frame in populations:
        for scope, scoped in [
            ("all_candidates", frame),
            ("target_only", frame[frame.target_flag.eq(1)]),
            ("non_targets", frame[frame.target_flag.eq(0)]),
        ]:
            for feature in ["cf_rank_bin", "brand_overlap_stratum", "centered_similarity_sign"]:
                for label, part in scoped.groupby(feature, sort=True, observed=True):
                    if part.empty:
                        continue
                    f, m = part.included_top10_F, part.included_top10_M
                    rows.append({
                        "population": population, "target_scope": scope,
                        "stratifier": feature, "stratum": str(label),
                        "n_users": int(part._user.nunique()), "n_candidates": int(len(part)),
                        "LF_included": int(f.sum()), "LM_included": int(m.sum()),
                        "LF_inclusion_rate": float(f.mean()), "LM_inclusion_rate": float(m.mean()),
                        "delta_inclusion_rate": float((m - f).mean()),
                        "gained": int(((f == 0) & (m == 1)).sum()),
                        "lost": int(((f == 1) & (m == 0)).sum()),
                        "retained": int(((f == 1) & (m == 1)).sum()),
                        "excluded_both": int(((f == 0) & (m == 0)).sum()),
                        "inference": "descriptive; candidates are not independent replicates",
                    })
    return pd.DataFrame(rows)


def prepare_model(pairs: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, str], dict[str, Any]]:
    statuses: dict[str, str] = {}
    eligible: list[str] = []
    n_total_users = int(pairs._user.nunique())
    availability: dict[str, Any] = {}
    for term, feature in FEATURES.items():
        values = pairs[feature].replace([np.inf, -np.inf], np.nan)
        complete = values.notna().groupby(pairs._user).transform("all")
        n_complete_users = int(pairs.loc[complete, "_user"].nunique())
        coverage = n_complete_users / n_total_users
        availability[term] = {
            "feature": feature,
            "n_total_users": n_total_users,
            "n_complete_users": n_complete_users,
            "complete_user_coverage": coverage,
            "missing_candidate_values": int(values.isna().sum()),
        }
        if coverage < MIN_FEATURE_COMPLETE_USER_COVERAGE:
            statuses[term] = "not_estimated_due_to_missingness"
            continue
        finite = values[complete]
        if finite.empty:
            statuses[term] = "not_estimated_no_complete_user_feature_data"
            continue
        centered = finite - finite.groupby(pairs.loc[complete, "_user"]).transform("mean")
        if np.max(np.abs(centered.to_numpy())) <= 1e-12:
            statuses[term] = "not_estimated_no_within_user_variation"
            continue
        eligible.append(term)
    availability_diagnostics: dict[str, Any] = {
        "minimum_feature_complete_user_coverage": MIN_FEATURE_COMPLETE_USER_COVERAGE,
        "missingness_gate_rule": (
            "Omit a fixed predictor if fewer than 80 percent of all paired users have finite values "
            "on every candidate; retain missing values as unknown, never replace with zero. "
            "The gate depends only on measurement availability, not outcomes or coefficient direction. "
            "The interval family remains all three originally fixed terms."
        ),
        "feature_availability": availability,
    }
    if not eligible:
        return pairs.iloc[0:0].copy(), [], statuses, {
            **availability_diagnostics, "n_model_users": 0,
            "n_excluded_users_missing_features": n_total_users,
            "n_model_candidates": 0,
            "feature_status": statuses,
            "reason": "no_estimable_predictor",
        }
    features = [FEATURES[t] for t in eligible]
    valid = np.isfinite(pairs[features]).all(axis=1)
    complete_users = valid.groupby(pairs._user).transform("all")
    frame = pairs.loc[complete_users].copy()
    diagnostics: dict[str, Any] = {
        **availability_diagnostics,
        "complete_case_policy": "retain only users with every candidate finite on every eligible predictor",
        "n_model_users": int(frame._user.nunique()),
        "n_excluded_users_missing_features": int(pairs._user.nunique() - frame._user.nunique()),
        "n_model_candidates": int(len(frame)),
        "prespecified_predictor_order": list(TERMS),
    }
    if frame.empty:
        for term in eligible:
            statuses[term] = "not_estimated_no_joint_complete_users"
        diagnostics["feature_status"] = statuses
        return frame, [], statuses, diagnostics
    active: list[str] = []
    standardized: list[np.ndarray] = []
    for term in eligible:
        feature = FEATURES[term]
        values = frame[feature] - frame.groupby("_user")[feature].transform("mean")
        scale = float(np.sqrt(np.mean(values.to_numpy() ** 2)))
        if scale <= 1e-12:
            statuses[term] = "not_estimated_no_within_user_variation_in_joint_sample"
            continue
        z = values.to_numpy() / scale
        trial = np.column_stack(standardized + [z])
        gram = trial.T @ trial
        eig = np.linalg.eigvalsh(gram)
        if eig[0] <= max(float(eig[-1]), 1.0) * 1e-10:
            statuses[term] = "not_estimated_collinear_with_earlier_fixed_predictors"
            continue
        frame[term] = z
        frame[f"{term}_scale"] = scale
        active.append(term)
        standardized.append(z)
        statuses[term] = "estimated"
    frame["_y"] = frame.delta_inclusion - frame.groupby("_user").delta_inclusion.transform("mean")
    diagnostics["active_predictors"] = active
    diagnostics["feature_status"] = statuses
    diagnostics["feature_selection_rule"] = (
        "fixed order; omit only predictors below the fixed measurement-availability gate, "
        "within-user constant predictors, or linearly dependent predictors; no outcome selection"
    )
    return frame, active, statuses, diagnostics


def sufficient_statistics(frame: pd.DataFrame, active: list[str]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], dict[str, Any]]:
    # Each component remains intact within a target-domain stratum. A cross-domain
    # component contradicts the fixed resampling protocol and must fail closed.
    component_labels = pd.MultiIndex.from_frame(frame[["cohort", "donor_component_id"]])
    component_index, component_keys = component_labels.factorize(sort=True)
    n_components = len(component_keys)
    x = frame[active].to_numpy(dtype=float)
    y = frame._y.to_numpy(dtype=float)
    xx = np.zeros((n_components, len(active), len(active)))
    xy = np.zeros((n_components, len(active)))
    np.add.at(xx, component_index, x[:, :, None] * x[:, None, :])
    np.add.at(xy, component_index, x * y[:, None])
    signatures: dict[tuple[str, ...], list[int]] = {}
    metadata = frame[["target_domain"]].copy()
    metadata["_component"] = component_index
    for idx, part in metadata.groupby("_component", sort=True):
        signature = tuple(sorted(part.target_domain.unique().tolist()))
        if len(signature) != 1:
            raise ValueError(
                "A donor component spans multiple target domains. The fixed protocol requires "
                "whole donor components within target-domain strata; refusing to split components "
                "or change the stratification scheme."
            )
        signatures.setdefault(signature, []).append(int(idx))
    strata = [np.asarray(signatures[s], dtype=int) for s in sorted(signatures)]
    diagnostic = {
        "n_donor_components": int(n_components),
        "components_crossing_target_domains": 0,
        "bootstrap_strata": [
            {"target_domain_signature": list(s), "n_components": len(signatures[s])}
            for s in sorted(signatures)
        ],
        "bootstrap_cluster_policy": "whole donor components, stratified by target domain; cross-domain components cause an error",
    }
    return xx, xy, strata, diagnostic


def bootstrap_coefficients(
    xx: np.ndarray, xy: np.ndarray, strata: list[np.ndarray],
    draws: int, seed: int, batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    p = xy.shape[1]
    if draws == 0 or not any(len(s) > 1 for s in strata):
        return np.empty((0, p)), {
            "bootstrap_requested": draws, "bootstrap_valid": 0,
            "bootstrap_reason": "disabled" if draws == 0 else "no_resampling_variation_within_strata",
        }
    rng = np.random.default_rng(seed)
    result = np.full((draws, p), np.nan)
    for start in range(0, draws, batch_size):
        stop = min(start + batch_size, draws)
        n = stop - start
        weights = np.zeros((n, len(xx)), dtype=float)
        for indices in strata:
            weights[:, indices] = rng.multinomial(
                len(indices), np.full(len(indices), 1.0 / len(indices)), size=n,
            )
        gram = (weights @ xx.reshape(len(xx), -1)).reshape(n, p, p)
        rhs = weights @ xy
        eigenvalues = np.linalg.eigvalsh(gram)
        valid = eigenvalues[:, 0] > np.maximum(eigenvalues[:, -1], 1.0) * 1e-10
        if valid.any():
            # Explicit RHS singleton dimension works in both numpy 1.x and 2.x.
            result[start:stop][valid] = np.linalg.solve(
                gram[valid], rhs[valid, :, None],
            )[:, :, 0]
    finite = np.isfinite(result).all(axis=1)
    return result[finite], {
        "bootstrap_requested": draws, "bootstrap_valid": int(finite.sum()),
        "bootstrap_singular_draws": int((~finite).sum()),
        "bootstrap_seed": seed, "bootstrap_batch_size": batch_size,
        "bootstrap_resampling_unit": "original donor component",
        "bootstrap_interval_method": "percentile",
        "bootstrap_reason": "completed",
    }


def model_summary(
    pairs: pd.DataFrame, frame: pd.DataFrame, active: list[str],
    statuses: dict[str, str], args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    family_level = 1.0 - 0.05 / len(TERMS)
    populations = [("ALL", frame)] + [(str(k), v) for k, v in frame.groupby("target_domain", sort=True)]
    for population, part in populations:
        point = np.full(len(active), np.nan)
        boot = np.empty((0, len(active)))
        info: dict[str, Any] = {"n_donor_components": 0}
        fit_status = "not_estimated"
        if active and not part.empty:
            xx, xy, strata, info = sufficient_statistics(part, active)
            gram, rhs = xx.sum(axis=0), xy.sum(axis=0)
            eig = np.linalg.eigvalsh(gram)
            if eig[0] > max(float(eig[-1]), 1.0) * 1e-10:
                point = np.linalg.solve(gram, rhs)
                fit_status = "estimated"
                info["design_condition_number"] = float(eig[-1] / eig[0])
                if population == "ALL":
                    boot, boot_info = bootstrap_coefficients(
                        xx, xy, strata, args.bootstrap, args.seed, args.bootstrap_batch_size,
                    )
                    info.update(boot_info)
                    if len(boot) < 0.95 * args.bootstrap:
                        info["interval_warning"] = "Fewer than 95 percent of requested draws are valid; intervals require caution."
                    residual = part._y.to_numpy() - part[active].to_numpy() @ point
                    denom = float(np.sum(part._y.to_numpy() ** 2))
                    info["within_r_squared"] = (
                        float(1.0 - np.sum(residual ** 2) / denom) if denom > 0 else None
                    )
                    info["rmse"] = float(np.sqrt(np.mean(residual ** 2)))
                else:
                    info["interval_note"] = "domain-specific joint estimates are descriptive; no additional bootstrap family"
            else:
                fit_status = "not_estimated_singular_population_design"
        diagnostics[population] = info
        for term in TERMS:
            row: dict[str, Any] = {
                "population": population, "term": term,
                "status": statuses.get(term, "not_estimated"),
                "coefficient": np.nan, "coefficient_per_sd": np.nan,
                "within_user_predictor_sd": np.nan,
                "ci95_low": np.nan, "ci95_high": np.nan,
                "ci98333_low": np.nan, "ci98333_high": np.nan,
                "ci_family_level": family_level, "coefficient_unit": UNITS[term],
                "n_users": int(part._user.nunique()) if not part.empty else 0,
                "n_candidates": int(len(part)),
                "n_donor_components": info.get("n_donor_components", 0),
                "n_bootstrap_valid": int(len(boot)),
                "n_bootstrap_requested": args.bootstrap if population == "ALL" else 0,
                "adjusted_for": ";".join(t for t in active if t != term),
                "note": "offline exploratory association; not preregistered, not causal mediation",
            }
            if term in active:
                row["status"] = fit_status
                j = active.index(term)
                scale = float(frame[f"{term}_scale"].iloc[0])
                row["within_user_predictor_sd"] = scale
                row["coefficient_per_sd"] = float(point[j])
                row["coefficient"] = float(point[j] / scale)
                if len(boot):
                    low95, high95 = np.quantile(boot[:, j] / scale, [0.025, 0.975])
                    tail = (1.0 - family_level) / 2.0
                    lowfamily, highfamily = np.quantile(boot[:, j] / scale, [tail, 1.0 - tail])
                    row.update({
                        "ci95_low": float(low95), "ci95_high": float(high95),
                        "ci98333_low": float(lowfamily), "ci98333_high": float(highfamily),
                    })
                if population != "ALL":
                    row["note"] += "; domain point estimate only; scale uses the overall analysis sample"
            rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS), diagnostics


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-table", "--input", dest="candidate_table", type=Path,
                        default=Path("reports/memory_mechanism_v1/candidate_table.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/memory_mechanism_v1"))
    parser.add_argument("--cohort", default="IO")
    parser.add_argument("--candidate-pool", default="original")
    parser.add_argument("--expected-candidates", type=int, default=50)
    parser.add_argument("--expected-included", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--bootstrap-batch-size", type=int, default=250)
    args = parser.parse_args()
    if args.bootstrap < 0 or args.bootstrap_batch_size < 1:
        parser.error("bootstrap must be nonnegative and bootstrap-batch-size positive")
    if args.expected_candidates != 50 or args.expected_included != 10:
        parser.error("This fixed diagnostic is defined for the frozen 10-of-50 ranking task.")
    pairs, input_diagnostics = read_pairs(args)
    strata = strata_table(pairs)
    frame, active, statuses, fitting_diagnostics = prepare_model(pairs)
    summary, population_diagnostics = model_summary(pairs, frame, active, statuses, args)
    diagnostic = {
        "schema_version": 1,
        "candidate_table": str(args.candidate_table.resolve()),
        "analysis_type": "paired within-user fixed-effects linear probability association diagnostic",
        "is_mixed_logit": False,
        "is_conditional_logit": False,
        "is_preregistered": False,
        "model_calls": 0,
        "outcome": "included_top10(LM) minus included_top10(LF), demeaned within user",
        "formula": (
            "within_user(delta_inclusion) ~ within_user(log(cf_rank)) + "
            "within_user(sim_to_M - sim_to_F) + within_user(source_brand_overlap)"
        ),
        "three_fixed_interactions": list(TERMS),
        "primary_interval_for_this_diagnostic": "98.333333 percent percentile intervals, Bonferroni over three fixed coefficients",
        "secondary_interval": "95 percent percentile intervals for interpretation",
        "multiplicity_scope": "does not cover prior analyses, domain descriptions, or outcome-informed design choices",
        "substantive_threshold": (
            "No 0.01 NDCG threshold is applied to inclusion-probability regression coefficients; scales differ."
        ),
        "limitations": [
            "This descriptive substitute does not satisfy a request for a mixed logistic likelihood model.",
            "Coefficients are associations in fixed candidate pools, not causal feature effects or mediation.",
            "A linear probability model can produce predictions outside the admissible outcome range.",
            "There is no fitted target-only model; sparse target discordances are reported descriptively only.",
            "Similarity differences are observed representation features, not randomized interventions.",
            "User and candidate dependence is handled through whole donor-component resampling, not independent-candidate standard errors.",
            "Complete-user feature availability can change the analyzed population; exclusions are reported.",
        ],
        "input_validation": input_diagnostics,
        "fitting": fitting_diagnostics,
        "population_fits": population_diagnostics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "inclusion_model_summary.csv", index=False, na_rep="NA")
    strata.to_csv(args.output_dir / "inclusion_strata.csv", index=False, na_rep="NA")
    (args.output_dir / "model_diagnostics.json").write_text(
        json.dumps(clean_json(diagnostic), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "completed", "model_calls": 0,
        "n_users": input_diagnostics["paired_users"],
        "n_model_users": fitting_diagnostics["n_model_users"],
        "active_predictors": active, "output_dir": str(args.output_dir),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as exc:
        print(f"model_memory_mechanism: {exc}", file=sys.stderr)
        raise SystemExit(2)
