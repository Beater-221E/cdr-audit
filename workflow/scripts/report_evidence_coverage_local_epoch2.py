#!/usr/bin/env python3
"""Unchanged scientific analysis with active-epoch provenance and unique costs."""
import run_evidence_coverage_local_epoch2 as epoch
epoch.activate()
import report_evidence_coverage_local as report

original_save = report.r.save_report


def save(args, result, requests, index):
    args.output = str(epoch.REPORT)
    result['execution_epoch'] = dict(
        technical_overlay_sha256=epoch.local.sha(epoch.EPOCH / 'technical_overlay.json'),
        original_scientific_freeze_sha256=epoch.local.sha(epoch.EPOCH / 'local_freeze.json'),
        revision='Outcome-blind monitoring window20 to200; unchanged95% threshold and per-method gates.',
        original_pilot_invalid_generations_retained=8, semantic_retries=False,
        cost_origin_audit=epoch.costs())
    return original_save(args, result, requests, index)


if __name__ == '__main__':
    epoch.guard(formal=True)
    report.r.save_report = save
    report.main()
