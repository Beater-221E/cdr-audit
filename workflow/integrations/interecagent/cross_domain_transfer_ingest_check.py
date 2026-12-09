"""Read-only fixture/schema gate; no effect estimates, bootstrap or model calls."""
import argparse
import json
from pathlib import Path
import unittest

import cross_domain_transfer_analysis as analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--check-contracts', action='store_true')
    args = parser.parse_args()
    if args.check_contracts:
        from test_cross_domain_transfer_analysis import AnalysisContracts
        names = ('test_confirmation_provenance_rejects_dev_overlap_or_protocol_drift',
                 'test_completion_marker_hashes_are_verified_without_rewriting_inputs')
        result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(AnalysisContracts(name) for name in names))
        if not result.wasSuccessful():
            raise SystemExit(1)
    fixture = args.fixture
    requests = analysis.read_jsonl(fixture / 'requests.jsonl')
    labels = analysis.read_json(fixture / 'labels.json')
    analysis.validate_fixture(requests, labels)
    native = analysis.validate_native(requests, labels, analysis.read_jsonl(fixture / 'backend_native.jsonl'))
    provenance = analysis.validate_provenance(requests, labels, analysis.read_json(fixture / 'protocol.json'),
                                              analysis.read_json(fixture / 'selection.json'), analysis.read_json(fixture / 'manifest.json'))
    completion = analysis.validate_completion(fixture)
    print(json.dumps({'analysis_ingest': 'PASS', 'requests': len(requests), 'labels': len(labels),
                      'native_rows': len(native), 'label_fields': sorted(next(iter(labels.values()))),
                      'provenance': provenance, 'completion': completion,
                      'analysis_sha256': analysis.file_hash(Path(analysis.__file__))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
