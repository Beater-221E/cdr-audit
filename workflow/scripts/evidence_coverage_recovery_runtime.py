#!/usr/bin/env python3
"""Technical-only transport recovery; frozen v7 prompts/science remain untouched."""
from __future__ import annotations
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import ssl
import threading
import time
import run_evidence_coverage_api_v3 as v7

CA_FILE = '/etc/ssl/certs/ca-certificates.crt'

def configure_ca():
    if not Path(CA_FILE).is_file():
        raise RuntimeError('Trusted system CA bundle missing')
    os.environ['SSL_CERT_FILE'] = CA_FILE
    context = ssl.create_default_context(cafile=CA_FILE)
    if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
        raise RuntimeError('TLS verification is required')
    return dict(cafile=CA_FILE, sha256=hashlib.sha256(Path(CA_FILE).read_bytes()).hexdigest(),
                certificate_verification=True, hostname_verification=True)

class RecoveryHealth:
    """Outcome-blind health gate. API token usage, parse and identity only."""
    def __init__(self, output, stop_event, write_fn=v7.write):
        self.output, self.stop, self.write = Path(output), stop_event, write_fn
        self.lock = threading.Lock()
        self.counts = Counter()
        self.by_stage = {}
        self.window = deque(maxlen=20)
        self.consecutive_transport = 0
        self.started = time.time()
        self.reason = None
    def observe(self, identity, call, cache_hit=False):
        valid = call.get('status') == 'ok' and call.get('finish_reason') in ('stop', 'length')
        if identity.get('stage') == 'reader':
            valid = valid and v7.shared.strict_ranking(call.get('text'), [f'C{i:02d}' for i in range(1,51)])[0] is not None
        else:
            valid = valid and bool(str(call.get('text') or '').strip())
        usage = call.get('usage_complete') is True
        reasoning = call.get('reasoning_tokens') == 0
        transport = call.get('status') == 'api_error'
        with self.lock:
            key = 'cached' if cache_hit else 'new'
            self.counts[key+'_calls'] += 1
            self.counts[key+'_valid'] += int(valid and usage and reasoning)
            self.counts[key+'_transport_errors'] += int(transport)
            stage = self.by_stage.setdefault(identity.get('stage', 'unknown'), Counter())
            stage['calls'] += 1
            stage['valid'] += int(valid and usage and reasoning)
            stage['usage_complete'] += int(usage)
            stage['transport_errors'] += int(transport)
            if not cache_hit:
                self.window.append(bool(valid and usage and reasoning))
                self.consecutive_transport = self.consecutive_transport + 1 if transport else 0
                if self.consecutive_transport >= 3:
                    self.reason = 'three_consecutive_transport_failures'
                elif len(self.window) == 20 and sum(self.window) < 19:
                    self.reason = 'rolling20_valid_response_rate_below_95_percent'
                elif call.get('response_path') and (not usage or not reasoning):
                    self.reason = 'returned_response_usage_or_reasoning_invalid'
            if self.reason:
                self.stop.set()
            snapshot = dict(status='halted' if self.reason else 'healthy', reason=self.reason,
                updated_utc=datetime.now(timezone.utc).isoformat(), updated_unix=time.time(),
                elapsed_seconds=time.time()-self.started, counts=dict(self.counts),
                by_stage={k:dict(v) for k,v in self.by_stage.items()},
                rolling20_size=len(self.window), rolling20_valid=sum(self.window),
                consecutive_transport_failures=self.consecutive_transport,
                last_call_id=call.get('call_id'), last_stage=identity.get('stage'),
                quality_effect_values_observed=False)
            self.write(self.output/'health.json', snapshot)
            if self.reason:
                self.write(self.output/'HALTED.json', snapshot)
                raise v7.ProtocolDeviation(self.reason)
        return valid and usage and reasoning

class RecoveryClient(v7.MonitoredClient):
    def __init__(self, args, output, secret):
        configure_ca()
        super().__init__(args, output, secret)
        self.health = RecoveryHealth(output, self.stop)
    def cached_call(self, identity, messages, cap):
        payload = self.payload(messages, cap)
        call_id = v7.shared.digest([v7.shared.SCHEMA, self.endpoint, identity, payload])
        cached = (self.output/'call_cache'/call_id/'call.json').exists()
        call = super().cached_call(identity, messages, cap)
        self.health.observe(identity, call, cache_hit=cached)
        return call

def validate_completed_stage(output, command):
    output = Path(output)
    phase = 'development' if command == 'preflight' else 'confirmation'
    pdir = output/phase
    schedule = v7.read(pdir/f'{command}_schedule.json')['specs']
    expected = {(r['request_id'],r['method'],r['replicate_id']) for r in schedule}
    rows = [json.loads(x) for x in (pdir/'predictions.jsonl').read_text().splitlines() if x.strip()]
    rows = [r for r in rows if (r['request_id'],r['method'],r['replicate_id']) in expected]
    keys = {(r['request_id'],r['method'],r['replicate_id']) for r in rows}
    valid = sum(bool(r.get('valid') and r.get('usage_complete') and r.get('reasoning_tokens') == 0) for r in rows)
    by_method = {}
    for row in rows:
        item = by_method.setdefault(row['method'], dict(rows=0, valid=0))
        item['rows'] += 1
        item['valid'] += bool(row.get('valid') and row.get('usage_complete') and row.get('reasoning_tokens') == 0)
    threshold = 1.0 if command == 'preflight' else .95
    passed = len(rows) == len(expected) and keys == expected and all(v['valid']/v['rows'] >= threshold for v in by_method.values())
    result = dict(status='valid_completed' if passed else 'invalid', requested_rows=len(expected), exported_rows=len(rows),
        valid_rows=valid, minimum_each_method_valid_fraction=threshold, by_method=by_method,
        all_users_retained=True, semantic_retries=False, updated_utc=datetime.now(timezone.utc).isoformat())
    v7.write(pdir/f'{command}_VALIDITY.json', result)
    if not passed:
        v7.write(output/'HALTED.json', result)
        raise v7.ProtocolDeviation('Completed-stage response validity gate failed')
    return result
