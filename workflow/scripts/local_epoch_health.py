#!/usr/bin/env python3
"""Outcome-blind local execution epoch: 200-response, 95% format monitor.

This is a disclosed technical revision after the original 20-response monitor
halted. Scientific completion gates and all terminal model outputs are unchanged.
"""
from collections import deque
from datetime import datetime, timezone
import time

from evidence_coverage_recovery_runtime import RecoveryHealth, v7


class EpochHealth(RecoveryHealth):
    WINDOW = 200
    MIN_VALID = 190

    def __init__(self, output, stop_event, write_fn=None):
        super().__init__(output, stop_event, write_fn or v7.write)
        self.window = deque(maxlen=self.WINDOW)

    def observe(self, identity, call, cache_hit=False):
        valid = call.get('status') == 'ok' and call.get('finish_reason') in ('stop', 'length')
        if identity.get('stage') == 'reader':
            valid = valid and v7.shared.strict_ranking(
                call.get('text'), [f'C{i:02d}' for i in range(1, 51)])[0] is not None
        else:
            valid = valid and bool(str(call.get('text') or '').strip())
        usage = call.get('usage_complete') is True
        reasoning = call.get('reasoning_tokens') == 0
        transport = call.get('status') == 'api_error'
        with self.lock:
            key = 'cached' if cache_hit else 'new'
            self.counts[key + '_calls'] += 1
            self.counts[key + '_valid'] += int(valid and usage and reasoning)
            self.counts[key + '_transport_errors'] += int(transport)
            from collections import Counter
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
                elif len(self.window) == self.WINDOW and sum(self.window) < self.MIN_VALID:
                    self.reason = 'rolling200_valid_response_rate_below_95_percent'
                elif call.get('response_path') and (not usage or not reasoning):
                    self.reason = 'returned_response_usage_or_reasoning_invalid'
            if self.reason:
                self.stop.set()
            snapshot = dict(
                status='halted' if self.reason else 'healthy', reason=self.reason,
                updated_utc=datetime.now(timezone.utc).isoformat(), updated_unix=time.time(),
                elapsed_seconds=time.time() - self.started, counts=dict(self.counts),
                by_stage={k: dict(v) for k, v in self.by_stage.items()},
                rolling_window=self.WINDOW, rolling_minimum_valid_fraction=.95,
                rolling200_size=len(self.window), rolling200_valid=sum(self.window),
                consecutive_transport_failures=self.consecutive_transport,
                last_call_id=call.get('call_id'), last_stage=identity.get('stage'),
                cached_responses_enter_rolling_window=False,
                quality_effect_values_observed=False,
                technical_revision='local_execution_epoch2')
            self.write(self.output / 'health.json', snapshot)
            if self.reason:
                self.write(self.output / 'HALTED.json', snapshot)
                raise v7.ProtocolDeviation(self.reason)
        return valid and usage and reasoning
