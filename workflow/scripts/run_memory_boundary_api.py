#!/usr/bin/env python3
"""TritonAI writer/reader with durable per-call caches and actual API usage.

Never estimates API tokens with a local tokenizer. Writer API text is not clipped.
Only HTTP 429/5xx or timeout can trigger one retry. Invalid rankings use the frozen
candidate display order and remain in the intention-to-treat result denominator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

SCHEMA = 'memory-boundary-api-v1'

RATE_HEADER_NAMES = frozenset({
    'retry-after', 'x-ratelimit-limit-requests', 'x-ratelimit-remaining-requests',
    'x-ratelimit-reset-requests', 'x-ratelimit-limit-tokens', 'x-ratelimit-remaining-tokens',
    'x-ratelimit-reset-tokens', 'ratelimit-limit', 'ratelimit-remaining', 'ratelimit-reset',
    'x-litellm-key-rpm-limit', 'x-litellm-key-max-parallel-requests',
})


def rate_headers(headers):
    """Persist only an explicit rate-limit metadata allowlist; never auth headers."""
    return {str(k).lower():str(v) for k,v in (headers.items() if headers is not None else [])
            if str(k).lower() in RATE_HEADER_NAMES}


def retry_after_seconds(headers, now=None):
    value = headers.get('retry-after')
    if value is None:
        return 0.
    try:
        return max(0., float(value))
    except (ValueError, TypeError):
        try:
            return max(0., parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now))
        except (ValueError, TypeError, OverflowError):
            return 0.


class SharedRateLimiter:
    """One thread-shared monotonic request-start schedule, including retries."""
    def __init__(self, requests_per_minute, clock=None, sleeper=None):
        if requests_per_minute <= 0:
            raise ValueError('requests_per_minute must be positive')
        self.interval = 60. / requests_per_minute
        self.clock = clock or time.monotonic
        self.sleeper = sleeper or time.sleep
        self.lock = threading.Lock()
        self.next_start = 0.
        self.cooldown_until = 0.

    def acquire(self):
        start = self.clock()
        while True:
            with self.lock:
                now = self.clock()
                wait = max(self.next_start, self.cooldown_until) - now
                if wait <= 0:
                    self.next_start = now + self.interval
                    return self.clock() - start
            # Recheck after short waits so another thread's 429 extends the gate.
            self.sleeper(min(wait, 1.))

    def cooldown(self, seconds):
        with self.lock:
            duration = max(60., seconds)
            self.cooldown_until = max(self.cooldown_until, self.clock() + duration)
            self.next_start = max(self.next_start, self.cooldown_until)
            return duration


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def nonnegative_integer(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def usage_fields(response):
    usage = response.get('usage') or {}
    input_tokens = nonnegative_integer(usage.get('prompt_tokens', usage.get('input_tokens')))
    output_tokens = nonnegative_integer(usage.get('completion_tokens', usage.get('output_tokens')))
    total = nonnegative_integer(usage.get('total_tokens'))
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    completion_details = usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}
    prompt_details = usage.get('prompt_tokens_details') or usage.get('input_tokens_details') or {}
    return dict(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total,
                reasoning_tokens=nonnegative_integer(completion_details.get('reasoning_tokens')),
                cached_input_tokens=nonnegative_integer(prompt_details.get('cached_tokens')),
                api_usage=usage, usage_complete=input_tokens is not None and output_tokens is not None,
                token_source='provider_usage',
                token_accounting='Completion includes reasoning when reported by provider; never add reasoning twice. Cached input is reported, not subtracted.')


def strict_ranking(text, allowed_aliases):
    """Accept exact JSON or an exact bare alias array; never mine prose."""
    if not isinstance(text, str):
        return None, 'not_array', None
    stripped = text.strip()
    try:
        aliases = json.loads(stripped)
        ranking_format = 'json'
    except (ValueError, TypeError):
        # Fixed before formal reader execution after a format-only smoke check.
        # Complete-string matching excludes prose, fences, partial lists and repairs.
        if re.fullmatch(r'\[\s*C[0-9]+(?:\s*,\s*C[0-9]+){9}\s*\]', stripped):
            aliases = [value.strip() for value in stripped[1:-1].split(',')]
            ranking_format = 'bare_alias_array'
        else:
            return None, 'not_json_or_exact_bare_alias_array', None
    if not isinstance(aliases, list) or len(aliases) != 10:
        return None, 'not_exactly_ten', None
    if not all(isinstance(alias, str) for alias in aliases):
        return None, 'non_string_alias', None
    if len(set(aliases)) != 10:
        return None, 'duplicate_alias', None
    if not set(aliases) <= set(allowed_aliases):
        return None, 'unknown_alias', None
    return aliases, None, ranking_format


def metrics(ranking, target):
    position = ranking.index(target) + 1 if target in ranking else None
    return dict(ndcg_at_10=1. / math.log2(position + 1) if position and position <= 10 else 0.,
                recall_at_10=float(position is not None and position <= 10))


def sums(rows, field):
    return sum(row[field] for row in rows if isinstance(row.get(field), (int, float)))


class APIClient:
    def __init__(self, args, output, secret):
        self.args, self.output, self.secret = args, output, secret
        self.endpoint = args.base_url.rstrip('/') + '/chat/completions'
        self.limiter = SharedRateLimiter(args.requests_per_minute)

    def payload(self, messages, cap):
        return dict(model=self.args.model, messages=messages, temperature=0., max_tokens=cap,
                    stream=False, chat_template_kwargs={'enable_thinking': False})

    def cached_call(self, identity, messages, cap):
        payload = self.payload(messages, cap)
        call_id = digest([SCHEMA, self.endpoint, identity, payload])
        folder = self.output / 'call_cache' / call_id
        folder.mkdir(parents=True, exist_ok=True)
        request_record = dict(call_id=call_id, endpoint=self.endpoint, identity=identity,
                              request=payload, request_sha256=digest(payload))
        request_file = folder / 'request.json'
        if request_file.exists():
            assert read(request_file) == request_record, 'Cached request mismatch'
        else:
            write(request_file, request_record)
        result_file = folder / 'call.json'
        attempts = [read(path) for path in sorted(folder.glob('attempt_*.json'))]
        if result_file.exists():
            result = read(result_file)
            assert result['request_sha256'] == digest(payload)
            eligible = (self.args.retry_transport_failures and result.get('status') == 'api_error'
                        and attempts and attempts[-1].get('status') == 'retryable_error'
                        and len(attempts) < 1 + self.args.http_retries)
            if not eligible:
                return result
            # Preserve the prior terminal result as well as every historical attempt.
            previous = folder / f'call_before_retry_{len(attempts):02d}.json'
            if not previous.exists():
                write(previous, result)
        # Recover a successful response saved before interruption, without another API call.
        for attempt in reversed(attempts):
            if attempt.get('status') == 'response_saved':
                response = read(folder / attempt['response_file'])
                return self.finish(folder, identity, payload, call_id, attempts, response)
        allowed_attempts = 1 + self.args.http_retries
        if attempts and attempts[-1]['status'] not in ('started', 'retryable_error'):
            return self.finish(folder, identity, payload, call_id, attempts, None)
        while len(attempts) < allowed_attempts:
            rate_wait = self.limiter.acquire()
            number = len(attempts) + 1
            attempt = dict(attempt=number, started_unix=time.time(), status='started',
                           cost_unknown=True, usage=None, rate_wait_seconds=rate_wait,
                           requests_per_minute=self.args.requests_per_minute)
            attempt_file = folder / f'attempt_{number:02d}.json'
            write(attempt_file, attempt)
            attempts.append(attempt)
            start = time.perf_counter()
            response = None
            try:
                request = urllib.request.Request(self.endpoint,
                    data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                    headers={'Authorization': 'Bearer ' + self.secret,
                             'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(request, timeout=self.args.timeout) as handle:
                    body = handle.read()
                    attempt['http_status'] = handle.status
                    attempt['rate_limit_headers'] = rate_headers(getattr(handle, 'headers', None))
                response = json.loads(body)
                if not isinstance(response, dict):
                    raise ValueError('Response JSON is not an object')
                response_file = f'response_{number:02d}.json'
                write(folder / response_file, response)
                write(folder / 'response.json', response)
                u = usage_fields(response)
                attempt.update(status='response_saved', response_file=response_file,
                               usage=u['api_usage'], cost_unknown=not u['usage_complete'])
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or 500 <= error.code < 600
                headers = rate_headers(error.headers)
                attempt.update(status='retryable_error' if retryable else 'http_error',
                               http_status=error.code, error_kind='HTTPError', rate_limit_headers=headers)
                if error.code == 429:
                    attempt['global_cooldown_seconds'] = self.limiter.cooldown(retry_after_seconds(headers))
                # Error bodies may echo request data; never print or persist them.
            except (TimeoutError, socket.timeout):
                attempt.update(status='retryable_error', error_kind='timeout')
            except urllib.error.URLError as error:
                timed_out = isinstance(error.reason, (TimeoutError, socket.timeout))
                attempt.update(status='retryable_error' if timed_out else 'transport_error',
                               error_kind='timeout' if timed_out else 'URLError')
            except (ValueError, UnicodeError):
                attempt.update(status='invalid_api_response', error_kind='invalid_json_response')
            except OSError as error:
                attempt.update(status='transport_error', error_kind=type(error).__name__)
            attempt.update(finished_unix=time.time(), elapsed_seconds=time.perf_counter() - start)
            write(attempt_file, attempt)
            if response is not None and attempt['status'] == 'response_saved':
                return self.finish(folder, identity, payload, call_id, attempts, response)
            if attempt['status'] != 'retryable_error' or len(attempts) >= allowed_attempts:
                break
            if attempt.get('http_status') != 429:
                time.sleep(min(2 ** number, 8))
        return self.finish(folder, identity, payload, call_id, attempts, None)

    def finish(self, folder, identity, payload, call_id, attempts, response):
        final = dict(call_id=call_id, identity=identity, request_sha256=digest(payload),
                     request=payload, stage=identity['stage'], attempts=len(attempts),
                     retry_count=max(0, len(attempts) - 1),
                     retry_cost_unknown=any(a.get('cost_unknown', True) for a in attempts[:-1]),
                     unknown_cost_attempts=sum(a.get('cost_unknown', True) for a in attempts),
                     elapsed_seconds=sum(a.get('elapsed_seconds', 0.) for a in attempts),
                     api_model_requested=self.args.model, max_new_tokens=payload['max_tokens'],
                     api_output_token_limit=payload['max_tokens'],
                     response_path=str(folder / 'response.json') if response is not None else None,
                     input_tokens=None, output_tokens=None, total_tokens=None,
                     reasoning_tokens=None, cached_input_tokens=None, api_usage={}, usage_complete=False,
                     text='', hit_output_cap=False, finish_reason=None,
                     api_model_returned=None, system_fingerprint=None, status='api_error')
        if response is not None:
            final.update(usage_fields(response))
            choices = response.get('choices')
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = choice.get('message') or {}
            content = message.get('content') if isinstance(message, dict) else None
            final.update(text=content if isinstance(content, str) else '',
                         status='ok' if isinstance(content, str) and bool(content.strip()) else 'empty_content',
                         finish_reason=choice.get('finish_reason'),
                         hit_output_cap=choice.get('finish_reason') == 'length',
                         api_model_returned=response.get('model'), system_fingerprint=response.get('system_fingerprint'))
        else:
            final['error_kind'] = attempts[-1].get('error_kind', 'interrupted_or_no_response') if attempts else 'no_attempt'
            final['http_status'] = attempts[-1].get('http_status') if attempts else None
        write(folder / 'call.json', final)
        return final


def parallel_calls(client, tasks, concurrency, output, completed_start=0):
    results = {}
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(client.cached_call, task['identity'], task['messages'], task['cap']): task['key'] for task in tasks}
        for future in as_completed(futures):
            key = futures[future]
            results[key] = future.result()
            n = len(results)
            write(output / 'progress.json', dict(complete=completed_start + n, phase_tasks=len(tasks),
                                               updated_unix=time.time()))
            if n == len(tasks) or n % 25 == 0:
                print('Completed API calls', completed_start + n, flush=True)
    return results


def export_attempts(output):
    attempts = []
    for folder in sorted((output / 'call_cache').glob('*')):
        for path in sorted(folder.glob('attempt_*.json')):
            attempts.append(dict(call_id=folder.name, **read(path)))
    write_jsonl(output / 'attempts.jsonl', attempts)
    return attempts


def run_writer(args, client, jobs, output):
    complete = {}
    for phase in ('build', 'update'):
        tasks, prepared_jobs = [], {}
        for original in jobs:
            if original['stage'] != phase:
                continue
            job = copy.deepcopy(original)
            previous_call_id = None
            if phase == 'update':
                if job.get('previous'):
                    prior = complete[(job['request_id'], job['previous'])]
                    if prior['status'] != 'ok' or not prior['usage_complete']:
                        continue
                    previous_text, previous_call_id = prior['text'], prior['call_id']
                else:
                    previous_text = 'No earlier recorded interactions.'
                job['messages'][1]['content'] = job['messages'][1]['content'].replace('{previous_summary}', previous_text)
            key = (job['request_id'], job['name'])
            job['previous_call_id'] = previous_call_id
            prepared_jobs[key] = job
            identity = dict(stage=phase, request_id=job['request_id'], name=job['name'],
                            previous_call_id=previous_call_id, evidence_sha256=job['evidence_sha256'])
            tasks.append(dict(key=key, identity=identity, messages=job['messages'], cap=job['cap']))
        answers = parallel_calls(client, tasks, args.concurrency, output, len(complete))
        for key, call in answers.items():
            job = prepared_jobs[key]
            call = dict(call, request_id=job['request_id'], request_index=job['request_index'], name=job['name'],
                        previous_call_id=job['previous_call_id'], evidence_sha256=job['evidence_sha256'],
                        memory_tokens=None, reference_memory_tokens=None, reference_budget_tokens=job['cap'],
                        payload_clipped=False, token_budget_note='Facts use Qwen reference selection caps; this summary uses an API output cap. These are not equal actual-token budgets.',
                        model_identity=dict(provider='TritonAI', requested=args.model,
                                            returned=call['api_model_returned'], system_fingerprint=call['system_fingerprint']))
            complete[key] = call
        export_attempts(output)
    expected = {(job['request_id'], job['name']) for job in jobs}
    rows = [complete[(job['request_id'], job['name'])] for job in jobs if (job['request_id'], job['name']) in complete]
    write_jsonl(output / 'calls.jsonl', rows)
    write(output / 'memories.json', [{k: v for k, v in row.items() if k != 'request'} for row in rows])
    failures = [dict(request_id=row['request_id'], name=row['name'], status=row['status'], usage_complete=row['usage_complete'], call_id=row['call_id']) for row in rows if row['status'] != 'ok' or not row['usage_complete']]
    missing = sorted(expected - set(complete))
    if failures or missing:
        write(output / 'FAILED.json', dict(failures=failures, missing=missing,
              note='Writer failures are retained. No fabricated summary or DONE marker; no quality-based retries.'))
        raise RuntimeError('Writer contains failed, missing, or unmetered calls; inspect FAILED.json')
    write(output / 'DONE.json', dict(jobs=len(rows), input_tokens=sums(rows, 'input_tokens'),
          output_tokens=sums(rows, 'output_tokens'), reasoning_tokens=sums(rows, 'reasoning_tokens'),
          cached_input_tokens=sums(rows, 'cached_input_tokens'), records_sha256=digest(rows),
          hit_caps=sum(row['hit_output_cap'] for row in rows),
          unknown_cost_attempts=sum(row['unknown_cost_attempts'] for row in rows),
          config_sha256=digest(read(output / 'config.json'))))
    print('WRITER DONE', len(rows), flush=True)


def run_reader(args, client, cases, output):
    tasks = []
    for case in cases:
        identity = dict(stage='query', request_id=case['request_id'], method=case['method'],
                        prompt_messages_sha256=digest(case['messages']))
        tasks.append(dict(key=(case['request_id'], case['method']), identity=identity,
                          messages=case['messages'], cap=args.reader_max_tokens))
    answers = parallel_calls(client, tasks, args.concurrency, output)
    rows, calls = [], []
    for case in cases:
        call = answers[(case['request_id'], case['method'])]
        aliases, parse_error, ranking_format = strict_ranking(call['text'], case['allowed_aliases'])
        valid = call['status'] == 'ok' and aliases is not None
        if valid:
            ranking = [case['alias_to_item'][alias] for alias in aliases]
            status = 'ok'
        else:
            # Freeze before inference: tool score order, or seeded random order in text-only cells.
            ranking = list(case['visible_ids'][:10])
            status = 'format_failure' if call['status'] == 'ok' else 'api_failure'
        assert len(ranking) == len(set(ranking)) == 10
        assert set(ranking) <= set(case['alias_to_item'].values())
        row = dict(case)
        row.update(reader=args.reader, ranking=ranking, output_aliases=aliases if valid else [],
                   status=status, valid_output=valid, ranking_format=ranking_format if valid else None, fallback_used=not valid,
                   fallback_policy='frozen visible_ids[:10]: tool-score order or seeded random display order',
                   parse_error=parse_error if call['status'] == 'ok' else None,
                   api_status=call['status'], call_id=call['call_id'], response=call['text'],
                   input_tokens=call['input_tokens'], output_tokens=call['output_tokens'], total_tokens=call['total_tokens'],
                   reasoning_tokens=call['reasoning_tokens'], cached_input_tokens=call['cached_input_tokens'],
                   api_usage=call['api_usage'], usage_complete=call['usage_complete'], token_source='provider_usage',
                   api_model_requested=call['api_model_requested'], api_model_returned=call['api_model_returned'],
                   system_fingerprint=call['system_fingerprint'], finish_reason=call['finish_reason'],
                   hit_output_cap=call['hit_output_cap'], retry_count=call['retry_count'],
                   retry_cost_unknown=call['retry_cost_unknown'], unknown_cost_attempts=call['unknown_cost_attempts'],
                   elapsed_seconds=call['elapsed_seconds'], api_output_token_limit=args.reader_max_tokens,
                   reference_budget_tokens=case.get('memory_budget'),
                   reference_prepared_input_tokens=case.get('prepared_input_tokens'),
                   reference_tokenizer_note='Prepared/payload reference lengths use Qwen; API usage is the actual query token count.',
                   **metrics(ranking, case['target_id']))
        rows.append(row)
        calls.append(dict(call, request_id=case['request_id'], method=case['method'], valid_output=valid,
                          ranking_format=ranking_format if valid else None))
    write_jsonl(output / 'results.jsonl', rows)
    write_jsonl(output / 'calls.jsonl', calls)
    attempts = export_attempts(output)
    valid_rows = [row for row in rows if row['valid_output']]
    def mean(values, name):
        return sum(row[name] for row in values) / len(values) if values else None
    write(output / 'DONE.json', dict(rows=len(rows), results_sha256=digest(rows), calls_sha256=digest(calls),
        actual_input_tokens=sums(calls, 'input_tokens'), actual_output_tokens=sums(calls, 'output_tokens'),
        reasoning_tokens=sums(calls, 'reasoning_tokens'), cached_input_tokens=sums(calls, 'cached_input_tokens'),
        physical_seconds=sums(calls, 'elapsed_seconds'), request_latency_sum_seconds=sums(calls, 'elapsed_seconds'),
        timing_note='Summed request latencies overlap under concurrency; wall time is in run_timing.json.', valid_outputs=len(valid_rows),
        failure_rate=(len(rows)-len(valid_rows))/len(rows) if rows else None,
        actual_usage_unknown_calls=sum(not row['usage_complete'] for row in rows),
        ranking_format_counts={fmt:sum(row.get('ranking_format') == fmt for row in rows) for fmt in ('json','bare_alias_array')},
        unknown_cost_attempts=sum(a.get('cost_unknown', True) for a in attempts),
        valid_only_ndcg_at_10=mean(valid_rows,'ndcg_at_10'), valid_only_recall_at_10=mean(valid_rows,'recall_at_10'),
        intention_to_treat_ndcg_at_10=mean(rows,'ndcg_at_10'), intention_to_treat_recall_at_10=mean(rows,'recall_at_10'),
        config_sha256=digest(read(output / 'config.json'))))
    print('READER DONE', len(rows), 'valid', len(valid_rows), flush=True)


def self_test():
    allowed = [f'C{i:02d}' for i in range(1, 21)]
    good = json.dumps(allowed[:10])
    assert strict_ranking(good, allowed) == (allowed[:10], None, 'json')
    bare = '[' + ', '.join(allowed[:10]) + ']'
    assert strict_ranking(bare, allowed) == (allowed[:10], None, 'bare_alias_array')
    for bad_bare in ['prose ' + bare, bare + ' trailing', '```' + bare + '```',
                     '[' + ', '.join(allowed[:9]) + ']',
                     '[' + ', '.join(allowed[:9] + [allowed[0]]) + ']',
                     '[' + ', '.join(allowed[:9] + ['C99']) + ']']:
        assert strict_ranking(bad_bare, allowed)[0] is None
    for bad in [json.dumps(allowed[:9]), json.dumps(allowed[:9] + [allowed[0]]),
                json.dumps(allowed[:9] + ['BAD']), '```json\n' + good + '\n```',
                json.dumps({'ranking': allowed[:10]}), 'prose ' + good]:
        assert strict_ranking(bad, allowed)[0] is None
    u = usage_fields({'usage': {'prompt_tokens':100, 'completion_tokens':30, 'total_tokens':130,
        'prompt_tokens_details': {'cached_tokens':20}, 'completion_tokens_details': {'reasoning_tokens':10}}})
    assert u['total_tokens'] == 130 and u['input_tokens'] == 100 and u['reasoning_tokens'] == 10
    assert not usage_fields({})['usage_complete']
    assert metrics(list(range(10)), 0)['ndcg_at_10'] == 1.
    assert metrics(list(range(10)), 20)['recall_at_10'] == 0.
    from types import SimpleNamespace
    from unittest.mock import patch
    import tempfile
    class FakeHTTP:
        status = 200
        def __init__(self, response): self.body = json.dumps(response).encode()
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return self.body
    response = {'model':'mock-glm', 'system_fingerprint':'mock-fp',
                'choices':[{'message':{'content':good},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':100,'completion_tokens':30,'total_tokens':130}}
    args = SimpleNamespace(base_url='https://mock.invalid/v1', model='api-glm-5.3', timeout=1.,
                           http_retries=1, concurrency=2, reader_max_tokens=256, reader='glm53',
                           requests_per_minute=90., retry_transport_failures=False)
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        write(output/'config.json', {'mock':True})
        client = APIClient(args, output, 'TEST_SECRET_NEVER_LOG')
        virtual = [0.]
        client.limiter = SharedRateLimiter(90., clock=lambda:virtual[0], sleeper=lambda seconds:virtual.__setitem__(0, virtual[0]+seconds))
        count = [0]
        def mocked_urlopen(*unused_args, **unused_kwargs):
            count[0] += 1
            if count[0] == 1:
                raise urllib.error.HTTPError('https://mock.invalid', 429, 'rate limit', {}, None)
            return FakeHTTP(response)
        identity = {'stage':'query','request_id':'r1','method':'cf_none'}
        messages = [{'role':'user','content':'Rank candidates.'}]
        with patch('urllib.request.urlopen', mocked_urlopen), patch('time.sleep', lambda seconds:None):
            first = client.cached_call(identity, messages, 256)
            second = client.cached_call(identity, messages, 256)
        assert count[0] == 2 and first == second
        assert virtual[0] >= 60., '429 did not globally cool down'
        assert first['input_tokens'] == 100 and first['retry_cost_unknown']
        assert first['unknown_cost_attempts'] == 1
        assert 'TEST_SECRET_NEVER_LOG' not in ''.join(p.read_text() for p in output.rglob('*.json'))
        case = {'request_id':'r2','request_index':0,'method':'cf_none', 'messages':messages,
                'allowed_aliases':allowed,'alias_to_item':{a:str(i) for i,a in enumerate(allowed)},
                'visible_ids':[str(i) for i in range(20)],'target_id':'0','memory_budget':0}
        invalid = dict(response, choices=[{'message':{'content':'invalid ranking'},'finish_reason':'stop'}])
        with patch('urllib.request.urlopen', lambda *a, **k:FakeHTTP(invalid)):
            run_reader(args, client, [case], output)
        result = json.loads((output/'results.jsonl').read_text())
        assert result['status'] == 'format_failure' and result['fallback_used']
        assert result['ranking'] == case['visible_ids'][:10] and result['recall_at_10'] == 1.
        assert len(list((output/'call_cache').glob('*/request.json'))) == 2
    virtual = [0.]
    limiter = SharedRateLimiter(90., clock=lambda:virtual[0], sleeper=lambda seconds:virtual.__setitem__(0,virtual[0]+seconds))
    starts = []
    for unused in range(92):
        limiter.acquire()
        starts.append(virtual[0])
    assert all(b-a >= 60./90. - 1e-9 for a,b in zip(starts,starts[1:]))
    before = virtual[0]
    limiter.cooldown(75.)
    limiter.acquire()
    assert virtual[0]-before >= 75. - 1e-9
    assert retry_after_seconds({'retry-after':'120'}) == 120.
    assert retry_after_seconds({'retry-after':'Thu, 01 Jan 1970 00:02:00 GMT'}, now=30.) == 90.
    assert rate_headers({'Authorization':'SECRET','Retry-After':'60','x-ratelimit-limit-requests':'100'}) == {'retry-after':'60','x-ratelimit-limit-requests':'100'}
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        old_args = copy.copy(args)
        old_args.http_retries = 1
        old_args.retry_transport_failures = False
        client = APIClient(old_args, output, 'MOCK_SECRET')
        virtual = [0.]
        client.limiter = SharedRateLimiter(90., clock=lambda:virtual[0], sleeper=lambda seconds:virtual.__setitem__(0,virtual[0]+seconds))
        def always_429(*a, **k):
            raise urllib.error.HTTPError('https://mock.invalid',429,'limit',{'Retry-After':'60'},None)
        identity = {'stage':'build','request_id':'r3','name':'summary128'}
        with patch('urllib.request.urlopen',always_429):
            failed = client.cached_call(identity,messages,128)
        assert failed['status'] == 'api_error' and failed['attempts'] == 2
        recover_args = copy.copy(old_args)
        recover_args.http_retries = 3
        recover_args.retry_transport_failures = True
        recovered_client = APIClient(recover_args,output,'MOCK_SECRET')
        recovered_client.limiter = client.limiter
        calls = [0]
        def recovered_http(*a, **k):
            calls[0] += 1
            return FakeHTTP(response)
        with patch('urllib.request.urlopen',recovered_http):
            recovered = recovered_client.cached_call(identity,messages,128)
            reused = recovered_client.cached_call(identity,messages,128)
        assert calls[0] == 1 and recovered == reused and recovered['attempts'] == 3
        assert recovered['unknown_cost_attempts'] == 2 and recovered['status'] == 'ok'
        folder = output/'call_cache'/recovered['call_id']
        assert len(list(folder.glob('attempt_*.json'))) == 3
        assert (folder/'call_before_retry_02.json').exists()
    print('SELF TEST PASS (mocked HTTP only; rate limits, cooldown, recovery, no network or credentials)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['writer', 'reader'], nargs='?')
    parser.add_argument('--prepared', default='runs/memory_boundary_v6/llm/prepared')
    parser.add_argument('--output')
    parser.add_argument('--base-url', default='$LLM_ENDPOINT')
    parser.add_argument('--model', default='api-glm-5.3')
    parser.add_argument('--reader', default='glm53')
    parser.add_argument('--key-file', default='/tmp/agent4rec_triton_api_key')
    parser.add_argument('--concurrency', type=int, default=6)
    parser.add_argument('--requests-per-minute', type=float, default=90.)
    parser.add_argument('--retry-transport-failures', action='store_true',
                        help='Resume cached 429/5xx/timeout failures only, within the total attempt cap; successful calls are never repeated.')
    parser.add_argument('--timeout', type=float, default=120.)
    parser.add_argument('--http-retries', type=int, choices=range(4), default=1)
    parser.add_argument('--reader-max-tokens', type=int, default=256)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--max-requests', type=int, help='Smoke-only: first N distinct frozen request IDs; use a separate output directory.')
    parser.add_argument('--auxiliary-only', action='store_true', help='Reader only: the already frozen auxiliary cohort.')
    parser.add_argument('--methods', nargs='+', help='Reader only: space- or comma-separated frozen method names; never selected from outcomes.')
    parser.add_argument('--check-only', action='store_true', help='Validate configuration and inputs without reading a secret or sending requests.')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.stage is None or args.output is None:
        parser.error('stage and --output are required')
    if args.concurrency < 1 or args.concurrency > 7 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error('Invalid concurrency or shard settings')
    if args.reader_max_tokens < 1 or args.timeout <= 0 or not 0 < args.requests_per_minute <= 100 or (args.max_requests is not None and args.max_requests < 1):
        parser.error('Invalid token, timeout or smoke settings')
    source = Path(args.prepared) / ('writer_jobs.json' if args.stage == 'writer' else 'cases.json')
    all_rows = read(source)
    selected = [row for row in all_rows if row['request_index'] % args.shards == args.shard]
    if args.stage == 'writer' and (args.auxiliary_only or args.methods):
        parser.error('--auxiliary-only and --methods apply only to reader cases')
    if args.auxiliary_only:
        selected = [row for row in selected if row.get('auxiliary_cohort') is True]
    if args.methods:
        wanted = {name.strip() for group in args.methods for name in group.split(',') if name.strip()}
        args.methods = ','.join(sorted(wanted))
        available = {row['method'] for row in all_rows}
        if not wanted or not wanted <= available:
            parser.error('Unknown or empty method filter')
        selected = [row for row in selected if row['method'] in wanted]
    if args.max_requests is not None:
        first = list(dict.fromkeys(row['request_id'] for row in selected))[:args.max_requests]
        selected = [row for row in selected if row['request_id'] in set(first)]
    if not selected:
        raise ValueError('No jobs selected')
    unique = {(row['request_id'], row['name'] if args.stage == 'writer' else row['method']) for row in selected}
    assert len(unique) == len(selected), 'Duplicate logical jobs'
    config = dict(schema=SCHEMA, stage=args.stage, selected_jobs_sha256=digest(selected), selected_jobs=len(selected),
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model=args.model, base_url=args.base_url, reader=args.reader, concurrency=args.concurrency,
        requests_per_minute=args.requests_per_minute, retry_transport_failures=args.retry_transport_failures,
        rate_policy='Thread-shared monotonic request-start spacing; every attempt gated; 429 triggers global cooldown >=60s or Retry-After.',
        timeout=args.timeout, http_retries=args.http_retries, reader_max_tokens=args.reader_max_tokens,
        shards=args.shards, shard=args.shard, max_requests=args.max_requests,
        auxiliary_only=args.auxiliary_only, methods=args.methods,
        temperature=0., chat_template_kwargs={'enable_thinking':False},
        writer_text_policy='Keep provider content unchanged; no local tokenizer clipping.',
        budget_policy='Qwen reference selection allowance is not the actual API token budget.',
        fallback_policy='Reader failures use frozen visible_ids[:10]; all users retained; valid-only separately.',
        ranking_parser='Exactly ten unique supplied aliases; full JSON array or complete-string bare alias array only. No prose extraction.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        args={'reader':args.reader, 'model_path':args.model, 'shards':args.shards, 'shard':args.shard})
    if args.check_only:
        print(json.dumps({'stage':args.stage,'jobs':len(selected),'distinct_requests':len({r['request_id'] for r in selected}),
                          'selected_jobs_sha256':digest(selected),'network_calls':0}, indent=2))
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / 'config.json').exists():
        assert read(output / 'config.json') == config, 'Cannot resume a changed API configuration'
    else:
        write(output / 'config.json', config)
    secret = os.environ.get('TRITONAI_API_KEY')
    if not secret:
        secret = Path(args.key_file).read_text().strip()
    if not secret or '\n' in secret or '\r' in secret:
        raise ValueError('Missing or malformed API credential')
    client = APIClient(args, output, secret)
    started = time.time()
    try:
        if args.stage == 'writer':
            run_writer(args, client, selected, output)
        else:
            run_reader(args, client, selected, output)
    finally:
        export_attempts(output)
        write(output / 'run_timing.json', {'started_unix':started,'finished_unix':time.time()})


if __name__ == '__main__':
    main()
