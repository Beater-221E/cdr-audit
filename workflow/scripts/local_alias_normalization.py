#!/usr/bin/env python3
"""Local-only lexical alias correction; preserves raw output and ranked order."""
import json
import re
_ORIGINAL = None


def install(shared):
    global _ORIGINAL
    if hasattr(shared, '_local_original_strict_ranking'):
        _ORIGINAL = shared._local_original_strict_ranking
    else:
        _ORIGINAL = shared.strict_ranking
        shared._local_original_strict_ranking = _ORIGINAL
    shared.strict_ranking = strict_ranking


def analyze(text, allowed):
    if _ORIGINAL is None:
        raise RuntimeError('Install the local adapter before parsing')
    ranking, error, fmt = _ORIGINAL(text, allowed)
    result = dict(raw_response=text, raw_strict_valid=ranking is not None,
                  alias_normalized=False, canonical_valid=ranking is not None,
                  ranking=ranking, parse_error=error, ranking_format=fmt)
    if ranking is not None:
        return result
    try:
        value = json.loads(text.strip())
    except (ValueError, TypeError, AttributeError):
        return result
    if not isinstance(value, list) or len(value) != 10 or any(not isinstance(alias, str) for alias in value):
        return result
    canonical = []
    for alias in value:
        target = 'C0' + alias[1:] if re.fullmatch(r'C[1-9]', alias) else alias
        canonical.append(target if alias not in allowed and target in allowed else alias)
    if canonical == value or len(set(canonical)) != 10:
        return result
    ranking, error, fmt = _ORIGINAL(json.dumps(canonical), allowed)
    if ranking is None:
        return result
    result.update(alias_normalized=True, canonical_valid=True, ranking=ranking,
                  parse_error=None, ranking_format=fmt + '_alias_zero_padded')
    return result


def diagnostics(text, allowed):
    result = analyze(text, allowed)
    return {key:result[key] for key in ('raw_response','raw_strict_valid','alias_normalized','canonical_valid')}


def strict_ranking(text, allowed):
    result = analyze(text, allowed)
    return result['ranking'], result['parse_error'], result['ranking_format']
