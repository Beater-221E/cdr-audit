"""Unique JSON ranking grammar; no scores, relevance labels, or fallback.

Canonical JSON segments define a stricter token language than free-form JSON.
Apply the same grammar to all compared methods. Every distinct alias ordering
is reachable. Charge all generated tokens, including forced punctuation/EOS.
"""
from __future__ import annotations
import json


class UniqueRankingGrammar:
    """Stateless Transformers prefix constraint for one ranking request."""
    version = "segmented-json-unique-ranking-v1"

    def __init__(self, tokenizer, aliases, length=10, eos_token_id=None):
        aliases = list(aliases)
        if any(not isinstance(a, str) or not a for a in aliases):
            raise ValueError("Aliases must be nonempty strings")
        if len(aliases) != len(set(aliases)):
            raise ValueError("Aliases must be unique")
        if not isinstance(length, int) or not 1 <= length <= len(aliases):
            raise ValueError("Invalid ranking length")
        self.aliases = tuple(sorted(aliases))
        self.length = length
        self.eos_token_id = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
        if not isinstance(self.eos_token_id, int):
            raise ValueError("One explicit integer EOS token is required")

        def encode(text):
            ids = tuple(tokenizer.encode(text, add_special_tokens=False))
            if not ids or self.eos_token_id in ids:
                raise ValueError("Empty segment or EOS in JSON segment")
            if tokenizer.decode(list(ids), skip_special_tokens=False,
                                clean_up_tokenization_spaces=False) != text:
                raise ValueError("Tokenizer does not exactly round-trip JSON")
            return ids

        quoted = {a: json.dumps(a, ensure_ascii=False) for a in self.aliases}
        self.first = {a: encode("[" + s) for a, s in quoted.items()}
        self.rest = {a: encode(", " + s) for a, s in quoted.items()}
        self.closing = encode("]") + (self.eos_token_id,)
        for choices in (self.first, self.rest):
            paths = list(choices.values())
            if len(set(paths)) != len(paths):
                raise ValueError("Aliases have identical token paths")
            if any(a != b and len(a) <= len(b) and b[:len(a)] == a
                   for a in paths for b in paths):
                raise ValueError("JSON segments must have prefix-free paths")
        self.max_new_tokens = (max(map(len, self.first.values()))
                               + (length - 1) * max(map(len, self.rest.values()))
                               + len(self.closing))

    def _walk(self, generated):
        remaining = list(generated)
        selected = []
        while len(selected) < self.length:
            paths = self.first if not selected else self.rest
            choices = [(a, p) for a, p in paths.items() if a not in selected]
            completed = [(a, p) for a, p in choices if len(remaining) >= len(p)
                         and tuple(remaining[:len(p)]) == p]
            if completed:
                alias, path = completed[0]
                selected.append(alias)
                remaining = remaining[len(path):]
                continue
            prefix = tuple(remaining)
            allowed = sorted({p[len(prefix)] for _, p in choices
                              if len(prefix) < len(p) and p[:len(prefix)] == prefix})
            if not allowed:
                raise ValueError("Generated prefix violates ranking grammar")
            return allowed, selected
        prefix = tuple(remaining)
        if len(prefix) > len(self.closing) or self.closing[:len(prefix)] != prefix:
            raise ValueError("Generated closing violates ranking grammar")
        if len(prefix) == len(self.closing):
            return [self.eos_token_id], selected
        return [self.closing[len(prefix)]], selected

    def prefix_allowed_tokens_fn(self, prompt_length):
        if not isinstance(prompt_length, int) or prompt_length < 0:
            raise ValueError("prompt_length must be a nonnegative integer")

        def callback(batch_id, input_ids):
            del batch_id
            ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
            if len(ids) < prompt_length:
                raise ValueError("Input shorter than recorded prompt")
            return self._walk(ids[prompt_length:])[0]
        return callback

    def validate(self, output_token_ids):
        """Replay saved tokens and return aliases only for exact completion."""
        ids = list(output_token_ids)
        if not ids or ids[-1] != self.eos_token_id:
            raise ValueError("Ranking must terminate with the configured EOS")
        if len(ids) > self.max_new_tokens or self.eos_token_id in ids[:-1]:
            raise ValueError("Ranking has extra tokens or premature EOS")
        for i, token in enumerate(ids):
            if token not in self._walk(ids[:i])[0]:
                raise ValueError("Illegal saved token at its generation step")
        _, selected = self._walk(ids)
        if len(selected) != self.length:
            raise ValueError("Ranking did not complete the requested length")
        return selected

    def metadata(self, prompt_length=None):
        result = {"version": self.version, "aliases": list(self.aliases),
                  "length": self.length, "eos_token_id": self.eos_token_id,
                  "max_new_tokens": self.max_new_tokens}
        if prompt_length is not None:
            result["prompt_length"] = prompt_length
        return result
