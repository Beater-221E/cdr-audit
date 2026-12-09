"""Declared, fail-closed state/control guards for the pinned upstream tools.

No vendor source, recommendation scores, model weights, or ranking algorithm is
changed. Compose the buffer factory with the existing catalog-ID adapter. These
guards do not fix every upstream input/algorithm limitation.
"""
import ast
import json
import math
from numbers import Integral, Real


class ToolSafetyError(ValueError):
    """A tool precondition failed; execution must stop before mapping results."""


def native_tool_failure_reason(tool, output):
    """Recognize complete pinned failure sentences, never general error words."""
    if not isinstance(output, str):
        return None
    if output.strip() in {"Storing games failed, please retry.", "can not seach related information."}:
        return output.strip()
    name = getattr(tool, "name", None)
    if not isinstance(name, str):
        return None
    failures = {
        name + ": Input format error.",
        name + ": some thing went wrong in execution, the tool is broken for current input.",
        name + ": something went wrong in execution, the tool is broken for current input. The candidates are not modified.",
    }
    return next((line.strip() for line in output.splitlines() if line.strip() in failures), None)


class FailureCheckedTool:
    """Turn an exact upstream failure return into a stop-execution exception."""
    def __init__(self, tool):
        self.wrapped_tool = tool

    def __getattr__(self, name):
        return getattr(self.wrapped_tool, name)

    def run(self, inputs):
        output = self.wrapped_tool.run(inputs)
        failure = native_tool_failure_reason(self.wrapped_tool, output)
        if failure is not None:
            raise ToolSafetyError(failure)
        return output


def _finite_scores(values, count):
    if values is None:
        return None
    try:
        values = list(values)
    except TypeError:
        return None
    if len(values) != count:
        return None
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not math.isfinite(float(value)) for value in values):
        return None
    return values


def similarity_status(buffer):
    """Check a score vector's explicit ID binding, not merely its length."""
    ids = list(buffer.get())
    bound_ids = getattr(buffer, "_similarity_item_ids", None)
    scores = _finite_scores(buffer.similarity, len(ids))
    if not ids:
        return False, "empty candidate set"
    if len(set(ids)) != len(ids):
        return False, "duplicate candidate IDs"
    if scores is None:
        return False, "missing, non-finite, or incorrectly sized similarity scores"
    if bound_ids != ids:
        return False, "similarity scores are not bound to the current candidate IDs"
    return True, "scores explicitly aligned to current candidate IDs"


def make_safe_candidate_buffer_class(base_class):
    """Preserve scores through ID subsets/reorders; invalidate unknown scores."""
    class SafeCandidateBuffer(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._similarity_item_ids = None
            self.similarity_invalidation_reason = "no similarity has been computed"

        def _invalidate_similarity(self, reason):
            self.similarity = None
            self._similarity_item_ids = None
            self.similarity_invalidation_reason = reason

        def save_similarity(self, values):
            # Match upstream num_limit behavior before checking the binding.
            try:
                values = list(values)
                if self.num_limit is not None:
                    values = values[:self.num_limit]
            except TypeError as exc:
                self._invalidate_similarity("similarity is not a sequence")
                raise ToolSafetyError(self.similarity_invalidation_reason) from exc
            ids = list(self.get())
            scores = _finite_scores(values, len(ids))
            if len(set(ids)) != len(ids) or scores is None:
                self._invalidate_similarity("cannot bind malformed similarity scores to candidate IDs")
                raise ToolSafetyError(self.similarity_invalidation_reason)
            super().save_similarity(scores)
            self._similarity_item_ids = ids
            self.similarity_invalidation_reason = None

        def update(self, tool, candidates):
            old_ids = list(self.get())
            aligned, _ = similarity_status(self)
            old_scores = list(self.similarity) if aligned else None
            super().update(tool, candidates)
            new_ids = list(self.get())
            if old_scores is None:
                self._invalidate_similarity("candidate update without valid prior similarity")
                return
            by_id = dict(zip(old_ids, old_scores))
            if len(set(new_ids)) != len(new_ids) or any(item not in by_id for item in new_ids):
                self._invalidate_similarity("candidate update introduced duplicate or unscored IDs")
                return
            self.similarity = [by_id[item] for item in new_ids]
            self._similarity_item_ids = new_ids
            self.similarity_invalidation_reason = None

        def init_candidates(self, inputs):
            # Upstream Store assigns memory directly, bypassing update().
            self._invalidate_similarity("explicit candidate initialization")
            result = super().init_candidates(inputs)
            failure = native_tool_failure_reason(self, result)
            if failure is not None:
                raise ToolSafetyError(failure)
            before = list(self.get())
            self.memory = list(dict.fromkeys(before))
            if hasattr(self, "init_memory"):
                self.init_memory = list(dict.fromkeys(self.init_memory))
            if len(self.memory) != len(before):
                result += " After stable ID deduplication: {} unique candidates remain.".format(len(self.memory))
            return result

        def clear(self):
            super().clear()
            self._invalidate_similarity("buffer cleared")

        def replan(self, inputs):
            result = super().replan(inputs)
            self._invalidate_similarity("replan cleared candidates")
            return result

    SafeCandidateBuffer.__name__ = "SafeCandidateBuffer"
    return SafeCandidateBuffer


def make_similarity_guarded_ranker_class(base_class):
    """Inference mode and strict candidate domain; retain native scoring/sampling."""
    class SimilarityGuardedRanker(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            model = getattr(self, "model", None)
            self.native_model_training_before_eval = getattr(model, "training", None)
            if model is not None:
                model.eval()

        def run(self, inputs):
            try:
                payload = json.loads(inputs)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and payload.get("schema") == "similarity":
                valid, reason = similarity_status(self.buffer)
                if not valid:
                    message = "Similarity ranking refused: " + reason
                    self.buffer.track(self.name, inputs, message)
                    # Pinned ToolBox.run catches this and returns immediately;
                    # a normal error string would otherwise allow a later Map.
                    raise ToolSafetyError(message)
            if isinstance(payload, dict):
                excluded = set()
                for key in ("prefer", "unwanted"):
                    titles = payload.get(key, [])
                    if not isinstance(titles, list):
                        raise ToolSafetyError(key + " must be a list of item titles")
                    if titles:
                        matched = self.item_corups.fuzzy_match(titles, "title")
                        ids = self.item_corups.convert_title_2_info(matched, col_names="id")["id"]
                        if isinstance(ids, Integral):
                            ids = [ids]
                        excluded.update(ids)
                current = list(self.buffer.get())
                eligible = [item for item in current if item not in excluded]
                if len(eligible) != len(current):
                    self.buffer.push(self.name + " eligible candidate restriction", eligible)
                if not eligible:
                    message = self.name + ": No eligible candidates remain; ranking stopped."
                    self.buffer.track(self.name, inputs, message)
                    return message
            result = super().run(inputs)
            failure = native_tool_failure_reason(self, result)
            if failure is not None:
                raise ToolSafetyError(failure)
            return result

    SimilarityGuardedRanker.__name__ = "SimilarityGuardedRanker"
    return SimilarityGuardedRanker


def validate_tool_plan(inputs, tool_names):
    """Validate native parse forms before its list-to-dict conversion loses calls."""
    try:
        plan = json.loads(inputs)
    except (ValueError, TypeError):
        try:
            plan = ast.literal_eval(inputs)
        except (ValueError, SyntaxError, TypeError) as exc:
            raise ToolSafetyError("tool plan cannot be parsed") from exc
    if not isinstance(plan, list) or not plan:
        raise ToolSafetyError("tool plan must be a non-empty list")
    resolved = []
    for step in plan:
        if not isinstance(step, dict) or not isinstance(step.get("tool_name"), str) or "input" not in step:
            raise ToolSafetyError("each step needs a tool_name string and input")
        # Match the pinned executor's substring lookup, but reject ambiguity.
        matches = [name for name in tool_names if name in step["tool_name"]]
        if len(matches) != 1:
            raise ToolSafetyError("unknown or ambiguous tool name: " + step["tool_name"])
        resolved.append(matches[0])
    if len(resolved) != len(set(resolved)):
        raise ToolSafetyError("repeated tool calls are unsupported by the native executor")
    map_positions = [index for index, name in enumerate(resolved) if "map" in name.lower()]
    if len(map_positions) > 1 or (map_positions and map_positions[0] != len(resolved) - 1):
        raise ToolSafetyError("Map must occur at most once and only as the final step")
    return plan


def make_safe_toolbox_class(base_class):
    """Reject unsafe plans; leave execution and upstream stop-on-error intact."""
    class SafeToolBox(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tools = {name: FailureCheckedTool(tool) for name, tool in self.tools.items()}

        def run(self, inputs, user_profile=None):
            try:
                validate_tool_plan(inputs, self.tools.keys())
            except ToolSafetyError as exc:
                self.failed_times += 1
                return False, "Tool plan refused: " + str(exc)
            return super().run(inputs, user_profile=user_profile)

    SafeToolBox.__name__ = "SafeToolBox"
    return SafeToolBox
