from typing import Hashable, TypeVar
from .llm_service import LLMService


T = TypeVar("T", bound=Hashable)


def select_sequence(
    llm_service: LLMService, prompt_tokens: list[int],
    candidates: dict[T, list[int]], *, end_token_id: int | None = None,
) -> T:
    """Select one candidate sequence under token-level constraints.

    At each position only the next tokens of still-matching candidates are
    allowed, plus an optional end token once a candidate is complete. The
    highest-logit allowed token is chosen greedily.

    Without ``end_token_id``, the sole complete candidate is returned as
    soon as it is reached, so no candidate may be a prefix of another. With
    ``end_token_id``, a complete candidate is returned only when the model
    picks the end token, which is not included in any sequence.

    Args:
        llm_service: Service used for logits.
        prompt_tokens: Encoded context preceding the sequence. It is not
            modified.
        candidates: Mapping from candidate keys (any hashable type) to
            their non-empty token sequences.
        end_token_id: Optional token that terminates a complete candidate.
            Needed to choose between candidates when one is a prefix of
            another; without it, that situation raises an error.

    Returns:
        The key of the selected candidate sequence.

    Raises:
        RuntimeError: In any of these cases:

            * ``candidates`` is empty or contains an empty sequence.
            * Several candidates are complete at the same time, or the
              selected one cannot be identified uniquely.
            * A candidate is a prefix of another and ``end_token_id`` is
              ``None``.
            * No token is allowed at some position, or no candidate
              matches the generated tokens.
            * The maximum candidate length is exceeded.
    """
    if not candidates:
        raise RuntimeError("No candidate sequences available.")
    if any(not tokens for tokens in candidates.values()):
        raise RuntimeError("Candidate sequences must not be empty.")
    active: dict[T, list[int]] = dict(candidates)
    generated: list[int] = []
    max_length = max(len(tokens) for tokens in candidates.values())
    for position in range(max_length + 1):
        complete = {
            key: tokens
            for key, tokens in active.items() if len(tokens) == position}
        if end_token_id is None and complete:
            if len(complete) != 1:
                raise RuntimeError("Multiple complete candidate sequences.")
            key = next(iter(complete))
            if any(len(tokens) > position for tokens in active.values()):
                raise RuntimeError(
                    "A candidate sequence is a prefix of another, "
                    "an end token is required.")
            return key
        allowed_ids: set[int] = {
            tokens[position]
            for tokens in active.values() if len(tokens) > position}
        if end_token_id is not None and complete:
            allowed_ids.add(end_token_id)
        if not allowed_ids:
            raise RuntimeError(
                "No valid tokens available for sequence selection.")
        logits = llm_service.get_logits(prompt_tokens + generated)
        next_token = max(allowed_ids, key=lambda token_id: logits[token_id])
        if (end_token_id is not None and next_token == end_token_id
                and complete):
            matches = [key for key, tokens in complete.items()
                       if tokens == generated]
            if len(matches) != 1:
                raise RuntimeError("Could not identify the selected sequence.")
            return matches[0]
        generated.append(next_token)
        active = {key: tokens for key, tokens in active.items()
                  if tokens[:len(generated)] == generated}
        if not active:
            raise RuntimeError(
                "No candidate sequences match the generated tokens.")
    raise RuntimeError("Sequence selection exceeded the maximum token length.")
