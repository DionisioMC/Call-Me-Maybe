import heapq
import re
from math import isfinite
from typing import Any
from pydantic import BaseModel, ConfigDict
from .llm_service import LLMService
from .models import FunctionDef
from .sequence_selector import select_sequence
from .token_manager import TokenManager


_INTEGER_PREFIX = re.compile(r"-?(?:0|[1-9][0-9]*)?")
_INTEGER_COMPLETE = re.compile(r"-?(?:0|[1-9][0-9]*)")
_FLOAT_PREFIX = re.compile(
    r"-?(?:(?:0|[1-9][0-9]*)"
    r"(?:\.[0-9]*)?"
    r"(?:[eE][+-]?[0-9]*)?)?")
_FLOAT_COMPLETE = re.compile(
    r"-?(?:0|[1-9][0-9]*)"
    r"(?:\.[0-9]+)?"
    r"(?:[eE][+-]?[0-9]+)?")
_NUMBER_MAX_TOKENS = 32
_STRING_MAX_TOKENS = 64
_STRING_TOP_K = 256
_TRAILING_SEPARATORS = ",} \t\r\n"


class JsonStringState(BaseModel):
    """Decoding state carried across JSON string tokens.

    Attributes:
        escaping: Whether the previous character was a backslash, so the
            next character completes an escape sequence.
        unicode_remaining: Number of hex digits still expected for a
            ``\\u`` escape. Not used by ``consume_string_token``.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    escaping: bool = False
    unicode_remaining: int = 0


class JsonStringTokenResult(BaseModel):
    """Outcome of consuming one token as JSON string content.

    Attributes:
        state: Decoding state to use for the next token.
        content: Decoded string content produced by this token.
        closed: Whether the token contained the closing quote.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    state: JsonStringState
    content: str
    closed: bool


def consume_string_token(text: str, state: JsonStringState
                         ) -> JsonStringTokenResult | None:
    """Consume a token as literal content of a JSON string.

    The decoder owns JSON syntax. The model only has to produce the raw
    argument text, so only ``\\"`` and ``\\\\`` are treated as escapes:
    those are needed to embed a quote or a backslash in a value. Every
    other backslash sequence is kept verbatim, because regexes commonly
    contain sequences such as ``\\b``, ``\\d`` or ``\\w`` that must not be
    interpreted as JSON escapes.

    Args:
        text: Decoded text of the candidate token.
        state: Decoding state left by the previous token.

    Returns:
        A ``JsonStringTokenResult`` with the updated state, the content
        contributed by this token and whether the string was closed, or
        ``None`` if the token cannot be part of the string. That happens
        for a control character, or for a closing quote followed by
        anything other than allowed separators. Text after the closing
        quote is not included in the content.
    """
    escaping = state.escaping
    parts: list[str] = []
    for index, char in enumerate(text):
        if escaping:
            if char in ('"', "\\"):
                parts.append(char)
            else:
                parts.append("\\")
                parts.append(char)
            escaping = False
            continue
        if char == "\\":
            escaping = True
            continue
        if char == '"':
            trailing = text[index + 1:]
            if any(c not in _TRAILING_SEPARATORS for c in trailing):
                return None
            return JsonStringTokenResult(
                state=JsonStringState(),
                content="".join(parts),
                closed=True,
            )
        if ord(char) < 0x20:
            return None
        parts.append(char)
    return JsonStringTokenResult(
        state=JsonStringState(escaping=escaping),
        content="".join(parts),
        closed=False)


def _is_regex_parameter(parameter_name: str) -> bool:
    """Return whether a parameter name denotes a regular expression.

    Args:
        parameter_name: Name of the function parameter.

    Returns:
        ``True`` if the lowercased name contains ``regex`` or ``pattern``,
        or equals ``re``; otherwise ``False``.
    """
    name = parameter_name.lower()
    return "regex" in name or "pattern" in name or name == "re"


def _strip_wrapping_group(pattern: str) -> str:
    """Drop a plain group that wraps the whole regex.

    ``(\\b[0-9]+)`` and ``\\b[0-9]+`` match exactly the same text, but the
    model often adds the redundant outer group. Lookarounds and named
    groups are left alone because removing them would change the meaning.

    Args:
        pattern: Regular expression text.

    Returns:
        ``pattern`` without its outer parentheses if one plain group
        encloses the whole expression; otherwise ``pattern`` unchanged.
    """
    if len(pattern) < 2 or pattern[0] != "(" or pattern[-1] != ")":
        return pattern
    if pattern[1] == "?":
        return pattern
    depth = 0
    escaped = False
    in_class = False
    for index, char in enumerate(pattern):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if in_class:
            if char == "]":
                in_class = False
            continue
        if char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and index != len(pattern) - 1:
                return pattern
    if depth != 0:
        return pattern
    return pattern[1:-1]


def normalize_string_value(value: str, parameter_name: str) -> str:
    """Remove decoding artifacts from a generated string argument.

    Surrounding whitespace is stripped unless that would leave the value
    empty. For regex parameters, a redundant wrapping group is also removed.

    Args:
        value: Raw string generated by the model.
        parameter_name: Name of the parameter, used to detect regexes.

    Returns:
        The normalized string value.
    """
    stripped = value.strip()
    if stripped:
        value = stripped
    if _is_regex_parameter(parameter_name):
        value = _strip_wrapping_group(value)
    return value


class ParameterGenerator(BaseModel):
    """Generate function parameters under type-specific token constraints.

    Attributes:
        token_manager: Provides the precomputed token sets and the token
            text cache used during generation.
    """

    token_manager: TokenManager

    def generate_parameters(
        self, llm_service: LLMService, prompt: str,
            function: FunctionDef, prompt_output: str) -> dict[str, object]:
        """Generate every parameter of ``function`` in declaration order.

        Numbers, booleans and strings use dedicated constrained decoders;
        any other type falls back to ``generate_unknown``. ``prompt_output``
        is extended locally after each parameter so later ones see earlier
        values as context.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Base instruction describing the available functions.
            function: Function whose arguments must be produced.
            prompt_output: Text generated so far, used as decoding context.

        Returns:
            A mapping from parameter name to its generated value.

        Raises:
            ValueError: Propagated from ``generate_number``.
            RuntimeError: Propagated from the per-type generators when no
                valid token is available or the length limit is reached.
        """
        params: dict[str, Any] = {}
        parameter_items = list(function.parameters.items())
        for index, (name, definition) in enumerate(parameter_items):
            value: Any
            is_last = index == len(parameter_items) - 1
            prompt_output += f'"{name}": '
            allowed_terminators: set[str] = {"}"} if is_last else {","}
            if definition.type in ("number", "integer", "float"):
                value = self.generate_number(
                    llm_service, prompt, definition.type,
                    allowed_terminators, prompt_output)
                prompt_output += (f"{value}" if is_last else f"{value}, ")
            elif definition.type == "boolean":
                value = self.generate_boolean(
                    llm_service, prompt, prompt_output)
                prompt_output += (f"{value}" if is_last else f"{value}, ")
            elif definition.type == "string":
                prompt_output += '"'
                value = self.generate_string(
                    llm_service, prompt, prompt_output, name)
                prompt_output += (f"{value}\"" if is_last else f"{value}\", ")
            else:
                prompt_output += '"'
                value = self.generate_unknown(
                    llm_service, prompt, prompt_output, is_last)
                prompt_output += (f"{value}\"" if is_last else f"{value}\", ")
            params[name] = value
        return params

    @staticmethod
    def is_valid_number_prefix(text: str, number_type: str) -> bool:
        """Return whether ``text`` can be extended into a valid number.

        Args:
            text: Candidate number text. Surrounding whitespace is ignored.
            number_type: ``"integer"`` for integer rules; any other value
                uses the float rules.

        Returns:
            ``True`` if ``text`` is a valid prefix of a number of that
            type, otherwise ``False``.
        """
        text = text.strip()
        pattern = (
            _INTEGER_PREFIX if number_type == "integer" else _FLOAT_PREFIX)
        return pattern.fullmatch(text) is not None

    @staticmethod
    def is_complete_number(text: str, number_type: str) -> bool:
        """Return whether ``text`` is a complete, valid number of its type.

        Args:
            text: Candidate number text. Surrounding whitespace is ignored.
            number_type: ``"integer"`` for integer rules; any other value
                uses the float rules.

        Returns:
            ``True`` if ``text`` is a complete number of that type,
            otherwise ``False``.
        """
        text = text.strip()
        pattern = (
            _INTEGER_COMPLETE if number_type == "integer" else _FLOAT_COMPLETE)
        return pattern.fullmatch(text) is not None

    def _get_token_text(self, llm_service: LLMService, token_id: int) -> str:
        """Return the decoded text for a token, caching the result.

        The cache is the ``token_text`` mapping of the token manager, so
        every decoded token is stored there for later calls.

        Args:
            llm_service: Service used to decode a token on a cache miss.
            token_id: ID of the token to look up.

        Returns:
            The text of the token.
        """
        token_text = self.token_manager.token_text
        text = token_text.get(token_id)
        if text is None:
            text = llm_service.decode([token_id])
            token_text[token_id] = text
        return text

    @staticmethod
    def _top_token_ids(logits: list[float], token_ids: list[int], limit: int
                       ) -> list[int]:
        """Return up to ``limit`` token IDs with the highest logits.

        Args:
            logits: Logits indexed by token ID.
            token_ids: Candidate token IDs to rank.
            limit: Maximum number of IDs to return.

        Returns:
            At most ``limit`` IDs from ``token_ids``, ordered from the
            highest logit to the lowest.
        """
        count = min(limit, len(token_ids))
        return heapq.nlargest(count, token_ids, key=lambda id: logits[id])

    def generate_number(
        self, llm_service: LLMService, prompt: str,
        number_type: str, allowed_terminators: set[str], prompt_output: str
    ) -> int | float:
        """Generate a numeric parameter with constrained token selection.

        Only tokens that keep a valid numeric prefix are allowed; a separator
        token is accepted only once the accumulated text is a complete number.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Base instruction describing the available functions.
            number_type: One of ``number``, ``integer`` or ``float``.
            allowed_terminators: Separators that may end the value, ``{","}``
                or ``{"}"}``.
            prompt_output: Text generated so far, used as decoding context.

        Returns:
            An ``int`` if ``number_type`` is ``integer``; otherwise a
            finite ``float``.

        Raises:
            ValueError: If the type or terminators are invalid, or if a
                non-finite value is produced.
            RuntimeError: If no valid token is available or the maximum
                generation length is reached.
        """
        if number_type not in ("number", "integer", "float"):
            raise ValueError(f"Unsupported number type: {number_type}")
        if (not allowed_terminators or not allowed_terminators.intersection({
                ",", "}"})):
            raise ValueError("Invalid number terminators.")
        (valid_tokens, valid_tokens_last,
            minus_tokens, point_tokens) = self.token_manager.valid_tokens_num
        candidate_ids = (set(valid_tokens) | set(valid_tokens_last)
                         | set(minus_tokens))
        token_text = {token_id: self._get_token_text(llm_service, token_id)
                      for token_id in candidate_ids}
        prompt_tokens = llm_service.encode(prompt + prompt_output)
        generated_ids: list[int] = []
        generated_text: str = ""
        for _ in range(_NUMBER_MAX_TOKENS):
            continuation_ids: list[int] = []
            terminating_ids: set[int] = set()
            for token_id in candidate_ids:
                text = token_text[token_id]
                terminator: str | None = next(
                    (ending for ending in allowed_terminators
                     if text.endswith(ending)), None)
                number_piece = text[:-1] if terminator else text
                candidate = generated_text + number_piece
                if terminator:
                    if self.is_complete_number(candidate, number_type):
                        terminating_ids.add(token_id)
                elif self.is_valid_number_prefix(candidate, number_type):
                    if (number_type == "integer" and token_id in point_tokens):
                        continue
                    continuation_ids.append(token_id)
            allowed_ids: set[int] = set(continuation_ids) | terminating_ids
            if not allowed_ids:
                raise RuntimeError("No valid numeric tokens available.")
            logits = llm_service.get_logits(prompt_tokens + generated_ids)
            next_token = max(allowed_ids, key=lambda id: logits[id])
            if next_token in terminating_ids:
                if number_type == "integer":
                    return int(generated_text)
                result = float(generated_text)
                if not isfinite(result):
                    raise ValueError(
                        f"Invalid generated number: {generated_text}")
                return result
            generated_ids.append(next_token)
            generated_text += token_text[next_token]
        raise RuntimeError(
            f"Maximum generation length reached: {generated_text}")

    def generate_boolean(
        self, llm_service: LLMService,
            prompt: str, prompt_output: str) -> bool:
        """Select a boolean by comparing the ``true`` and ``false`` tokens.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Base instruction describing the available functions.
            prompt_output: Text generated so far, used as decoding context.

        Returns:
            The selected boolean value.

        Raises:
            RuntimeError: If the boolean token sequences are unavailable,
                or if ``select_sequence`` cannot resolve a value.
        """
        true_tokens, false_tokens = self.token_manager.valid_tokens_bool
        if not true_tokens or not false_tokens:
            raise RuntimeError("Boolean tokens are unavailable.")
        candidates: dict[bool, list[int]] = {True: true_tokens,
                                             False: false_tokens}
        return select_sequence(
            llm_service, llm_service.encode(prompt + prompt_output),
            candidates)

    def generate_string(
        self, llm_service: LLMService,
            prompt: str, prompt_output: str, parameter_name: str) -> str:
        """Generate a string parameter as raw JSON string content.

        Tokens are consumed until an unescaped closing quote is produced, then
        decoding artifacts are stripped. Only escaped quotes and backslashes
        are treated as escapes so that regex backslashes survive intact.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Base instruction describing the available functions.
            prompt_output: Text generated so far, used as decoding context.
            parameter_name: Name of the parameter, used for normalization.

        Returns:
            The normalized string value.

        Raises:
            RuntimeError: If no valid token is available or the maximum
                generation length is reached.
        """
        valid_tokens: list[int] = self.token_manager.valid_tokens_str
        if not valid_tokens:
            raise RuntimeError("String tokens are unavailable.")
        state = JsonStringState()
        raw_parts: list[str] = []
        generated_ids: list[int] = []
        prompt_tokens = llm_service.encode(prompt + prompt_output)
        for _ in range(_STRING_MAX_TOKENS):
            logits = llm_service.get_logits(prompt_tokens + generated_ids)
            selected_id: int | None = None
            selected_result: JsonStringTokenResult | None = None
            for token_id in self._top_token_ids(
                    logits, valid_tokens, _STRING_TOP_K):
                text = self._get_token_text(llm_service, token_id)
                if not text:
                    continue
                result = consume_string_token(text, state)
                if result is not None:
                    selected_id = token_id
                    selected_result = result
                    break
            if selected_id is None:
                best_logit: float | None = None
                for token_id in valid_tokens:
                    text = self._get_token_text(llm_service, token_id)
                    if not text:
                        continue
                    result = consume_string_token(text, state)
                    if result is None:
                        continue
                    token_logit = logits[token_id]
                    if best_logit is None or token_logit > best_logit:
                        best_logit = token_logit
                        selected_id = token_id
                        selected_result = result
            if selected_id is None or selected_result is None:
                raise RuntimeError("No valid string tokens available.")
            if selected_result.closed:
                raw = "".join(raw_parts) + selected_result.content
                return normalize_string_value(raw, parameter_name)
            generated_ids.append(selected_id)
            raw_parts.append(selected_result.content)
            state = selected_result.state
        raise RuntimeError("Maximum string generation length reached.")

    def generate_unknown(
        self, llm_service: LLMService, prompt: str,
            prompt_output: str, is_last: bool) -> str:
        """Generate a value for a parameter type without a decoder.

        This keeps the original string-style fallback: the highest-logit
        string token is selected at every step, closing smart quotes are
        normalised to a plain quote, and generation stops at the closing
        quote, optionally followed by the expected separator. The caller adds
        the surrounding quotes and the separator, as it does for the other
        parameter types.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Base instruction describing the available functions.
            prompt_output: Text generated so far, used as decoding context.
            is_last: Whether this is the last parameter, which selects the
                token set and separator (``"}`` instead of ``",``).

        Returns:
            The generated text, without the closing quote or separator.

        Raises:
            RuntimeError: If no string tokens are available.
        """
        valid_tokens, valid_tokens_last = (
            self.token_manager.valid_tokens_unknown)
        allowed_tokens = valid_tokens_last if is_last else valid_tokens
        if not allowed_tokens:
            raise RuntimeError("String tokens are unavailable.")
        quotation_marks = {"“": "”", "„": "“", "«": "»", "❝": "❞",
                           "「": "」", "『": "』", "〝": "〞"}
        parameter_output = ""
        generated_ids: list[int] = []
        prompt_tokens = llm_service.encode(prompt + prompt_output)
        for _ in range(_STRING_MAX_TOKENS):
            logits = llm_service.get_logits(prompt_tokens + generated_ids)
            token_id = max(allowed_tokens, key=lambda id: logits[id])
            token_text = self._get_token_text(llm_service, token_id)
            for left_quote, right_quote in quotation_marks.items():
                if right_quote in token_text:
                    if left_quote not in parameter_output:
                        token_text = '"'
            generated_ids.append(token_id)
            if not is_last and token_text.endswith('",'):
                parameter_output += token_text[:-2]
                break
            if is_last and token_text.endswith('"}'):
                parameter_output += token_text[:-2]
                break
            if token_text.endswith('"'):
                parameter_output += token_text[:-1]
                break
            parameter_output += token_text
        return parameter_output
