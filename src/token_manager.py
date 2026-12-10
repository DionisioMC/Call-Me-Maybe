import json
from math import isfinite
from pathlib import Path
from pydantic import BaseModel, PrivateAttr
from .llm_service import LLMService


class TokenManager(BaseModel):
    """Precompute and cache vocabulary token subsets for constrained decoding.

    The model vocabulary is scanned once so that numeric, boolean, string, and
    unknown-type token sets can be reused across prompts.

    Attributes:
        id_content_vocab: Mapping from token ID to its raw vocabulary string.
        token_text: Cache mapping token ID to decoded text. It starts with
            the numeric tokens and is extended on demand by other modules.
        valid_tokens_num: Numeric token sets, as returned by
            ``get_valid_tokens_num``.
        valid_tokens_bool: Token sequences of ``true`` and ``false``, as
            returned by ``get_valid_tokens_bool``.
        valid_tokens_str: IDs of tokens usable inside a JSON string.
        valid_tokens_unknown: Token sets for the unknown-type fallback, as
            returned by ``get_valid_tokens_unknown``.
    """

    id_content_vocab: dict[int, str]
    token_text: dict[int, str]
    valid_tokens_num: tuple[list[int], list[int], list[int], list[int]]
    valid_tokens_bool: tuple[list[int], list[int]]
    valid_tokens_str: list[int]
    valid_tokens_unknown: tuple[list[int], list[int]]
    _id_content_vocab: dict[int, str] = PrivateAttr()

    @classmethod
    def from_model(cls, llm: LLMService) -> "TokenManager":
        """Load the vocabulary and build all token subsets for a model.

        The vocabulary file is read once and scanned to build every token
        set. The decoded-text cache is pre-filled for the numeric tokens.

        Args:
            llm: Service exposing the vocabulary path and tokenizer.

        Returns:
            A fully initialized token manager.

        Raises:
            FileNotFoundError: If the vocabulary file cannot be found.
            json.JSONDecodeError: If the vocabulary file is not valid JSON.
        """
        vocab_path = Path(llm.get_vocab_path())
        try:
            with vocab_path.open("r") as file:
                vocabulary: dict[str, int] = json.load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")
        cls._id_content_vocab = {
            token_id: token
            for token, token_id in vocabulary.items()}
        valid_tokens_num = cls.get_valid_tokens_num(
            cls._id_content_vocab)
        valid_tokens_bool = cls.get_valid_tokens_bool(llm)
        valid_tokens_str = cls.get_valid_tokens_str(
            cls._id_content_vocab)
        valid_tokens_unknown = cls.get_valid_tokens_unknown(
            cls._id_content_vocab)
        numeric_ids = (set(valid_tokens_num[0]) | set(valid_tokens_num[1])
                       | set(valid_tokens_num[2]) | set(valid_tokens_num[3]))
        token_text = {token_id: llm.decode([token_id])
                      for token_id in numeric_ids}
        return cls(
            id_content_vocab=cls._id_content_vocab,
            token_text=token_text,
            valid_tokens_num=valid_tokens_num,
            valid_tokens_bool=valid_tokens_bool,
            valid_tokens_str=valid_tokens_str,
            valid_tokens_unknown=valid_tokens_unknown)

    @staticmethod
    def get_valid_tokens_num(vocabulary: dict[int, str]
                             ) -> tuple[list[int], list[int], list[int],
                                        list[int]]:
        """Classify vocabulary tokens useful for numeric generation.

        Tokens are grouped by whether they carry valid numeric content and by
        any trailing comma, closing brace, leading minus sign, or decimal
        point they contain.

        Args:
            vocabulary: Mapping from token ID to raw vocabulary string.

        Returns:
            A tuple ``(valid_tokens, valid_tokens_last, minus_tokens,
            point_tokens)``:

            * ``valid_tokens``: non-negative numeric tokens, plus tokens
              that end with a comma after optional numeric content.
            * ``valid_tokens_last``: non-negative numeric tokens, plus
              tokens that end with a closing brace after optional numeric
              content.
            * ``minus_tokens``: tokens that start a negative number, such
              as ``-`` or ``-5``.
            * ``point_tokens``: tokens that contain a decimal point.
        """
        valid_minus_token: list[int] = []
        valid_tokens: list[int] = []
        valid_tokens_last: list[int] = []
        point_tokens: list[int] = []
        for id, token in vocabulary.items():
            flag_minus = False
            flag_middle = False
            flag_last = False
            try:
                check_token = float(token)
                if not isfinite(check_token):
                    raise
                if token.count(".") == 1:
                    point_tokens.append(id)
                if check_token < 0:
                    valid_minus_token.append(id)
                else:
                    valid_tokens.append(id)
                    valid_tokens_last.append(id)
            except Exception:
                if "-" in token and token.count("-") == 1 and token[0] == "-":
                    if token == "-":
                        valid_minus_token.append(id)
                        continue
                    token = token[1:]
                    flag_minus = True
                if "," in token and token.count(",") == 1 and token[-1] == ",":
                    if token == "," and not flag_minus:
                        valid_tokens.append(id)
                        continue
                    token = token[:-1]
                    flag_middle = True
                elif ("}" in token and token.count("}") == 1 and
                        token[-1] == "}"):
                    if token == "}" and not flag_minus:
                        valid_tokens_last.append(id)
                        continue
                    token = token[:-1]
                    flag_last = True
                if token.count(".") == 1:
                    if (token == "." and not flag_minus and
                            not flag_middle and not flag_last):
                        valid_tokens.append(id)
                        valid_tokens_last.append(id)
                        point_tokens.append(id)
                        continue
                    token_split = token.split(".")
                    try:
                        check_token = float(token_split[0])
                        if not isfinite(check_token):
                            raise
                        check_token = float(token_split[1])
                        if not isfinite(check_token):
                            raise
                        if flag_minus:
                            valid_minus_token.append(id)
                        valid_tokens.append(id)
                        valid_tokens_last.append(id)
                        point_tokens.append(id)
                        continue
                    except Exception:
                        pass
                try:
                    check_token = float(token)
                    if not isfinite(check_token):
                        raise
                    if flag_minus:
                        valid_minus_token.append(id)
                    if flag_middle:
                        valid_tokens.append(id)
                    if flag_last:
                        valid_tokens_last.append(id)
                except Exception:
                    pass
        return (valid_tokens, valid_tokens_last,
                valid_minus_token, point_tokens)

    @staticmethod
    def get_valid_tokens_bool(llm_service: LLMService
                              ) -> tuple[list[int], list[int]]:
        """Tokenize the literals ``true`` and ``false``.

        Args:
            llm_service: Service used to encode the literals.

        Returns:
            A tuple ``(true_tokens, false_tokens)``, each the full token
            sequence of the literal. A sequence may have several tokens.
        """
        true_tokens = llm_service.encode("true")
        false_tokens = llm_service.encode("false")
        return (true_tokens, false_tokens)

    @staticmethod
    def _is_valid_string_token(token: str) -> bool:
        """Return whether a token is usable as JSON string content.

        Tokens that contain the byte-level markers for newline, tab or
        carriage return (``Ċ``, ``ĉ``, ``č``), or any control character
        below ``0x20``, are rejected.

        Args:
            token: Raw vocabulary string of the token.

        Returns:
            ``True`` if the token is safe inside a JSON string, otherwise
            ``False``.
        """
        if "Ċ" in token or "ĉ" in token or "č" in token:
            return False
        return not any(ord(char) < 0x20 for char in token)

    @staticmethod
    def get_valid_tokens_str(vocabulary: dict[int, str]) -> list[int]:
        """Return token IDs that are safe inside a JSON string.

        Args:
            vocabulary: Mapping from token ID to raw vocabulary string.

        Returns:
            The IDs of all tokens accepted by ``_is_valid_string_token``,
            in vocabulary order.
        """
        return [token_id for token_id, token in vocabulary.items()
                if TokenManager._is_valid_string_token(token)]

    @staticmethod
    def get_valid_tokens_unknown(
        vocabulary: dict[int, str]
    ) -> tuple[list[int], list[int]]:
        """Return the string token sets used by the unknown-type fallback.

        The first list is for parameters followed by another parameter: a
        token may close the string and carry the following comma. The second
        list is for the last parameter: a token may close the string and
        carry the closing brace. Tokens without a quote are valid content for
        both cases.

        Args:
            vocabulary: Mapping from token ID to raw vocabulary string.

        Returns:
            A tuple ``(valid_tokens, valid_tokens_last)`` of token IDs for
            the non-last and last parameter cases.
        """
        valid_tokens: list[int] = []
        valid_tokens_last: list[int] = []
        for token_id, token in vocabulary.items():
            if not TokenManager._is_valid_string_token(token):
                continue
            if token.count('"') == 1:
                if token.endswith('"') or token.endswith('",'):
                    valid_tokens.append(token_id)
                if token.endswith('"}'):
                    valid_tokens_last.append(token_id)
            elif token.count('"') == 0:
                valid_tokens.append(token_id)
                valid_tokens_last.append(token_id)
        return valid_tokens, valid_tokens_last
