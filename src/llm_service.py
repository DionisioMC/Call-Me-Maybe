from pydantic import BaseModel, PrivateAttr
from llm_sdk import Small_LLM_Model


class LLMService(BaseModel):
    """Thin, typed wrapper around the bundled local model SDK.

    Exposes tokenization, detokenization, next-token logits and the
    vocabulary path through plain Python types, so the rest of the code
    does not depend on the SDK's tensor types.
    """

    _llm: Small_LLM_Model = PrivateAttr(default_factory=Small_LLM_Model)

    def encode(self, text: str) -> list[int]:
        """Encode text into a flat list of token IDs.

        Args:
            text: Text to tokenize.

        Returns:
            The token IDs of ``text`` as a flat list of integers.
        """
        token_list: list[int] = self._llm.encode(text).squeeze(0).tolist()
        return token_list

    def decode(self, token_ids: list[int]) -> str:
        """Decode a list of token IDs back into text.

        Args:
            token_ids: Token IDs to convert, as produced by ``encode``.

        Returns:
            The text represented by ``token_ids``.
        """
        decoded_txt: str = self._llm.decode(token_ids)
        return decoded_txt

    def get_logits(self, input_ids: list[int]) -> list[float]:
        """Return next-token logits for the given input token IDs.

        Args:
            input_ids: Token IDs of the sequence generated so far.

        Returns:
            One raw (unnormalized) score per vocabulary entry for the token
            that would follow ``input_ids``.
        """
        logit_list: list[float] = self._llm.get_logits_from_input_ids(
            input_ids)
        return logit_list

    def get_vocab_path(self) -> str:
        """Return the filesystem path of the model vocabulary file.

        Returns:
            The path to the vocabulary file used by the model, as a string.
        """
        path: str = self._llm.get_path_to_vocab_file()
        return path
