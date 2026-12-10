import json
from typing import Any
from time import time
from pathlib import Path
from pydantic import BaseModel, PrivateAttr, ConfigDict
from .models import FunctionDef, PromptInput, FunctionCallOutput
from .llm_service import LLMService
from .token_manager import TokenManager
from .parameter_generator import ParameterGenerator
from .sequence_selector import select_sequence

_SELECTION_PREFIX = '\nFunction name: "'


def gen_prompt(function_defs: Any, prompt: str) -> str:
    """Build the instruction sent to the model for one user request.

    Serializes the function catalogue (name, description, parameters, and
    return type) together with the user prompt and the argument rules.

    Args:
        function_defs: Iterable of function definitions to advertise. Each
            item must expose ``name``, ``description``, ``parameters`` (a
            mapping of argument name to an object with ``type``) and
            ``returns`` (an object with ``type``).
        prompt: Natural-language user request.

    Returns:
        The complete prompt string for the model.
    """
    function_descriptions = []
    for function in function_defs:
        description: dict[str, Any] = {
            "name": function.name,
            "description": function.description,
            "parameters": {
                name: {"type": parameter.type}
                for name, parameter in function.parameters.items()
            },
            "returns": {
                "type": function.returns.type
            }
        }
        function_descriptions.append(description)
    functions_json: str = json.dumps(function_descriptions, indent=4)
    return (f"""
You are a function calling assistant.
Your task is to identify the function that best matches the user's request.
Available functions:
{functions_json}
User request:
{prompt}
Identify the appropriate function and extract all its required arguments.
Do not execute the function.
Do not answer the user's request directly.
Return the function name and its arguments.

Argument rules:
- Copy string arguments exactly as they appear in the user request.
- Do not add surrounding parentheses, quotes, or extra whitespace to an
  argument.
- For a `regex` argument, return a regular expression that matches the
  described text. Do not wrap the whole expression in parentheses.
- For a `replacement` argument, return exactly the replacement text requested
  by the user, without leading or trailing spaces.""")


class FunctionSelector(BaseModel):
    """Choose a function name from the catalogue using token constraints.

    Attributes:
        functions: Candidate function definitions the model may choose from.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    functions: list[FunctionDef]

    def get_function_tokens(self, llm_service: LLMService
                            ) -> dict[str, list[int]]:
        """Tokenize every candidate function name.

        Args:
            llm_service: Service used to encode the names.

        Returns:
            A mapping from each function name to its list of token IDs.
        """
        return {function.name: llm_service.encode(function.name)
                for function in self.functions}

    def select_function(self, llm_service: LLMService, prompt: str
                        ) -> FunctionDef:
        """Select the function whose name best continues the prompt.

        Generation is restricted to the token sequences of the known function
        names, with a closing double quote acting as the end marker. The
        instruction is completed with the ``_SELECTION_PREFIX`` assistant
        prefix so that the model starts directly on a catalogue entry instead
        of drifting through unrelated text.

        Args:
            llm_service: Service used for encoding and logits.
            prompt: Instruction already containing the function catalogue.

        Returns:
            The function definition matching the generated name.

        Raises:
            ValueError: If the catalogue is empty.
            RuntimeError: If the quote is not a single token, or if no name
                is produced.
        """
        if not self.functions:
            raise ValueError("No functions available.")
        function_tokens = self.get_function_tokens(llm_service)
        quote_tokens = llm_service.encode('"')
        if len(quote_tokens) != 1:
            raise RuntimeError(
                "The quotation mark must be represented by one token.")
        selected_name = select_sequence(
            llm_service, llm_service.encode(prompt + _SELECTION_PREFIX),
            function_tokens, end_token_id=quote_tokens[0])
        return next(function for function in self.functions
                    if function.name == selected_name)


class OutputHandler(BaseModel):
    """Write generated function calls to a JSON file atomically.

    Attributes:
        output_path: Destination path of the JSON output file.
    """

    output_path: Path

    def clear_output(self) -> None:
        """Remove the existing output file, if it is a regular file."""
        if self.output_path.exists() and self.output_path.is_file():
            self.output_path.unlink()

    def save_output(self, outputs: list[FunctionCallOutput]) -> None:
        """Serialize and write the outputs, creating parent directories.

        Writing goes through a temporary sibling file that is then renamed,
        so a failed write never leaves a partially written output file. JSON
        serialization is strict: non-finite floats raise an error.

        Args:
            outputs: Function calls to write, in order, as a JSON array.

        Raises:
            ValueError: If an output contains a non-finite float
                (``NaN`` or infinity).
            OSError: If the directory, temporary file or final file cannot
                be created or written.
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [output.model_dump() for output in outputs]
        temp_path = self.output_path.with_name(
            f".{self.output_path.name}.tmp")
        try:
            with temp_path.open("w") as file:
                json.dump(data, file, indent=4, ensure_ascii=False,
                          allow_nan=False)
                file.write("\n")
            temp_path.replace(self.output_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


class ConstrainedDecoder(BaseModel):
    """Orchestrate constrained decoding for every input prompt.

    The decoder owns the pipeline: it selects a function name, generates its
    parameters under token-level constraints, reports progress, and writes the
    final list of function calls.

    Attributes:
        functions_json_data: Validated function definitions to choose from.
        tests_json_data: Validated prompts to process, in order.
        output_path: Path where the resulting function calls are saved.
    """
    functions_json_data: list[FunctionDef]
    tests_json_data: list[PromptInput]
    output_path: str
    _llm: LLMService = PrivateAttr(default_factory=LLMService)
    _token_manager: TokenManager = PrivateAttr()
    _function_selector: FunctionSelector = PrivateAttr()
    _parameter_generator: ParameterGenerator = PrivateAttr()
    _output_handler: OutputHandler = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        self._token_manager = TokenManager.from_model(self._llm)
        self._function_selector = FunctionSelector(
            functions=self.functions_json_data)
        self._parameter_generator = ParameterGenerator(
            token_manager=self._token_manager)
        self._output_handler = OutputHandler(
            output_path=Path(self.output_path))

    @staticmethod
    def print_time(initial_time: float, final_time: float, text: str) -> str:
        """Format an elapsed time as a human-readable label and duration.

        Args:
            initial_time: Start timestamp, in seconds.
            final_time: End timestamp, in seconds.
            text: Label placed in front of the formatted duration.

        Returns:
            A string that starts with a newline, followed by the label and
            the elapsed time, for example ``"\\nLabel: 12 seconds"`` or
            ``"\\nLabel: 2 minutes and 5 seconds"``.
        """
        exec_time: float = final_time - initial_time
        exec_time_min: float = exec_time // 60
        exec_time_sec: float = exec_time % 60
        if exec_time_min == 0:
            text = (f"\n{text}: {exec_time_sec:.0f} "
                    f"{'second' if exec_time_sec == 1 else 'seconds'}")
        else:
            text = (f"\n{text}: {exec_time_min:.0f} "
                    f"{'minute' if exec_time_min == 1 else 'minutes'} and "
                    f"{exec_time_sec:.0f} "
                    f"{'second' if exec_time_sec == 1 else 'seconds'}")
        return text

    def decode(self) -> None:
        """Generate and save one function call for every input prompt.

        Any existing output file is removed first. Each prompt is turned into
        an instruction, its function is selected under constraints, and its
        parameters are generated type by type. Progress and per-prompt
        execution time are printed to the terminal; the collected results are
        written to ``output_path`` at the end.

        Raises:
            ValueError: If there are no function definitions to choose from.
            RuntimeError: If function selection fails.
            OSError: If the output file cannot be written.
        """
        outputs: list[FunctionCallOutput] = []
        terminal_output: str = "\nCall me maybe - output generation:\n"
        self._output_handler.clear_output()
        for index, prompt in enumerate(self.tests_json_data):
            initial_time = time()
            partial_prompt: str = gen_prompt(self.functions_json_data,
                                             prompt.prompt)
            if index == 0:
                terminal_output += "\n" + "=" * 130
            terminal_output += f"\n{index + 1}º prompt: {prompt.prompt}"
            prompt_output = ("\n  {\n    \"prompt\": "
                             f"{json.dumps(prompt.prompt, ensure_ascii=False)}"
                             ",\n    \"name\": \"")
            print("\n" * 50 + terminal_output + prompt_output)
            function = self._function_selector.select_function(self._llm,
                                                               partial_prompt)
            prompt_output += function.name + '",\n    "parameters": {'
            print("\n" * 50 + terminal_output + prompt_output)
            parameters = (self._parameter_generator.generate_parameters(
                    self._llm, partial_prompt, function, prompt_output))
            prompt_output += ", ".join((f"\"{name}\": \"{value}\""
                                        if isinstance(value, str)
                                        else f"\"{name}\": {value}")
                                       for name, value in parameters.items())
            prompt_output += '}\n  }'
            final_time = time()
            terminal_output += prompt_output
            terminal_output += self.print_time(
                initial_time, final_time, "Execution time")
            terminal_output += "\n" + "=" * 130
            print("\n" * 50 + terminal_output)
            outputs.append(FunctionCallOutput(
                    prompt=prompt.prompt, name=function.name,
                    parameters=parameters))
        self._output_handler.save_output(outputs)
        print(f"\nFinal output saved in '{self.output_path}'")
