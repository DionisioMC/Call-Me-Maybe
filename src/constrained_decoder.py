import json
from typing import Any
from time import time
from pydantic import BaseModel, PrivateAttr
from .models import FunctionDef, PromptInput, FunctionCallOutput
from .llm_service import LLMService
from .token_manager import TokenManager
from .function_selector import FunctionSelector
from .parameter_generator import ParameterGenerator
from .output_handler import OutputHandler
from .prompt_generator import gen_prompt
from pathlib import Path


class ConstrainedDecoder(BaseModel):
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
            token_manager=self._token_manager
        )
        self._output_handler = OutputHandler(
            output_path=Path(self.output_path))

    @staticmethod
    def print_time(initial_time: float, final_time: float, text: str) -> str:
        execution_time = final_time - initial_time
        exec_time_minutes = execution_time // 60
        exec_time_seconds = execution_time % 60
        if exec_time_minutes == 0:
            text = (f"\n{text}: {exec_time_seconds:.2f} "
                    f"{'second' if exec_time_seconds == 1 else 'seconds'}")
        else:
            text = (f"\n{text}: {exec_time_minutes:.0f} "
                    f"{'minute' if exec_time_minutes == 1 else 'minutes'} and "
                    f"{exec_time_seconds:.2f} "
                    f"{'second' if exec_time_seconds == 1 else 'seconds'}")
        return text

    def decode(self) -> None:
        outputs: list[FunctionCallOutput] = []
        terminal_output: str = "\nCall me maybe - output generation:\n"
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
