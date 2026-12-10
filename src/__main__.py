import json
from sys import argv
from typing import TypeVar
from pydantic import BaseModel, ValidationError
from time import time
from .models import FunctionDef, PromptInput
from .constrained_decoder import ConstrainedDecoder


TV = TypeVar("TV", bound=BaseModel)


def load_json(file_path: str, model_class: type[TV]) -> list[TV]:
    """Load a JSON array from disk and validate every entry.

    Args:
        file_path: Path to the JSON file to read.
        model_class: Pydantic model used to validate each array element.

    Returns:
        A list of validated ``model_class`` instances, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file does not contain valid JSON, or if the
            top-level value is not a non-empty array.
        Exception: If one or more entries fail validation. The message
            combines all validation errors, one per line.
    """
    try:
        with open(file_path, "r") as file:
            content = json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {file_path}: {e}")
    if not isinstance(content, list):
        raise ValueError(f"{file_path} must contain a JSON array")
    if not content:
        raise ValueError(f"{file_path} is empty")
    errors = ""
    list_model_class = []
    for item in content:
        try:
            item_validate = model_class.model_validate(item)
            list_model_class.append(item_validate)
        except ValidationError as e:
            for error in e.errors():
                errors += f"Validation error in {file_path}: {error['msg']}\n"
    if errors != "":
        raise Exception(errors)
    return list_model_class


def parse(argv: list[str]) -> tuple[list[FunctionDef], list[PromptInput], str]:
    """Parse command-line arguments and load the input files.

    Either no flags or all three flags must be provided, in this order:
    ``--functions_definition``, ``--input`` and ``--output``. With no
    flags, the default paths under ``data/`` are used.

    Args:
        argv: Raw command-line arguments, including the program name.

    Returns:
        A tuple ``(functions, prompts, output_path)`` where ``functions``
        is the list of validated function definitions, ``prompts`` is the
        list of validated prompt inputs, and ``output_path`` is the path
        where results should be written.

    Raises:
        Exception: If the arguments do not match the expected layout, or
            if an input file fails validation.
        FileNotFoundError: If an input file does not exist.
        ValueError: If an input file is not valid JSON or is not a
            non-empty array.
    """
    if len(argv) != 1 and len(argv) != 7:
        raise Exception("Usage: v run python -m src "
                        "[--functions_definition <function_definition_file>] "
                        "[--input <input_file>] [--output <output_file>] "
                        "arguments in square brackets are optional")
    if (len(argv) == 7 and (argv[1] != "--functions_definition" or
                            argv[3] != "--input" or
                            argv[5] != "--output")):
        raise Exception("Usage: v run python -m src "
                        "[--functions_definition <function_definition_file>] "
                        "[--input <input_file>] [--output <output_file>] "
                        "arguments in square brackets are optional")
    if len(argv) == 1:
        functions_definition_path = "data/input/functions_definition.json"
        input_path = "data/input/function_calling_tests.json"
        output_path = "data/output/function_calls.json"
    else:
        functions_definition_path = argv[2]
        input_path = argv[4]
        output_path = argv[6]
    functions_json_data: list[FunctionDef] = load_json(
        functions_definition_path, FunctionDef)
    prompts_json_data: list[PromptInput] = load_json(input_path, PromptInput)
    return (functions_json_data, prompts_json_data, output_path)


def main() -> None:
    try:
        initial_time = time()
        functions_json_data, tests_json_data, output_path = parse(argv)
        constrained_decoder = ConstrainedDecoder(
            functions_json_data=functions_json_data,
            tests_json_data=tests_json_data,
            output_path=output_path)
        constrained_decoder.decode()
        final_time = time()
        print(ConstrainedDecoder.print_time(
            initial_time, final_time, "\n\nFinal execution time"))
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
