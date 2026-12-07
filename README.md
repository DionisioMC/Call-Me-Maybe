*This project has been created as part of the 42 curriculum by dcoelho.*

# Call Me Maybe

## Description

**Call Me Maybe** is an introduction to **function calling in Large Language
Models (LLMs)**. Given a set of available function definitions and a list of
natural-language user prompts, the program decides which function should be
called and extracts the arguments required by that function, producing a
structured JSON function call.

The goal of the project is not to build a chatbot or to answer the prompts
directly. The goal is to make a small local language model behave like a
reliable function-calling engine:

- it must choose exactly one function from a known catalogue;
- it must only use functions that exist;
- it must generate every required parameter;
- it must respect the parameter types declared in the function schema;
- and it must emit valid JSON that can be consumed by another program.

The implementation uses **constrained decoding**: instead of letting the model
generate free text and trying to repair it afterwards, the token-level output is
restricted to tokens that keep the answer valid according to the current
function schema. Inference runs locally with `Qwen/Qwen3-0.6B` through the
provided `llm_sdk`; no external API or network inference service is used at
runtime.

### What the program does

For every prompt, the output is an object with this shape:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

### Main features

- Local inference with a small Hugging Face causal language model.
- Constrained selection of the function name from the provided catalogue.
- Type-aware generation of `number`, `integer`, `float`, `string`, and
  `boolean` parameters.
- Strict input validation with Pydantic models.
- JSON output written to a configurable path.
- Progress and per-prompt execution time printed to the terminal.
- `flake8` and `mypy` checks available through the Makefile.

## Project structure

```text
.
├── data/
│   ├── input/
│   │   ├── functions_definition.json    # Available function schemas
│   │   └── function_calling_tests.json  # User prompts to process
│   └── output/
│       └── function_calls.json          # Generated function calls
├── llm_sdk/                             # Provided local LLM wrapper
├── src/
│   ├── __main__.py                      # Entry point
│   ├── parsing.py                       # CLI and JSON input validation
│   ├── models.py                        # Pydantic data models
│   ├── prompt_generator.py              # Builds the LLM prompt
│   ├── llm_service.py                   # Thin wrapper around llm_sdk
│   ├── token_manager.py                 # Vocabulary filtering and caching
│   ├── function_selector.py             # Constrained function-name decoding
│   ├── parameter_generator.py           # Constrained parameter decoding
│   ├── constrained_decoder.py           # Pipeline orchestration
│   └── output_handler.py                # JSON output writing
├── Makefile
├── pyproject.toml
└── README.md
```

## Instructions

### Requirements

- Python **3.10 or newer**
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- A POSIX-like environment (Linux or macOS; the SDK also supports CUDA and
  Apple MPS when available)
- Enough disk space for the `Qwen/Qwen3-0.6B` weights, which are downloaded
  from Hugging Face on first use

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. The
`llm_sdk` directory is installed as a local editable dependency.

### Installation

From the root of the repository:

```sh
make install
```

This target installs `uv` if it is not already available, then runs:

```sh
uv sync --no-cache
```

The Makefile also sets `HF_HOME` to `./.cache/huggingface`, so model weights
stay inside the project directory instead of being written to the global user
cache.

### Running the program

The easiest way is:

```sh
make run
```

This is equivalent to:

```sh
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

Note: the default output path used when no arguments are given is
`data/output/function_calls.json`, while the `make run` target explicitly
writes `data/output/function_calling_results.json`.

The program also works without arguments, using the default file paths:

```sh
uv run python -m src
```

### Command-line options

```text
uv run python -m src \
    --functions_definition <functions_definition.json> \
    --input <prompts.json> \
    --output <output.json>
```

All three flags must be provided together, or none of them. If none are given,
the default paths above are used.

### Input formats

`--functions_definition` expects a JSON array of function definitions:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": { "type": "number" },
      "b": { "type": "number" }
    },
    "returns": { "type": "number" }
  }
]
```

`--input` expects a JSON array of prompt objects:

```json
[
  { "prompt": "What is the sum of 2 and 3?" },
  { "prompt": "Reverse the string 'hello'" }
]
```

The output is a JSON array of function calls:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  }
]
```

### Development commands

```sh
make debug        # Run the program under pdb
make lint         # Run flake8 and mypy with project settings
make lint-strict  # Run flake8 and mypy --strict
make clean        # Remove __pycache__, .mypy_cache and *.pyc files
make fclean       # Also remove .venv and the Hugging Face cache
make re           # fclean followed by install
```

## Example usage

### Run the bundled test set

```sh
make install
make run
```

Terminal output is updated for every prompt and includes the selected function,
the generated parameters, and the execution time. The final result is written
to the output JSON file.

### Process a custom prompt file

```sh
uv run python -m src \
    --functions_definition ./my_functions.json \
    --input ./my_prompts.json \
    --output ./results.json
```

Example custom prompt:

```json
[
  { "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS" }
]
```

Example generated result:

```json
[
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "\\d+",
      "replacement": "NUMBERS"
    }
  }
]
```

### Debug a single run

```sh
make debug
```

## Algorithm explanation

The core idea is **constrained decoding**. A causal language model normally
produces a probability distribution over its entire vocabulary for the next
token. In this project, that distribution is never used directly to sample
arbitrary text. Instead, at every decoding step, the vocabulary is reduced to
the set of tokens that are still compatible with the expected output structure,
and only that subset is considered. The token with the highest logit inside the
allowed subset is selected (greedy decoding).

This turns the generation problem into a sequence of small, well-defined
decisions.

### 1. Input parsing and validation

`src/parsing.py` loads the two input files and validates every entry through
Pydantic models (`FunctionDef`, `ParameterDef`, `PromptInput`). Malformed JSON,
missing fields, wrong types, and empty inputs are rejected before the model is
loaded.

### 2. Prompt construction

`src/prompt_generator.py` serializes the available function catalogue and the
current user prompt into a single instruction. The model receives:

- its role as a function-calling assistant;
- the available functions, their descriptions, parameters, and return types;
- the user request;
- an instruction to identify the function and extract its arguments, without
  executing the function or answering the user directly.

The important detail is that the prompt only guides the model. Correctness is
enforced by the decoder, not by hoping that the model follows instructions.

### 3. Constrained function-name selection

`src/function_selector.py` tokenizes every function name once and performs a
token-level search over the set of names:

1. All function names are candidate sequences of token IDs.
2. At each position, the allowed token set is the union of the next token of
   every candidate whose prefix matches the tokens already generated.
3. If at least one candidate name is complete at this position, the token for a
   closing double quote (`"`) is also allowed as an end marker.
4. The model computes logits for the prompt plus the tokens generated so far.
5. The highest-logit token among the allowed IDs is chosen.
6. Candidates that no longer match the generated prefix are discarded.
7. If the end marker is selected, the matching function is returned.
8. If a name is a prefix of another name, the quote marker lets the decoder stop
   at the shorter name instead of being forced to continue.

A quote token is used as a sentinel rather than as part of the function name.
The selector verifies that `"` is represented by exactly one token and fails
explicitly if that assumption does not hold.

### 4. Constrained parameter generation

`src/parameter_generator.py` processes the parameters in the order declared by
the function definition. Each parameter type has its own constrained generator.

#### Numbers (`number`, `integer`, `float`)

`src/token_manager.py` scans the model vocabulary once and precomputes relevant
token subsets:

- tokens that are valid numeric content;
- tokens that are valid numeric content and end with `,` (non-final parameter);
- tokens that are valid numeric content and end with `}` (last parameter);
- tokens that start a negative number (`-`);
- tokens that contain a decimal point.

During generation, the decoder incrementally builds a numeric string and checks
it against a regular expression for a valid prefix:

- integers: optional minus sign followed by digits, with no leading zeros;
- floats: optional sign, decimal part, and scientific notation.

A separator token (`,` or `}`) is only allowed when the accumulated text forms a
complete number. The loop is bounded to 32 tokens, and non-finite values such as
`NaN` or `inf` are rejected.

#### Strings

`src/token_manager.py` filters the vocabulary to tokens that are safe inside a
JSON string:

- tokens without `"` and without newline-like vocabulary markers are allowed;
- a token that contains a single quote is allowed only when the quote appears at
  the end, so it can close the string.

`generate_string` then:

1. computes logits for the prompt and the string generated so far;
2. chooses the best allowed token;
3. decodes the accumulated token IDs;
4. applies small normalization rules for common tokenizer artifacts;
5. wraps the candidate in quotes and attempts `json.loads`;
6. stops as soon as the candidate is a valid JSON string.

The loop is bounded to 64 tokens.

#### Booleans

`generate_boolean` compares the logits of the first token of `true` and the first
token of `false`, then returns the corresponding Boolean value. If both words
share their first token, the implementation raises an explicit error rather
than silently producing a wrong answer.

### 5. Output assembly

`src/constrained_decoder.py` runs the selector and the parameter generator for
every prompt, builds a `FunctionCallOutput` object, and passes the complete list
to `src/output_handler.py`, which writes indented JSON and rejects non-finite
floats.

## Design decisions

**Token-level constraints instead of post-processing.** A common alternative is
to let the model generate text and then parse or repair it. That approach can
produce invalid JSON, unknown function names, or missing parameters. Here, every
token is checked before it is accepted, so invalid structures cannot be emitted
at all.

**Greedy decoding instead of sampling.** Function calling is a structured task,
not a creative one. Taking the argmax inside the allowed set makes runs
deterministic and reproducible, which is valuable for testing and grading.

**A separate selector and parameter generator.** Function selection and argument
extraction have different constraint models: one is a trie over known names, the
other is type-specific. Keeping them in separate modules makes each one easier to
test and change.

**Vocabulary preprocessing.** Scanning the model vocabulary on every token would
be wasteful. `TokenManager` builds the allowed numeric, Boolean, and string token
sets once per run and reuses them.

**Schema-driven generation.** Parameter names, order, and types come directly
from the input JSON. Adding a new function does not require changing the decoder
as long as its parameters use supported types.

**Strict input validation.** Pydantic models with `strict=True` and
`extra="forbid"` make malformed input fail early with a clear error instead of
producing confusing model behaviour later.

**Separation of concerns.** Parsing, prompting, model access, token filtering,
decoding, and output writing are separate modules. This keeps the pipeline
readable and makes it possible to replace one part, such as the model wrapper,
without rewriting the rest.

**Local-only inference.** The project deliberately relies on the provided
`llm_sdk` and a local Qwen model. There is no dependency on an external LLM API,
which keeps the project self-contained and reproducible.

## Performance analysis

### Accuracy

The bundled dataset contains 11 prompts covering all five example functions
(addition, greeting, string reversal, square root, and regex substitution). In
the reference run, every prompt was routed to the intended function and every
generated call had the correct parameter names and JSON-compatible types.

Accuracy has two different meanings in this project:

- **Structural accuracy** is very high by construction: the decoder cannot emit
  an unknown function name, a missing parameter, or syntactically invalid JSON
  for the supported types.
- **Semantic accuracy** depends on the model. The constrained decoder guarantees
  that a value has the right type, but it cannot guarantee that the value is the
  one a human intended. For example, the small model may produce a string
  argument with an extra space, or choose a regex that is plausible but not
  exactly the one a human would write.

This distinction is intentional: the decoder removes format errors, while the
language model remains responsible for understanding the request.

### Speed

Runtime is dominated by model forward passes, not by the decoder logic. The
provided SDK exposes next-token logits by running the model on the full input
sequence each time, so generating `N` tokens requires `N` forward passes and the
cost grows with sequence length.

Consequences:

- Short outputs such as function names are fast.
- String parameters are the most expensive part because they may require many
  tokens.
- CPU execution is noticeably slower than CUDA or Apple MPS.
- The program processes prompts sequentially; it does not batch requests.
- The vocabulary is scanned only once, so token filtering itself is cheap.

On a machine with a supported GPU or Apple Silicon, the bundled dataset is
comfortable to run interactively. On CPU, expect longer runs, especially for
prompts that generate long string arguments.

### Reliability

Reliability is strengthened by:

- early input validation;
- explicit errors when tokenizer assumptions are violated;
- bounded generation loops (32 tokens for numbers, 64 for strings);
- rejection of non-finite numbers;
- a final JSON serialization step with `allow_nan=False`;
- deterministic greedy selection.

Known reliability limits:

- The string generator relies on tokenizer artifacts and a small set of
  normalization rules. A different tokenizer or model could require adjustments.
- The Boolean generator assumes that `true` and `false` begin with different
  first tokens.
- The number generator assumes that relevant numeric and separator tokens can
  be identified from the raw vocabulary.
- A malformed input file causes the program to print an error and stop; it does
  not skip the invalid entry and continue.

## Challenges faced

**Choosing the right level of constraint.** Constraining too little allows
invalid output; constraining too much can make it impossible for the model to
finish. The solution was to allow only tokens that keep a valid prefix possible,
plus explicit terminator tokens when the value is complete.

**Tokenizer boundaries.** Function names, numbers, and strings do not necessarily
align with token boundaries. A single vocabulary token can contain a number, a
comma, a brace, or a quote. The token manager therefore classifies tokens by
their decoded content and handles combined tokens such as `12,` or `"}`.

**Detecting the end of a value.** For numbers, completion is checked with a
regular expression before a separator is accepted. For strings, the candidate is
repeatedly wrapped in quotes and passed to `json.loads` until it becomes valid.
This avoids needing a separate "end of string" token.

**String escaping and tokenizer artifacts.** Decoded tokens sometimes contain
escape fragments or leading spaces that are not part of the intended value.
Several normalization rules were added after observing real outputs, and the
final value is always validated through `json.loads`.

**Prefix names in the function catalogue.** If one function name is a prefix of
another, the decoder cannot stop as soon as the shorter name is complete.
Allowing a quote token as an explicit end marker solved this case.

**Small-model behaviour.** A 0.6B model can be uncertain about the intended
function or produce imperfect arguments. The decoder cannot fix semantic
mistakes, so prompts were kept explicit and the model instruction was made
unambiguous.

**Keeping the code maintainable.** The first versions mixed parsing, prompting,
and decoding responsibilities. Splitting the pipeline into small modules made
debugging much easier and is reflected in the current structure.

## Testing strategy

Validation was performed at several levels.

**Input validation tests.** The parser was exercised with missing files, invalid
JSON, empty arrays, wrong field types, and unknown fields. Each case should fail
with a clear message before any model inference starts.

**Bundled end-to-end tests.** The 11 prompts in
`data/input/function_calling_tests.json` cover every provided function. Each run
was checked manually against the expected function and argument meaning, and the
output file was verified to be valid JSON.

**Type-level checks.** Numeric parameters were checked for correct JSON number
syntax, string parameters for correct quoting and escaping, and output files for
rejection of `NaN` and infinity.

**Token-level edge cases.** The decoder was tested with function names that share
prefixes, negative numbers, decimal numbers, integers that must not contain a
decimal point, strings containing quotes or regex backslashes, and values that
require multiple tokens.

**Static analysis and linting.** The project provides:

```sh
make lint
```

which runs `flake8` and a configured `mypy` pass, and:

```sh
make lint-strict
```

for a stricter type check of `src/`.

**Debugging.** `make debug` starts the program under `pdb`, which was used to
inspect token choices and trace why a particular candidate was accepted or
rejected.

## Resources

### Classic references

- 42 subject: *Call Me Maybe — Introduction to function calling in LLMs*
- Qwen3-0.6B model card:
  <https://huggingface.co/Qwen/Qwen3-0.6B>
- Hugging Face Transformers documentation:
  <https://huggingface.co/docs/transformers/>
- Hugging Face `generate` and logits documentation:
  <https://huggingface.co/docs/transformers/main_classes/text_generation>
- OpenAI function calling guide:
  <https://platform.openai.com/docs/guides/function-calling>
- JSON Schema documentation:
  <https://json-schema.org/learn/getting-started-step-by-step>
- Python `json` module:
  <https://docs.python.org/3/library/json.html>
- Python `re` module:
  <https://docs.python.org/3/library/re.html>
- Pydantic documentation:
  <https://docs.pydantic.dev/>
- `uv` documentation:
  <https://docs.astral.sh/uv/>
- Willard & Louf, *Efficient Guided Generation for Large Language Models*
  (2023), the paper behind grammar-constrained decoding approaches such as
  Outlines: <https://arxiv.org/abs/2307.09702>
- llama.cpp GBNF grammars:
  <https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md>

### Use of AI

AI assistance was used as a support tool, not as a runtime component. The
program does not call any external AI API; all generation is performed locally
by the bundled `llm_sdk` and `Qwen/Qwen3-0.6B`.

AI was used for the following tasks:

- explaining constrained decoding and token-level vocabulary masking;
- reviewing the module structure and suggesting separation of concerns;
- helping draft and revise this README;
- suggesting edge cases for numbers, strings, booleans, and prefix-sharing
  function names;
- assisting with debugging tokenizer and JSON-escaping issues.

All design decisions, implementation choices, and validation of the final
behaviour remain the author's responsibility.

## Limitations and possible improvements

- Cache key/value states between decoding steps instead of recomputing the full
  sequence for every token.
- Batch multiple prompts to improve throughput.
- Add a formal unit-test suite with golden outputs and property-based tests for
  the numeric and string generators.
- Generalize the vocabulary filtering to support other tokenizers and models.
- Add support for nested objects, arrays, and `null` parameters.
- Continue processing remaining prompts when one prompt fails, and report errors
  per prompt.
- Measure and document exact latency and accuracy on a fixed hardware setup.
