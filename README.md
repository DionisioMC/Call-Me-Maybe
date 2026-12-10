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
- A string-style fallback for parameter types without a dedicated decoder.
- Strict input validation with Pydantic models.
- JSON output written atomically to a configurable path.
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
│   ├── __main__.py                      # Entry point, CLI and JSON validation
│   ├── models.py                        # Pydantic data models
│   ├── llm_service.py                   # Thin wrapper around llm_sdk
│   ├── token_manager.py                 # Vocabulary filtering and caching
│   ├── sequence_selector.py             # Generic constrained sequence selection
│   ├── parameter_generator.py           # Constrained parameter decoding
│   └── constrained_decoder.py           # Prompt building, selection, output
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
    --output data/output/function_calls.json
```

The program also works without arguments, using the same default file paths:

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

`src/__main__.py` loads the two input files and validates every entry through
Pydantic models (`FunctionDef`, `ParameterDef`, `PromptInput`). `load_json`
checks that each file contains a non-empty JSON array and aggregates every
validation error before failing. Malformed JSON, missing fields, wrong types,
and empty inputs are rejected before the model is loaded.

### 2. Prompt construction

`gen_prompt` in `src/constrained_decoder.py` serializes the available function
catalogue and the current user prompt into a single instruction. The model
receives:

- its role as a function-calling assistant;
- the available functions, their descriptions, parameters, and return types;
- the user request;
- an instruction to identify the function and extract its arguments, without
  executing the function or answering the user directly;
- argument rules that ask the model to copy strings verbatim, avoid extra
  parentheses or whitespace, and return bare regular expressions and replacement
  text.

The important detail is that the prompt only guides the model. Correctness is
enforced by the decoder, not by hoping that the model follows instructions.

### 3. Constrained function-name selection

`FunctionSelector` in `src/constrained_decoder.py` tokenizes every function name
once and delegates the token-level search to `select_sequence` from
`src/sequence_selector.py`:

1. All function names are candidate sequences of token IDs.
2. The instruction is completed with the assistant prefix `Function name: "`,
   so the model is already positioned at the start of a catalogue entry.
3. At each position, the allowed token set is the union of the next token of
   every candidate whose prefix matches the tokens already generated.
4. If at least one candidate name is complete at this position, the token for a
   closing double quote (`"`) is also allowed as an end marker.
5. The model computes logits for the prompt plus the tokens generated so far.
6. The highest-logit token among the allowed IDs is chosen.
7. Candidates that no longer match the generated prefix are discarded.
8. If the end marker is selected, the matching function is returned.
9. If a name is a prefix of another name, the quote marker lets the decoder stop
   at the shorter name instead of being forced to continue.

A quote token is used as a sentinel rather than as part of the function name.
The selector verifies that `"` is represented by exactly one token and fails
explicitly if that assumption does not hold. `select_sequence` is generic and is
also reused by the Boolean generator.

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
JSON string: tokens without newline-like vocabulary markers and without control
characters are allowed. Quotes are kept in the candidate set because a token may
combine string content with the closing quote and the following separator.

`generate_string` then:

1. computes logits for the prompt and the string generated so far;
2. considers the 256 highest-logit valid tokens first;
3. uses `consume_string_token` to accept a token only if it keeps the string
   consumable; if none of the top candidates works, it scans the remaining valid
   tokens for the highest-logit acceptable one;
4. treats the decoded token text as the literal string content, keeping regex
   backslashes such as `\b` and `\d` intact (only `\"` and `\\` are escapes);
5. tracks escape and control-character state across tokens, rejecting unescaped
   control characters and any content after an unescaped closing quote other
   than separators or whitespace;
6. stops when the model emits the closing quote;
7. strips tokenizer whitespace artifacts and removes a redundant outer group
   around a regex argument.

The loop is bounded to 64 tokens.

#### Booleans

`generate_boolean` uses the same generic `select_sequence` helper as the
function selector. The candidates are the full token sequences for `true` and
`false`, and the highest-logit allowed token is chosen at each position. This
works even when both words share their first token.

#### Other types

Parameter types without a dedicated decoder (`generate_unknown`) fall back to a
string-style generator. It repeatedly selects the highest-logit token from the
string token set, normalizes Unicode quotation marks to a plain `"`, and stops
when a token closes the string, optionally together with the expected `,` or
`}` separator.

### 5. Output assembly

`src/constrained_decoder.py` runs the selector and the parameter generator for
every prompt and builds a `FunctionCallOutput` object. Its `OutputHandler` first
removes any previous output file, then writes indented JSON through a temporary
sibling file that is atomically renamed into place. Serialization rejects
non-finite floats.

## Design decisions

**Token-level constraints instead of post-processing.** A common alternative is
to let the model generate text and then parse or repair it. That approach can
produce invalid JSON, unknown function names, or missing parameters. Here, every
token is checked before it is accepted, so invalid structures cannot be generated.

**Greedy decoding instead of sampling.** Taking the highest logit inside the
allowed set makes runs deterministic and reproducible, which is valuable for
testing and grading.

**A separate selector and parameter generator.** Function selection and argument
extraction have different constraint models: one is a selection over the provided
functions, the other is type-specific. Keeping them separate makes each one
easier to test, understand, and change.

**Vocabulary preprocessing.** Scanning the model vocabulary on every token would
be wasteful. `TokenManager` builds the allowed numeric, Boolean, string, and
unknown-type token sets once per run and reuses them. Decoded text for numeric
candidate tokens is cached as well.

**Schema-driven generation.** Parameter names, order, and types come directly
from the input JSON. Adding a new function does not require changing the decoder
as long as its parameters use supported types.

**Strict input validation.** Pydantic models with `strict=True` and
`extra="forbid"` make malformed input fail early with a clear error instead of
producing confusing model behaviour later.

**Separation of concerns.** Parsing, prompting, model access, token filtering,
decoding, and output writing are split into small functions and classes. This
keeps the pipeline readable and makes it possible to replace one part, such as
the model wrapper, without rewriting the rest.

**Local-only inference.** The project deliberately relies on the provided
`llm_sdk` and a local Qwen model. There is no dependency on an external LLM API,
which keeps the project self-contained and reproducible.

## Performance analysis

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
- String generation checks only the 256 highest-logit valid tokens first and
  falls back to a full scan only when none of them is usable.

### Reliability

Reliability is strengthened by:

- early input validation;
- explicit errors when tokenizer assumptions are violated;
- bounded generation loops (32 tokens for numbers, 64 for strings);
- rejection of non-finite numbers;
- a final JSON serialization step with `allow_nan=False`;
- atomic output writes through a temporary file;
- deterministic greedy selection.

Known reliability limits:

- The string generator assumes that an unescaped closing quote is emitted within
  64 tokens; otherwise the run fails explicitly instead of truncating the value.
- The Boolean generator requires an unambiguous token sequence for `true` and
  `false`; ambiguous or prefix cases raise an explicit error.
- The number generator assumes that relevant numeric and separator tokens can
  be identified from the raw vocabulary.
- Parameter types without a dedicated decoder use a heuristic string fallback,
  so they are not type-checked.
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
regular expression before a separator is accepted. For strings, the decoder
tracks whether the previous character was an unescaped backslash and stops as
soon as an unescaped closing quote is generated. This avoids needing a separate
"end of string" token.

**String escaping and tokenizer artifacts.** The decoder owns the JSON syntax,
so the model produces the literal argument text. Only `\"` and `\\` are decoded;
other backslash sequences are preserved so that regexes such as `\b[0-9]+` are
not turned into control characters. Leading and trailing tokenizer spaces are
stripped, and a redundant group wrapping an entire regex is removed.

**Prefix names in the function catalogue.** If one function name is a prefix of
another, the decoder cannot stop as soon as the shorter name is complete.
Allowing a quote token as an explicit end marker solved this case.

**Small-model behaviour.** A 0.6B model can be uncertain about the intended
function or produce imperfect arguments. The decoder cannot fix semantic
mistakes, so prompts were kept explicit and the model instructions were made
unambiguous.

**Keeping the code maintainable.** The first versions mixed parsing, prompting,
and decoding responsibilities. Splitting the pipeline into small modules made
debugging much easier and also simplified adding new features.

## Testing strategy

Validation was performed at several levels.

**Input validation tests.** `load_json` in `src/__main__.py` was exercised with
missing files, invalid JSON, empty arrays, wrong field types, and unknown fields.
Each case should fail with a clear message before any model inference starts.

**Bundled end-to-end tests.** The 11 prompts in
`data/input/function_calling_tests.json` cover every provided function. Each run
was checked manually against the expected function and argument meaning, and the
output file was verified to be valid JSON.

**Type-level checks.** Numeric parameters were checked for correct JSON number
syntax, string parameters for correct quoting and escaping, and output files for
rejection of `NaN` and infinity.

**Token-level edge cases.** The decoder was tested with function names that share
prefixes, negative numbers, decimal numbers, integers that must not contain a
decimal point, strings containing quotes, regex backslashes, or control
characters, parameters of unknown types, and values that require multiple tokens.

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
- Python `json` module:
  <https://docs.python.org/3/library/json.html>
- Python `re` module:
  <https://docs.python.org/3/library/re.html>
- Pydantic documentation:
  <https://docs.pydantic.dev/>
- `uv` documentation:
  <https://docs.astral.sh/uv/>

### Use of AI

AI assistance was used as a support tool, not as a runtime component. The
program does not call any external AI API; all generation is performed locally
by the bundled `llm_sdk` with `Qwen/Qwen3-0.6B`.

AI was used for the following tasks:

- explaining constrained decoding and token-level vocabulary masking;
- reviewing the module structure and suggesting separation of concerns;
- suggesting edge cases for numbers, strings, booleans, and prefix-sharing
  function names;

## Limitations and possible improvements

- Cache key/value states between decoding steps instead of recomputing the full
  sequence for every token.
- Batch multiple prompts to improve throughput.
- Add a formal unit-test suite with golden outputs and property-based tests for
  the numeric and string generators.
- Generalize the vocabulary filtering to support other tokenizers and models.
- Add dedicated constrained decoders for the parameter types that currently use
  the `generate_unknown` string fallback.
- Add support for nested objects, arrays, and `null` parameters.
- Continue processing remaining prompts when one prompt fails, and report errors
  per prompt.
- Measure and document exact latency and accuracy on a fixed hardware setup.
