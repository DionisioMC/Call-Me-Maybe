from pydantic import BaseModel, ConfigDict
from typing import Any


class PromptInput(BaseModel):
    """A single natural-language user request.

    Attributes:
        prompt: The user's request, in plain text.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    prompt: str


class ParameterDef(BaseModel):
    """Schema of one function parameter or return value.

    Attributes:
        type: Name of the value's type, such as ``"string"`` or ``"number"``.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    type: str


class FunctionDef(BaseModel):
    """Schema of an available function in the catalogue.

    Attributes:
        name: Unique name of the function.
        description: Human-readable summary of what the function does.
        parameters: Mapping from each parameter name to its schema.
        returns: Schema of the value the function returns.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    name: str
    description: str
    parameters: dict[str, ParameterDef]
    returns: ParameterDef


class FunctionCallOutput(BaseModel):
    """A generated function call ready to be serialized to JSON.

    Attributes:
        prompt: The user request the call was generated for.
        name: Name of the selected function.
        parameters: Mapping from parameter name to the generated argument
            value.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    prompt: str
    name: str
    parameters: dict[str, Any]
