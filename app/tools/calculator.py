
from app.tools.registry import register_tool


def multiply(a: float, b: float) -> float:
    if not isinstance(a, (int, float)) or isinstance(a, bool):
        raise TypeError("First argument must be a number.")

    if not isinstance(b, (int, float)) or isinstance(b, bool):
        raise TypeError("Second argument must be a number.")

    return a * b


def add(a: float, b: float) -> float:
    if not isinstance(a, (int, float)) or isinstance(a, bool):
        raise TypeError("First argument must be a number.")

    if not isinstance(b, (int, float)) or isinstance(b, bool):
        raise TypeError("Second argument must be a number.")

    return a + b


NUMBER_PARAMETERS = {
    "type": "object",
    "properties": {
        "a": {"type": "number"},
        "b": {"type": "number"}
    },
    "required": ["a", "b"]
}


register_tool(
    "multiply",
    multiply,
    "Multiply two numbers and return the result.",
    NUMBER_PARAMETERS
)

register_tool(
    "add",
    add,
    "Add two numbers and return the result.",
    NUMBER_PARAMETERS
)
