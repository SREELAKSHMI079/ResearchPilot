
from google.genai import types

TOOL_REGISTRY = {}


def register_tool(name, function, description, parameters):
    TOOL_REGISTRY[name] = {
        "function": function,
        "declaration": types.FunctionDeclaration(
            name=name,
            description=description,
            parameters_json_schema=parameters
        )
    }


def get_tool_declarations():
    return [
        tool["declaration"]
        for tool in TOOL_REGISTRY.values()
    ]
