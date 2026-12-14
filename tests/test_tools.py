from app.tools import TOOL_REGISTRY
from app.tools.calculator import add, multiply


def test_add():
    assert add(150, 275) == 425


def test_multiply():
    assert multiply(12, 5) == 60


def test_tool_registry():
    assert "add" in TOOL_REGISTRY
    assert "multiply" in TOOL_REGISTRY


def test_invalid_add_arguments():
    try:
        add("hello", 5)
        assert False, "Expected TypeError"
    except TypeError:
        pass


def test_invalid_multiply_arguments():
    try:
        multiply(10, "hello")
        assert False, "Expected TypeError"
    except TypeError:
        pass