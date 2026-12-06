import pytest

from app.hello import greet


def test_greet_uses_the_name():
    assert greet("Lina") == "Hello, Lina!"


def test_greet_strips_spaces():
    assert greet("  Omar ") == "Hello, Omar!"


def test_greet_rejects_an_empty_name():
    with pytest.raises(ValueError):
        greet("   ")