import re
from typing import Protocol


class LLM(Protocol):
    # A Protocol describes a shape: ANY object with a method
    #   complete(prompt: str) -> str
    # counts as an LLM, with no inheritance needed. That is why a test can
    # pass in a spy object, and a real model client can replace FakeLLM later.
    def complete(self, prompt: str) -> str: ...


class FakeLLM:
    # An offline stand-in for a real model: it does not "think", it copies the
    # first sentence of the first context line. No API key, same answer every run.
    def complete(self, prompt: str) -> str:
        # Walk the prompt one line at a time.
        for line in prompt.splitlines():
            # Context lines look like: [returns#1] Refunds take 5 days. Keep the receipt.
            # The pattern means: starts with "[", an id, "]", a space, then text.
            # re.match only checks the START of the line, so the instruction
            # line must never begin with "[".
            #   group(1) = "returns#1"
            #   group(2) = "Refunds take 5 days. Keep the receipt."
            match = re.match(r"\[([^\]]+)\] (.+)", line)
            if match:
                chunk_id, text = match.group(1), match.group(2)

                # First sentence: the shortest run up to a . ! or ? that is
                # followed by a space. (?= ) is a lookahead: "followed by a
                # space" without consuming it. No match -> use the whole text.
                #   "Refunds take 5 days. Keep the receipt." -> "Refunds take 5 days."
                sentence = re.search(r".*?[.!?](?= )", text)
                first = sentence.group(0) if sentence else text

                # Answer plus citation, like a model told to cite chunk ids:
                #   "Refunds take 5 days. [returns#1]"
                return f"{first} [{chunk_id}]"

        # No context line found: say so instead of inventing an answer.
        return "I don't know based on the documents."
