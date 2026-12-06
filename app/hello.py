def greet(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Name cannot be empty or whitespace.")
    return f"Hello, {cleaned}!"
