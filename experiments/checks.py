"""Runtime checks must remain active under Python -O."""


def require(condition, message):
    if not condition:
        raise ValueError(message)
