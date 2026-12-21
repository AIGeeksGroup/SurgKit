"""Exceptions raised by SurgKit."""

from __future__ import annotations


class SurgKitError(Exception):
    """Base class for every error SurgKit raises on purpose."""


class UnknownIdError(SurgKitError):
    """A simulator, task or framework name is not registered."""


class BackendNotAvailable(SurgKitError):
    """A backend is registered but cannot be used from this interpreter.

    The message says what is missing and how to get it, because the usual cause
    is simply that the backend lives in another environment.
    """

    def __init__(self, name: str, reason: str, hint: str = "") -> None:
        self.name = name
        self.reason = reason
        self.hint = hint
        message = "{} is not available here: {}".format(name, reason)
        if hint:
            message += "\n" + hint
        super().__init__(message)


class RemoteError(SurgKitError):
    """A call failed inside a worker process; carries the worker's traceback."""

    def __init__(self, error_type: str, message: str, traceback: str = "") -> None:
        self.error_type = error_type
        self.remote_message = message
        self.remote_traceback = traceback
        text = "{}: {}".format(error_type, message)
        if traceback:
            text += "\n--- worker traceback ---\n" + traceback.rstrip()
        super().__init__(text)
