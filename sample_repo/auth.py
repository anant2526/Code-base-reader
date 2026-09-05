"""Authentication flow — the star of the demo.

`authenticate_user` depends on three helpers defined in *other* files
(get_user, verify_password, make_token) and one class in this file (Session).
That cross-file web is exactly what naive similarity search struggles with and
what the Phase 2 dependency graph will solve.
"""
from crypto import make_token, verify_password
from db import get_user


class Session:
    """A logged-in user's session."""

    def __init__(self, user_id: int, token: str):
        self.user_id = user_id
        self.token = token

    def describe(self) -> str:
        """Return a short human-readable description of the session."""
        return f"session for user {self.user_id}"


def authenticate_user(email: str, password: str):
    """Authenticate a user by email + password and start a session.

    Returns a Session on success, or None if the user does not exist or the
    password is wrong.
    """
    user = get_user(email)
    if user is None:
        return None
    if not verify_password(password, user["password"]):
        return None
    token = make_token(user["id"])
    return Session(user["id"], token)
