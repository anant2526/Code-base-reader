"""A fake in-memory "database" so the demo has no external dependencies."""

_CONNECTION = None


def connect():
    """Open (or reuse) the database connection."""
    global _CONNECTION
    if _CONNECTION is None:
        _CONNECTION = {
            "users": {
                "ada@example.com": {"id": 1, "email": "ada@example.com",
                                    "password": "seedsalt$deadbeef"},
            }
        }
    return _CONNECTION


def get_user(email: str):
    """Look up a user record by email, or return None if there is no match."""
    db = connect()
    return db["users"].get(email)
