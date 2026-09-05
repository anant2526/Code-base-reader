"""Password hashing and token helpers (toy implementations for the demo)."""
import hashlib
import secrets


def hash_password(password: str) -> str:
    """Hash a plaintext password with a random salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}${digest}"


def verify_password(password: str, hashed: str) -> bool:
    """Check a plaintext password against a stored salted hash."""
    salt, digest = hashed.split("$")
    return hashlib.sha256((salt + password).encode()).hexdigest() == digest


def make_token(user_id: int) -> str:
    """Create a random session token for a user id."""
    return f"{user_id}.{secrets.token_urlsafe(24)}"
