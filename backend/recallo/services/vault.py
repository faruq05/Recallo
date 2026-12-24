"""Encrypts provider API keys before they are saved. Without ADMIN_ENCRYPTION_KEY nothing can be read back."""
import base64
import hashlib
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..errors import ApiError


class Vault:
    def __init__(self, secret: str):
        self._cipher = AESGCM(hashlib.sha256(secret.encode()).digest()) if secret else None

    @property
    def ready(self) -> bool:
        return self._cipher is not None

    def seal(self, text: str, owner: str) -> str:
        """`owner` ties the result to one row, so it cannot be copied onto another."""
        if not self._cipher:
            raise ApiError("Set ADMIN_ENCRYPTION_KEY on the server before saving API keys.", 503)
        nonce = os.urandom(12)
        return base64.b64encode(nonce + self._cipher.encrypt(nonce, text.encode(), owner.encode())).decode()

    def open(self, sealed: str, owner: str) -> str | None:
        """The key, or None when it was saved with a different ADMIN_ENCRYPTION_KEY."""
        if not self._cipher:
            return None
        try:
            raw = base64.b64decode(sealed)
            return self._cipher.decrypt(raw[:12], raw[12:], owner.encode()).decode()
        except (InvalidTag, ValueError):
            return None


def hint(key: str) -> str:
    """Enough to recognise a key by, and nothing more."""
    return f"{key[:4]}••••{key[-4:]}" if len(key) >= 20 else "••••"
