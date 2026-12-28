"""Sender identity for shared model files.

Each installation has a sender key pair (Ed25519). The private key stays in the
application support folder. A shared model file contains the public key and a
signature over the run record, and the record contains the hash of the model. A
recipient can then check two things that the installation's secret bundle key
cannot show to another computer: the file is unchanged since the sender wrote it,
and the same sender wrote a later file.

The check does not show who has a key. A recipient compares the sender code (a
short form of the public key) with the sender by another route, and then marks
the sender as trusted. A file with no sender block, or from a sender that is not
on the list, still opens: the allowed-types list and the structure check protect
the load, not this signature.

The `cryptography` package provides Ed25519. Without the package, a file is
written without a sender block and the check reports "unavailable".
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

KEY_FILE_NAME = "sender_identity.key"
TRUSTED_FILE_NAME = "trusted_senders.json"
ALGORITHM = "Ed25519"
MAX_SENDER_NAME = 80
MAX_TRUSTED = 500

# States of the sender check, as the summary of a file reports them.
TRUSTED = "trusted"  # the signature verifies and the key is on the trusted list
OWN = "own"  # the signature verifies and the key is the key of this installation
UNKNOWN = "unknown"  # the signature verifies and the key is not on the list
INVALID = "invalid"  # the file has a sender block and the signature does not verify
NONE = "none"  # the file has no sender block
UNAVAILABLE = "unavailable"  # the cryptography package is not installed


def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        return None
    return ed25519


def available() -> bool:
    return _ed25519() is not None


def _support_file(name: str) -> Path:
    from python_scripts import config

    return Path(config.APP_SUPPORT_DIR) / name


def _private_key(create: bool):
    """The Ed25519 private key of this installation, or None."""
    ed = _ed25519()
    if ed is None:
        return None
    path = _support_file(KEY_FILE_NAME)
    try:
        if path.is_file():
            raw = bytes.fromhex(path.read_text(encoding="utf-8").strip())
            return ed.Ed25519PrivateKey.from_private_bytes(raw)
        if not create:
            return None
        from cryptography.hazmat.primitives import serialization

        key = ed.Ed25519PrivateKey.generate()
        raw = key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw.hex(), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return key
    except (OSError, ValueError) as e:
        logger.warning("Sender key unavailable: %s", e)
        return None


def _public_hex(private_key) -> str:
    from cryptography.hazmat.primitives import serialization

    return private_key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def sender_code(public_key_hex: str) -> str:
    """The short code that two people compare: 20 hex characters of the SHA-256 of
    the public key, in five groups of four."""
    digest = hashlib.sha256(b"digiterra-sender:" + bytes.fromhex(public_key_hex)).hexdigest()[:20].upper()
    return "-".join(digest[i : i + 4] for i in range(0, 20, 4))


def clean_name(name) -> str:
    """A sender name as one line of printable text."""
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(name or "")).strip()
    return text[:MAX_SENDER_NAME]


def own_identity(create: bool = True) -> dict | None:
    """{"public_key", "code"} of this installation, or None without the package or the key."""
    key = _private_key(create)
    if key is None:
        return None
    public = _public_hex(key)
    return {"public_key": public, "code": sender_code(public)}


def sender_block(record: bytes, name: str = "") -> dict | None:
    """The sender block for a record: public key, name, and signature of the record bytes."""
    key = _private_key(create=True)
    if key is None:
        return None
    return {
        "algorithm": ALGORITHM,
        "public_key": _public_hex(key),
        "name": clean_name(name),
        "signature": key.sign(record).hex(),
    }


def _signature_verifies(block: dict, record: bytes) -> bool:
    ed = _ed25519()
    if ed is None:
        return False
    try:
        public = ed.Ed25519PublicKey.from_public_bytes(bytes.fromhex(str(block.get("public_key") or "")))
        public.verify(bytes.fromhex(str(block.get("signature") or "")), record)
    except Exception:  # noqa: BLE001 - a malformed key or a failed check are both "does not verify"
        return False
    return True


def trusted_senders() -> dict[str, dict]:
    """The trusted list: public key (hex) -> {"name", "added"}."""
    path = _support_file(TRUSTED_FILE_NAME)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}


def _write_trusted(data: dict) -> None:
    path = _support_file(TRUSTED_FILE_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def trust(public_key_hex: str, name: str = "") -> dict:
    """Put a sender on the trusted list. The caller has verified a signature of this key."""
    bytes.fromhex(public_key_hex)
    data = trusted_senders()
    if public_key_hex not in data and len(data) >= MAX_TRUSTED:
        raise ValueError(f"The trusted list has {MAX_TRUSTED} senders. Remove a sender, then add this one.")
    data[public_key_hex] = {
        "name": clean_name(name),
        "added": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _write_trusted(data)
    return data[public_key_hex]


def forget(public_key_hex: str) -> bool:
    data = trusted_senders()
    if public_key_hex not in data:
        return False
    del data[public_key_hex]
    _write_trusted(data)
    return True


def check(block, record: bytes) -> dict:
    """The sender check of a record.

    Returns {"state", "code", "name"}. `name` is the name on the trusted list for a
    trusted sender, and the name that the file states for the other states. A name
    from a file is a claim of the file.
    """
    if not isinstance(block, dict) or not block.get("public_key"):
        return {"state": NONE, "code": None, "name": ""}
    try:
        code = sender_code(str(block["public_key"]))
    except ValueError:
        return {"state": INVALID, "code": None, "name": ""}
    stated = clean_name(block.get("name"))
    if not available():
        return {"state": UNAVAILABLE, "code": code, "name": stated}
    if block.get("algorithm") != ALGORITHM or not _signature_verifies(block, record):
        return {"state": INVALID, "code": code, "name": stated}
    own = own_identity(create=False)
    if own and own["public_key"] == block["public_key"]:
        return {"state": OWN, "code": code, "name": stated}
    listed = trusted_senders().get(str(block["public_key"]))
    if listed is not None:
        return {"state": TRUSTED, "code": code, "name": clean_name(listed.get("name")) or stated}
    return {"state": UNKNOWN, "code": code, "name": stated}
