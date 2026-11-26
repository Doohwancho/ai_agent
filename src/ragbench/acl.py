"""Document-level access control.

Policy (config/acl_policy.json): groups grant filings by company prefix, users belong to groups,
API keys map to users by SHA-256 hash. Anything not granted is denied, including unknown users.

The allowed set is computed once per request and passed into every retrieval stage as a hard
filter, so forbidden documents are never searched, routed to, read, put in a prompt or cited.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

from ragbench.config import ROOT

POLICY_PATH = ROOT / "config" / "acl_policy.json"
DEV_KEYS_PATH = ROOT / "config" / "dev_api_keys.json"


@dataclass(frozen=True)
class User:
    name: str
    groups: tuple[str, ...]


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def doc_matches(doc: str, prefix: str) -> bool:
    if prefix == "*":
        return True
    return doc.upper().startswith(prefix.upper() + "_")


class Policy:
    def __init__(self, data: dict):
        self.groups: dict[str, list[str]] = data.get("groups", {})
        self.users: dict[str, User] = {
            name: User(name, tuple(u.get("groups", []))) for name, u in data.get("users", {}).items()
        }
        self.key_hashes: dict[str, str] = data.get("api_keys_sha256", {})

    @classmethod
    def load(cls, path: Path = POLICY_PATH) -> "Policy":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def authenticate(self, api_key: str | None) -> User | None:
        if not api_key:
            return None
        digest = _sha256(api_key)
        for known, name in self.key_hashes.items():
            if hmac.compare_digest(known, digest):
                return self.users.get(name)
        return None

    def allowed_docs(self, user: User | None, all_docs: list[str]) -> set[str]:
        if user is None:
            return set()
        prefixes = [p for g in user.groups for p in self.groups.get(g, [])]
        return {d for d in all_docs if any(doc_matches(d, p) for p in prefixes)}


def make_dev_keys(policy_path: Path = POLICY_PATH, keys_path: Path = DEV_KEYS_PATH) -> dict[str, str]:
    """Create a fresh local API key per user, store only hashes in the policy, plaintext in a
    git-ignored file for local testing."""
    data = json.loads(policy_path.read_text(encoding="utf-8"))
    keys = {u: f"dev-{u}-{secrets.token_hex(12)}" for u in data["users"]}
    data["api_keys_sha256"] = {_sha256(k): u for u, k in keys.items()}
    policy_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    keys_path.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
    return keys
