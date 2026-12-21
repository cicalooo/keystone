"""At-rest AES-256-GCM vault backed by Linux Secret Service (KWallet / GNOME Keyring)."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENC_PREFIX = "enc:v1:"
_DEK_AAD = b"keystone-v1:vault:dek"
_NONCE_LEN = 12
_KEY_LEN = 32


class VaultError(RuntimeError):
    """Base error for vault encryption/key custody failures."""


class VaultLockedError(VaultError):
    """Raised when encrypted chat/thinking/prompt data is accessed while vault is locked."""


class KeyringBackend(Protocol):
    service: str
    account: str

    def lookup(self) -> bytes | None: ...
    def store(self, secret: bytes) -> None: ...
    def clear(self) -> None: ...


class SecretToolKeyring:
    """Stores the 256-bit vault master KEK exclusively in the Linux desktop keyring via secret-tool."""

    def __init__(
        self,
        service: str = "keystone",
        account: str = "vault-master-key",
        label: str = "keystone Vault Key",
        timeout_s: float = 5.0,
    ) -> None:
        self.service = service
        self.account = account
        self.label = label
        self.timeout_s = timeout_s
        self._bin = shutil.which("secret-tool") or "/usr/bin/secret-tool"

    def _require_bin(self) -> str:
        if not Path(self._bin).is_file():
            raise VaultError("secret-tool binary not found; Linux Secret Service keyring is required.")
        return self._bin

    # Desktop switches (KDE <-> GNOME/COSMIC) hand org.freedesktop.secrets to a different daemon,
    # but the old one usually still runs under its own bus name; libsecret honors SECRET_SERVICE_BUS_NAME.
    FALLBACK_BUS_NAMES = ("org.kde.ksecretd", "org.gnome.keyring")

    def lookup(self) -> bytes | None:
        primary_err: VaultError | None = None
        try:
            key = self._lookup_on(None)
        except VaultError as exc:
            primary_err, key = exc, None
        if key is not None:
            return key
        for bus in self.FALLBACK_BUS_NAMES:
            try:
                key = self._lookup_on(bus)
            except VaultError:
                continue
            if key is not None:
                try:
                    self.store(key)  # mirror into the active provider so the next start is direct
                except VaultError:
                    pass
                return key
        if primary_err is not None:
            raise primary_err
        return None

    def _lookup_on(self, bus_name: str | None) -> bytes | None:
        st = self._require_bin()
        env = None
        if bus_name:
            env = {**os.environ, "SECRET_SERVICE_BUS_NAME": bus_name}
        try:
            res = subprocess.run(
                [st, "lookup", "service", self.service, "account", self.account],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
                env=env,
            )
        except Exception as exc:
            raise VaultError("Linux keyring lookup failed (redacted).") from exc
        if res.returncode != 0:
            if (res.stderr or "").strip():
                raise VaultError("Linux keyring unavailable or locked (redacted).")
            return None
        raw = (res.stdout or "").strip()
        if not raw:
            return None
        try:
            key = base64.urlsafe_b64decode(raw.encode("ascii"))
        except Exception as exc:
            raise VaultError("Corrupted vault master key in Linux keyring.") from exc
        if len(key) != _KEY_LEN:
            raise VaultError("Invalid vault master key length in Linux keyring.")
        return key

    def store(self, secret: bytes) -> None:
        if len(secret) != _KEY_LEN:
            raise VaultError("Master key must be 32 bytes.")
        st = self._require_bin()
        encoded = base64.urlsafe_b64encode(secret).decode("ascii")
        try:
            res = subprocess.run(
                [
                    st,
                    "store",
                    "--label",
                    self.label,
                    "service",
                    self.service,
                    "account",
                    self.account,
                ],
                input=encoded,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except Exception as exc:
            raise VaultError("Linux keyring store failed (redacted).") from exc
        if res.returncode != 0:
            raise VaultError("Failed to store vault key in Linux keyring (redacted).")

    def clear(self) -> None:
        st = self._require_bin()
        try:
            subprocess.run(
                [st, "clear", "service", self.service, "account", self.account],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except Exception:
            pass


class MemoryKeyring:
    """In-memory keyring backend strictly for isolated unit tests."""

    def __init__(self, service: str = "keystone-test", account: str = "vault-master-key") -> None:
        self.service = service
        self.account = account
        self._store: dict[tuple[str, str], bytes] = {}
        self.locked: bool = False

    def lookup(self) -> bytes | None:
        if self.locked:
            raise VaultError("Test keyring is locked.")
        return self._store.get((self.service, self.account))

    def store(self, secret: bytes) -> None:
        if self.locked:
            raise VaultError("Test keyring is locked.")
        self._store[(self.service, self.account)] = bytes(secret)

    def clear(self) -> None:
        self._store.pop((self.service, self.account), None)


def _zero_bytearray(buf: bytearray | None) -> None:
    if buf is None:
        return
    for i in range(len(buf)):
        buf[i] = 0


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class VaultManager:
    """Manages an AES-256-GCM DEK kept only in RAM and wrapped at rest via the Linux keyring."""

    def __init__(self, vault_path: str | Path, keyring: KeyringBackend | None = None) -> None:
        self.vault_path = Path(vault_path)
        self.keyring: KeyringBackend = keyring or SecretToolKeyring()
        self._dek_buf: bytearray | None = None
        self._aead: AESGCM | None = None
        self._prev_dek_bufs: list[bytearray] = []
        self._prev_aeads: list[AESGCM] = []
        self._prev_wrapped: list[dict[str, str]] = []
        self.last_error: str = ""
        self.dek_id: str | None = None
        self.key_version: int = 1
        self.last_activity: float = time.time()
        self.auto_lock_secs: float = 30 * 60

    @property
    def is_initialized(self) -> bool:
        return self.vault_path.is_file()
    def _touch(self) -> None:
        self.last_activity = time.time()

    def check_idle_lock(self) -> bool:
        """Auto-lock after inactivity. Returns True if this call locked the vault."""
        if self._aead is not None and (time.time() - self.last_activity) > self.auto_lock_secs:
            self.lock()
            self.last_error = "Locked after 30 minutes of inactivity."
            return True
        return False

    @property
    def is_unlocked(self) -> bool:
        return self._aead is not None

    def _set_dek(self, dek: bytes, *, dek_id: str | None = None, version: int = 2) -> None:
        _zero_bytearray(self._dek_buf)
        self._dek_buf = bytearray(dek)
        self._aead = AESGCM(bytes(self._dek_buf))
        self.dek_id = dek_id or os.urandom(4).hex()
        self.key_version = version
        self.last_error = ""
        self._touch()

    def lock(self) -> None:
        """Zero the in-memory DEK (and any previous DEKs) and immediately lock the vault."""
        _zero_bytearray(self._dek_buf)
        self._dek_buf = None
        self._aead = None
        for buf in self._prev_dek_bufs:
            _zero_bytearray(buf)
        self._prev_dek_bufs.clear()
        self._prev_aeads.clear()
        self._prev_wrapped.clear()

    @staticmethod
    def _unwrap_dek(kek: bytes, wrapped_b64: str) -> bytes:
        blob = base64.urlsafe_b64decode(wrapped_b64.encode("ascii"))
        if len(blob) <= _NONCE_LEN + 16:
            raise VaultLockedError("Corrupted wrapped_dek in vault.json.")
        nonce, ct = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
        try:
            return AESGCM(kek).decrypt(nonce, ct, _DEK_AAD)
        except InvalidTag as exc:
            raise VaultLockedError("Linux keyring master key failed to unwrap vault DEK.") from exc

    def unlock_or_init(self) -> None:
        """Unlock existing vault via Linux keyring, or initialize a new wrapped DEK on first run."""
        if self.is_unlocked:
            self._touch()
            return
        try:
            if not self.vault_path.is_file():
                kek = self.keyring.lookup()
                if kek is None:
                    kek = os.urandom(_KEY_LEN)
                    self.keyring.store(kek)
                dek = os.urandom(_KEY_LEN)
                nonce = os.urandom(_NONCE_LEN)
                wrapped = AESGCM(kek).encrypt(nonce, dek, _DEK_AAD)
                dek_id = os.urandom(4).hex()
                meta = {
                    "version": 2,
                    "cipher": "AES-256-GCM",
                    "kdf": "linux-keyring-kek",
                    "dek_id": dek_id,
                    "wrapped_dek": base64.urlsafe_b64encode(nonce + wrapped).decode("ascii"),
                    "created_at": time.time(),
                }
                _write_private_json(self.vault_path, meta)
                self._prev_dek_bufs.clear()
                self._prev_aeads.clear()
                self._prev_wrapped.clear()
                self._set_dek(dek, dek_id=dek_id, version=2)
                return

            meta = json.loads(self.vault_path.read_text(encoding="utf-8"))
            wrapped_b64 = str(meta.get("wrapped_dek") or "")
            if not wrapped_b64:
                raise VaultLockedError("vault.json is missing wrapped_dek.")
            kek = self.keyring.lookup()
            if kek is None:
                raise VaultLockedError("Master key not found in Linux keyring.")
            dek = self._unwrap_dek(kek, wrapped_b64)
            prev_bufs: list[bytearray] = []
            prev_aeads: list[AESGCM] = []
            prev_wrapped: list[dict[str, str]] = []
            for entry in meta.get("previous_deks") or []:
                if not isinstance(entry, dict):
                    continue
                pw_b64 = str(entry.get("wrapped_dek") or "")
                if not pw_b64:
                    continue
                try:
                    pdek = self._unwrap_dek(kek, pw_b64)
                except VaultLockedError:
                    continue
                pbuf = bytearray(pdek)
                prev_bufs.append(pbuf)
                prev_aeads.append(AESGCM(bytes(pbuf)))
                prev_wrapped.append({
                    "dek_id": str(entry.get("dek_id") or ""),
                    "wrapped_dek": pw_b64,
                })
            self._prev_dek_bufs = prev_bufs
            self._prev_aeads = prev_aeads
            self._prev_wrapped = prev_wrapped
            self._set_dek(dek, dek_id=str(meta.get("dek_id") or "v1-legacy"), version=int(meta.get("version") or 1))
        except VaultLockedError as exc:
            self.last_error = str(exc)
            self.lock()
            raise
        except Exception as exc:
            self.last_error = "Vault unlock failed (redacted)."
            self.lock()
            raise VaultLockedError("Vault unlock failed.") from exc

    def rotate_dek(self, keyring: KeyringBackend | None = None) -> str:
        """Generate a fresh DEK, re-wrap via the Linux keyring, retain previous DEKs for decryption."""
        if self._aead is None or self._dek_buf is None:
            raise VaultLockedError("Vault is locked.")
        kr = keyring or self.keyring
        kek = kr.lookup()
        if kek is None:
            raise VaultLockedError("Master key not found in Linux keyring.")
        old_dek_id = self.dek_id
        prev_wrapped: list[dict[str, str]] = list(self._prev_wrapped)
        if self.vault_path.is_file():
            try:
                old_meta = json.loads(self.vault_path.read_text(encoding="utf-8"))
                old_wb64 = str(old_meta.get("wrapped_dek") or "")
                if old_wb64:
                    prev_wrapped.insert(0, {
                        "dek_id": str(old_meta.get("dek_id") or old_dek_id or ""),
                        "wrapped_dek": old_wb64,
                    })
                for entry in old_meta.get("previous_deks") or []:
                    if isinstance(entry, dict) and entry.get("wrapped_dek"):
                        item = {
                            "dek_id": str(entry.get("dek_id") or ""),
                            "wrapped_dek": str(entry["wrapped_dek"]),
                        }
                        if item not in prev_wrapped:
                            prev_wrapped.append(item)
            except Exception:
                pass
        prev_wrapped = prev_wrapped[:16]

        old_buf = bytearray(bytes(self._dek_buf))
        self._prev_dek_bufs.insert(0, old_buf)
        self._prev_aeads.insert(0, self._aead)
        self._prev_wrapped = prev_wrapped

        new_dek = os.urandom(_KEY_LEN)
        nonce = os.urandom(_NONCE_LEN)
        wrapped = AESGCM(kek).encrypt(nonce, new_dek, _DEK_AAD)
        new_id = os.urandom(4).hex()
        meta = {
            "version": 2,
            "cipher": "AES-256-GCM",
            "kdf": "linux-keyring-kek",
            "dek_id": new_id,
            "wrapped_dek": base64.urlsafe_b64encode(nonce + wrapped).decode("ascii"),
            "created_at": time.time(),
            "rotated_from": old_dek_id,
            "previous_deks": prev_wrapped,
        }
        _write_private_json(self.vault_path, meta)
        self._set_dek(new_dek, dek_id=new_id, version=2)
        _zero_bytearray(bytearray(new_dek))
        return new_id

    @staticmethod
    def is_encrypted(value: str | None) -> bool:
        return isinstance(value, str) and value.startswith(ENC_PREFIX)

    def encrypt_str(self, plaintext: str, aad: str) -> str:
        if self._aead is None:
            raise VaultLockedError("Vault is locked.")
        if plaintext == "":
            return ""
        self._touch()
        nonce = os.urandom(_NONCE_LEN)
        ct = self._aead.encrypt(nonce, plaintext.encode("utf-8"), aad.encode("utf-8"))
        return ENC_PREFIX + base64.urlsafe_b64encode(nonce + ct).decode("ascii")

    def decrypt_str(self, value: str, aad: str, *, allow_plaintext: bool = False) -> str:
        if self._aead is None:
            raise VaultLockedError("Vault is locked.")
        if not value:
            return ""
        self._touch()
        if not value.startswith(ENC_PREFIX):
            if allow_plaintext:
                return value
            raise VaultError("Unencrypted value encountered for protected field.")
        raw_b64 = value[len(ENC_PREFIX):]
        try:
            blob = base64.urlsafe_b64decode(raw_b64.encode("ascii"))
            if len(blob) <= _NONCE_LEN + 16:
                raise VaultError("Truncated ciphertext.")
            nonce, ct = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
            aad_bytes = aad.encode("utf-8")
            try:
                pt = self._aead.decrypt(nonce, ct, aad_bytes)
                return pt.decode("utf-8")
            except InvalidTag:
                for prev_aead in self._prev_aeads:
                    try:
                        pt = prev_aead.decrypt(nonce, ct, aad_bytes)
                        return pt.decode("utf-8")
                    except InvalidTag:
                        continue
                raise VaultError("Ciphertext authentication failed.")
        except VaultError:
            raise
        except Exception as exc:
            raise VaultError("Ciphertext decode failed.") from exc

    def status(self) -> dict[str, Any]:
        return {
            "initialized": self.is_initialized,
            "unlocked": self.is_unlocked,
            "backend": "linux_keyring",
            "cipher": "AES-256-GCM",
            "dek_id": self.dek_id if self.is_unlocked else None,
            "version": self.key_version,
        }
