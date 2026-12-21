"""Tests for AES-256-GCM vault encryption, Linux keyring wrapping, SQLite at-rest encryption, and migration."""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import stat
import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from server.store import StudioStore
from server.vault import ENC_PREFIX, MemoryKeyring, VaultError, VaultLockedError, VaultManager


def test_vault_aes_gcm_roundtrip_uniqueness_and_tamper_detection(tmp_path):
    kr = MemoryKeyring()
    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    vault.unlock_or_init()

    assert vault.is_initialized
    assert vault.is_unlocked
    assert (tmp_path / "vault.json").is_file()
    mode = stat.S_IMODE(os.stat(tmp_path / "vault.json").st_mode)
    assert mode == 0o600

    # Ensure vault.json does not contain plaintext KEK or DEK
    raw_vault = (tmp_path / "vault.json").read_text(encoding="utf-8")
    kek = kr.lookup()
    assert kek is not None
    assert base64.urlsafe_b64encode(kek).decode("ascii") not in raw_vault
    assert vault._dek_buf is not None
    assert base64.urlsafe_b64encode(bytes(vault._dek_buf)).decode("ascii") not in raw_vault

    pt = "Top secret MiniMax prompt with unicode: 夜の東京"
    aad = "keystone-v1:messages:m1:content"
    ct1 = vault.encrypt_str(pt, aad)
    ct2 = vault.encrypt_str(pt, aad)
    assert ct1.startswith(ENC_PREFIX)
    assert ct2.startswith(ENC_PREFIX)
    assert ct1 != ct2  # fresh 96-bit nonce each call
    assert pt not in ct1

    assert vault.decrypt_str(ct1, aad) == pt
    assert vault.decrypt_str(ct2, aad) == pt

    # Wrong AAD must fail authentication
    try:
        vault.decrypt_str(ct1, "keystone-v1:messages:m2:content")
        raise AssertionError("Expected VaultError on AAD mismatch")
    except VaultError:
        pass

    # Bit-flip tamper must fail authentication
    blob = bytearray(base64.urlsafe_b64decode(ct1[len(ENC_PREFIX):].encode("ascii")))
    blob[-1] ^= 0x01
    tampered = ENC_PREFIX + base64.urlsafe_b64encode(bytes(blob)).decode("ascii")
    try:
        vault.decrypt_str(tampered, aad)
        raise AssertionError("Expected VaultError on ciphertext tampering")
    except VaultError:
        pass

    # Lock zeroes key in RAM and blocks encrypt/decrypt
    dek_ref = vault._dek_buf
    vault.lock()
    assert not vault.is_unlocked
    assert all(b == 0 for b in dek_ref)
    try:
        vault.decrypt_str(ct1, aad)
        raise AssertionError("Expected VaultLockedError when vault is locked")
    except VaultLockedError:
        pass

    # Unlock via keyring restores access
    vault.unlock_or_init()
    assert vault.is_unlocked
    assert vault.decrypt_str(ct1, aad) == pt


def test_store_at_rest_encryption_search_branch_and_lock(tmp_path):
    kr = MemoryKeyring()
    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    db_path = tmp_path / "studio.db"
    st = StudioStore(db_path, vault=vault)
    try:
        secret_title = "SECRET_TITLE_CYBERPUNK_77"
        secret_prompt = "SECRET_USER_PROMPT_RAINY_ALLEY_99"
        secret_thinking = "SECRET_CHAIN_OF_THOUGHT_PLAN_88"
        secret_reply = "SECRET_ENHANCED_MINIMAX_PROMPT_66"
        secret_wf = "SECRET_WORKFLOW_POSITIVE_TEXT_55"
        secret_att = "SECRET_REFERENCE_FACE_44.png"

        conv = st.create_conversation(title=secret_title, h3_mode="REF2VA")
        att = st.save_attachment(
            {
                "kind": "image",
                "filename": secret_att,
                "mime": "image/png",
                "path": str(tmp_path / "att.png"),
                "thumb_path": "",
                "width": 64,
                "height": 64,
            }
        )
        st.update_conversation(conv["id"], ref_attachments=[att])
        m1 = st.add_message(conv["id"], "user", secret_prompt, attachments=[att])
        m2 = st.add_message(
            conv["id"],
            "assistant",
            secret_reply,
            reasoning=secret_thinking,
            h3_meta={"mode": "REF2VA", "enhanced_prompt": secret_reply},
            parent_id=m1["id"],
        )
        st.create_job(
            prompt_id="pid_enc_1",
            conversation_id=conv["id"],
            message_id=m2["id"],
            aspect_ratio="9:16",
            duration=8.0,
            mode="REF2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="off",
            workflow={"1": {"inputs": {"text": secret_wf}}},
            meta={"note": secret_reply},
        )
        st.update_job_by_prompt_id("pid_enc_1", error="SECRET_ERROR_TRACE_33")

        # Flush WAL and inspect raw DB file bytes on disk
        st._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        raw_bytes = db_path.read_bytes()
        for needle in (
            secret_title,
            secret_prompt,
            secret_thinking,
            secret_reply,
            secret_wf,
            secret_att,
            "SECRET_ERROR_TRACE_33",
        ):
            assert needle.encode("utf-8") not in raw_bytes, f"Plaintext leaked on disk: {needle}"

        # File permissions must be owner-only
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(tmp_path).st_mode) == 0o700

        # Decrypted reads & in-memory search work transparently
        found = st.list_conversations(query="cyberpunk_77")
        assert len(found) == 1
        assert found[0]["title"] == secret_title
        assert found[0]["ref_attachments"][0]["filename"] == secret_att

        msgs = st.list_messages(conv["id"])
        assert msgs[0]["content"] == secret_prompt
        assert msgs[1]["content"] == secret_reply
        assert msgs[1]["reasoning"] == secret_thinking

        # Branching re-encrypts with new row IDs/AADs cleanly
        branch = st.branch_from_message(m2["id"])
        assert branch is not None
        assert "(branch)" in branch["title"]
        b_msgs = st.list_messages(branch["id"])
        assert len(b_msgs) == 2
        assert b_msgs[1]["reasoning"] == secret_thinking

        # Locking vault blocks all chat reads/writes immediately
        vault.lock()
        try:
            st.list_conversations()
            raise AssertionError("Expected VaultLockedError on list_conversations while locked")
        except VaultLockedError:
            pass
        try:
            st.add_message(conv["id"], "user", "blocked")
            raise AssertionError("Expected VaultLockedError on add_message while locked")
        except VaultLockedError:
            pass
    finally:
        st.close()


def test_legacy_plaintext_db_migration_and_vacuum(tmp_path):
    db_path = tmp_path / "legacy.db"
    # Build a legacy plaintext SQLite DB matching the pre-encryption schema
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            h3_mode TEXT NOT NULL DEFAULT 'T2VA',
            ref_attachments_json TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            parent_conversation_id TEXT,
            branched_from_message_id TEXT
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            parent_id TEXT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            reasoning TEXT NOT NULL DEFAULT '',
            h3_meta_json TEXT NOT NULL DEFAULT '{}',
            metrics_json TEXT NOT NULL DEFAULT '{}',
            attachments_json TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL
        );
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            prompt_id TEXT UNIQUE,
            conversation_id TEXT,
            message_id TEXT,
            status TEXT NOT NULL,
            progress REAL NOT NULL DEFAULT 0.0,
            step INTEGER NOT NULL DEFAULT 0,
            total_steps INTEGER NOT NULL DEFAULT 8,
            aspect_ratio TEXT NOT NULL DEFAULT '9:16',
            duration REAL NOT NULL DEFAULT 8,
            mode TEXT NOT NULL DEFAULT 'T2VA',
            attention_preset TEXT NOT NULL DEFAULT 'curveattn_vsa_chunked',
            cache_preset TEXT NOT NULL DEFAULT 'off',
            workflow_json TEXT NOT NULL DEFAULT '{}',
            outputs_json TEXT NOT NULL DEFAULT '[]',
            meta_json TEXT NOT NULL DEFAULT '{}',
            error TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE attachments (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            filename TEXT NOT NULL,
            mime TEXT NOT NULL,
            path TEXT NOT NULL,
            thumb_path TEXT NOT NULL DEFAULT '',
            size_bytes INTEGER NOT NULL DEFAULT 0,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            duration_s REAL NOT NULL DEFAULT 0.0,
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO conversations VALUES ('c1', 'LEGACY_PLAIN_TITLE', 'T2VA', '[]', 1.0, 1.0, NULL, NULL)"
    )
    conn.execute(
        "INSERT INTO messages VALUES ('m1', 'c1', NULL, 'assistant', 'LEGACY_PLAIN_PROMPT', 'LEGACY_PLAIN_THINKING', ?, '{}', '[]', 1.0)",
        (json.dumps({"enhanced_prompt": "LEGACY_PLAIN_PROMPT"}),),
    )
    conn.execute(
        "INSERT INTO jobs VALUES ('j1', 'p1', 'c1', 'm1', 'done', 1.0, 8, 8, '9:16', 8.0, 'T2VA', 'curveattn_vsa_chunked', 'off', ?, '[]', '{}', 'LEGACY_PLAIN_ERR', 1.0, 1.0)",
        (json.dumps({"prompt": "LEGACY_PLAIN_WF"}),),
    )
    conn.execute(
        "INSERT INTO attachments VALUES ('a1', 'image', 'LEGACY_PLAIN_FILE.png', 'image/png', '/tmp/x.png', '', 10, 8, 8, 0.0, 1.0)"
    )
    conn.commit()
    conn.close()

    # Confirm plaintext is present before migration
    assert b"LEGACY_PLAIN_THINKING" in db_path.read_bytes()

    kr = MemoryKeyring()
    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    st = StudioStore(db_path, vault=vault)
    try:
        # Auto-migration + VACUUM must wipe every plaintext string from disk
        raw = db_path.read_bytes()
        for needle in (
            "LEGACY_PLAIN_TITLE",
            "LEGACY_PLAIN_PROMPT",
            "LEGACY_PLAIN_THINKING",
            "LEGACY_PLAIN_WF",
            "LEGACY_PLAIN_ERR",
            "LEGACY_PLAIN_FILE.png",
        ):
            assert needle.encode("utf-8") not in raw, f"Legacy plaintext remained after VACUUM: {needle}"

        # All data must decrypt accurately
        conv = st.get_conversation("c1")
        assert conv is not None and conv["title"] == "LEGACY_PLAIN_TITLE"
        msgs = st.list_messages("c1")
        assert msgs[0]["content"] == "LEGACY_PLAIN_PROMPT"
        assert msgs[0]["reasoning"] == "LEGACY_PLAIN_THINKING"
        job = st.get_job_by_prompt_id("p1")
        assert job is not None and job["workflow"]["prompt"] == "LEGACY_PLAIN_WF"
        assert job["error"] == "LEGACY_PLAIN_ERR"
        att = st.get_attachment("a1")
        assert att is not None and att["filename"] == "LEGACY_PLAIN_FILE.png"
    finally:
        st.close()


def test_vault_dek_rotation_rewraps_and_keeps_data(tmp_path):
    kr = MemoryKeyring()
    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    vault.unlock_or_init()
    ct = vault.encrypt_str("rotate-me", "keystone-v1:messages:m1:content")
    old_blob = (tmp_path / "vault.json").read_text(encoding="utf-8")
    new_id = vault.rotate_dek()
    assert new_id and vault.dek_id == new_id
    assert vault.key_version == 2
    assert vault.decrypt_str(ct, "keystone-v1:messages:m1:content") == "rotate-me"
    assert (tmp_path / "vault.json").read_text(encoding="utf-8") != old_blob
    assert new_id in (tmp_path / "vault.json").read_text(encoding="utf-8")


def test_metrics_and_outputs_encrypted_at_rest(tmp_path):
    kr = MemoryKeyring()
    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    st = StudioStore(tmp_path / "studio.db", vault=vault)
    try:
        conv = st.create_conversation(title="t")
        msg = st.add_message(conv["id"], "assistant", "hello", metrics={"tok": "SECRET_METRICS_123"})
        assert msg["metrics"] == {"tok": "SECRET_METRICS_123"}
        raw = (tmp_path / "studio.db").read_bytes()
        assert b"SECRET_METRICS_123" not in raw
        created_job = st.create_job(
            prompt_id="p9", conversation_id=conv["id"], message_id=msg["id"],
            aspect_ratio="9:16", duration=5.0, mode="T2VA",
            attention_preset="curveattn_vsa_chunked", cache_preset="off",
        )
        st.update_job_by_prompt_id("p9", outputs=[{"kind": "video", "tag": "SECRET_OUTPUT_456"}])
        job = st.get_job(created_job["id"])
        assert job is not None and job["outputs"] == [{"kind": "video", "tag": "SECRET_OUTPUT_456"}]
        assert b"SECRET_OUTPUT_456" not in (tmp_path / "studio.db").read_bytes()
    finally:
        st.close()


def test_vault_rotate_reencrypts_store_and_survives_relock(tmp_path):
    kr = MemoryKeyring()
    vault_file = tmp_path / "vault.json"
    db_file = tmp_path / "studio.db"
    vault = VaultManager(vault_file, keyring=kr)
    st = StudioStore(db_file, vault=vault)
    try:
        conv = st.create_conversation(title="ROTATE_TITLE_XYZ")
        msg = st.add_message(
            conv["id"],
            "assistant",
            "ROTATE_PROMPT_XYZ",
            reasoning="ROTATE_THINK_XYZ",
            metrics={"tok": 42},
        )
        att = st.save_attachment(
            {
                "filename": "ROTATE_ATT_XYZ.png",
                "kind": "image",
                "mime": "image/png",
                "path": "/tmp/fake.png",
            }
        )
        job = st.create_job(
            prompt_id="p_rot",
            conversation_id=conv["id"],
            message_id=msg["id"],
            aspect_ratio="16:9",
            duration=5.0,
            mode="T2VA",
            attention_preset="curveattn_vsa_chunked",
            cache_preset="off",
            workflow={"prompt": "ROTATE_WF_XYZ"},
        )
        old_dek_id = vault.dek_id
        new_dek_id = vault.rotate_dek()
        assert new_dek_id != old_dek_id
        count = st.reencrypt_all()
        assert count >= 8
    finally:
        st.close()

    # Fresh VaultManager + StudioStore after lock/unlock must read everything cleanly
    vault2 = VaultManager(vault_file, keyring=kr)
    st2 = StudioStore(db_file, vault=vault2)
    try:
        assert vault2.dek_id == new_dek_id
        assert st2.get_conversation(conv["id"])["title"] == "ROTATE_TITLE_XYZ"
        msgs = st2.list_messages(conv["id"])
        assert msgs[0]["content"] == "ROTATE_PROMPT_XYZ"
        assert msgs[0]["reasoning"] == "ROTATE_THINK_XYZ"
        assert st2.get_attachment(att["id"])["filename"] == "ROTATE_ATT_XYZ.png"
        assert st2.get_job(job["id"])["workflow"]["prompt"] == "ROTATE_WF_XYZ"
        raw = db_file.read_bytes()
        for needle in (b"ROTATE_TITLE_XYZ", b"ROTATE_PROMPT_XYZ", b"ROTATE_THINK_XYZ", b"ROTATE_ATT_XYZ.png", b"ROTATE_WF_XYZ"):
            assert needle not in raw
    finally:
        st2.close()



def test_vault_hf_token_secret_encryption_lock_and_rotation(tmp_path):
    kr = MemoryKeyring()
    vault_file = tmp_path / "vault.json"
    db_file = tmp_path / "studio.db"
    vault = VaultManager(vault_file, keyring=kr)
    st = StudioStore(db_file, vault=vault)
    try:
        secret_tok = "hf_test_token_SECRET_987654321"
        st.set_secret("hf_token", secret_tok)
        assert st.get_secret("hf_token") == secret_tok
        status = st.has_secret("hf_token")
        assert status["configured"] is True
        assert secret_tok not in status["hint"]
        assert secret_tok.encode("utf-8") not in db_file.read_bytes()

        # Lock enforces VaultLockedError on get_secret and has_secret
        vault.lock()
        try:
            st.get_secret("hf_token")
            raise AssertionError("Expected VaultLockedError on get_secret while locked")
        except VaultLockedError:
            pass
        try:
            st.has_secret("hf_token")
            raise AssertionError("Expected VaultLockedError on has_secret while locked")
        except VaultLockedError:
            pass

        # Unlock + rotate DEK re-encrypts secrets cleanly
        vault.unlock_or_init()
        old_id = vault.dek_id
        new_id = vault.rotate_dek()
        assert new_id != old_id
        st.reencrypt_all()
        assert st.get_secret("hf_token") == secret_tok
        assert secret_tok.encode("utf-8") not in db_file.read_bytes()
    finally:
        st.close()


def test_secret_tool_keyring_falls_back_to_old_desktop_provider_and_mirrors(tmp_path):
    # Fake secret-tool: the key only exists on the KDE bus name, as after a Plasma -> COSMIC/GNOME switch.
    from server.vault import SecretToolKeyring

    key = os.urandom(32)
    store_log = tmp_path / "stored"
    fake = tmp_path / "secret-tool"
    fake.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = store ]; then cat > "{store_log}"; exit 0; fi\n'
        f'if [ "$1" = lookup ] && [ "$SECRET_SERVICE_BUS_NAME" = org.kde.ksecretd ]; then '
        f'printf %s "{base64.urlsafe_b64encode(key).decode()}"; exit 0; fi\n'
        "exit 1\n"
    )
    fake.chmod(0o755)
    kr = SecretToolKeyring()
    kr._bin = str(fake)

    assert kr.lookup() == key
    assert base64.urlsafe_b64decode(store_log.read_text()) == key

    vault = VaultManager(tmp_path / "vault.json", keyring=kr)
    vault.unlock_or_init()
    assert vault.is_unlocked
