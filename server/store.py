"""Encrypted-at-rest SQLite persistence for conversations, messages, reasoning, attachments, and H3 jobs."""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from server.vault import VaultError, VaultLockedError, VaultManager


class StudioStore:
    def __init__(self, db_path: str | Path, vault: VaultManager | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self.vault: VaultManager = vault or VaultManager(self.db_path.parent / "vault.json")
        if not self.vault.is_unlocked:
            try:
                self.vault.unlock_or_init()
            except VaultError:
                pass

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA secure_delete = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()
        self._enforce_file_perms()
        if self.vault.is_unlocked:
            self.migrate_plaintext_to_encrypted()

    def close(self) -> None:
        self._conn.close()

    def _enforce_file_perms(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            if p.exists():
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass

    @staticmethod
    def _aad(table: str, row_id: str, col: str) -> str:
        return f"keystone-v1:{table}:{row_id}:{col}"

    def _enc(self, table: str, row_id: str, col: str, text: str) -> str:
        return self.vault.encrypt_str(text, self._aad(table, row_id, col))

    def _dec(self, table: str, row_id: str, col: str, value: str, *, allow_plaintext: bool = False) -> str:
        return self.vault.decrypt_str(value, self._aad(table, row_id, col), allow_plaintext=allow_plaintext)

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                preset TEXT NOT NULL DEFAULT 'auto_official',
                h3_mode TEXT NOT NULL DEFAULT 'REF2VA',
                unet_name TEXT NOT NULL DEFAULT '',
                attention_preset TEXT NOT NULL DEFAULT 'h3_auto',
                cache_preset TEXT NOT NULL DEFAULT 'off',
                ref_attachments_json TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                parent_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                reasoning TEXT NOT NULL DEFAULT '',
                h3_meta_json TEXT NOT NULL DEFAULT '',
                attachments_json TEXT NOT NULL DEFAULT '',
                metrics_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                kind TEXT NOT NULL,
                mime TEXT NOT NULL,
                path TEXT NOT NULL,
                thumb_path TEXT NOT NULL DEFAULT '',
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                duration_s REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                prompt_id TEXT NOT NULL DEFAULT '',
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'queued',
                step INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 0,
                batch_index INTEGER NOT NULL DEFAULT 1,
                batch_total INTEGER NOT NULL DEFAULT 1,
                aspect_ratio TEXT NOT NULL DEFAULT '9:16',
                duration REAL NOT NULL DEFAULT 8,
                mode TEXT NOT NULL DEFAULT 'REF2VA',
                attention_preset TEXT NOT NULL DEFAULT '',
                cache_preset TEXT NOT NULL DEFAULT '',
                workflow_json TEXT NOT NULL DEFAULT '',
                meta_json TEXT NOT NULL DEFAULT '',
                outputs_json TEXT NOT NULL DEFAULT '[]',
                error TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                finished_at REAL NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS secrets (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS subjects (
                id TEXT PRIMARY KEY,
                data_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_jobs_prompt ON jobs(prompt_id);
            CREATE INDEX IF NOT EXISTS idx_jobs_conv ON jobs(conversation_id, created_at);
            """
        )
        # Idempotent migration for existing databases
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(conversations)").fetchall()}
        if "ref_attachments_json" not in cols:
            self._conn.execute("ALTER TABLE conversations ADD COLUMN ref_attachments_json TEXT NOT NULL DEFAULT ''")
        if "ref_subjects_json" not in cols:
            self._conn.execute("ALTER TABLE conversations ADD COLUMN ref_subjects_json TEXT NOT NULL DEFAULT ''")
        self._conn.commit()

    def migrate_plaintext_to_encrypted(self) -> int:
        """Encrypt any legacy plaintext sensitive columns in-place and VACUUM to wipe residual pages."""
        if not self.vault.is_unlocked:
            raise VaultLockedError("Cannot migrate plaintext rows while vault is locked.")
        specs = (
            ("conversations", ("title", "ref_attachments_json", "ref_subjects_json")),
            ("messages", ("content", "reasoning", "h3_meta_json", "attachments_json", "metrics_json")),
            ("jobs", ("workflow_json", "meta_json", "outputs_json", "error")),
            ("attachments", ("filename",)),
            ("secrets", ("value",)),
            ("subjects", ("data_json",)),
        )
        migrated_fields = 0
        for table, columns in specs:
            id_col = "key" if table == "secrets" else "id"
            col_sql = ", ".join(columns)
            rows = self._conn.execute(f"SELECT {id_col} AS row_id, {col_sql} FROM {table}").fetchall()
            for r in rows:
                row_id = str(r["row_id"])
                updates: dict[str, str] = {}
                for col in columns:
                    val = r[col]
                    if isinstance(val, str) and val and not self.vault.is_encrypted(val):
                        updates[col] = self._enc(table, row_id, col, val)
                        migrated_fields += 1
                if updates:
                    set_sql = ", ".join(f"{k} = ?" for k in updates)
                    self._conn.execute(f"UPDATE {table} SET {set_sql} WHERE {id_col} = ?", (*updates.values(), row_id))
        if migrated_fields > 0:
            self._conn.commit()
            # Truncate WAL and rebuild database file so zero plaintext pages linger on disk
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.execute("VACUUM")
            self._enforce_file_perms()
        return migrated_fields

    def reencrypt_all(self) -> int:
        """Decrypt and re-encrypt all protected fields under the current active DEK, then VACUUM."""
        if not self.vault.is_unlocked:
            raise VaultLockedError("Cannot re-encrypt rows while vault is locked.")
        specs = (
            ("conversations", ("title", "ref_attachments_json", "ref_subjects_json")),
            ("messages", ("content", "reasoning", "h3_meta_json", "attachments_json", "metrics_json")),
            ("jobs", ("workflow_json", "meta_json", "outputs_json", "error")),
            ("attachments", ("filename",)),
            ("secrets", ("value",)),
            ("subjects", ("data_json",)),
        )
        reencrypted = 0
        for table, columns in specs:
            id_col = "key" if table == "secrets" else "id"
            col_sql = ", ".join(columns)
            rows = self._conn.execute(f"SELECT {id_col} AS row_id, {col_sql} FROM {table}").fetchall()
            for r in rows:
                row_id = str(r["row_id"])
                updates: dict[str, str] = {}
                for col in columns:
                    val = r[col]
                    if isinstance(val, str) and val:
                        pt = self._dec(table, row_id, col, val, allow_plaintext=True)
                        updates[col] = self._enc(table, row_id, col, pt)
                        reencrypted += 1
                if updates:
                    set_sql = ", ".join(f"{k} = ?" for k in updates)
                    self._conn.execute(f"UPDATE {table} SET {set_sql} WHERE {id_col} = ?", (*updates.values(), row_id))
        if reencrypted > 0:
            self._conn.commit()
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.execute("VACUUM")
            self._enforce_file_perms()
        return reencrypted

    # ---------- Conversations ----------

    def _hydrate_conversation(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        cid = str(d["id"])
        d["title"] = self._dec("conversations", cid, "title", d.get("title") or "")
        raw_refs = self._dec("conversations", cid, "ref_attachments_json", d.pop("ref_attachments_json", "") or "")
        try:
            d["ref_attachments"] = json.loads(raw_refs) if raw_refs else []
        except (TypeError, json.JSONDecodeError):
            d["ref_attachments"] = []
        raw_subj = self._dec("conversations", cid, "ref_subjects_json", d.pop("ref_subjects_json", "") or "")
        try:
            d["ref_subject_ids"] = [str(x) for x in json.loads(raw_subj)] if raw_subj else []
        except (TypeError, json.JSONDecodeError):
            d["ref_subject_ids"] = []
        return d

    def create_conversation(
        self,
        title: str = "New chat",
        preset: str = "auto_official",
        h3_mode: str = "REF2VA",
        unet_name: str = "",
        attention_preset: str = "h3_auto",
        cache_preset: str = "off",
        ref_attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        now = time.time()
        enc_title = self._enc("conversations", cid, "title", title)
        enc_refs = self._enc("conversations", cid, "ref_attachments_json", json.dumps(ref_attachments or []))
        self._conn.execute(
            """INSERT INTO conversations
               (id, title, preset, h3_mode, unet_name, attention_preset, cache_preset, ref_attachments_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cid,
                enc_title,
                preset,
                h3_mode,
                unet_name,
                attention_preset,
                cache_preset,
                enc_refs,
                now,
                now,
            ),
        )
        self._conn.commit()
        return self.get_conversation(cid)  # type: ignore[return-value]

    def get_conversation(self, cid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        return self._hydrate_conversation(row) if row else None

    def list_conversations(self, query: str = "") -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """SELECT c.*, (SELECT COUNT(*) FROM jobs j WHERE j.conversation_id = c.id) AS job_count
               FROM conversations c ORDER BY c.updated_at DESC"""
        ).fetchall()
        convs = [self._hydrate_conversation(r) for r in rows]
        needle = query.strip().lower()
        if not needle:
            return convs
        matched: list[dict[str, Any]] = []
        for c in convs:
            if needle in (c.get("title") or "").lower():
                matched.append(c)
                continue
            m_rows = self._conn.execute(
                "SELECT id, content FROM messages WHERE conversation_id = ?",
                (c["id"],),
            ).fetchall()
            for mr in m_rows:
                pt = self._dec("messages", str(mr["id"]), "content", mr["content"] or "")
                if needle in pt.lower():
                    matched.append(c)
                    break
        return matched

    def update_conversation(self, cid: str, **fields: Any) -> dict[str, Any] | None:
        allowed_plain = {"preset", "h3_mode", "unet_name", "attention_preset", "cache_preset"}
        updates: dict[str, Any] = {k: v for k, v in fields.items() if k in allowed_plain}
        if "title" in fields:
            updates["title"] = self._enc("conversations", cid, "title", str(fields["title"] or ""))
        if "ref_attachments" in fields:
            updates["ref_attachments_json"] = self._enc(
                "conversations", cid, "ref_attachments_json", json.dumps(fields["ref_attachments"] or [])
            )
        if "ref_subject_ids" in fields:
            updates["ref_subjects_json"] = self._enc(
                "conversations", cid, "ref_subjects_json", json.dumps([str(x) for x in fields["ref_subject_ids"] or []])
            )
        if not updates:
            return self.get_conversation(cid)
        updates["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in updates)
        self._conn.execute(f"UPDATE conversations SET {cols} WHERE id = ?", (*updates.values(), cid))
        self._conn.commit()
        return self.get_conversation(cid)

    def delete_conversation(self, cid: str) -> bool:
        cur = self._conn.execute("DELETE FROM conversations WHERE id = ?", (cid,))
        self._conn.commit()
        return cur.rowcount > 0

    # ---------- Messages ----------

    def _hydrate_message(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        mid = str(d["id"])
        d["content"] = self._dec("messages", mid, "content", d.get("content") or "")
        d["reasoning"] = self._dec("messages", mid, "reasoning", d.get("reasoning") or "")
        raw_meta = self._dec("messages", mid, "h3_meta_json", d.pop("h3_meta_json", "") or "")
        raw_atts = self._dec("messages", mid, "attachments_json", d.pop("attachments_json", "") or "")
        raw_metrics = self._dec("messages", mid, "metrics_json", d.pop("metrics_json", "") or "", allow_plaintext=True)
        d["h3_meta"] = json.loads(raw_meta) if raw_meta else {}
        d["attachments"] = json.loads(raw_atts) if raw_atts else []
        d["metrics"] = json.loads(raw_metrics) if raw_metrics else {}
        return d

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        reasoning: str = "",
        h3_meta: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
        parent_id: str | None = None,
    ) -> dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = time.time()
        self._conn.execute(
            """INSERT INTO messages
               (id, conversation_id, parent_id, role, content, reasoning, h3_meta_json, attachments_json, metrics_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                mid,
                conversation_id,
                parent_id,
                role,
                self._enc("messages", mid, "content", content or ""),
                self._enc("messages", mid, "reasoning", reasoning or ""),
                self._enc("messages", mid, "h3_meta_json", json.dumps(h3_meta or {})),
                self._enc("messages", mid, "attachments_json", json.dumps(attachments or [])),
                self._enc("messages", mid, "metrics_json", json.dumps(metrics or {})),
                now,
            ),
        )
        self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        self._conn.commit()
        return self.get_message(mid)  # type: ignore[return-value]

    def get_message(self, mid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
        return self._hydrate_message(row) if row else None

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
        return [self._hydrate_message(r) for r in rows]

    def update_message(
        self,
        mid: str,
        *,
        content: str | None = None,
        h3_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        cur = self.get_message(mid)
        if not cur:
            return None
        new_content = content if content is not None else cur["content"]
        new_meta = h3_meta if h3_meta is not None else cur["h3_meta"]
        self._conn.execute(
            "UPDATE messages SET content = ?, h3_meta_json = ? WHERE id = ?",
            (
                self._enc("messages", mid, "content", new_content),
                self._enc("messages", mid, "h3_meta_json", json.dumps(new_meta)),
                mid,
            ),
        )
        self._conn.commit()
        return self.get_message(mid)

    def delete_message(self, mid: str) -> bool:
        cur = self._conn.execute("DELETE FROM messages WHERE id = ?", (mid,))
        self._conn.commit()
        return cur.rowcount > 0

    def branch_from_message(self, mid: str) -> dict[str, Any] | None:
        msg = self.get_message(mid)
        if not msg:
            return None
        orig_conv = self.get_conversation(msg["conversation_id"])
        if not orig_conv:
            return None
        new_conv = self.create_conversation(
            title=f"{orig_conv['title']} (branch)",
            preset=orig_conv["preset"],
            h3_mode=orig_conv["h3_mode"],
            unet_name=orig_conv["unet_name"],
            attention_preset=orig_conv["attention_preset"],
            cache_preset=orig_conv["cache_preset"],
            ref_attachments=orig_conv.get("ref_attachments") or [],
        )
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND created_at <= ? ORDER BY created_at ASC",
            (msg["conversation_id"], msg["created_at"]),
        ).fetchall()
        prev_id = None
        for r in rows:
            hm = self._hydrate_message(r)
            created = self.add_message(
                new_conv["id"],
                hm["role"],
                hm["content"],
                reasoning=hm["reasoning"],
                h3_meta=hm["h3_meta"],
                attachments=hm["attachments"],
                metrics=hm["metrics"],
                parent_id=prev_id,
            )
            prev_id = created["id"]
        return new_conv

    # ---------- Attachments ----------

    def _hydrate_attachment(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        aid = str(d["id"])
        d["filename"] = self._dec("attachments", aid, "filename", d.get("filename") or "")
        return d

    def save_attachment(self, att: dict[str, Any]) -> dict[str, Any]:
        aid = att.get("id") or f"att_{uuid.uuid4().hex[:12]}"
        now = time.time()
        self._conn.execute(
            """INSERT INTO attachments
               (id, filename, kind, mime, path, thumb_path, width, height, duration_s, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                aid,
                self._enc("attachments", aid, "filename", str(att["filename"])),
                att["kind"],
                att["mime"],
                att["path"],
                att.get("thumb_path", ""),
                int(att.get("width", 0)),
                int(att.get("height", 0)),
                float(att.get("duration_s", 0.0)),
                now,
            ),
        )
        self._conn.commit()
        return self.get_attachment(aid)  # type: ignore[return-value]

    def get_attachment(self, aid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM attachments WHERE id = ?", (aid,)).fetchone()
        return self._hydrate_attachment(row) if row else None

    def get_attachments(self, ids: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for aid in ids:
            item = self.get_attachment(aid)
            if item:
                out.append(item)
        return out

    # ---------- Jobs ----------

    def _hydrate_job(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        jid = str(d["id"])
        raw_wf = self._dec("jobs", jid, "workflow_json", d.pop("workflow_json", "") or "")
        raw_meta = self._dec("jobs", jid, "meta_json", d.pop("meta_json", "") or "")
        raw_outputs = self._dec("jobs", jid, "outputs_json", d.pop("outputs_json", "") or "", allow_plaintext=True)
        d["workflow"] = json.loads(raw_wf) if raw_wf else {}
        d["meta"] = json.loads(raw_meta) if raw_meta else {}
        d["error"] = self._dec("jobs", jid, "error", d.get("error") or "")
        d["outputs"] = json.loads(raw_outputs) if raw_outputs else []
        return d

    def create_job(
        self,
        *,
        prompt_id: str,
        conversation_id: str,
        message_id: str,
        aspect_ratio: str,
        duration: float,
        mode: str,
        attention_preset: str,
        cache_preset: str,
        batch_index: int = 1,
        batch_total: int = 1,
        total_steps: int = 6,
        workflow: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        jid = f"job_{uuid.uuid4().hex[:12]}"
        now = time.time()
        self._conn.execute(
            """INSERT INTO jobs
               (id, prompt_id, conversation_id, message_id, status, step, total_steps,
                batch_index, batch_total, aspect_ratio, duration, mode,
                attention_preset, cache_preset, workflow_json, meta_json, outputs_json, error, created_at)
               VALUES (?, ?, ?, ?, 'queued', 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)""",
            (
                jid,
                prompt_id,
                conversation_id,
                message_id,
                int(total_steps),
                int(batch_index),
                int(batch_total),
                aspect_ratio,
                round(float(duration), 2),
                mode,
                attention_preset,
                cache_preset,
                self._enc("jobs", jid, "workflow_json", json.dumps(workflow or {})),
                self._enc("jobs", jid, "meta_json", json.dumps(meta or {})),
                self._enc("jobs", jid, "outputs_json", "[]"),
                now,
            ),
        )
        self._conn.commit()
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, jid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
        return self._hydrate_job(row) if row else None

    def get_job_by_prompt_id(self, prompt_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE prompt_id = ?", (prompt_id,)).fetchone()
        return self._hydrate_job(row) if row else None

    def list_jobs(self, conversation_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if conversation_id:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE conversation_id = ? ORDER BY created_at DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._hydrate_job(r) for r in rows]

    def update_job_by_prompt_id(self, prompt_id: str, **fields: Any) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT id FROM jobs WHERE prompt_id = ?", (prompt_id,)).fetchone()
        if not row:
            return None
        jid = str(row["id"])
        mapping = {
            "status": "status",
            "step": "step",
            "total_steps": "total_steps",
            "finished_at": "finished_at",
        }
        updates: dict[str, Any] = {}
        for k, col in mapping.items():
            if k in fields:
                updates[col] = fields[k]
        if "error" in fields:
            updates["error"] = self._enc("jobs", jid, "error", str(fields["error"] or ""))
        if "outputs" in fields:
            updates["outputs_json"] = self._enc("jobs", jid, "outputs_json", json.dumps(fields["outputs"]))
        if not updates:
            return self.get_job(jid)
        cols = ", ".join(f"{k} = ?" for k in updates)
        self._conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*updates.values(), jid))
        self._conn.commit()
        return self.get_job(jid)

    # ---------- Encrypted Secrets (e.g. HF_TOKEN) ----------

    def set_secret(self, key: str, plaintext: str) -> None:
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("Secret key is required.")
        if not plaintext:
            self.delete_secret(clean_key)
            return
        enc_val = self._enc("secrets", clean_key, "value", plaintext)
        now = time.time()
        self._conn.execute(
            """INSERT INTO secrets (key, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
            (clean_key, enc_val, now),
        )
        self._conn.commit()
        self._enforce_file_perms()

    def get_secret(self, key: str) -> str | None:
        clean_key = str(key or "").strip()
        row = self._conn.execute("SELECT value FROM secrets WHERE key = ?", (clean_key,)).fetchone()
        if not row:
            return None
        return self._dec("secrets", clean_key, "value", str(row["value"] or ""))

    def delete_secret(self, key: str) -> bool:
        cur = self._conn.execute("DELETE FROM secrets WHERE key = ?", (str(key or "").strip(),))
        self._conn.commit()
        return cur.rowcount > 0

    def has_secret(self, key: str) -> dict[str, Any]:
        clean_key = str(key or "").strip()
        row = self._conn.execute("SELECT value, updated_at FROM secrets WHERE key = ?", (clean_key,)).fetchone()
        if not row:
            return {"configured": False, "hint": ""}
        if not self.vault.is_unlocked:
            raise VaultLockedError("Vault is locked.")
        pt = self._dec("secrets", clean_key, "value", str(row["value"] or ""))
        hint = f"{pt[:5]}…{pt[-4:]}" if len(pt) > 10 else "••••"
        return {"configured": bool(pt), "hint": hint, "updated_at": float(row["updated_at"])}

    def reset_all(self, include_subjects: bool = False) -> dict[str, int]:
        """Wipe all conversations, messages, jobs, attachments, and secrets while keeping vault DEK intact.

        Reference Cluster subjects survive unless ``include_subjects`` is set."""
        if not self.vault.is_unlocked:
            raise VaultLockedError("Vault is locked.")
        counts: dict[str, int] = {}
        tables = ["messages", "jobs", "conversations", "attachments", "secrets"]
        if include_subjects:
            tables.append("subjects")
        for tbl in tables:
            row = self._conn.execute(f"SELECT COUNT(*) AS n FROM {tbl}").fetchone()
            counts[tbl] = int(row["n"] or 0) if row else 0
            self._conn.execute(f"DELETE FROM {tbl}")
        self._conn.commit()
        try:
            self._conn.execute("VACUUM")
        except Exception:
            pass
        self._enforce_file_perms()
        return counts

    # ---------- Reference Cluster subjects ----------

    def _hydrate_subject(self, row: sqlite3.Row) -> dict[str, Any]:
        sid = str(row["id"])
        raw = self._dec("subjects", sid, "data_json", row["data_json"] or "")
        try:
            data = json.loads(raw) if raw else {}
        except (TypeError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.update({"id": sid, "created_at": float(row["created_at"]), "updated_at": float(row["updated_at"])})
        data.setdefault("members", [])
        return data

    def list_subjects(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM subjects ORDER BY updated_at DESC").fetchall()
        return [self._hydrate_subject(r) for r in rows]

    def get_subject(self, sid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM subjects WHERE id = ?", (sid,)).fetchone()
        return self._hydrate_subject(row) if row else None

    def save_subject(self, data: dict[str, Any]) -> dict[str, Any]:
        """Insert or replace a subject; everything but the id and timestamps is encrypted."""
        sid = str(data.get("id") or f"subj_{uuid.uuid4().hex[:12]}")
        payload = {k: v for k, v in data.items() if k not in ("id", "created_at", "updated_at")}
        now = time.time()
        enc = self._enc("subjects", sid, "data_json", json.dumps(payload))
        cur = self._conn.execute("UPDATE subjects SET data_json = ?, updated_at = ? WHERE id = ?", (enc, now, sid))
        if cur.rowcount == 0:
            self._conn.execute(
                "INSERT INTO subjects (id, data_json, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, enc, now, now),
            )
        self._conn.commit()
        return self.get_subject(sid)  # type: ignore[return-value]

    def delete_subject(self, sid: str) -> bool:
        cur = self._conn.execute("DELETE FROM subjects WHERE id = ?", (sid,))
        self._conn.commit()
        return cur.rowcount > 0
