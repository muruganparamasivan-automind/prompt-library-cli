"""
Prompt Store
Versioned, tagged, searchable SQLite-backed storage for all prompt assets.
Full version history, diffing, branching, and rollback.
"""

import sqlite3
import json
import uuid
import hashlib
import os
import difflib
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field, asdict
from src.utils.logger import get_logger

logger = get_logger(__name__)

DB_PATH = os.getenv("PROMPT_LIB_DB", os.path.expanduser("~/.prompt-library/prompts.db"))


@dataclass
class Prompt:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    slug: str = ""                  # URL-safe unique identifier
    content: str = ""               # The actual prompt text
    system: str = ""                # System prompt (optional)
    description: str = ""
    version: str = "1.0.0"
    tags: list = field(default_factory=list)
    models: list = field(default_factory=list)   # Compatible models
    variables: list = field(default_factory=list) # {{variable}} placeholders
    author: str = ""
    category: str = "general"       # general|coding|writing|analysis|creative|system
    is_active: bool = True
    parent_id: Optional[str] = None  # For versioning
    content_hash: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    run_count: int = 0
    avg_score: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.slug and self.name:
            import re
            self.slug = re.sub(r'[^a-z0-9-]', '-', self.name.lower()).strip('-')
        if not self.content_hash and self.content:
            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]
        self._extract_variables()

    def _extract_variables(self):
        import re
        if self.content:
            found = re.findall(r'\{\{(\w+)\}\}', self.content)
            if self.system:
                found += re.findall(r'\{\{(\w+)\}\}', self.system)
            self.variables = list(dict.fromkeys(found))

    def render(self, variables: dict) -> tuple[str, str]:
        """Render prompt with variable substitution. Returns (content, system)."""
        content = self.content
        system = self.system
        for key, value in variables.items():
            content = content.replace(f"{{{{{key}}}}}", str(value))
            system = system.replace(f"{{{{{key}}}}}", str(value))
        return content, system

    def bump_version(self, bump: str = "patch") -> str:
        """Bump semantic version. Returns new version string."""
        parts = [int(x) for x in self.version.split(".")]
        if bump == "major":
            parts = [parts[0] + 1, 0, 0]
        elif bump == "minor":
            parts = [parts[0], parts[1] + 1, 0]
        else:
            parts = [parts[0], parts[1], parts[2] + 1]
        return ".".join(str(p) for p in parts)


class PromptStore:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS prompts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    slug TEXT NOT NULL,
                    content TEXT NOT NULL,
                    system TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    version TEXT DEFAULT '1.0.0',
                    tags TEXT DEFAULT '[]',
                    models TEXT DEFAULT '[]',
                    variables TEXT DEFAULT '[]',
                    author TEXT DEFAULT '',
                    category TEXT DEFAULT 'general',
                    is_active INTEGER DEFAULT 1,
                    parent_id TEXT,
                    content_hash TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    run_count INTEGER DEFAULT 0,
                    avg_score REAL,
                    metadata TEXT DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_slug ON prompts(slug);
                CREATE INDEX IF NOT EXISTS idx_category ON prompts(category);
                CREATE INDEX IF NOT EXISTS idx_tags ON prompts(tags);
                CREATE INDEX IF NOT EXISTS idx_active ON prompts(is_active);

                CREATE TABLE IF NOT EXISTS prompt_runs (
                    run_id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    variables TEXT DEFAULT '{}',
                    rendered_content TEXT,
                    response TEXT,
                    latency_ms INTEGER DEFAULT 0,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0,
                    score REAL,
                    feedback TEXT,
                    success INTEGER DEFAULT 1,
                    error TEXT,
                    run_at TEXT NOT NULL,
                    FOREIGN KEY (prompt_id) REFERENCES prompts(id)
                );
                CREATE INDEX IF NOT EXISTS idx_runs_prompt ON prompt_runs(prompt_id);
                CREATE INDEX IF NOT EXISTS idx_runs_model ON prompt_runs(model);

                CREATE TABLE IF NOT EXISTS prompt_versions (
                    version_id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    content TEXT NOT NULL,
                    system TEXT DEFAULT '',
                    change_note TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (prompt_id) REFERENCES prompts(id)
                );
                CREATE INDEX IF NOT EXISTS idx_versions ON prompt_versions(prompt_id, version);

                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    prompt_ids TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
            """)
            conn.commit()
        logger.debug(f"PromptStore initialized: {self.db_path}")

    # ── CRUD ───────────────────────────────────────────────────────────────────
    def save(self, prompt: Prompt, change_note: str = "") -> Prompt:
        """Save or update a prompt. Auto-snapshots previous version."""
        with self._conn() as conn:
            existing = conn.execute("SELECT * FROM prompts WHERE slug=?", (prompt.slug,)).fetchone()

            if existing:
                # Archive current version
                conn.execute("""
                    INSERT OR IGNORE INTO prompt_versions
                    (version_id, prompt_id, version, content, system, change_note, created_at)
                    VALUES (?,?,?,?,?,?,?)
                """, (str(uuid.uuid4())[:8], existing["id"], existing["version"],
                      existing["content"], existing["system"] or "", change_note,
                      datetime.now(timezone.utc).isoformat()))
                prompt.id = existing["id"]
                prompt.run_count = existing["run_count"]
                prompt.created_at = existing["created_at"]
                prompt.updated_at = datetime.now(timezone.utc).isoformat()
                prompt.content_hash = hashlib.sha256(prompt.content.encode()).hexdigest()[:16]

            conn.execute("""
                INSERT OR REPLACE INTO prompts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (prompt.id, prompt.name, prompt.slug, prompt.content, prompt.system,
                  prompt.description, prompt.version, json.dumps(prompt.tags),
                  json.dumps(prompt.models), json.dumps(prompt.variables),
                  prompt.author, prompt.category, int(prompt.is_active), prompt.parent_id,
                  prompt.content_hash, prompt.created_at, prompt.updated_at,
                  prompt.run_count, prompt.avg_score, json.dumps(prompt.metadata)))
            conn.commit()

        logger.info(f"Saved prompt: {prompt.slug} v{prompt.version}")
        return prompt

    def get(self, identifier: str) -> Optional[Prompt]:
        """Get prompt by ID or slug."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM prompts WHERE id=? OR slug=?", (identifier, identifier)
            ).fetchone()
        return self._row_to_prompt(row) if row else None

    def list(
        self,
        category: Optional[str] = None,
        tag: Optional[str] = None,
        model: Optional[str] = None,
        search: Optional[str] = None,
        active_only: bool = True,
        limit: int = 50,
        sort_by: str = "updated_at",
    ) -> list[Prompt]:
        clauses = []
        params = []
        if active_only:
            clauses.append("is_active=1")
        if category:
            clauses.append("category=?"); params.append(category)
        if tag:
            clauses.append("tags LIKE ?"); params.append(f'%"{tag}"%')
        if model:
            clauses.append("models LIKE ?"); params.append(f'%{model}%')
        if search:
            clauses.append("(name LIKE ? OR description LIKE ? OR content LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        valid_sorts = {"updated_at", "created_at", "name", "run_count", "avg_score", "version"}
        order = sort_by if sort_by in valid_sorts else "updated_at"

        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM prompts {where} ORDER BY {order} DESC LIMIT ?",
                params + [limit]
            ).fetchall()
        return [self._row_to_prompt(r) for r in rows]

    def delete(self, identifier: str, hard: bool = False) -> bool:
        with self._conn() as conn:
            if hard:
                conn.execute("DELETE FROM prompts WHERE id=? OR slug=?", (identifier, identifier))
            else:
                conn.execute("UPDATE prompts SET is_active=0 WHERE id=? OR slug=?", (identifier, identifier))
            conn.commit()
        return True

    def get_versions(self, identifier: str) -> list[dict]:
        """Get full version history for a prompt."""
        prompt = self.get(identifier)
        if not prompt:
            return []
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM prompt_versions WHERE prompt_id=? ORDER BY created_at DESC",
                (prompt.id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def diff(self, identifier: str, version1: str = None, version2: str = None) -> str:
        """Show diff between two versions of a prompt."""
        prompt = self.get(identifier)
        if not prompt:
            return f"Prompt not found: {identifier}"

        with self._conn() as conn:
            versions = conn.execute(
                "SELECT * FROM prompt_versions WHERE prompt_id=? ORDER BY created_at",
                (prompt.id,)
            ).fetchall()

        if not versions:
            return "No version history available"

        v1_content = versions[-1]["content"] if not version1 else next(
            (v["content"] for v in versions if v["version"] == version1), versions[-1]["content"])
        v2_content = prompt.content  # Current version

        diff = difflib.unified_diff(
            v1_content.splitlines(keepends=True),
            v2_content.splitlines(keepends=True),
            fromfile=f"v{version1 or versions[-1]['version']}",
            tofile=f"v{prompt.version} (current)",
            lineterm="",
        )
        return "".join(diff) or "No differences found"

    def rollback(self, identifier: str, to_version: str) -> Optional[Prompt]:
        """Roll back a prompt to a specific version."""
        prompt = self.get(identifier)
        if not prompt:
            return None
        with self._conn() as conn:
            version_row = conn.execute(
                "SELECT * FROM prompt_versions WHERE prompt_id=? AND version=?",
                (prompt.id, to_version)
            ).fetchone()
        if not version_row:
            return None

        prompt.content = version_row["content"]
        prompt.system = version_row["system"]
        prompt.version = to_version
        return self.save(prompt, change_note=f"Rollback to v{to_version}")

    # ── Run Tracking ───────────────────────────────────────────────────────────
    def record_run(self, prompt_id: str, model: str, variables: dict,
                   rendered_content: str, response: str, latency_ms: int,
                   input_tokens: int, output_tokens: int, cost_usd: float,
                   score: Optional[float] = None, success: bool = True,
                   error: Optional[str] = None) -> str:
        run_id = str(uuid.uuid4())[:8]
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO prompt_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (run_id, prompt_id, model, json.dumps(variables), rendered_content[:2000],
                  response[:2000], latency_ms, input_tokens, output_tokens, cost_usd,
                  score, None, int(success), error, datetime.now(timezone.utc).isoformat()))
            # Update run count and avg score
            conn.execute("UPDATE prompts SET run_count = run_count + 1 WHERE id=?", (prompt_id,))
            if score is not None:
                conn.execute("""
                    UPDATE prompts SET avg_score = (
                        SELECT AVG(score) FROM prompt_runs WHERE prompt_id=? AND score IS NOT NULL
                    ) WHERE id=?
                """, (prompt_id, prompt_id))
            conn.commit()
        return run_id

    def get_runs(self, prompt_id: str, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM prompt_runs WHERE prompt_id=? ORDER BY run_at DESC LIMIT ?",
                (prompt_id, limit)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self, prompt_id: str) -> dict:
        with self._conn() as conn:
            row = conn.execute("""
                SELECT COUNT(*) as runs,
                       AVG(latency_ms) as avg_latency,
                       AVG(score) as avg_score,
                       SUM(cost_usd) as total_cost,
                       SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) as errors,
                       AVG(input_tokens) as avg_input_tokens,
                       AVG(output_tokens) as avg_output_tokens
                FROM prompt_runs WHERE prompt_id=?
            """, (prompt_id,)).fetchone()
        return dict(row) if row else {}

    # ── Import / Export ────────────────────────────────────────────────────────
    def export_all(self, path: str, format: str = "json"):
        prompts = self.list(active_only=False, limit=10000)
        data = [asdict(p) for p in prompts]
        with open(path, "w") as f:
            if format == "json":
                json.dump(data, f, indent=2, default=str)
            elif format == "jsonl":
                for item in data:
                    f.write(json.dumps(item, default=str) + "\n")
        logger.info(f"Exported {len(data)} prompts to {path}")
        return len(data)

    def import_file(self, path: str) -> int:
        with open(path) as f:
            if path.endswith(".jsonl"):
                data = [json.loads(line) for line in f if line.strip()]
            else:
                data = json.load(f)
        if isinstance(data, dict):
            data = [data]

        imported = 0
        for item in data:
            try:
                p = Prompt(**{k: v for k, v in item.items() if k in Prompt.__dataclass_fields__})
                self.save(p)
                imported += 1
            except Exception as e:
                logger.warning(f"Skip import item: {e}")

        logger.info(f"Imported {imported} prompts")
        return imported

    def _row_to_prompt(self, row: sqlite3.Row) -> Prompt:
        d = dict(row)
        for list_field in ("tags", "models", "variables"):
            if isinstance(d.get(list_field), str):
                d[list_field] = json.loads(d[list_field])
        if isinstance(d.get("metadata"), str):
            d["metadata"] = json.loads(d["metadata"])
        d["is_active"] = bool(d.get("is_active", 1))
        return Prompt(**{k: v for k, v in d.items() if k in Prompt.__dataclass_fields__})
