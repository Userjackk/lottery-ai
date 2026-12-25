import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from .config import DB_PATH, DATA_DIR
from .validation import validate_draw


@contextmanager
def get_conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS draws (
                draw_no   TEXT PRIMARY KEY,
                date      TEXT NOT NULL,
                red1      INTEGER NOT NULL,
                red2      INTEGER NOT NULL,
                red3      INTEGER NOT NULL,
                red4      INTEGER NOT NULL,
                red5      INTEGER NOT NULL,
                red6      INTEGER NOT NULL,
                blue      INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS models (
                name       TEXT PRIMARY KEY,
                version    INTEGER NOT NULL DEFAULT 1,
                trained_on TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                pickle     BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                draw_no                 TEXT NOT NULL,
                created_at              TEXT NOT NULL,
                source                  TEXT NOT NULL DEFAULT 'live',
                config                  TEXT NOT NULL,
                models                  TEXT NOT NULL,
                fused                   TEXT NOT NULL,
                recommendations         TEXT NOT NULL,
                review                  TEXT,
                model_version           TEXT,
                feature_version         TEXT,
                fusion_config_version   TEXT,
                run_id                  TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_draw ON predictions(draw_no);
            CREATE INDEX IF NOT EXISTS idx_predictions_source ON predictions(source);
            CREATE TABLE IF NOT EXISTS optimization_runs (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                window     INTEGER NOT NULL,
                candidates TEXT NOT NULL,
                adopted    TEXT NOT NULL
            );
        """)
        # 旧库增量迁移：补齐 predictions 版本追溯列（幂等）
        cols = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        for col in ("model_version", "feature_version", "fusion_config_version", "run_id"):
            if col not in cols:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} TEXT")


def insert_draws(draws: list[dict]) -> int:
    if not draws:
        return 0
    with get_conn() as conn:
        existing = {row[0] for row in conn.execute("SELECT draw_no FROM draws")}
        new = [d for d in draws if validate_draw(d) and d["draw_no"] not in existing]
        if not new:
            return 0
        conn.executemany(
            "INSERT INTO draws (draw_no, date, red1, red2, red3, red4, red5, red6, blue) "
            "VALUES (:draw_no, :date, :red1, :red2, :red3, :red4, :red5, :red6, :blue)",
            new,
        )
        return len(new)


def get_all_draws() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM draws ORDER BY draw_no ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_draws_since(n: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM draws ORDER BY draw_no DESC LIMIT ?", (n,)
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


def get_latest_draw_number() -> str | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT draw_no FROM draws ORDER BY draw_no DESC LIMIT 1"
        ).fetchone()
        return row[0] if row else None


def get_draw_count() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) FROM draws").fetchone()
        return row[0]


def save_model(name: str, trained_on: str, data: bytes):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO models (name, trained_on, pickle) VALUES (?, ?, ?)",
            (name, trained_on, data),
        )


def load_model(name: str) -> tuple[str, bytes] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT trained_on, pickle FROM models WHERE name = ?", (name,)
        ).fetchone()
        return (row["trained_on"], row["pickle"]) if row else None


def next_draw_number(latest_no: str, latest_date: str) -> str:
    """按开奖日历（周二/四/日 21:15）推断下一期期号，跨年重新编号

    与 cf-worker/src/index.js 的 nextDrawNo 同口径。
    """
    year = int(latest_no[:4])
    seq = int(latest_no[4:]) + 1
    try:
        d = datetime.strptime(latest_date, "%Y-%m-%d").replace(hour=21, minute=15)
    except (ValueError, TypeError):
        return f"{year}{seq:03d}"
    draw_days = [1, 3, 6]  # 周一=0：周二/周四/周日
    add = min(((x - d.weekday()) % 7) or 7 for x in draw_days)
    nxt = d + timedelta(days=add)
    if nxt.year != year:
        return f"{nxt.year}001"
    return f"{year}{seq:03d}"


def get_next_draw_number() -> str:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT draw_no, date FROM draws ORDER BY draw_no DESC LIMIT 1"
        ).fetchone()
    if not row:
        return ""
    return next_draw_number(row["draw_no"], row["date"])
