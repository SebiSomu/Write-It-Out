"""Encrypted SQLite (SQLCipher) storage for entries. Opening needs the vault key."""
from contextlib import contextmanager

import sqlcipher3

from . import vault

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL DEFAULT '',
    body        TEXT    NOT NULL DEFAULT '',
    status      TEXT    NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'done')),
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_created ON entries (created_at);

-- F2: the feeling the writer named after finishing an entry. One per entry.
-- valence/arousal are copied from NRC VAD at the time of picking (NULL if not in the lexicon).
CREATE TABLE IF NOT EXISTS feeling_labels (
    entry_id    INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE,
    word        TEXT    NOT NULL,
    source      TEXT    NOT NULL CHECK (source IN ('list', 'own')),
    valence     REAL,
    arousal     REAL,
    created_at  TEXT    NOT NULL
);

-- F13: entries the writer chose to analyse even though the safety check matched. Tied to the
-- text's hash: after an edit the entry is checked again.
CREATE TABLE IF NOT EXISTS safety_overrides (
    entry_id    INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE,
    text_hash   TEXT    NOT NULL
);

-- F6 (experimental): thinking patterns the writer said don't fit. Kept per sentence span, so an
-- edit that moves the sentence shows the pattern again.
CREATE TABLE IF NOT EXISTS pattern_dismissals (
    entry_id    INTEGER NOT NULL REFERENCES entries (id) ON DELETE CASCADE,
    pattern     TEXT    NOT NULL,
    start_char  INTEGER NOT NULL,
    end_char    INTEGER NOT NULL,
    PRIMARY KEY (entry_id, pattern, start_char, end_char)
);

-- F9 (experimental): entries the writer said aren't a stuck loop; they never join one again.
CREATE TABLE IF NOT EXISTS loop_dismissals (
    entry_id    INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE
);

-- F10 (experimental): the writer's answers on needs, with the score and model they answered.
CREATE TABLE IF NOT EXISTS need_feedback (
    entry_id    INTEGER NOT NULL REFERENCES entries (id) ON DELETE CASCADE,
    label       TEXT NOT NULL,
    fits        INTEGER NOT NULL,
    score       REAL NOT NULL,
    model       TEXT NOT NULL,
    PRIMARY KEY (entry_id, label)
);

-- F3/F5: cached model output for an entry. Recomputed when the text or the models change.
CREATE TABLE IF NOT EXISTS analyses (
    entry_id    INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE,
    text_hash   TEXT    NOT NULL,
    models      TEXT    NOT NULL,
    result      TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);

-- F8: people mentioned in each entry (spaCy NER + family words), and the writer's corrections.
CREATE TABLE IF NOT EXISTS mentions (
    entry_id    INTEGER NOT NULL REFERENCES entries (id) ON DELETE CASCADE,
    key         TEXT    NOT NULL,
    surface     TEXT    NOT NULL,
    start_char  INTEGER NOT NULL,
    end_char    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS mentions_entry ON mentions (entry_id);
CREATE INDEX IF NOT EXISTS mentions_key ON mentions (key);

-- Which text and model each entry was last scanned with, so edits trigger a rescan.
CREATE TABLE IF NOT EXISTS people_scans (
    entry_id    INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE,
    text_hash   TEXT    NOT NULL,
    model       TEXT    NOT NULL
);

-- Writer's corrections: merged_into = "same person as"; hidden = "not a person".
CREATE TABLE IF NOT EXISTS people (
    key          TEXT    PRIMARY KEY,
    merged_into  TEXT,
    hidden       INTEGER NOT NULL DEFAULT 0
);

-- F8 topics: the writer's corrections to the model's topics for an entry.
-- present = 1 adds a topic the model missed; present = 0 removes one it got wrong.
CREATE TABLE IF NOT EXISTS topic_overrides (
    entry_id    INTEGER NOT NULL REFERENCES entries (id) ON DELETE CASCADE,
    topic       TEXT    NOT NULL,
    present     INTEGER NOT NULL CHECK (present IN (0, 1)),
    PRIMARY KEY (entry_id, topic)
);

-- F8 evaluation: the writer's own topic labels for an entry, made blind (without the model's
-- topics on screen). topics is a JSON list (may be empty: none of the 11). text_hash ties the label
-- to the text it was made for; after an edit the label no longer counts.
CREATE TABLE IF NOT EXISTS topic_labels (
    entry_id     INTEGER PRIMARY KEY REFERENCES entries (id) ON DELETE CASCADE,
    topics       TEXT    NOT NULL,
    text_hash    TEXT    NOT NULL,
    labelled_at  TEXT    NOT NULL
);

-- Small per-account settings, e.g. the first name used for the own-name marker (F7).
CREATE TABLE IF NOT EXISTS profile (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
"""


@contextmanager
def connect():
    key = vault.current_key()  # raises vault.Locked when nobody is logged in
    con = sqlcipher3.connect(vault.current_db_path())
    try:
        con.execute(vault.key_pragma(key))
        con.execute("PRAGMA foreign_keys = ON")
        con.row_factory = sqlcipher3.Row
        yield con
        con.commit()
    finally:
        con.close()


def init() -> None:
    """Create or upgrade the schema. Called right after login or registration."""
    with connect() as con:
        con.executescript(SCHEMA)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(entries)")}
        if "title" not in cols:  # journals created before titles existed
            con.execute("ALTER TABLE entries ADD COLUMN title TEXT NOT NULL DEFAULT ''")
