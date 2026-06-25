"""
database.py
===========
Lưu trữ StudentProfile và lịch sử bài làm bằng SQLite.

Dùng:
    db = Database()
    db.save_profile(profile)
    profile = db.load_profile("student_id")
    db.save_feedback(feedback)
    history = db.get_student_history("student_id")
"""
from __future__ import annotations
import json
import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime

from core.models.schemas import StudentProfile, FeedbackPayload
from core.config.settings import settings

logger = logging.getLogger(__name__)


class Database:
    """SQLite persistence cho hệ thống học code thích ứng."""

    def __init__(self, db_path: str = None):
        self.db_path = Path(db_path or settings.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Tạo bảng nếu chưa có."""
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id   TEXT PRIMARY KEY,
                    name         TEXT NOT NULL,
                    language     TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at   TEXT NOT NULL,
                    updated_at   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id      TEXT PRIMARY KEY,
                    student_id      TEXT NOT NULL,
                    started_at      TEXT NOT NULL,
                    ended_at        TEXT,
                    exercise_count  INTEGER DEFAULT 0,
                    is_complete     INTEGER DEFAULT 0,
                    summary_json    TEXT,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                );

                CREATE TABLE IF NOT EXISTS feedback_history (
                    feedback_id    TEXT PRIMARY KEY,
                    student_id     TEXT NOT NULL,
                    session_id     TEXT,
                    exercise_id    TEXT NOT NULL,
                    attempt_number INTEGER DEFAULT 1,
                    overall_score  REAL NOT NULL,
                    passed         INTEGER NOT NULL,
                    next_action    TEXT,
                    feedback_json  TEXT NOT NULL,
                    created_at     TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_student
                    ON feedback_history(student_id);
                CREATE INDEX IF NOT EXISTS idx_sessions_student
                    ON sessions(student_id);
            """)
        logger.info(f"Database initialized: {self.db_path}")

    # ------------------------------------------------------------------
    # StudentProfile
    # ------------------------------------------------------------------

    def save_profile(self, profile: StudentProfile) -> bool:
        """Upsert StudentProfile."""
        try:
            with self._get_conn() as conn:
                conn.execute("""
                    INSERT INTO students (student_id, name, language, profile_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(student_id) DO UPDATE SET
                        profile_json = excluded.profile_json,
                        updated_at   = excluded.updated_at
                """, (
                    profile.student_id,
                    profile.name,
                    profile.language.value,
                    profile.to_json(),
                    profile.created_at,
                    profile.updated_at,
                ))
            return True
        except Exception as e:
            logger.error(f"save_profile error: {e}")
            return False

    def load_profile(self, student_id: str) -> Optional[StudentProfile]:
        """Load StudentProfile theo ID."""
        try:
            with self._get_conn() as conn:
                row = conn.execute(
                    "SELECT profile_json FROM students WHERE student_id = ?",
                    (student_id,)
                ).fetchone()
            if row:
                return StudentProfile.from_json(row["profile_json"])
        except Exception as e:
            logger.error(f"load_profile error: {e}")
        return None

    def find_profile_by_name(self, name: str, language: str = None) -> List[StudentProfile]:
        """Tìm profile theo tên (partial match)."""
        try:
            with self._get_conn() as conn:
                if language:
                    rows = conn.execute(
                        "SELECT profile_json FROM students WHERE name LIKE ? AND language = ?",
                        (f"%{name}%", language)
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT profile_json FROM students WHERE name LIKE ?",
                        (f"%{name}%",)
                    ).fetchall()
            return [StudentProfile.from_json(r["profile_json"]) for r in rows]
        except Exception as e:
            logger.error(f"find_profile error: {e}")
        return []

    def list_all_profiles(self) -> List[Dict]:
        """Danh sách tóm tắt tất cả sinh viên."""
        try:
            with self._get_conn() as conn:
                rows = conn.execute(
                    "SELECT student_id, name, language, updated_at FROM students ORDER BY updated_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"list_profiles error: {e}")
        return []

    def delete_profile(self, student_id: str) -> bool:
        try:
            with self._get_conn() as conn:
                conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
                conn.execute("DELETE FROM sessions WHERE student_id = ?", (student_id,))
                conn.execute("DELETE FROM feedback_history WHERE student_id = ?", (student_id,))
            return True
        except Exception as e:
            logger.error(f"delete_profile error: {e}")
        return False

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def save_session(self, session_id: str, student_id: str, started_at: str,
                     exercise_count: int = 0, is_complete: bool = False,
                     summary: dict = None) -> bool:
        try:
            with self._get_conn() as conn:
                conn.execute("""
                    INSERT INTO sessions
                        (session_id, student_id, started_at, exercise_count, is_complete, summary_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        exercise_count = excluded.exercise_count,
                        is_complete    = excluded.is_complete,
                        ended_at       = CASE WHEN excluded.is_complete = 1
                                         THEN datetime('now') ELSE ended_at END,
                        summary_json   = excluded.summary_json
                """, (
                    session_id, student_id, started_at,
                    exercise_count, int(is_complete),
                    json.dumps(summary or {}, ensure_ascii=False)
                ))
            return True
        except Exception as e:
            logger.error(f"save_session error: {e}")
        return False

    # ------------------------------------------------------------------
    # Feedback history
    # ------------------------------------------------------------------

    def save_feedback(self, feedback: FeedbackPayload, session_id: str = None,
                      attempt_number: int = 1) -> bool:
        try:
            with self._get_conn() as conn:
                conn.execute("""
                    INSERT OR IGNORE INTO feedback_history
                        (feedback_id, student_id, session_id, exercise_id,
                         attempt_number, overall_score, passed, next_action,
                         feedback_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    feedback.feedback_id,
                    feedback.student_id,
                    session_id,
                    feedback.exercise_id,
                    attempt_number,
                    feedback.overall_score,
                    int(feedback.passed),
                    feedback.next_action,
                    feedback.to_json(),
                    feedback.generated_at,
                ))
            return True
        except Exception as e:
            logger.error(f"save_feedback error: {e}")
        return False

    def get_student_history(self, student_id: str, limit: int = 20) -> List[Dict]:
        """Lịch sử bài làm gần nhất của sinh viên."""
        try:
            with self._get_conn() as conn:
                rows = conn.execute("""
                    SELECT exercise_id, attempt_number, overall_score, passed,
                           next_action, created_at
                    FROM feedback_history
                    WHERE student_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (student_id, limit)).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_history error: {e}")
        return []

    def get_student_stats(self, student_id: str) -> Dict:
        """Thống kê tổng hợp cho một sinh viên."""
        try:
            with self._get_conn() as conn:
                row = conn.execute("""
                    SELECT
                        COUNT(*)                            AS total_attempts,
                        SUM(passed)                         AS total_passed,
                        AVG(overall_score)                  AS avg_score,
                        COUNT(DISTINCT exercise_id)         AS unique_exercises,
                        MAX(created_at)                     AS last_activity
                    FROM feedback_history
                    WHERE student_id = ?
                """, (student_id,)).fetchone()
            if row:
                d = dict(row)
                d["pass_rate"] = round(
                    (d["total_passed"] or 0) / max(d["total_attempts"] or 1, 1), 2
                )
                return d
        except Exception as e:
            logger.error(f"get_stats error: {e}")
        return {}

    def get_score_trend(self, student_id: str, limit: int = 10) -> List[float]:
        """Xu hướng điểm số (10 bài gần nhất, cũ → mới)."""
        try:
            with self._get_conn() as conn:
                rows = conn.execute("""
                    SELECT overall_score FROM feedback_history
                    WHERE student_id = ?
                    ORDER BY created_at DESC LIMIT ?
                """, (student_id, limit)).fetchall()
            scores = [r["overall_score"] for r in rows]
            return list(reversed(scores))
        except Exception as e:
            logger.error(f"get_trend error: {e}")
        return []
