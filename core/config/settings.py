"""
settings.py
===========
Quản lý toàn bộ cấu hình hệ thống từ .env / biến môi trường.
Import ở bất kỳ đâu: from core.config.settings import settings
"""
from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass, field

# Load .env nếu có (không bắt buộc cài python-dotenv)
_ENV_FILE = Path(__file__).parent.parent.parent / ".env"
if _ENV_FILE.exists():
    for line in _ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    # API Keys
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    # Models
    agent1_model: str = field(default_factory=lambda: os.getenv("AGENT1_MODEL", "llama-3.3-70b-versatile"))
    agent2_model: str = field(default_factory=lambda: os.getenv("AGENT2_MODEL", "llama-3.3-70b-versatile"))
    agent3_model: str = field(default_factory=lambda: os.getenv("AGENT3_MODEL", "llama-3.3-70b-versatile"))

    # Database
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "data/learning.db"))

    # Session
    max_exercises_per_session: int = 10
    max_attempts_per_exercise: int = 3
    reassess_every_n_exercises: int = 5
    pass_threshold: float = 6.0         # điểm tối thiểu để "đạt"
    mastery_accuracy_threshold: float = 0.85

    # Assessment
    assessment_num_questions: int = 3

    # Exercise quality
    exercise_quality_threshold: float = 6.0
    exercise_max_retries: int = 3

    @property
    def llm_available(self) -> bool:
        return bool(self.groq_api_key)

    def to_dict(self) -> dict:
        return {
            "llm_available":   self.llm_available,
            "agent1_model":    self.agent1_model,
            "agent2_model":    self.agent2_model,
            "agent3_model":    self.agent3_model,
            "db_path":         self.db_path,
        }


# Singleton toàn cục
settings = Settings()
