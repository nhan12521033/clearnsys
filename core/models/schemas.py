"""
schemas.py
==========
Core data models cho hệ thống học code thích ứng.

Hierarchy:
  KCStatus          — trạng thái 1 KC của sinh viên
  StudentProfile    — toàn bộ hồ sơ học tập của sinh viên
  ExerciseAttempt   — 1 lần sinh viên nộp bài
  KCFeedback        — kết quả chấm 1 KC trong bài nộp
  FeedbackPayload   — toàn bộ kết quả chấm của Agent 3 → gửi cho Agent 1
  AgentMessage      — gói dữ liệu chuẩn giữa các agent
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal
from datetime import datetime
from enum import Enum
import json
import uuid


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class KCLevel(int, Enum):
    """Mức độ thành thạo một KC (0–3)."""
    NOT_SEEN   = 0   # Chưa từng gặp
    ATTEMPTED  = 1   # Đã thử nhưng chưa hiểu
    DEVELOPING = 2   # Hiểu cơ bản, còn lỗi
    MASTERED   = 3   # Thành thạo


class Difficulty(str, Enum):
    EASY   = "Easy"
    MEDIUM = "Medium"
    HARD   = "Hard"


class Language(str, Enum):
    JAVA       = "Java"
    PYTHON     = "Python"
    CPP        = "C++"
    JAVASCRIPT = "JavaScript"
    CSHARP     = "C#"


class SubmissionStatus(str, Enum):
    PENDING   = "pending"
    GRADED    = "graded"
    SKIPPED   = "skipped"


# ---------------------------------------------------------------------------
# KCStatus — trạng thái từng KC của sinh viên
# ---------------------------------------------------------------------------

@dataclass
class KCStatus:
    """
    Trạng thái học tập của sinh viên đối với một KC cụ thể.

    Attributes:
        kc_id        : ID duy nhất của KC (vd: "java.list.add")
        kc_name      : Tên hiển thị (vd: "ArrayList.add()")
        topic        : Topic cha (vd: "List", "Map", "Loop")
        language     : Ngôn ngữ liên quan
        level        : Mức độ thành thạo hiện tại (KCLevel 0–3)
        attempts     : Số lần đã làm bài liên quan KC này
        correct_count: Số lần áp dụng đúng KC
        last_seen    : Lần cuối gặp KC này
        error_history: Danh sách lỗi thường gặp (tối đa 5 gần nhất)
        needs_review : Flag để Agent 1 ưu tiên ôn tập
    """
    kc_id:         str
    kc_name:       str
    topic:         str
    language:      Language
    level:         KCLevel          = KCLevel.NOT_SEEN
    attempts:      int              = 0
    correct_count: int              = 0
    last_seen:     Optional[str]    = None   # ISO datetime string
    error_history: List[str]        = field(default_factory=list)
    needs_review:  bool             = False

    # ------------------------------------------------------------------
    def accuracy(self) -> float:
        """Tỉ lệ áp dụng đúng KC (0.0 – 1.0)."""
        if self.attempts == 0:
            return 0.0
        return round(self.correct_count / self.attempts, 2)

    def update_after_attempt(self, correct: bool, error_note: str = "") -> None:
        """Cập nhật sau mỗi lần sinh viên làm bài có KC này."""
        self.attempts += 1
        self.last_seen = datetime.now().isoformat()

        if correct:
            self.correct_count += 1
        else:
            if error_note:
                self.error_history.append(error_note)
                # Giữ tối đa 5 lỗi gần nhất
                self.error_history = self.error_history[-5:]
            self.needs_review = True

        # Tự động tính lại level
        self._recalculate_level()

    def _recalculate_level(self) -> None:
        """Tính lại KCLevel dựa trên attempts và accuracy."""
        if self.attempts == 0:
            self.level = KCLevel.NOT_SEEN
        elif self.attempts < 2:
            self.level = KCLevel.ATTEMPTED
        elif self.accuracy() >= 0.85 and self.attempts >= 3:
            self.level = KCLevel.MASTERED
            self.needs_review = False
        elif self.accuracy() >= 0.5:
            self.level = KCLevel.DEVELOPING
        else:
            self.level = KCLevel.ATTEMPTED

    def to_dict(self) -> Dict:
        return {
            "kc_id":         self.kc_id,
            "kc_name":       self.kc_name,
            "topic":         self.topic,
            "language":      self.language.value,
            "level":         self.level.value,
            "attempts":      self.attempts,
            "correct_count": self.correct_count,
            "accuracy":      self.accuracy(),
            "last_seen":     self.last_seen,
            "error_history": self.error_history,
            "needs_review":  self.needs_review,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "KCStatus":
        obj = cls(
            kc_id=data["kc_id"],
            kc_name=data["kc_name"],
            topic=data["topic"],
            language=Language(data["language"]),
        )
        obj.level         = KCLevel(data.get("level", 0))
        obj.attempts      = data.get("attempts", 0)
        obj.correct_count = data.get("correct_count", 0)
        obj.last_seen     = data.get("last_seen")
        obj.error_history = data.get("error_history", [])
        obj.needs_review  = data.get("needs_review", False)
        return obj


# ---------------------------------------------------------------------------
# StudentProfile — hồ sơ học tập toàn diện
# ---------------------------------------------------------------------------

@dataclass
class StudentProfile:
    """
    Hồ sơ học tập của một sinh viên.

    Chứa toàn bộ thông tin về mức độ thành thạo KC,
    lịch sử bài làm và trạng thái phiên học hiện tại.

    Attributes:
        student_id      : ID sinh viên (tự sinh nếu không truyền)
        name            : Tên hiển thị
        language        : Ngôn ngữ đang học
        kc_map          : {kc_id → KCStatus} — bản đồ KC toàn bộ
        current_session : ID phiên học hiện tại
        session_history : Danh sách session_id đã hoàn thành
        created_at      : Thời điểm tạo profile
        updated_at      : Thời điểm cập nhật gần nhất
        total_exercises : Tổng số bài đã làm
        total_sessions  : Tổng số phiên học
    """
    student_id:      str
    name:            str
    language:        Language
    kc_map:          Dict[str, KCStatus]  = field(default_factory=dict)
    current_session: Optional[str]        = None
    session_history: List[str]            = field(default_factory=list)
    created_at:      str                  = field(default_factory=lambda: datetime.now().isoformat())
    updated_at:      str                  = field(default_factory=lambda: datetime.now().isoformat())
    total_exercises: int                  = 0
    total_sessions:  int                  = 0

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create_new(cls, name: str, language: Language) -> "StudentProfile":
        """Tạo StudentProfile mới với ID tự sinh."""
        return cls(
            student_id=str(uuid.uuid4())[:8],
            name=name,
            language=language,
        )

    # ------------------------------------------------------------------
    # KC helpers
    # ------------------------------------------------------------------

    def get_kc(self, kc_id: str) -> Optional[KCStatus]:
        return self.kc_map.get(kc_id)

    def upsert_kc(self, kc: KCStatus) -> None:
        """Thêm mới hoặc cập nhật KC trong profile."""
        self.kc_map[kc.kc_id] = kc
        self.updated_at = datetime.now().isoformat()

    def get_weak_kcs(self, max_count: int = 5) -> List[KCStatus]:
        """
        Trả về danh sách KC yếu nhất để Agent 1 ưu tiên luyện tập.
        Chỉ lấy KC đúng ngôn ngữ sinh viên đang học.
        Ưu tiên: needs_review → level thấp → accuracy thấp.
        """
        all_kcs = list(self.kc_map.values())

        # Lọc đúng ngôn ngữ — tránh KC Java xuất hiện khi học Python
        lang_kcs = [kc for kc in all_kcs if kc.language == self.language]

        # Nếu chưa có KC nào → lấy tất cả (phiên đầu tiên chưa có KC nào)
        candidates = lang_kcs if lang_kcs else all_kcs

        # Lọc bỏ KC đã thành thạo
        weak = [kc for kc in candidates if kc.level != KCLevel.MASTERED]

        # Sắp xếp: needs_review trước, rồi level tăng, rồi accuracy tăng
        weak.sort(key=lambda k: (
            not k.needs_review,
            k.level.value,
            k.accuracy(),
        ))

        return weak[:max_count]

    def get_mastered_kcs(self) -> List[KCStatus]:
        return [kc for kc in self.kc_map.values() if kc.level == KCLevel.MASTERED]

    def mastery_rate(self) -> float:
        """Tỉ lệ KC đã thành thạo / tổng KC đã gặp."""
        seen = [kc for kc in self.kc_map.values() if kc.level != KCLevel.NOT_SEEN]
        if not seen:
            return 0.0
        mastered = [kc for kc in seen if kc.level == KCLevel.MASTERED]
        return round(len(mastered) / len(seen), 2)

    def overall_level(self) -> Difficulty:
        """Ước tính trình độ tổng thể để Agent 2 chọn độ khó bài tập."""
        rate = self.mastery_rate()
        if rate >= 0.7:
            return Difficulty.HARD
        elif rate >= 0.35:
            return Difficulty.MEDIUM
        else:
            return Difficulty.EASY

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict:
        return {
            "student_id":      self.student_id,
            "name":            self.name,
            "language":        self.language.value,
            "kc_map":          {k: v.to_dict() for k, v in self.kc_map.items()},
            "current_session": self.current_session,
            "session_history": self.session_history,
            "created_at":      self.created_at,
            "updated_at":      self.updated_at,
            "total_exercises": self.total_exercises,
            "total_sessions":  self.total_sessions,
            # Computed summaries để UI dùng trực tiếp
            "mastery_rate":    self.mastery_rate(),
            "overall_level":   self.overall_level().value,
            "weak_kcs_count":  len(self.get_weak_kcs(99)),
            "mastered_count":  len(self.get_mastered_kcs()),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict) -> "StudentProfile":
        profile = cls(
            student_id=data["student_id"],
            name=data["name"],
            language=Language(data["language"]),
        )
        profile.kc_map          = {k: KCStatus.from_dict(v) for k, v in data.get("kc_map", {}).items()}
        profile.current_session = data.get("current_session")
        profile.session_history = data.get("session_history", [])
        profile.created_at      = data.get("created_at", profile.created_at)
        profile.updated_at      = data.get("updated_at", profile.updated_at)
        profile.total_exercises = data.get("total_exercises", 0)
        profile.total_sessions  = data.get("total_sessions", 0)
        return profile

    @classmethod
    def from_json(cls, json_str: str) -> "StudentProfile":
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# ExerciseAttempt — 1 lần sinh viên nộp bài
# ---------------------------------------------------------------------------

@dataclass
class ExerciseAttempt:
    """
    Ghi lại một lần sinh viên nộp code cho một bài tập.

    Attributes:
        attempt_id    : ID duy nhất của lần nộp
        student_id    : ID sinh viên
        exercise_id   : ID bài tập
        language      : Ngôn ngữ lập trình
        code_submitted: Code sinh viên đã nộp
        submitted_at  : Thời điểm nộp
        status        : pending / graded / skipped
        attempt_number: Lần nộp thứ mấy (1, 2, 3 — tối đa 3)
        kc_ids_in_exercise: Danh sách KC có trong bài tập
    """
    attempt_id:          str
    student_id:          str
    exercise_id:         str
    language:            Language
    code_submitted:      str
    submitted_at:        str                  = field(default_factory=lambda: datetime.now().isoformat())
    status:              SubmissionStatus     = SubmissionStatus.PENDING
    attempt_number:      int                  = 1
    kc_ids_in_exercise:  List[str]            = field(default_factory=list)

    @classmethod
    def create(
        cls,
        student_id: str,
        exercise_id: str,
        language: Language,
        code: str,
        attempt_number: int = 1,
        kc_ids: List[str] = None,
    ) -> "ExerciseAttempt":
        return cls(
            attempt_id=str(uuid.uuid4())[:12],
            student_id=student_id,
            exercise_id=exercise_id,
            language=language,
            code_submitted=code,
            attempt_number=attempt_number,
            kc_ids_in_exercise=kc_ids or [],
        )

    def to_dict(self) -> Dict:
        return {
            "attempt_id":           self.attempt_id,
            "student_id":           self.student_id,
            "exercise_id":          self.exercise_id,
            "language":             self.language.value,
            "code_submitted":       self.code_submitted,
            "submitted_at":         self.submitted_at,
            "status":               self.status.value,
            "attempt_number":       self.attempt_number,
            "kc_ids_in_exercise":   self.kc_ids_in_exercise,
        }


# ---------------------------------------------------------------------------
# KCFeedback — kết quả chấm 1 KC (output của Agent 3)
# ---------------------------------------------------------------------------

@dataclass
class KCFeedback:
    """
    Kết quả phân tích của Agent 3 cho một KC cụ thể trong bài nộp.

    Attributes:
        kc_id        : KC được chấm
        kc_name      : Tên KC
        is_correct   : Sinh viên áp dụng đúng KC này không
        score        : Điểm 0–3 (tương ứng KCLevel)
        error_type   : Loại lỗi nếu sai (None nếu đúng)
        error_detail : Mô tả chi tiết lỗi, trỏ vào dòng code cụ thể
        correct_code : Đoạn code mẫu đúng (ngắn, chỉ phần liên quan KC)
        advice       : Lời khuyên cụ thể để sinh viên cải thiện
        reference_kc : KC prerequisite cần ôn lại nếu sai
    """
    kc_id:        str
    kc_name:      str
    is_correct:   bool
    score:        int                  # 0, 1, 2, 3
    error_type:   Optional[str]        = None   # vd: "logic_error", "syntax_error", "missing_concept"
    error_detail: Optional[str]        = None
    correct_code: Optional[str]        = None
    advice:       Optional[str]        = None
    reference_kc: Optional[str]        = None   # kc_id cần ôn trước

    def to_dict(self) -> Dict:
        return {
            "kc_id":        self.kc_id,
            "kc_name":      self.kc_name,
            "is_correct":   self.is_correct,
            "score":        self.score,
            "error_type":   self.error_type,
            "error_detail": self.error_detail,
            "correct_code": self.correct_code,
            "advice":       self.advice,
            "reference_kc": self.reference_kc,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "KCFeedback":
        return cls(
            kc_id=data["kc_id"],
            kc_name=data["kc_name"],
            is_correct=data["is_correct"],
            score=data["score"],
            error_type=data.get("error_type"),
            error_detail=data.get("error_detail"),
            correct_code=data.get("correct_code"),
            advice=data.get("advice"),
            reference_kc=data.get("reference_kc"),
        )


# ---------------------------------------------------------------------------
# FeedbackPayload — gói kết quả chấm đầy đủ từ Agent 3 → Agent 1
# ---------------------------------------------------------------------------

@dataclass
class FeedbackPayload:
    """
    Toàn bộ kết quả chấm bài của Agent 3.
    Đây là dữ liệu Agent 3 gửi lại cho Agent 1 để cập nhật StudentProfile
    và quyết định bài tập tiếp theo.

    Attributes:
        feedback_id     : ID duy nhất
        attempt_id      : Liên kết với ExerciseAttempt
        student_id      : ID sinh viên
        exercise_id     : ID bài tập
        kc_results      : {kc_id → KCFeedback} — kết quả từng KC
        overall_score   : Điểm tổng (0.0–10.0)
        passed          : Sinh viên qua được bài hay không (>= 6.0)
        summary         : Nhận xét tổng quan ngắn gọn
        weak_kc_ids     : Danh sách KC cần Agent 1 lên bài ôn tập
        next_action     : Hành động tiếp theo đề xuất cho Orchestrator
        generated_at    : Thời điểm Agent 3 sinh ra feedback
    """
    feedback_id:   str
    attempt_id:    str
    student_id:    str
    exercise_id:   str
    kc_results:    Dict[str, KCFeedback]     # kc_id → KCFeedback
    overall_score: float                      # 0.0 – 10.0
    passed:        bool
    summary:       str
    weak_kc_ids:   List[str]                  = field(default_factory=list)
    next_action:   Literal[
                    "continue_same_level",   # Bài tập cùng level, KC khác
                    "retry_exercise",        # Tạo lại bài tập với KC sai
                    "review_prerequisites",  # Ôn KC prerequisite trước
                    "advance_level",         # Nâng độ khó
                    "session_complete",      # Kết thúc phiên
                ] = "continue_same_level"
    generated_at:  str = field(default_factory=lambda: datetime.now().isoformat())

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        attempt: ExerciseAttempt,
        kc_results: Dict[str, KCFeedback],
        summary: str,
    ) -> "FeedbackPayload":
        """Tạo FeedbackPayload từ attempt + kết quả chấm."""
        # Tính điểm tổng: trung bình score của các KC (thang 3) → quy về 10
        scores = [fb.score for fb in kc_results.values()]
        avg = sum(scores) / len(scores) if scores else 0
        overall = round((avg / 3.0) * 10, 1)

        # Lấy danh sách KC sai
        weak_ids = [kc_id for kc_id, fb in kc_results.items() if not fb.is_correct]

        # Quyết định next_action
        action = cls._decide_action(overall, weak_ids, attempt.attempt_number)

        return cls(
            feedback_id=str(uuid.uuid4())[:12],
            attempt_id=attempt.attempt_id,
            student_id=attempt.student_id,
            exercise_id=attempt.exercise_id,
            kc_results=kc_results,
            overall_score=overall,
            passed=(overall >= 6.0),
            summary=summary,
            weak_kc_ids=weak_ids,
            next_action=action,
        )

    @staticmethod
    def _decide_action(
        score: float,
        weak_ids: List[str],
        attempt_number: int,
    ) -> str:
        """Logic quyết định hành động tiếp theo."""
        if score >= 9.0:
            return "advance_level"
        elif score >= 6.0:
            return "continue_same_level"
        elif attempt_number < 3 and weak_ids:
            return "retry_exercise"
        elif weak_ids:
            return "review_prerequisites"
        else:
            return "continue_same_level"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_wrong_kcs(self) -> List[KCFeedback]:
        """Danh sách KC sinh viên làm sai."""
        return [fb for fb in self.kc_results.values() if not fb.is_correct]

    def get_correct_kcs(self) -> List[KCFeedback]:
        """Danh sách KC sinh viên làm đúng."""
        return [fb for fb in self.kc_results.values() if fb.is_correct]

    def apply_to_profile(self, profile: StudentProfile) -> StudentProfile:
        """
        Áp dụng kết quả chấm vào StudentProfile.
        Đây là bridge giữa Agent 3 → Agent 1.

        Cập nhật KCStatus trong profile dựa trên kết quả từng KC.
        """
        for kc_id, fb in self.kc_results.items():
            if kc_id not in profile.kc_map:
                # KC mới chưa có trong profile → tạo mới
                kc_status = KCStatus(
                    kc_id=kc_id,
                    kc_name=fb.kc_name,
                    topic=kc_id.split(".")[1] if "." in kc_id else kc_id,
                    language=profile.language,
                )
                profile.kc_map[kc_id] = kc_status

            profile.kc_map[kc_id].update_after_attempt(
                correct=fb.is_correct,
                error_note=fb.error_detail or "",
            )

        profile.total_exercises += 1
        profile.updated_at = datetime.now().isoformat()
        return profile

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict:
        return {
            "feedback_id":   self.feedback_id,
            "attempt_id":    self.attempt_id,
            "student_id":    self.student_id,
            "exercise_id":   self.exercise_id,
            "kc_results":    {k: v.to_dict() for k, v in self.kc_results.items()},
            "overall_score": self.overall_score,
            "passed":        self.passed,
            "summary":       self.summary,
            "weak_kc_ids":   self.weak_kc_ids,
            "next_action":   self.next_action,
            "generated_at":  self.generated_at,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict) -> "FeedbackPayload":
        kc_results = {k: KCFeedback.from_dict(v) for k, v in data.get("kc_results", {}).items()}
        obj = cls(
            feedback_id=data["feedback_id"],
            attempt_id=data["attempt_id"],
            student_id=data["student_id"],
            exercise_id=data["exercise_id"],
            kc_results=kc_results,
            overall_score=data["overall_score"],
            passed=data["passed"],
            summary=data["summary"],
            weak_kc_ids=data.get("weak_kc_ids", []),
            next_action=data.get("next_action", "continue_same_level"),
            generated_at=data.get("generated_at", datetime.now().isoformat()),
        )
        return obj


# ---------------------------------------------------------------------------
# AgentMessage — gói dữ liệu chuẩn giữa các agent (dùng trong Orchestrator)
# ---------------------------------------------------------------------------

@dataclass
class AgentMessage:
    """
    Gói dữ liệu chuẩn truyền giữa các agent qua Orchestrator.

    Dùng để Orchestrator không cần biết chi tiết từng agent,
    chỉ cần forward đúng message đến đúng agent.

    Attributes:
        sender      : Tên agent gửi ("agent1" / "agent2" / "agent3" / "orchestrator")
        receiver    : Tên agent nhận
        message_type: Loại message
        payload     : Dữ liệu thực tế (dict, có thể serialize được)
        session_id  : ID phiên học
        created_at  : Thời điểm tạo
    """
    sender:       str
    receiver:     str
    message_type: Literal[
        "assessment_request",    # Orchestrator → Agent1: bắt đầu test
        "assessment_result",     # Agent1 → Orchestrator: kết quả đánh giá
        "exercise_request",      # Orchestrator → Agent2: yêu cầu sinh bài
        "exercise_result",       # Agent2 → Orchestrator: bài tập đã sinh
        "grading_request",       # Orchestrator → Agent3: yêu cầu chấm
        "grading_result",        # Agent3 → Orchestrator: kết quả chấm (FeedbackPayload)
        "profile_update",        # Orchestrator → Agent1: cập nhật profile sau chấm
        "session_complete",      # Bất kỳ agent nào → Orchestrator: kết thúc phiên
    ]
    payload:      Dict
    session_id:   str
    created_at:   str = field(default_factory=lambda: datetime.now().isoformat())
    message_id:   str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> Dict:
        return {
            "message_id":   self.message_id,
            "sender":       self.sender,
            "receiver":     self.receiver,
            "message_type": self.message_type,
            "payload":      self.payload,
            "session_id":   self.session_id,
            "created_at":   self.created_at,
        }