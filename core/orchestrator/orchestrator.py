"""
orchestrator.py
===============
Bộ điều khiển chính cho hệ thống 3 agent.

Nhiệm vụ:
  - Quản lý luồng: Agent1 → Agent2 → Sinh viên → Agent3 → Agent1 (loop)
  - Duy trì StudentProfile xuyên suốt phiên
  - Quyết định bước tiếp theo dựa trên FeedbackPayload
  - Không chứa logic AI — chỉ điều phối

Dùng trong Streamlit thông qua st.session_state["orchestrator"].
"""

from __future__ import annotations
import logging
import asyncio
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

from core.models.schemas import (
    StudentProfile,
    ExerciseAttempt,
    FeedbackPayload,
    KCFeedback,
    AgentMessage,
    Language,
    Difficulty,
    KCLevel,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OrchestratorState — trạng thái của 1 phiên học
# ---------------------------------------------------------------------------

class OrchestratorState:
    """
    Trạng thái đầy đủ của một phiên học.
    Được lưu vào st.session_state để Streamlit giữ qua các lần rerun.
    """

    def __init__(self, profile: StudentProfile):
        self.profile         = profile
        self.session_id      = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.phase           = "assessment"   # assessment → exercise → grading → loop
        self.current_exercise: Optional[Dict] = None   # bài tập hiện tại từ Agent2
        self.current_attempt:  Optional[ExerciseAttempt] = None
        self.last_feedback:    Optional[FeedbackPayload] = None
        self.attempt_count    = 0             # số lần nộp bài tập hiện tại (max 3)
        self.exercise_count   = 0             # tổng số bài đã làm trong phiên
        self.message_log:     list[AgentMessage] = []
        self.started_at       = datetime.now().isoformat()
        self.is_complete      = False

    def log_message(self, msg: AgentMessage) -> None:
        self.message_log.append(msg)
        logger.info(f"[{msg.sender}→{msg.receiver}] {msg.message_type}")

    def to_summary(self) -> Dict:
        """Tóm tắt phiên học để hiển thị trên UI."""
        return {
            "session_id":    self.session_id,
            "phase":         self.phase,
            "exercises_done": self.exercise_count,
            "mastery_rate":  self.profile.mastery_rate(),
            "overall_level": self.profile.overall_level().value,
            "started_at":    self.started_at,
            "is_complete":   self.is_complete,
        }


# ---------------------------------------------------------------------------
# Orchestrator — bộ điều khiển chính
# ---------------------------------------------------------------------------

class Orchestrator:
    """
    Điều phối luồng giữa 3 agent.

    Cách dùng trong Streamlit:
        orc = Orchestrator(agent1, agent2, agent3)
        state = orc.start_session(profile)              # Bắt đầu phiên
        question = await orc.run_assessment(state)      # Agent1 sinh câu hỏi test
        orc.submit_assessment(state, answers)           # Sinh viên trả lời → profile
        exercise = await orc.request_exercise(state)   # Agent2 sinh bài
        feedback = await orc.grade_submission(state, code)  # Agent3 chấm
        next_exercise = await orc.next_step(state)     # Quyết định bước tiếp
    """

    MAX_ATTEMPTS_PER_EXERCISE = 3

    def __init__(self, agent1=None, agent2=None, agent3=None):
        """
        Args:
            agent1: Agent đánh giá trình độ (sẽ inject sau)
            agent2: Agent sinh bài tập
            agent3: Agent chấm bài
        Để None trong giai đoạn phát triển UI — dùng mock.
        """
        self.agent1 = agent1
        self.agent2 = agent2
        self.agent3 = agent3

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def start_session(self, profile: StudentProfile) -> OrchestratorState:
        """Khởi tạo phiên học mới."""
        state = OrchestratorState(profile)
        profile.current_session = state.session_id
        profile.total_sessions += 1
        logger.info(f"Session started: {state.session_id} | student: {profile.student_id}")
        return state

    def end_session(self, state: OrchestratorState) -> StudentProfile:
        """Kết thúc phiên, cập nhật profile."""
        state.is_complete = True
        state.phase = "complete"
        profile = state.profile
        if state.session_id not in profile.session_history:
            profile.session_history.append(state.session_id)
        profile.current_session = None
        logger.info(f"Session ended: {state.session_id} | exercises: {state.exercise_count}")
        return profile

    # ------------------------------------------------------------------
    # Phase 1: Assessment (Agent 1)
    # ------------------------------------------------------------------

    async def run_assessment(
        self,
        state: OrchestratorState,
        num_questions: int = 3,
    ) -> Dict:
        """
        Gọi Agent 1 sinh câu hỏi chẩn đoán trình độ.

        Returns:
            {
                "questions": [{"id": ..., "prompt": ..., "kc_id": ...}],
                "language": ...,
                "instructions": ...
            }
        """
        msg = AgentMessage(
            sender="orchestrator",
            receiver="agent1",
            message_type="assessment_request",
            payload={
                "student_id":    state.profile.student_id,
                "language":      state.profile.language.value,
                "num_questions": num_questions,
                "known_kcs":     list(state.profile.kc_map.keys()),
            },
            session_id=state.session_id,
        )
        state.log_message(msg)

        if self.agent1:
            result = await self.agent1.generate_assessment(msg.payload)
        else:
            result = self._mock_assessment(state.profile.language, num_questions)

        state.phase = "assessment"
        return result

    def submit_assessment_answers(
        self,
        state: OrchestratorState,
        answers: Dict[str, str],  # {question_id: code_answer}
        assessment_result: Dict,  # kết quả Agent1 phân tích câu trả lời
    ) -> StudentProfile:
        """
        Nhận kết quả Agent 1 phân tích bài test → cập nhật StudentProfile.

        assessment_result có dạng:
        {
            "kc_scores": {"kc_id": score_0_to_3, ...},
            "diagnosed_level": "Easy"|"Medium"|"Hard",
            "notes": "..."
        }
        """
        kc_scores: Dict[str, int] = assessment_result.get("kc_scores", {})

        for kc_id, score in kc_scores.items():
            from core.models.schemas import KCStatus
            if kc_id not in state.profile.kc_map:
                # Tạo KCStatus mới từ kết quả chẩn đoán
                kc_name = assessment_result.get("kc_names", {}).get(kc_id, kc_id)
                topic   = kc_id.split(".")[1] if "." in kc_id else kc_id
                kc = KCStatus(
                    kc_id=kc_id,
                    kc_name=kc_name,
                    topic=topic,
                    language=state.profile.language,
                    level=KCLevel(min(score, 3)),
                    attempts=1,
                    correct_count=score if score > 0 else 0,
                )
                state.profile.upsert_kc(kc)
            else:
                # Cập nhật KC đã có
                state.profile.kc_map[kc_id].level = KCLevel(min(score, 3))
                state.profile.kc_map[kc_id].attempts += 1

        state.phase = "exercise"
        logger.info(f"Assessment done | KCs diagnosed: {len(kc_scores)}")
        return state.profile

    # ------------------------------------------------------------------
    # Phase 2: Exercise generation (Agent 2)
    # ------------------------------------------------------------------

    async def request_exercise(self, state: OrchestratorState) -> Dict:
        """
        Gọi Agent 2 sinh bài tập phù hợp với trình độ hiện tại.

        Truyền vào Agent 2:
          - StudentProfile (level, KC yếu)
          - Ngôn ngữ
          - KC cần luyện (ưu tiên KC yếu nhất)
          - Độ khó dựa trên overall_level()

        Returns:
            exercise dict từ hệ thống cũ (có problem_description, code_solution, kc_ids...)
        """
        weak_kcs = state.profile.get_weak_kcs(max_count=3)
        target_kc_ids = [kc.kc_id for kc in weak_kcs]
        difficulty = state.profile.overall_level()

        msg = AgentMessage(
            sender="orchestrator",
            receiver="agent2",
            message_type="exercise_request",
            payload={
                "student_id":       state.profile.student_id,
                "language":         state.profile.language.value,
                "difficulty":       difficulty.value,
                "target_kc_ids":    target_kc_ids,
                "weak_kc_names":    [kc.kc_name for kc in weak_kcs],
                "student_level":    difficulty.value,
                "attempt_for_exercise": state.attempt_count,
                # Gửi thêm context để Agent2 không tạo bài trùng
                "exercise_history": [
                    state.current_exercise.get("exercise_id")
                ] if state.current_exercise else [],
            },
            session_id=state.session_id,
        )
        state.log_message(msg)

        if self.agent2:
            exercise = await self.agent2.generate_exercise(msg.payload)
        else:
            exercise = self._mock_exercise(state.profile.language, difficulty, target_kc_ids)

        state.current_exercise = exercise
        state.attempt_count = 0
        state.phase = "exercise"
        return exercise

    # ------------------------------------------------------------------
    # Phase 3: Grading (Agent 3)
    # ------------------------------------------------------------------

    async def grade_submission(
        self,
        state: OrchestratorState,
        code_submitted: str,
    ) -> FeedbackPayload:
        """
        Nhận code sinh viên nộp → gọi Agent 3 chấm → trả về FeedbackPayload.

        Flow:
          1. Tạo ExerciseAttempt
          2. Gửi Agent3 chấm
          3. Agent3 trả về kc_results + summary
          4. Tạo FeedbackPayload
          5. Gọi apply_to_profile() để cập nhật StudentProfile
        """
        if not state.current_exercise:
            raise ValueError("Chưa có bài tập hiện tại. Gọi request_exercise() trước.")

        state.attempt_count += 1

        # Tạo ExerciseAttempt
        attempt = ExerciseAttempt.create(
            student_id=state.profile.student_id,
            exercise_id=state.current_exercise.get("exercise_id", "unknown"),
            language=state.profile.language,
            code=code_submitted,
            attempt_number=state.attempt_count,
            kc_ids=state.current_exercise.get("kc_ids", []),
        )
        state.current_attempt = attempt

        msg = AgentMessage(
            sender="orchestrator",
            receiver="agent3",
            message_type="grading_request",
            payload={
                "attempt":     attempt.to_dict(),
                "exercise":    state.current_exercise,
                "kc_map":      {
                    kc_id: state.profile.kc_map[kc_id].to_dict()
                    for kc_id in attempt.kc_ids_in_exercise
                    if kc_id in state.profile.kc_map
                },
            },
            session_id=state.session_id,
        )
        state.log_message(msg)

        if self.agent3:
            raw_result = await self.agent3.grade(msg.payload)
        else:
            raw_result = self._mock_grading(attempt, state.current_exercise)

        # Xây dựng FeedbackPayload
        kc_results = {
            kc_id: KCFeedback.from_dict(fb_data)
            for kc_id, fb_data in raw_result.get("kc_results", {}).items()
        }
        feedback = FeedbackPayload.create(
            attempt=attempt,
            kc_results=kc_results,
            summary=raw_result.get("summary", ""),
        )

        # Cập nhật StudentProfile ngay lập tức
        feedback.apply_to_profile(state.profile)
        state.last_feedback = feedback
        state.exercise_count += 1

        # Log kết quả về Orchestrator
        result_msg = AgentMessage(
            sender="agent3",
            receiver="orchestrator",
            message_type="grading_result",
            payload=feedback.to_dict(),
            session_id=state.session_id,
        )
        state.log_message(result_msg)

        logger.info(
            f"Graded | score={feedback.overall_score} "
            f"| passed={feedback.passed} "
            f"| next={feedback.next_action}"
        )
        return feedback

    # ------------------------------------------------------------------
    # Điều phối bước tiếp theo
    # ------------------------------------------------------------------

    async def next_step(
        self,
        state: OrchestratorState,
    ) -> Tuple[str, Optional[Dict]]:
        """
        Dựa trên FeedbackPayload → quyết định bước tiếp theo.

        Returns:
            (action, data) trong đó action là:
              "show_assessment"   — quay về Agent1 test lại (sau nhiều bài)
              "new_exercise"      — sinh bài mới (Agent2)
              "retry_exercise"    — sinh lại bài tương tự (KC sai vẫn còn)
              "review_prerequisites" — sinh bài ôn KC prerequisite
              "advance_level"     — sinh bài khó hơn
              "session_complete"  — kết thúc phiên
        """
        if not state.last_feedback:
            return "new_exercise", None

        feedback = state.last_feedback

        # Kiểm tra kết thúc phiên
        if state.exercise_count >= 10:
            return "session_complete", None

        # Kiểm tra nên reassess sau mỗi 5 bài
        if state.exercise_count > 0 and state.exercise_count % 5 == 0:
            return "show_assessment", None

        action = feedback.next_action

        if action == "retry_exercise" and state.attempt_count < self.MAX_ATTEMPTS_PER_EXERCISE:
            # Còn được thử lại → sinh bài tương tự với KC sai
            exercise = await self._request_retry_exercise(state, feedback.weak_kc_ids)
            return "retry_exercise", exercise

        elif action == "review_prerequisites":
            # Cần ôn KC prerequisite → sinh bài dễ hơn
            exercise = await self._request_prerequisite_exercise(state, feedback)
            return "review_prerequisites", exercise

        elif action == "advance_level":
            exercise = await self.request_exercise(state)
            return "advance_level", exercise

        else:
            # continue_same_level hoặc mặc định
            exercise = await self.request_exercise(state)
            return "new_exercise", exercise

    async def _request_retry_exercise(
        self,
        state: OrchestratorState,
        weak_kc_ids: list,
    ) -> Dict:
        """Sinh lại bài tập tập trung vào đúng KC sinh viên vừa làm sai."""
        original_weak = state.profile.get_weak_kcs()
        # Ưu tiên KC vừa sai
        state.profile.kc_map  # đảm bảo đã update
        return await self.request_exercise(state)

    async def _request_prerequisite_exercise(
        self,
        state: OrchestratorState,
        feedback: FeedbackPayload,
    ) -> Dict:
        """Sinh bài ôn KC prerequisite."""
        # Tìm reference_kc từ feedback
        prereq_ids = [
            fb.reference_kc
            for fb in feedback.get_wrong_kcs()
            if fb.reference_kc
        ]
        if prereq_ids:
            # Tạm thời mark KC prereq là needs_review
            for pid in prereq_ids:
                if pid in state.profile.kc_map:
                    state.profile.kc_map[pid].needs_review = True
        return await self.request_exercise(state)

    # ------------------------------------------------------------------
    # Mock data (dùng khi chưa có agent thật)
    # ------------------------------------------------------------------

    def _mock_assessment(self, language: Language, num_q: int) -> Dict:
        """Mock câu hỏi test đơn giản để UI chạy được khi chưa có Agent1 thật."""
        questions = []
        templates = {
            Language.JAVA: [
                {"id": "q1", "kc_id": "java.list.add",
                 "prompt": "Viết code Java thêm 3 phần tử vào ArrayList và in ra màn hình."},
                {"id": "q2", "kc_id": "java.loop.for",
                 "prompt": "Dùng vòng lặp for duyệt qua mảng int[] arr = {1,2,3,4,5} và tính tổng."},
                {"id": "q3", "kc_id": "java.map.put",
                 "prompt": "Tạo HashMap<String, Integer> lưu tên và tuổi của 2 người bất kỳ."},
            ],
            Language.PYTHON: [
                {"id": "q1", "kc_id": "py.list.append",
                 "prompt": "Tạo list rỗng và thêm 3 số nguyên vào bằng append()."},
                {"id": "q2", "kc_id": "py.loop.for",
                 "prompt": "Dùng vòng lặp for tính tổng các phần tử trong list [1,2,3,4,5]."},
                {"id": "q3", "kc_id": "py.dict.update",
                 "prompt": "Tạo dict lưu thông tin 1 sinh viên (tên, tuổi, điểm)."},
            ],
        }
        tmpl = templates.get(language, templates[Language.JAVA])
        return {
            "questions": tmpl[:num_q],
            "language":  language.value,
            "instructions": "Viết code trực tiếp. Không cần import nếu không bắt buộc.",
        }

    def _mock_exercise(
        self,
        language: Language,
        difficulty: Difficulty,
        target_kc_ids: list,
    ) -> Dict:
        """Mock bài tập để UI chạy được khi chưa có Agent2 thật."""
        import uuid as _uuid
        kc_id = target_kc_ids[0] if target_kc_ids else "general"
        return {
            "exercise_id":        str(_uuid.uuid4())[:8],
            "kc_ids":             target_kc_ids[:2],
            "language":           language.value,
            "difficulty":         difficulty.value,
            "problem_description": (
                f"[Mock - {difficulty.value}] Viết hàm `solve()` bằng {language.value} "
                f"liên quan đến KC: {kc_id}. "
                "Hàm nhận vào một list số nguyên và trả về tổng các số chẵn."
            ),
            "signature_function": "public int solve(List<Integer> nums)" if language == Language.JAVA
                                  else "def solve(nums: list) -> int",
            "test_cases":         "Input: [1,2,3,4] → Output: 6\nInput: [1,3,5] → Output: 0",
            "reference":          f"Xem lại KC: {kc_id}",
        }

    def _mock_grading(
        self,
        attempt: ExerciseAttempt,
        exercise: Dict,
    ) -> Dict:
        """Mock kết quả chấm để UI chạy được khi chưa có Agent3 thật."""
        kc_ids = exercise.get("kc_ids", ["kc_mock"])
        kc_results = {}
        for i, kc_id in enumerate(kc_ids):
            correct = i == 0  # KC đầu đúng, KC sau sai (mock)
            kc_results[kc_id] = {
                "kc_id":        kc_id,
                "kc_name":      kc_id.split(".")[-1] if "." in kc_id else kc_id,
                "is_correct":   correct,
                "score":        3 if correct else 1,
                "error_type":   None if correct else "logic_error",
                "error_detail": None if correct else f"[Mock] Chưa áp dụng đúng {kc_id}.",
                "correct_code": None if correct else "// Xem lại cách dùng " + kc_id,
                "advice":       None if correct else f"Hãy ôn lại lý thuyết về {kc_id}.",
                "reference_kc": None,
            }
        return {
            "kc_results": kc_results,
            "summary": "[Mock] Bài làm có điểm mạnh và điểm cần cải thiện.",
        }


# ---------------------------------------------------------------------------
# Factory — tạo Orchestrator với 3 agent thật
# ---------------------------------------------------------------------------

def create_orchestrator(groq_api_key: str = None) -> "Orchestrator":
    """
    Khởi tạo Orchestrator với 3 agent thật.
    Nếu không có groq_api_key → fallback sang mock/rule-based.
    
    Dùng trong app.py:
        orc = create_orchestrator(os.getenv("GROQ_API_KEY"))
    """
    import os
    key = groq_api_key or os.getenv("GROQ_API_KEY", "")

    from core.agents.agent1.assessment_agent import AssessmentAgent
    from core.agents.agent2.exercise_agent import ExerciseAgent
    from core.agents.agent3.grading_agent import GradingAgent

    agent1 = AssessmentAgent(groq_api_key=key)
    agent2 = ExerciseAgent(groq_api_key=key)
    agent3 = GradingAgent(groq_api_key=key)

    # Patch interface để khớp với Orchestrator.grade_submission() call
    # Orchestrator gọi agent1.generate_assessment(payload)
    # Orchestrator gọi agent2.generate_exercise(payload)
    # Orchestrator gọi agent3.grade(payload)
    # → 3 method name đã khớp, không cần wrap thêm

    return Orchestrator(agent1=agent1, agent2=agent2, agent3=agent3)
