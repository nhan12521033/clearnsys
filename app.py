"""
app.py — Adaptive Code Learning System
=======================================
Streamlit UI hoàn chỉnh cho hệ thống học code thích ứng 3 agent.
Chạy: streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import asyncio
import streamlit as st
from datetime import datetime

from core.models.schemas import StudentProfile, Language, KCLevel, Difficulty
from core.orchestrator.orchestrator import Orchestrator, OrchestratorState
from core.config.settings import settings
from core.storage.database import Database

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Adaptive Code Learning",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS tối giản
st.markdown("""
<style>
.kc-card { border-left: 4px solid #4CAF50; padding: 8px 12px; margin: 4px 0;
           border-radius: 4px; background: rgba(76,175,80,0.05); }
.kc-card.wrong { border-left-color: #f44336; background: rgba(244,67,54,0.05); }
.kc-card.warn  { border-left-color: #ff9800; background: rgba(255,152,0,0.05); }
.score-big { font-size: 2.5rem; font-weight: 700; text-align: center; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 12px;
         font-size: 0.75rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Singletons
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_db() -> Database:
    return Database()


def get_orchestrator() -> Orchestrator:
    if "orchestrator" not in st.session_state:
        from core.orchestrator.orchestrator import create_orchestrator
        st.session_state["orchestrator"] = create_orchestrator(settings.groq_api_key)
    return st.session_state["orchestrator"]


def get_state() -> OrchestratorState | None:
    return st.session_state.get("orc_state")


def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ──────────────────────────────────────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────────────────────────────────────

def level_badge(level: KCLevel) -> str:
    return {
        KCLevel.NOT_SEEN:   "⬜",
        KCLevel.ATTEMPTED:  "🟡",
        KCLevel.DEVELOPING: "🟠",
        KCLevel.MASTERED:   "🟢",
    }.get(level, "❓")


def level_label(level: KCLevel) -> str:
    return {
        KCLevel.NOT_SEEN:   "Chưa gặp",
        KCLevel.ATTEMPTED:  "Đang học",
        KCLevel.DEVELOPING: "Phát triển",
        KCLevel.MASTERED:   "Thành thạo",
    }.get(level, "?")


def diff_icon(d: str) -> str:
    return {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}.get(d, "⚪")


def lang_to_code(lang: str) -> str:
    return {"Java": "java", "Python": "python", "C++": "cpp",
            "JavaScript": "javascript", "C#": "csharp"}.get(lang, "text")


def format_test_cases(tc) -> str:
    """Chuẩn hoá test_cases từ list[dict] hoặc str sang chuỗi hiển thị."""
    if isinstance(tc, list):
        lines = []
        for i, t in enumerate(tc, 1):
            if isinstance(t, dict):
                inp = t.get("input", "")
                out = t.get("expected_output", t.get("output", ""))
                exp = t.get("explanation", "")
                lines.append(f"Test {i}: Input={inp}  →  Output={out}"
                             + (f"  ({exp})" if exp else ""))
            else:
                lines.append(str(t))
        return "\n".join(lines)
    return str(tc) if tc else ""


def render_progress_bar(label: str, value: float, max_val: float = 1.0):
    pct = min(value / max_val, 1.0)
    color = "#4CAF50" if pct >= 0.7 else "#ff9800" if pct >= 0.4 else "#f44336"
    st.markdown(f"""
    <div style="margin:4px 0">
      <div style="font-size:0.8rem;color:#888">{label}</div>
      <div style="background:#eee;border-radius:4px;height:8px">
        <div style="width:{pct*100:.0f}%;background:{color};height:8px;border-radius:4px"></div>
      </div>
      <div style="font-size:0.75rem;text-align:right">{value*100:.0f}%</div>
    </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 💻 Code Learning")

        # LLM status
        if settings.llm_available:
            st.success("🤖 AI: Online", icon="✅")
        else:
            st.warning("🤖 AI: Offline (rule-based)", icon="⚠️")

        state = get_state()
        if not state:
            st.markdown("---")
            st.info("Bắt đầu phiên học để xem tiến độ.")
            _sidebar_login_hint()
            return

        profile = state.profile

        # Student info
        st.markdown(f"### {profile.name}")
        st.markdown(f"**Ngôn ngữ:** {profile.language.value}  {diff_icon(profile.overall_level().value)} **{profile.overall_level().value}**")

        # Metrics
        col1, col2 = st.columns(2)
        col1.metric("Bài làm", state.exercise_count)
        col2.metric("Thành thạo", f"{profile.mastery_rate()*100:.0f}%")

        # Progress bar tổng
        render_progress_bar("Tiến độ phiên", state.exercise_count / settings.max_exercises_per_session)

        # KC map
        if profile.kc_map:
            st.markdown("---")
            st.markdown("**Tiến độ KC**")
            for kc in sorted(profile.kc_map.values(), key=lambda x: (-x.level.value, x.kc_name)):
                acc = f"{kc.accuracy()*100:.0f}%" if kc.attempts > 0 else "—"
                st.markdown(
                    f"{level_badge(kc.level)} `{kc.kc_name}` "
                    f"<span style='font-size:0.75rem;color:#888'>{acc}</span>",
                    unsafe_allow_html=True
                )

        # Score trend (nếu có)
        db = get_db()
        trend = db.get_score_trend(profile.student_id, 8)
        if len(trend) >= 3:
            st.markdown("---")
            st.markdown("**Xu hướng điểm**")
            st.line_chart({"Điểm": trend}, height=80)

        # Navigation
        st.markdown("---")
        page = st.session_state.get("page", "onboarding")
        if page not in ("onboarding", "summary") and st.button("🏁 Kết thúc phiên", use_container_width=True):
            orc = get_orchestrator()
            orc.end_session(state)
            db.save_profile(profile)
            db.save_session(state.session_id, profile.student_id,
                            state.started_at, state.exercise_count, True,
                            state.to_summary())
            st.session_state["page"] = "summary"
            st.rerun()

        st.caption(f"Session: `{state.session_id}`")
        st.caption(f"Phase: `{state.phase}`")


def _sidebar_login_hint():
    """Gợi ý load profile cũ ở sidebar."""
    db = get_db()
    all_profiles = db.list_all_profiles()
    if all_profiles:
        st.markdown("---")
        st.markdown("**Tiếp tục phiên cũ**")
        choices = {f"{p['name']} ({p['language']})": p["student_id"] for p in all_profiles[:5]}
        chosen = st.selectbox("Chọn hồ sơ", ["— Mới —"] + list(choices.keys()), key="sidebar_profile_select")
        if chosen != "— Mới —" and st.button("Tải hồ sơ", use_container_width=True, key="sidebar_load"):
            sid = choices[chosen]
            profile = db.load_profile(sid)
            if profile:
                orc = get_orchestrator()
                state = orc.start_session(profile)
                st.session_state["orc_state"] = state
                st.session_state["page"] = "exercise"
                st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# Page: Onboarding
# ──────────────────────────────────────────────────────────────────────────────

def page_onboarding():
    st.markdown("# 💻 Adaptive Code Learning")
    st.markdown("Hệ thống luyện lập trình cá nhân hoá theo trình độ của bạn.")
    st.markdown("---")

    db = get_db()
    all_profiles = db.list_all_profiles()

    tab_new, tab_load = st.tabs(["🆕 Sinh viên mới", "📂 Tiếp tục học"])

    # ── Tab: Sinh viên mới ────────────────────────────────────────────
    with tab_new:
        col_form, col_info = st.columns([1, 1], gap="large")

        with col_form:
            st.subheader("Tạo hồ sơ học tập")
            name = st.text_input("Họ và tên *", placeholder="Nguyễn Văn A", key="new_name")
            language = st.selectbox("Ngôn ngữ lập trình *",
                                    [l.value for l in Language], key="new_lang")
            st.markdown(" ")
            if st.button("▶ Bắt đầu học", type="primary", use_container_width=True):
                if not name.strip():
                    st.warning("Vui lòng nhập tên.")
                    return
                profile = StudentProfile.create_new(name.strip(), Language(language))
                db.save_profile(profile)
                orc = get_orchestrator()
                state = orc.start_session(profile)
                st.session_state["orc_state"] = state
                st.session_state["page"] = "assessment"
                st.rerun()

        with col_info:
            st.subheader("Quy trình học")
            st.markdown("""
**1️⃣ Kiểm tra trình độ** (Agent 1)
Làm bài test ngắn → hệ thống xác định KC bạn đã biết và chưa biết.

**2️⃣ Luyện bài tập** (Agent 2)
Nhận bài phù hợp trình độ, gõ code hoặc upload file.

**3️⃣ Nhận phản hồi** (Agent 3)
Chấm bài chi tiết theo từng KC, chỉ ra đúng/sai và lời khuyên.

**🔄 Vòng lặp thích ứng**
Agent 3 báo kết quả về Agent 1 → sinh bài mới tập trung vào điểm yếu.
            """)

    # ── Tab: Load profile ─────────────────────────────────────────────
    with tab_load:
        if not all_profiles:
            st.info("Chưa có hồ sơ nào được lưu.")
        else:
            st.subheader("Chọn hồ sơ để tiếp tục")
            for p in all_profiles:
                profile_obj = db.load_profile(p["student_id"])
                stats = db.get_student_stats(p["student_id"])
                col_a, col_b, col_c = st.columns([3, 2, 1])
                with col_a:
                    st.markdown(f"**{p['name']}** — {p['language']}")
                    if profile_obj:
                        st.caption(f"Thành thạo: {profile_obj.mastery_rate()*100:.0f}% | "
                                   f"Bài: {stats.get('total_attempts', 0)} | "
                                   f"Điểm TB: {stats.get('avg_score', 0) or 0:.1f}")
                with col_b:
                    last = p.get("updated_at", "")[:10]
                    st.caption(f"Cập nhật: {last}")
                with col_c:
                    if st.button("Tải", key=f"load_{p['student_id']}", use_container_width=True):
                        if profile_obj:
                            orc = get_orchestrator()
                            state = orc.start_session(profile_obj)
                            st.session_state["orc_state"] = state
                            st.session_state["page"] = "exercise"
                            st.rerun()
                st.divider()


# ──────────────────────────────────────────────────────────────────────────────
# Page: Assessment
# ──────────────────────────────────────────────────────────────────────────────

def page_assessment():
    state = get_state()
    if not state:
        st.session_state["page"] = "onboarding"; st.rerun()

    st.markdown(f"# 📋 Kiểm tra trình độ")
    st.markdown(f"Xin chào **{state.profile.name}**! Làm bài test ngắn để hệ thống hiểu trình độ của bạn.")

    # Sinh câu hỏi
    if "assess_data" not in st.session_state:
        with st.spinner("Agent 1 đang chuẩn bị câu hỏi..."):
            orc = get_orchestrator()
            result = run_async(orc.run_assessment(state, settings.assessment_num_questions))
            st.session_state["assess_data"] = result

    data = st.session_state["assess_data"]
    questions = data.get("questions", [])

    st.info(f"📌 {data.get('instructions', '')}")
    st.markdown("---")

    answers = {}
    for i, q in enumerate(questions):
        diff = q.get("difficulty", "Easy")
        st.markdown(
            f"**Câu {i+1}** {diff_icon(diff)} `{diff}` — *KC: {q.get('kc_name', '')}*"
        )
        st.markdown(f"> {q['prompt']}")
        code = st.text_area(
            "code",
            height=130,
            key=f"assess_q_{q['id']}",
            placeholder=f"// Viết code {state.profile.language.value}...",
            label_visibility="collapsed",
        )
        answers[q["id"]] = code
        if i < len(questions) - 1:
            st.markdown("---")

    st.markdown(" ")
    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("✅ Nộp bài test", type="primary", use_container_width=True):
            with st.spinner("Agent 1 đang phân tích bài làm..."):
                orc = get_orchestrator()
                if orc.agent1:
                    analysis = run_async(orc.agent1.analyze_answers({
                        "answers": answers, "questions": questions,
                        "language": state.profile.language.value,
                    }))
                else:
                    analysis = _rule_analyze(questions, answers)
            orc.submit_assessment_answers(state, answers, analysis)
            _show_assessment_result(analysis, questions)
            db = get_db()
            db.save_profile(state.profile)
            st.session_state.pop("assess_data", None)
            st.session_state["page"] = "exercise"
            st.rerun()

    with col2:
        if st.button("⏭ Bỏ qua (dùng level mặc định)", use_container_width=True):
            orc = get_orchestrator()
            orc.submit_assessment_answers(state, {}, {"kc_scores": {}, "diagnosed_level": "Easy"})
            st.session_state.pop("assess_data", None)
            st.session_state["page"] = "exercise"
            st.rerun()


def _show_assessment_result(analysis: dict, questions: list):
    """Flash kết quả chẩn đoán trước khi chuyển trang."""
    level = analysis.get("diagnosed_level", "Easy")
    kc_scores = analysis.get("kc_scores", {})
    st.success(f"Chẩn đoán xong! Trình độ: **{diff_icon(level)} {level}**")
    if kc_scores:
        cols = st.columns(min(len(kc_scores), 4))
        for i, (kc_id, score) in enumerate(kc_scores.items()):
            name = analysis.get("kc_names", {}).get(kc_id, kc_id.split(".")[-1])
            cols[i % len(cols)].metric(name, f"{score}/3")


def _rule_analyze(questions: list, answers: dict) -> dict:
    """Fallback khi không có agent1."""
    kc_scores, kc_names = {}, {}
    for q in questions:
        kc_id = q.get("kc_id", "unknown")
        ans = answers.get(q["id"], "").strip()
        kc_scores[kc_id] = 1 if len(ans) > 15 else 0
        kc_names[kc_id] = q.get("kc_name", kc_id.split(".")[-1])
    avg = sum(kc_scores.values()) / max(len(kc_scores), 1)
    return {
        "kc_scores": kc_scores,
        "kc_names": kc_names,
        "diagnosed_level": "Hard" if avg >= 2.5 else "Medium" if avg >= 1.5 else "Easy",
        "notes": "Rule-based analysis.",
    }


# ──────────────────────────────────────────────────────────────────────────────
# Page: Exercise
# ──────────────────────────────────────────────────────────────────────────────

def page_exercise():
    state = get_state()
    if not state:
        st.session_state["page"] = "onboarding"; st.rerun()

    # Load bài mới nếu cần
    if "exercise" not in st.session_state or st.session_state.get("need_new_exercise"):
        with st.spinner("Agent 2 đang sinh bài tập phù hợp..."):
            orc = get_orchestrator()
            ex = run_async(orc.request_exercise(state))
            st.session_state["exercise"] = ex
            st.session_state["need_new_exercise"] = False
            st.session_state.pop("uploaded_code", None)

    ex = st.session_state["exercise"]
    lang_code = lang_to_code(ex.get("language", "Java"))

    # ── Header ────────────────────────────────────────────────────────
    col_h1, col_h2, col_h3 = st.columns([4, 1, 1])
    with col_h1:
        st.markdown(f"## 📝 Bài tập lập trình")
    with col_h2:
        diff = ex.get("difficulty", "Easy")
        st.markdown(f"**Độ khó**<br>{diff_icon(diff)} {diff}", unsafe_allow_html=True)
    with col_h3:
        attempt_txt = f"{state.attempt_count}/{settings.max_attempts_per_exercise}"
        st.markdown(f"**Lần thử**<br>`{attempt_txt}`", unsafe_allow_html=True)
    st.markdown("---")

    # ── 2 cột: Đề bài | Editor ────────────────────────────────────────
    col_left, col_right = st.columns([1, 1], gap="medium")

    with col_left:
        st.subheader("Đề bài")
        st.markdown(ex.get("problem_description", ""))

        if ex.get("signature_function"):
            st.markdown("**Function signature:**")
            st.code(ex["signature_function"], language=lang_code)

        tc = ex.get("test_cases")
        if tc:
            with st.expander("🧪 Test cases", expanded=False):
                st.text(format_test_cases(tc))

        if ex.get("hint"):
            with st.expander("💡 Gợi ý", expanded=False):
                st.markdown(ex["hint"])

        # KC liên quan
        kc_ids = ex.get("kc_ids", [])
        if kc_ids:
            st.markdown("**KC cần áp dụng:**")
            for kid in kc_ids:
                kc = state.profile.kc_map.get(kid)
                badge = level_badge(kc.level) if kc else "⬜"
                name = (kc.kc_name if kc else kid.split(".")[-1])
                st.markdown(f"{badge} `{name}`")

    with col_right:
        st.subheader("Code của bạn")

        # Upload file
        uploaded = st.file_uploader(
            f"Upload file .{lang_code} (tuỳ chọn)",
            type=["java", "py", "cpp", "cs", "js"],
            key=f"upload_{ex.get('exercise_id', '')}",
        )
        if uploaded:
            st.session_state["uploaded_code"] = uploaded.read().decode("utf-8", errors="replace")
            st.success(f"Đã tải: `{uploaded.name}`")

        default_code = st.session_state.get("uploaded_code", "")
        code_input = st.text_area(
            "Editor",
            value=default_code,
            height=320,
            placeholder=f"// Viết code {ex.get('language', '')} tại đây...",
            key=f"editor_{ex.get('exercise_id', '')}",
            label_visibility="collapsed",
        )

        if st.session_state.get("uploaded_code") and code_input != st.session_state["uploaded_code"]:
            st.session_state.pop("uploaded_code", None)

        col_sub, col_skip = st.columns([3, 1])
        with col_sub:
            if st.button("🚀 Nộp bài", type="primary", use_container_width=True):
                final_code = code_input or st.session_state.get("uploaded_code", "")
                if not final_code or len(final_code.strip()) < 5:
                    st.warning("Vui lòng viết hoặc upload code trước khi nộp.")
                else:
                    with st.spinner("Agent 3 đang chấm bài..."):
                        orc = get_orchestrator()
                        feedback = run_async(orc.grade_submission(state, final_code))
                        db = get_db()
                        db.save_feedback(feedback, state.session_id, state.attempt_count)
                        db.save_profile(state.profile)
                        st.session_state["last_feedback"] = feedback
                    st.session_state["page"] = "feedback"
                    st.rerun()

        with col_skip:
            if st.button("⏭ Bỏ qua", use_container_width=True):
                st.session_state["need_new_exercise"] = True
                st.rerun()

    # ── Feedback nhanh khi retry ──────────────────────────────────────
    if state.last_feedback and state.attempt_count > 0:
        fb = state.last_feedback
        color = "green" if fb.passed else "red"
        icon  = "✅" if fb.passed else "❌"
        st.markdown(f"---")
        st.markdown(
            f"{icon} **Lần trước:** `{fb.overall_score}/10` — {fb.summary}  "
            f"*(Còn {settings.max_attempts_per_exercise - state.attempt_count} lần thử)*"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Page: Feedback
# ──────────────────────────────────────────────────────────────────────────────

def page_feedback():
    state = get_state()
    feedback = st.session_state.get("last_feedback")
    if not state or not feedback:
        st.session_state["page"] = "exercise"; st.rerun()

    # ── Score header ──────────────────────────────────────────────────
    score = feedback.overall_score
    if feedback.passed:
        st.success(f"### ✅ Đạt!  {score:.1f} / 10")
    else:
        st.error(f"### ❌ Chưa đạt  {score:.1f} / 10")

    st.markdown(f"**Nhận xét:** {feedback.summary}")
    st.markdown("---")

    # ── KC results ────────────────────────────────────────────────────
    correct_kcs = feedback.get_correct_kcs()
    wrong_kcs   = feedback.get_wrong_kcs()

    if correct_kcs:
        st.subheader(f"✅ KC đúng ({len(correct_kcs)})")
        cols = st.columns(min(len(correct_kcs), 3))
        for i, fb in enumerate(correct_kcs):
            with cols[i % len(cols)]:
                st.markdown(
                    f'<div class="kc-card"><b>{fb.kc_name}</b><br>'
                    f'<span style="font-size:1.5rem">{"⭐"*fb.score}</span>'
                    f'<span style="color:#888"> {fb.score}/3</span></div>',
                    unsafe_allow_html=True
                )

    if wrong_kcs:
        st.markdown("---")
        st.subheader(f"⚠️ KC cần cải thiện ({len(wrong_kcs)})")
        for fb in wrong_kcs:
            lang_code = lang_to_code(state.profile.language.value)
            with st.container(border=True):
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.markdown(f"**{fb.kc_name}**")
                    if fb.error_type:
                        err_labels = {
                            "logic_error": "🔴 Lỗi logic",
                            "syntax_error": "🔴 Lỗi cú pháp",
                            "missing_concept": "🟠 Thiếu KC",
                            "wrong_api": "🟡 Sai API",
                            "incomplete": "⬜ Chưa hoàn chỉnh",
                            "off_topic": "🔵 Lạc đề",
                        }
                        st.caption(err_labels.get(fb.error_type, fb.error_type))
                with col_b:
                    st.markdown(
                        f'<div style="text-align:center;font-size:1.8rem">{"⭐"*fb.score}{"☆"*(3-fb.score)}</div>'
                        f'<div style="text-align:center;color:#888;font-size:0.8rem">{fb.score}/3</div>',
                        unsafe_allow_html=True
                    )

                if fb.error_detail:
                    st.markdown(f"**Lỗi:** {fb.error_detail}")

                if fb.advice:
                    st.info(f"💡 **Lời khuyên:** {fb.advice}")

                col_c1, col_c2 = st.columns(2)
                with col_c1:
                    if fb.correct_code:
                        with st.expander("📖 Xem code mẫu"):
                            st.code(fb.correct_code, language=lang_code)
                with col_c2:
                    if fb.reference_kc:
                        ref_kc = state.profile.kc_map.get(fb.reference_kc)
                        ref_name = ref_kc.kc_name if ref_kc else fb.reference_kc.split(".")[-1]
                        st.markdown(f"📚 Ôn lại: **{ref_name}**")

    # ── Next action ───────────────────────────────────────────────────
    st.markdown("---")
    _render_next_action_section(state, feedback)


def _render_next_action_section(state, feedback):
    """Hiển thị section hành động tiếp theo với giải thích rõ ràng."""
    action = feedback.next_action
    action_messages = {
        "advance_level":        ("🎉", "Xuất sắc! Tăng độ khó bài tiếp theo."),
        "continue_same_level":  ("▶️", "Tiếp tục bài mới cùng level."),
        "retry_exercise":       ("🔄", "Nên làm lại bài với KC còn sai."),
        "review_prerequisites": ("📚", "Cần ôn lại KC nền tảng trước."),
        "session_complete":     ("🏁", "Đã hoàn thành phiên học!"),
    }
    icon, msg = action_messages.get(action, ("▶️", "Bài tiếp theo."))
    st.markdown(f"**Gợi ý:** {icon} {msg}")

    orc = get_orchestrator()
    db  = get_db()

    col1, col2, col3 = st.columns(3)
    with col1:
        btn_label = "🏁 Xem tổng kết" if action == "session_complete" else "▶ Bài tiếp theo"
        if st.button(btn_label, type="primary", use_container_width=True):
            next_action, next_ex = run_async(orc.next_step(state))
            db.save_profile(state.profile)
            if next_action == "session_complete":
                orc.end_session(state)
                db.save_session(state.session_id, state.profile.student_id,
                                state.started_at, state.exercise_count, True,
                                state.to_summary())
                st.session_state["page"] = "summary"
            elif next_action == "show_assessment":
                st.session_state.pop("assess_data", None)
                st.session_state["page"] = "assessment"
            else:
                if next_ex:
                    st.session_state["exercise"] = next_ex
                    st.session_state["need_new_exercise"] = False
                else:
                    st.session_state["need_new_exercise"] = True
                st.session_state["page"] = "exercise"
            st.rerun()

    with col2:
        remaining = settings.max_attempts_per_exercise - state.attempt_count
        if action in ("retry_exercise",) and remaining > 0:
            if st.button(f"🔄 Thử lại ({remaining} lần còn)", use_container_width=True):
                st.session_state["page"] = "exercise"
                st.rerun()

    with col3:
        if st.button("🏁 Kết thúc phiên", use_container_width=True):
            orc.end_session(state)
            db.save_profile(state.profile)
            st.session_state["page"] = "summary"
            st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# Page: Summary
# ──────────────────────────────────────────────────────────────────────────────

def page_summary():
    state = get_state()
    if not state:
        st.session_state["page"] = "onboarding"; st.rerun()

    profile = state.profile
    db = get_db()
    orc = get_orchestrator()

    if not state.is_complete:
        orc.end_session(state)
        db.save_profile(profile)

    st.markdown("# 🏁 Tổng kết phiên học")
    st.markdown(f"**Sinh viên:** {profile.name} — **{profile.language.value}**")
    st.markdown("---")

    # ── Metrics row ───────────────────────────────────────────────────
    stats = db.get_student_stats(profile.student_id)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Bài đã làm", state.exercise_count)
    col2.metric("Tỉ lệ đạt", f"{stats.get('pass_rate', 0)*100:.0f}%")
    col3.metric("Điểm trung bình", f"{stats.get('avg_score') or 0:.1f}/10")
    col4.metric("Trình độ hiện tại", profile.overall_level().value)

    # ── Score chart ───────────────────────────────────────────────────
    trend = db.get_score_trend(profile.student_id, 10)
    if trend:
        st.markdown("---")
        st.subheader("📈 Xu hướng điểm số")
        st.line_chart({"Điểm / 10": trend})

    # ── KC breakdown ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Tiến độ Knowledge Components")

    mastered  = profile.get_mastered_kcs()
    weak      = profile.get_weak_kcs(99)
    not_seen  = [kc for kc in profile.kc_map.values() if kc.level == KCLevel.NOT_SEEN]

    summary_col1, summary_col2, summary_col3 = st.columns(3)
    summary_col1.metric("🟢 Thành thạo", len(mastered))
    summary_col2.metric("🟡 Đang học", len(weak))
    summary_col3.metric("⬜ Chưa gặp", len(not_seen))

    if mastered:
        with st.expander(f"🟢 KC đã thành thạo ({len(mastered)})", expanded=True):
            for kc in mastered:
                st.markdown(
                    f"🟢 **{kc.kc_name}** — "
                    f"{kc.attempts} lần thử, accuracy **{kc.accuracy()*100:.0f}%**"
                )

    if weak:
        with st.expander(f"⚠️ KC cần luyện thêm ({len(weak)})", expanded=True):
            for kc in weak:
                icon = level_badge(kc.level)
                acc_str = f"{kc.accuracy()*100:.0f}%" if kc.attempts else "—"
                st.markdown(
                    f"{icon} **{kc.kc_name}** — "
                    f"{kc.attempts} lần thử, accuracy {acc_str}"
                )
                if kc.error_history:
                    st.caption("Lỗi thường gặp: " + " • ".join(kc.error_history[-2:]))

    # ── Lịch sử bài làm ──────────────────────────────────────────────
    history = db.get_student_history(profile.student_id, 10)
    if history:
        st.markdown("---")
        with st.expander("📋 Lịch sử 10 bài gần nhất"):
            for i, h in enumerate(history, 1):
                icon = "✅" if h["passed"] else "❌"
                st.markdown(
                    f"{icon} **Bài {i}** — Điểm: `{h['overall_score']}/10` "
                    f"— Hành động tiếp: `{h['next_action']}` "
                    f"— {h['created_at'][:16]}"
                )

    # ── Actions ───────────────────────────────────────────────────────
    st.markdown("---")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("🔄 Phiên học mới (tiếp tục profile)", type="primary", use_container_width=True):
            # Giữ nguyên profile, reset session
            new_state = get_orchestrator().start_session(profile)
            st.session_state["orc_state"] = new_state
            for k in ["exercise", "last_feedback", "assess_data",
                      "need_new_exercise", "uploaded_code"]:
                st.session_state.pop(k, None)
            st.session_state["page"] = "assessment"
            st.rerun()

    with col_b:
        if st.button("🆕 Sinh viên mới", use_container_width=True):
            for k in ["orc_state", "orchestrator", "exercise", "last_feedback",
                      "assess_data", "need_new_exercise", "uploaded_code", "page"]:
                st.session_state.pop(k, None)
            st.rerun()

    with col_c:
        # Export profile JSON
        profile_json = profile.to_json(indent=2)
        st.download_button(
            "⬇️ Xuất hồ sơ JSON",
            data=profile_json,
            file_name=f"profile_{profile.student_id}.json",
            mime="application/json",
            use_container_width=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()
    page = st.session_state.get("page", "onboarding")

    PAGES = {
        "onboarding": page_onboarding,
        "assessment":  page_assessment,
        "exercise":    page_exercise,
        "feedback":    page_feedback,
        "summary":     page_summary,
    }
    PAGES.get(page, page_onboarding)()


if __name__ == "__main__":
    main()
