"""
grading_agent.py — Agent 3
===========================
Nhiệm vụ:
  - Nhận code sinh viên + đề bài + danh sách KC
  - Chấm từng KC: đúng/sai, lỗi ở đâu, tại sao sai
  - Đưa lời khuyên cụ thể cho từng KC sai
  - Trả về raw_result dict cho Orchestrator build FeedbackPayload

Interface Orchestrator gọi:
  await agent3.grade(payload) → {kc_results, summary}

Kc_results dict format (mỗi kc_id):
  {
    kc_id, kc_name, is_correct, score (0-3),
    error_type, error_detail, correct_code, advice, reference_kc
  }
"""

from __future__ import annotations
import json
import logging
import re
import asyncio
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama-3.3-70b-versatile"

# Mapping lỗi phổ biến theo ngôn ngữ
ERROR_TYPES = {
    "logic_error":       "Lỗi logic — code chạy được nhưng kết quả sai",
    "syntax_error":      "Lỗi cú pháp — code không biên dịch/chạy được",
    "missing_concept":   "Thiếu KC — chưa áp dụng KC cần thiết",
    "wrong_api":         "Dùng sai API/method",
    "incomplete":        "Code chưa hoàn chỉnh",
    "off_topic":         "Code không liên quan đến đề bài",
}


def _build_grading_prompt(
    code: str,
    exercise: Dict,
    kc_list: List[Dict],
    language: str,
) -> str:
    kc_descriptions = "\n".join(
        f"  - {kc['kc_id']}: {kc.get('kc_name', kc['kc_id'])}"
        for kc in kc_list
    )
    test_cases_str = json.dumps(exercise.get("test_cases", []), ensure_ascii=False, indent=2)

    return f"""Bạn là giáo viên chấm bài lập trình {language} chuyên nghiệp.

Đề bài:
{exercise.get('problem_description', '')}

Function signature:
{exercise.get('signature_function', '')}

Test cases:
{test_cases_str}

Code của sinh viên:
```{language.lower()}
{code}
```

Knowledge Components (KC) cần chấm:
{kc_descriptions}

Nhiệm vụ: Chấm từng KC theo thang điểm 0-3:
  0 = Hoàn toàn không áp dụng hoặc sai hoàn toàn
  1 = Có cố gắng nhưng sai logic chính
  2 = Đúng một phần, có lỗi nhỏ
  3 = Áp dụng đúng và chính xác

Với mỗi KC SAI (score < 3), phải chỉ ra:
- Lỗi ở đâu trong code (dòng/đoạn code cụ thể)
- Tại sao sai
- Code đúng nên viết như thế nào
- Lời khuyên ngắn gọn để sinh viên cải thiện

Trả về JSON (chỉ JSON, không giải thích):
{{
  "kc_results": {{
    "<kc_id>": {{
      "kc_id": "<kc_id>",
      "kc_name": "<tên KC>",
      "is_correct": <true|false>,
      "score": <0|1|2|3>,
      "error_type": "<logic_error|syntax_error|missing_concept|wrong_api|incomplete|off_topic|null>",
      "error_detail": "<mô tả lỗi cụ thể, trỏ vào code, hoặc null nếu đúng>",
      "correct_code": "<đoạn code mẫu ngắn liên quan KC, hoặc null nếu đúng>",
      "advice": "<lời khuyên 1 câu để cải thiện, hoặc null nếu đúng>",
      "reference_kc": "<kc_id cần học trước nếu thiếu prerequisite, hoặc null>"
    }}
  }},
  "overall_assessment": "<nhận xét tổng quan 1-2 câu>",
  "strongest_kc": "<kc_id làm tốt nhất>",
  "weakest_kc": "<kc_id cần cải thiện nhất>"
}}"""


def _build_summary_prompt(kc_results: Dict, score: float, language: str) -> str:
    wrong = [r for r in kc_results.values() if not r.get("is_correct")]
    correct = [r for r in kc_results.values() if r.get("is_correct")]
    return (
        f"Sinh viên đạt {score}/10 điểm khi làm bài {language}. "
        f"Đúng: {len(correct)} KC, Sai: {len(wrong)} KC. "
        f"{'Cần cải thiện: ' + ', '.join(r['kc_name'] for r in wrong[:2]) if wrong else 'Làm tốt tất cả!'}"
    )


# ---------------------------------------------------------------------------
# GradingAgent
# ---------------------------------------------------------------------------

class GradingAgent:
    """
    Agent 3: Chấm bài code sinh viên theo từng KC.
    """

    def __init__(self, model: str = DEFAULT_MODEL, groq_api_key: str = None):
        self.model = model
        self.groq_api_key = groq_api_key
        self._llm_available = False
        self._setup_llm()

    def _setup_llm(self):
        try:
            import os
            key = self.groq_api_key or os.getenv("GROQ_API_KEY", "")
            if not key:
                logger.warning("Agent3: GROQ_API_KEY not set — dùng rule-based grading")
                return
            from groq import Groq
            self._client = Groq(api_key=key)
            self._llm_available = True
            logger.info(f"Agent3: LLM ready ({self.model})")
        except Exception as e:
            logger.warning(f"Agent3: LLM setup failed ({e})")

    # ------------------------------------------------------------------
    # Interface cho Orchestrator
    # ------------------------------------------------------------------

    async def grade(self, payload: Dict) -> Dict:
        """
        Chấm bài code sinh viên theo từng KC.

        Input payload từ Orchestrator:
            {
              attempt: {code_submitted, exercise_id, language, kc_ids_in_exercise},
              exercise: {problem_description, signature_function, test_cases, kc_ids},
              kc_map: {kc_id: {kc_name, level, ...}}  — KC profile của sinh viên
            }

        Output:
            {
              kc_results: {kc_id: KCFeedback dict},
              summary: str
            }
        """
        attempt   = payload.get("attempt", {})
        exercise  = payload.get("exercise", {})
        kc_map    = payload.get("kc_map", {})

        code     = attempt.get("code_submitted", "")
        language = attempt.get("language", "Java")
        kc_ids   = attempt.get("kc_ids_in_exercise") or exercise.get("kc_ids", [])

        # Build KC list với tên đầy đủ
        kc_list = []
        for kc_id in kc_ids:
            kc_info = kc_map.get(kc_id, {})
            kc_list.append({
                "kc_id":   kc_id,
                "kc_name": kc_info.get("kc_name", kc_id.split(".")[-1] if "." in kc_id else kc_id),
            })

        if not kc_list:
            # Nếu không có KC cụ thể, tạo KC generic
            kc_list = [{"kc_id": "general", "kc_name": "Kỹ năng lập trình tổng quát"}]

        logger.info(f"Agent3: grading {len(kc_list)} KCs | lang={language} | code_len={len(code)}")

        if self._llm_available:
            result = await self._grade_llm(code, exercise, kc_list, language)
        else:
            result = self._grade_rule(code, exercise, kc_list, language)

        return result

    # ------------------------------------------------------------------
    # LLM grading
    # ------------------------------------------------------------------

    async def _grade_llm(
        self,
        code: str,
        exercise: Dict,
        kc_list: List[Dict],
        language: str,
    ) -> Dict:
        prompt = _build_grading_prompt(code, exercise, kc_list, language)
        try:
            raw = await self._call_llm(prompt, temperature=0.1, max_tokens=2000)
            parsed = self._parse_json(raw)

            if not isinstance(parsed, dict) or "kc_results" not in parsed:
                raise ValueError("Invalid LLM response structure")

            kc_results = parsed["kc_results"]

            # Đảm bảo mọi KC trong kc_list đều có kết quả
            for kc in kc_list:
                kc_id = kc["kc_id"]
                if kc_id not in kc_results:
                    kc_results[kc_id] = self._default_kc_result(kc_id, kc["kc_name"])

            # Normalize: đảm bảo đúng format
            for kc_id, r in kc_results.items():
                r["kc_id"] = kc_id
                r.setdefault("kc_name", kc_id.split(".")[-1])
                r.setdefault("is_correct", r.get("score", 0) >= 2)
                r.setdefault("error_type", None)
                r.setdefault("error_detail", None)
                r.setdefault("correct_code", None)
                r.setdefault("advice", None)
                r.setdefault("reference_kc", None)

            # Tính score tổng
            scores = [r.get("score", 0) for r in kc_results.values()]
            avg    = sum(scores) / len(scores) if scores else 0
            total  = round((avg / 3.0) * 10, 1)

            summary = parsed.get(
                "overall_assessment",
                _build_summary_prompt(kc_results, total, language)
            )

            return {"kc_results": kc_results, "summary": summary}

        except Exception as e:
            logger.error(f"Agent3 LLM grading failed: {e}")
            return self._grade_rule(code, exercise, kc_list, language)

    # ------------------------------------------------------------------
    # Rule-based grading (fallback khi không có LLM)
    # ------------------------------------------------------------------

    def _grade_rule(
        self,
        code: str,
        exercise: Dict,
        kc_list: List[Dict],
        language: str,
    ) -> Dict:
        """
        Chấm điểm dựa trên keyword matching và heuristic.
        Kém chính xác hơn LLM nhưng không cần API.
        """
        kc_results = {}
        code_lower = code.lower()

        # Keyword patterns cho từng KC
        KC_PATTERNS: Dict[str, Dict] = {
            # Java
            "java.list.add":        {"must": ["arraylist", ".add("],   "nice": ["for", "new arraylist"]},
            "java.list.iterate":    {"must": [".size()", "for"],        "nice": ["for-each", "get("]},
            "java.map.put":         {"must": ["hashmap", ".put("],      "nice": ["new hashmap"]},
            "java.map.get":         {"must": [".get("],                 "nice": ["hashmap", "containskey"]},
            "java.loop.for":        {"must": ["for (", "for("],         "nice": ["i++", "i<"]},
            "java.loop.while":      {"must": ["while (", "while("],     "nice": ["i++", "break"]},
            "java.array.basic":     {"must": ["int[]", "new int["],     "nice": [".length", "for"]},
            "java.method.define":   {"must": ["public ", "return "],    "nice": ["void ", "int ", "static"]},
            "java.oop.class":       {"must": ["class ", "public "],     "nice": ["this.", "new "]},
            "java.oop.inherit":     {"must": ["extends ", "@override"],  "nice": ["super.", "interface"]},
            "java.stream.filter":   {"must": [".stream()", ".filter("], "nice": [".collect(", ".tolist("]},
            "java.exception.try":   {"must": ["try {", "try{", "catch"],"nice": ["finally", "throws"]},
            # Python
            "py.list.append":       {"must": [".append("],              "nice": ["for ", "in range"]},
            "py.list.comprehension":{"must": ["[", " for ", " in "],    "nice": ["if ", "range"]},
            "py.dict.access":       {"must": ["[\"", "['"],             "nice": [".get(", "in dict"]},
            "py.dict.update":       {"must": ["[\"", "update("],        "nice": [".items(", "for"]},
            "py.loop.for":          {"must": ["for ", " in "],          "nice": ["range(", "enumerate"]},
            "py.loop.while":        {"must": ["while "],                "nice": ["break", "continue"]},
            "py.function.def":      {"must": ["def ", "return "],       "nice": [":", "    "]},
            "py.function.lambda":   {"must": ["lambda "],               "nice": ["sorted(", "map(", "filter("]},
            "py.class.basic":       {"must": ["class ", "def __init__"],"nice": ["self.", "def "]},
            "py.exception.try":     {"must": ["try:", "except "],       "nice": ["finally:", "raise "]},
            "py.var.assign":        {"must": ["="],                     "nice": ["print(", "type("]},
            # C++
            "cpp.loop.for":         {"must": ["for (", "for("],         "nice": ["i++", "i<"]},
            "cpp.array.basic":      {"must": ["int ", "int["],          "nice": ["sizeof", "for"]},
            "cpp.pointer.basic":    {"must": ["int*", "int *", "&"],    "nice": ["*ptr", "->"]},
            "cpp.vector.push":      {"must": ["vector<", "push_back("], "nice": ["#include <vector>", ".size()"]},
            "cpp.function.define":  {"must": ["return "],               "nice": ["int ", "void "]},
            "cpp.class.basic":      {"must": ["class ", "public:"],     "nice": ["private:", "::"]},
            "cpp.inherit":          {"must": [": public "],             "nice": ["virtual ", "override"]},
        }

        for kc in kc_list:
            kc_id   = kc["kc_id"]
            kc_name = kc["kc_name"]

            if not code or len(code.strip()) < 5:
                kc_results[kc_id] = {
                    **self._default_kc_result(kc_id, kc_name),
                    "error_type":   "incomplete",
                    "error_detail": "Sinh viên chưa viết code.",
                    "advice":       f"Hãy viết code thể hiện bạn hiểu {kc_name}.",
                }
                continue

            patterns = KC_PATTERNS.get(kc_id)
            if not patterns:
                # KC không có pattern → dùng heuristic chung
                score = 2 if len(code) > 30 else 1
                kc_results[kc_id] = {
                    "kc_id": kc_id, "kc_name": kc_name,
                    "is_correct": score >= 2, "score": score,
                    "error_type": None if score >= 2 else "incomplete",
                    "error_detail": None if score >= 2 else "Không đủ thông tin để chấm chính xác.",
                    "correct_code": None, "advice": None, "reference_kc": None,
                }
                continue

            must_count = sum(1 for kw in patterns["must"] if kw in code_lower)
            nice_count = sum(1 for kw in patterns["nice"] if kw in code_lower)
            must_total = len(patterns["must"])

            ratio = must_count / must_total if must_total else 0

            if ratio >= 1.0:
                score = 3 if nice_count >= 1 else 2
            elif ratio >= 0.5:
                score = 2
            elif ratio > 0:
                score = 1
            else:
                score = 0

            is_correct = score >= 2

            error_info = {}
            if not is_correct:
                missing = [kw for kw in patterns["must"] if kw not in code_lower]
                error_info = {
                    "error_type":   "missing_concept" if score == 0 else "logic_error",
                    "error_detail": f"Code thiếu: {', '.join(missing)}",
                    "correct_code": self._get_hint_code(kc_id, language),
                    "advice":       f"Hãy xem lại cách sử dụng {kc_name} và đảm bảo code có: {', '.join(missing[:2])}",
                    "reference_kc": self._get_prerequisite(kc_id),
                }
            else:
                error_info = {
                    "error_type": None, "error_detail": None,
                    "correct_code": None, "advice": None, "reference_kc": None,
                }

            kc_results[kc_id] = {
                "kc_id": kc_id, "kc_name": kc_name,
                "is_correct": is_correct, "score": score,
                **error_info,
            }

        # Summary
        correct_count = sum(1 for r in kc_results.values() if r["is_correct"])
        total_kcs     = len(kc_results)
        avg_score     = sum(r["score"] for r in kc_results.values()) / total_kcs if total_kcs else 0
        total_score   = round((avg_score / 3.0) * 10, 1)

        if correct_count == total_kcs:
            summary = f"Xuất sắc! Sinh viên áp dụng đúng tất cả {total_kcs} KC."
        elif correct_count > total_kcs / 2:
            wrong_names = [r["kc_name"] for r in kc_results.values() if not r["is_correct"]]
            summary = f"Tốt! Cần cải thiện: {', '.join(wrong_names)}."
        else:
            summary = f"Cần luyện thêm. Chỉ đúng {correct_count}/{total_kcs} KC. Điểm: {total_score}/10."

        return {"kc_results": kc_results, "summary": summary}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _default_kc_result(self, kc_id: str, kc_name: str) -> Dict:
        return {
            "kc_id": kc_id, "kc_name": kc_name,
            "is_correct": False, "score": 0,
            "error_type": "incomplete", "error_detail": "Không tìm thấy KC trong code.",
            "correct_code": None, "advice": f"Hãy thêm code thể hiện {kc_name}.",
            "reference_kc": None,
        }

    def _get_hint_code(self, kc_id: str, language: str) -> Optional[str]:
        """Đoạn code mẫu ngắn cho KC."""
        hints = {
            "java.list.add":        "ArrayList<Integer> list = new ArrayList<>();\nlist.add(1);",
            "java.map.put":         "HashMap<String,Integer> map = new HashMap<>();\nmap.put(\"key\", 1);",
            "java.loop.for":        "for (int i = 0; i < n; i++) { /* code */ }",
            "java.loop.while":      "while (condition) { /* code */ i++; }",
            "java.exception.try":   "try {\n    // code\n} catch (Exception e) {\n    // handle\n}",
            "py.list.append":       "lst = []\nlst.append(item)",
            "py.loop.for":          "for item in collection:\n    # code",
            "py.function.def":      "def my_func(param):\n    # code\n    return result",
            "py.exception.try":     "try:\n    # code\nexcept ValueError as e:\n    # handle",
            "cpp.vector.push":      "vector<int> v;\nv.push_back(1);",
            "cpp.pointer.basic":    "int x = 5;\nint* ptr = &x;\ncout << *ptr;",
        }
        return hints.get(kc_id)

    def _get_prerequisite(self, kc_id: str) -> Optional[str]:
        """KC cần học trước (prerequisite)."""
        prereqs = {
            "java.list.iterate":    "java.list.add",
            "java.map.get":         "java.map.put",
            "java.oop.inherit":     "java.oop.class",
            "java.stream.filter":   "java.list.add",
            "py.list.comprehension":"py.loop.for",
            "py.function.lambda":   "py.function.def",
            "cpp.inherit":          "cpp.class.basic",
            "cpp.pointer.basic":    "cpp.var.declare",
        }
        return prereqs.get(kc_id)

    # ------------------------------------------------------------------
    # LLM helper
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str, temperature: float, max_tokens: int) -> str:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        return response.choices[0].message.content

    def _parse_json(self, text: str) -> Any:
        text = text.strip()
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
        return json.loads(text)
