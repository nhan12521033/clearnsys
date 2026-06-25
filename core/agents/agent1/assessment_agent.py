"""
assessment_agent.py — Agent 1 (Tối ưu)
"""
from __future__ import annotations
import json, logging, re, asyncio
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "llama-3.3-70b-versatile"

KC_CATALOG: Dict[str, List[Dict]] = {
    "Java": [
        {"kc_id": "java.var.declare",   "kc_name": "Khai báo biến",       "topic": "Variables",  "difficulty": "Easy"},
        {"kc_id": "java.loop.for",      "kc_name": "Vòng lặp for",        "topic": "Loop",       "difficulty": "Easy"},
        {"kc_id": "java.loop.while",    "kc_name": "Vòng lặp while",      "topic": "Loop",       "difficulty": "Easy"},
        {"kc_id": "java.array.basic",   "kc_name": "Mảng cơ bản",         "topic": "Array",      "difficulty": "Easy"},
        {"kc_id": "java.method.define", "kc_name": "Định nghĩa hàm",      "topic": "Method",     "difficulty": "Easy"},
        {"kc_id": "java.list.add",      "kc_name": "ArrayList.add()",     "topic": "List",       "difficulty": "Medium"},
        {"kc_id": "java.list.iterate",  "kc_name": "Duyệt ArrayList",     "topic": "List",       "difficulty": "Medium"},
        {"kc_id": "java.map.put",       "kc_name": "HashMap.put()",       "topic": "Map",        "difficulty": "Medium"},
        {"kc_id": "java.map.get",       "kc_name": "HashMap.get()",       "topic": "Map",        "difficulty": "Medium"},
        {"kc_id": "java.oop.class",     "kc_name": "Định nghĩa class",    "topic": "OOP",        "difficulty": "Medium"},
        {"kc_id": "java.oop.inherit",   "kc_name": "Kế thừa class",       "topic": "OOP",        "difficulty": "Hard"},
        {"kc_id": "java.stream.filter", "kc_name": "Stream.filter()",     "topic": "Stream",     "difficulty": "Hard"},
        {"kc_id": "java.exception.try", "kc_name": "Try-catch exception", "topic": "Exception",  "difficulty": "Hard"},
    ],
    "Python": [
        {"kc_id": "py.var.assign",        "kc_name": "Gán biến",           "topic": "Variables", "difficulty": "Easy"},
        {"kc_id": "py.loop.for",          "kc_name": "Vòng lặp for",       "topic": "Loop",      "difficulty": "Easy"},
        {"kc_id": "py.loop.while",        "kc_name": "Vòng lặp while",     "topic": "Loop",      "difficulty": "Easy"},
        {"kc_id": "py.list.append",       "kc_name": "list.append()",      "topic": "List",      "difficulty": "Easy"},
        {"kc_id": "py.list.comprehension","kc_name": "List comprehension",  "topic": "List",      "difficulty": "Medium"},
        {"kc_id": "py.dict.access",       "kc_name": "Truy cập dict",      "topic": "Dict",      "difficulty": "Easy"},
        {"kc_id": "py.dict.update",       "kc_name": "Cập nhật dict",      "topic": "Dict",      "difficulty": "Medium"},
        {"kc_id": "py.function.def",      "kc_name": "Định nghĩa hàm",     "topic": "Function",  "difficulty": "Easy"},
        {"kc_id": "py.function.lambda",   "kc_name": "Lambda function",    "topic": "Function",  "difficulty": "Medium"},
        {"kc_id": "py.class.basic",       "kc_name": "Class cơ bản",       "topic": "OOP",       "difficulty": "Medium"},
        {"kc_id": "py.exception.try",     "kc_name": "Try-except",         "topic": "Exception", "difficulty": "Medium"},
        {"kc_id": "py.file.read",         "kc_name": "Đọc file",           "topic": "File",       "difficulty": "Hard"},
    ],
    "C++": [
        {"kc_id": "cpp.var.declare",     "kc_name": "Khai báo biến",       "topic": "Variables", "difficulty": "Easy"},
        {"kc_id": "cpp.loop.for",        "kc_name": "Vòng lặp for",        "topic": "Loop",      "difficulty": "Easy"},
        {"kc_id": "cpp.array.basic",     "kc_name": "Mảng cơ bản",         "topic": "Array",     "difficulty": "Easy"},
        {"kc_id": "cpp.pointer.basic",   "kc_name": "Con trỏ cơ bản",      "topic": "Pointer",   "difficulty": "Medium"},
        {"kc_id": "cpp.vector.push",     "kc_name": "vector.push_back()",  "topic": "STL",       "difficulty": "Medium"},
        {"kc_id": "cpp.function.define", "kc_name": "Định nghĩa hàm",      "topic": "Function",  "difficulty": "Easy"},
        {"kc_id": "cpp.class.basic",     "kc_name": "Class cơ bản",        "topic": "OOP",       "difficulty": "Medium"},
        {"kc_id": "cpp.inherit",         "kc_name": "Kế thừa",             "topic": "OOP",       "difficulty": "Hard"},
    ],
}

def _get_kcs_for_language(language: str) -> List[Dict]:
    return KC_CATALOG.get(language, KC_CATALOG["Java"])

def _select_diagnostic_kcs(language: str, num: int, known_kc_ids: List[str]) -> List[Dict]:
    all_kcs = _get_kcs_for_language(language)
    unknown = [kc for kc in all_kcs if kc["kc_id"] not in known_kc_ids]
    candidates = unknown if len(unknown) >= num else all_kcs
    easy   = [kc for kc in candidates if kc["difficulty"] == "Easy"]
    medium = [kc for kc in candidates if kc["difficulty"] == "Medium"]
    hard   = [kc for kc in candidates if kc["difficulty"] == "Hard"]
    selected, pools, i = [], [easy, medium, hard], 0
    while len(selected) < num:
        pool = pools[i % 3]
        if pool:
            selected.append(pool.pop(0))
        i += 1
        if i > num * 3:
            break
    return selected[:num]


class AssessmentAgent:
    def __init__(self, model: str = DEFAULT_MODEL, groq_api_key: str = None):
        self.model = model
        self.groq_api_key = groq_api_key
        self._llm_available = False
        self._client = None
        self._setup_llm()

    def _setup_llm(self):
        try:
            import os
            key = self.groq_api_key or os.getenv("GROQ_API_KEY", "")
            if not key:
                logger.warning("Agent1: GROQ_API_KEY not set — dùng rule-based")
                return
            from groq import Groq
            self._client = Groq(api_key=key)
            self._llm_available = True
            logger.info(f"Agent1: LLM ready ({self.model})")
        except Exception as e:
            logger.warning(f"Agent1: LLM setup failed ({e})")

    # ── Interface Orchestrator gọi ─────────────────────────────────────

    async def generate_assessment(self, payload: Dict) -> Dict:
        language  = payload.get("language", "Java")
        num_q     = payload.get("num_questions", 3)
        known_kcs = payload.get("known_kcs", [])
        kcs       = _select_diagnostic_kcs(language, num_q, known_kcs)

        if self._llm_available:
            questions = await self._generate_questions_llm(kcs, language)
        else:
            questions = self._generate_questions_rule(kcs, language)

        return {
            "questions":    questions,
            "instructions": (
                f"Viết code {language} cho từng câu hỏi. "
                "Không cần import nếu không bắt buộc. Logic đúng là được."
            ),
            "language": language,
        }

    async def analyze_answers(self, payload: Dict) -> Dict:
        answers   = payload.get("answers", {})
        questions = payload.get("questions", [])
        language  = payload.get("language", "Java")

        if self._llm_available:
            return await self._analyze_answers_llm(answers, questions, language)
        return self._analyze_answers_rule(answers, questions)

    async def plan_review(self, payload: Dict) -> Dict:
        weak_ids = payload.get("weak_kc_ids", [])
        language = payload.get("language", "Java")
        if not weak_ids:
            return {"priority_kcs": [], "suggested_topics": [], "reason": "Không có KC cần ôn."}
        all_kcs   = _get_kcs_for_language(language)
        kc_lookup = {kc["kc_id"]: kc for kc in all_kcs}
        diff_order = {"Easy": 0, "Medium": 1, "Hard": 2}
        sorted_kcs = sorted(weak_ids, key=lambda k: diff_order.get(kc_lookup.get(k, {}).get("difficulty", "Medium"), 1))
        topics = list({kc_lookup.get(k, {}).get("topic", "") for k in sorted_kcs if k in kc_lookup})
        return {"priority_kcs": sorted_kcs, "suggested_topics": topics,
                "reason": f"Cần ôn {len(sorted_kcs)} KC: {', '.join(sorted_kcs[:3])}"}

    # ── LLM methods ────────────────────────────────────────────────────

    async def _generate_questions_llm(self, kcs: List[Dict], language: str) -> List[Dict]:
        kc_list_str = "\n".join(
            f"- KC: {kc['kc_id']} | Tên: {kc['kc_name']} | Độ khó: {kc['difficulty']}"
            for kc in kcs
        )
        system = (
            "Bạn là giáo viên lập trình chuyên nghiệp. "
            "Chỉ trả về JSON hợp lệ, không giải thích, không markdown."
        )
        user = f"""Sinh câu hỏi chẩn đoán trình độ sinh viên {language}.

KC cần test:
{kc_list_str}

Yêu cầu:
- 1 câu hỏi / KC, yêu cầu VIẾT CODE thực sự
- Câu hỏi rõ ràng, có input/output cụ thể
- Độ khó khớp với KC

Trả về JSON array:
[{{"id":"q1","kc_id":"...","kc_name":"...","prompt":"...","difficulty":"Easy|Medium|Hard","language":"{language}"}}]"""

        try:
            resp = await self._call_llm(system, user, temperature=0.3, max_tokens=900)
            qs = self._parse_json(resp)
            if isinstance(qs, list) and qs:
                return qs
        except Exception as e:
            logger.warning(f"Agent1 LLM question gen failed: {e}")
        return self._generate_questions_rule(kcs, language)

    async def _analyze_answers_llm(self, answers: Dict, questions: List[Dict], language: str) -> Dict:
        qa_pairs = []
        for q in questions:
            code = answers.get(q.get("id", ""), "").strip()
            qa_pairs.append(
                f"KC: {q['kc_id']} ({q['kc_name']})\n"
                f"Đề: {q['prompt']}\n"
                f"Code sinh viên:\n```{language.lower()}\n{code or '(để trống)'}\n```"
            )

        system = (
            "Bạn là giáo viên chấm bài lập trình. "
            "Chấm CHÍNH XÁC logic code, không chỉ kiểm tra có keyword hay không. "
            "Chỉ trả về JSON, không giải thích thêm."
        )
        user = f"""Chấm bài test chẩn đoán trình độ {language}.

{chr(10).join(qa_pairs)}

Thang điểm:
- 0: Không viết gì hoặc sai hoàn toàn
- 1: Có cố gắng nhưng sai logic chính (ví dụ: dùng % 2 == 1 thay vì % 2 == 0 khi cần số chẵn)
- 2: Đúng một phần, có lỗi nhỏ
- 3: Đúng hoàn toàn

QUAN TRỌNG: Phân biệt rõ lỗi logic (sai điều kiện, sai công thức) với lỗi cú pháp nhỏ.

Trả về JSON:
{{"kc_scores":{{"<kc_id>":<0-3>}},"kc_names":{{"<kc_id>":"<tên>"}},"diagnosed_level":"Easy|Medium|Hard","notes":"<nhận xét>"}}"""

        try:
            resp = await self._call_llm(system, user, temperature=0.1, max_tokens=600)
            result = self._parse_json(resp)
            if isinstance(result, dict) and "kc_scores" in result:
                return result
        except Exception as e:
            logger.warning(f"Agent1 LLM analysis failed: {e}")
        return self._analyze_answers_rule(answers, questions)

    # ── Rule-based fallback ────────────────────────────────────────────

    def _generate_questions_rule(self, kcs: List[Dict], language: str) -> List[Dict]:
        templates = {
            "java.var.declare":      "Khai báo biến int, String và double rồi in ra màn hình.",
            "java.loop.for":         "Dùng vòng lặp for in các số từ 1 đến 10.",
            "java.loop.while":       "Dùng while loop tính tổng 1+2+...+100.",
            "java.array.basic":      "Tạo mảng int[] gồm 5 phần tử và tìm phần tử lớn nhất.",
            "java.method.define":    "Viết hàm tính diện tích hình chữ nhật (dài × rộng).",
            "java.list.add":         "Tạo ArrayList<String>, thêm 3 tên và in từng phần tử.",
            "java.list.iterate":     "Duyệt ArrayList<Integer> bằng for-each và tính tổng.",
            "java.map.put":          "Tạo HashMap<String,Integer> lưu điểm 3 môn và in ra.",
            "java.map.get":          "Từ HashMap cho sẵn, lấy giá trị theo key và in.",
            "java.oop.class":        "Tạo class Student có field name, age và method printInfo().",
            "java.oop.inherit":      "Tạo class Animal và Dog kế thừa, override method sound().",
            "java.stream.filter":    "Dùng Stream lọc các số CHẴN (% 2 == 0) từ List<Integer>.",
            "java.exception.try":    "Chia 2 số nguyên, xử lý ArithmeticException khi chia 0.",
            "py.var.assign":         "Khai báo 3 biến (int, str, float) và in kiểu dữ liệu.",
            "py.loop.for":           "Dùng for loop in bảng cửu chương số 5.",
            "py.loop.while":         "Dùng while loop tính tổng từ 1 đến 10.",
            "py.list.append":        "Tạo list rỗng, append 5 số nguyên và in ra.",
            "py.list.comprehension": "List comprehension tạo list bình phương của [1..10].",
            "py.dict.access":        "Tạo dict thông tin sinh viên và in giá trị theo key.",
            "py.dict.update":        "Cập nhật giá trị trong dict và thêm key mới.",
            "py.function.def":       "Viết hàm is_even(n) trả về True nếu n là số CHẴN (n % 2 == 0).",
            "py.function.lambda":    "Dùng lambda + sorted() sắp xếp list dict theo 'age'.",
            "py.class.basic":        "Tạo class Circle có radius và method area() = π*r².",
            "py.exception.try":      "Hàm chia 2 số, dùng try-except xử lý ZeroDivisionError.",
            "py.file.read":          "Đọc file text.txt và đếm số dòng.",
            "cpp.var.declare":       "Khai báo int, float, string và in ra.",
            "cpp.loop.for":          "For loop in bảng cửu chương số 3.",
            "cpp.array.basic":       "Tạo mảng int[5], nhập giá trị và tìm min.",
            "cpp.pointer.basic":     "Tạo con trỏ int*, gán địa chỉ biến và in qua con trỏ.",
            "cpp.vector.push":       "Tạo vector<int>, push_back 5 số và duyệt in.",
            "cpp.function.define":   "Viết hàm tính giai thừa n! bằng đệ quy.",
            "cpp.class.basic":       "Tạo class Rectangle có width, height và method area().",
            "cpp.inherit":           "Tạo class Shape và Circle kế thừa, override area().",
        }
        questions = []
        for i, kc in enumerate(kcs, 1):
            prompt = templates.get(kc["kc_id"],
                f"Viết code {language} minh họa cách dùng {kc['kc_name']}.")
            questions.append({
                "id": f"q{i}", "kc_id": kc["kc_id"], "kc_name": kc["kc_name"],
                "prompt": prompt, "difficulty": kc["difficulty"], "language": language,
            })
        return questions

    def _analyze_answers_rule(self, answers: Dict, questions: List[Dict]) -> Dict:
        """
        Rule-based nâng cao: kiểm tra cả logic pattern, không chỉ keyword.
        Ví dụ: bài tìm số chẵn phải có '% 2 == 0', không chấp nhận '% 2 == 1'.
        """
        kc_scores, kc_names = {}, {}

        # Pattern: (must_have, must_not_have, nice_to_have)
        # must_not_have: nếu có pattern này → sai logic → score max 1
        # Format: (must_have_any, bad_patterns, nice_to_have)
        # bad_patterns: nếu code chứa pattern này → lỗi logic → score tối đa 1
        KC_LOGIC = {
            "java.var.declare":     (["int ", "String "],           [],              ["double ", "System.out"]),
            "java.loop.for":        (["for "],                      [],              ["i++", "i<", "length"]),
            "java.loop.while":      (["while"],                     [],              ["i++", "++"]),
            "java.array.basic":     (["arr", "for", "return "],     [],              [".length", "int[]", "sum"]),
            "java.method.define":   (["return "],                   [],              ["public ", "int ", "void "]),
            "java.list.add":        (["ArrayList", ".add("],        [],              ["new ArrayList"]),
            "java.list.iterate":    (["for", "get("],               [],              [".size()", ":"]),
            "java.map.put":         (["HashMap", ".put("],          [],              ["new HashMap"]),
            "java.map.get":         ([".get("],                     [],              ["HashMap"]),
            "java.oop.class":       (["class "],                    [],              ["public ", "this."]),
            "java.oop.inherit":     (["extends "],                  [],              ["@Override", "super."]),
            "java.stream.filter":   ([".stream()", ".filter("],     [],              [".collect("]),
            "java.exception.try":   (["try", "catch"],              [],              ["Exception"]),
            # Python — bad_patterns để phát hiện lỗi logic số chẵn/lẻ
            "py.var.assign":        (["="],                         [],              ["print(", "type("]),
            "py.loop.for":          (["for ", " in "],              [],              ["range(", "enumerate"]),
            "py.loop.while":        (["while "],                    [],              ["break", "+= 1"]),
            "py.list.append":       ([".append("],                  [],              ["for", "range"]),
            "py.list.comprehension":(["for ", " in "],              [],              ["if ", "range"]),
            "py.dict.access":       (["["],                         [],              [".get(", "in "]),
            "py.dict.update":       (["="],                         [],              ["update(", ".items("]),
            # Bài check số chẵn: phát hiện sai logic nếu dùng % 2 == 1 (số lẻ)
            "py.function.def":      (["def ", "return "],           ["%2==1","% 2==1","% 2 ==1","% 2 == 1"],  ["% 2 == 0", "%2==0"]),
            "py.function.lambda":   (["lambda "],                   [],              ["sorted(", "map(", "filter("]),
            "py.class.basic":       (["class ", "__init__"],        [],              ["self.", "def "]),
            "py.exception.try":     (["try:", "except "],           [],              ["finally:", "raise "]),
            "py.file.read":         (["open("],                     [],              ["read()", "readlines(", "with "]),
            "cpp.var.declare":      (["int ", "float "],            [],              ["cout", "cin"]),
            "cpp.loop.for":         (["for "],                      [],              ["i++", "i<"]),
            "cpp.array.basic":      (["int ", "["],                 [],              ["for", "return"]),
            "cpp.pointer.basic":    (["int*", "int *", "&"],        [],              ["*ptr", "->", "cout"]),
            "cpp.vector.push":      (["vector<", "push_back("],     [],              [".size()"]),
            "cpp.function.define":  (["return "],                   [],              ["int ", "void "]),
            "cpp.class.basic":      (["class ", "public:"],         [],              ["private:", "::"]),
            "cpp.inherit":          ([": public "],                 [],              ["virtual ", "override"]),
        }

        for q in questions:
            kc_id   = q.get("kc_id", "")
            kc_name = q.get("kc_name", kc_id)
            qid     = q.get("id", "")
            code    = answers.get(qid, "").strip()
            kc_names[kc_id] = kc_name

            if not code or len(code) < 5:
                kc_scores[kc_id] = 0
                continue

            logic = KC_LOGIC.get(kc_id)
            if not logic:
                kc_scores[kc_id] = 2 if len(code) > 20 else 1
                continue

            must_have, must_not, nice = logic

            # Kiểm tra must_not: nếu có pattern sai logic → max score 1
            has_logic_error = any(bad in code for bad in must_not)

            # Kiểm tra must_have
            must_matched = sum(1 for kw in must_have if kw in code)
            must_ratio   = must_matched / len(must_have) if must_have else 1.0

            # Kiểm tra nice_to_have
            nice_matched = sum(1 for kw in nice if kw in code)

            if must_ratio == 0:
                score = 0
            elif has_logic_error:
                score = 1  # có code nhưng sai logic
            elif must_ratio >= 1.0 and nice_matched >= 1:
                score = 3
            elif must_ratio >= 1.0:
                score = 2
            else:
                score = 1

            kc_scores[kc_id] = score

        avg = sum(kc_scores.values()) / len(kc_scores) if kc_scores else 0
        level = "Hard" if avg >= 2.5 else "Medium" if avg >= 1.5 else "Easy"
        return {
            "kc_scores":       kc_scores,
            "kc_names":        kc_names,
            "diagnosed_level": level,
            "notes":           f"Rule-based (nâng cao). Avg: {avg:.1f}/3.",
        }

    # ── LLM helper ─────────────────────────────────────────────────────

    async def _call_llm(self, system: str, user: str,
                        temperature: float = 0.3, max_tokens: int = 1000) -> str:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        return response.choices[0].message.content

    def _parse_json(self, text: str) -> Any:
        text = re.sub(r"```json\s*", "", text.strip())
        text = re.sub(r"```\s*",     "", text)
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if match:
            text = match.group(1)
        return json.loads(text)