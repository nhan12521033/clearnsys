"""
exercise_agent.py — Agent 2 (Few-shot prompting)
=================================================
Dùng zero-shot / one-shot / few-shot examples trong prompt
để LLM hiểu chính xác từng mức độ Easy / Medium / Hard.
"""
from __future__ import annotations
import json, logging, re, uuid, asyncio, random
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_RETRIES   = 3
MIN_QUALITY   = 6.0

# ──────────────────────────────────────────────────────────────────────────────
# FEW-SHOT EXAMPLES — 1 ví dụ mẫu cho mỗi mức độ / ngôn ngữ
# LLM sẽ học cấu trúc và độ phức tạp từ đây
# ──────────────────────────────────────────────────────────────────────────────

FEW_SHOT: Dict[str, Dict[str, Dict]] = {
    "Java": {
        # ── EASY: 1 KC, 1 vòng lặp/điều kiện đơn, 5-10 dòng ──────────
        "Easy": {
            "description": (
                "Bài Easy chỉ dùng 1 KC duy nhất, logic thẳng, "
                "KHÔNG lồng vòng lặp, KHÔNG đệ quy, KHÔNG kết hợp nhiều cấu trúc. "
                "Solution 5-10 dòng."
            ),
            "example": {
                "problem_description": "Viết hàm `sumArray(int[] arr)` tính tổng tất cả phần tử trong mảng số nguyên.",
                "signature_function":  "public int sumArray(int[] arr)",
                "sample_solution": (
                    "public int sumArray(int[] arr) {\n"
                    "    int sum = 0;\n"
                    "    for (int x : arr) {\n"
                    "        sum += x;\n"
                    "    }\n"
                    "    return sum;\n"
                    "}"
                ),
                "test_cases": [
                    {"input": "[1,2,3,4,5]", "expected_output": "15",  "explanation": "1+2+3+4+5=15"},
                    {"input": "[10,20,30]",  "expected_output": "60",  "explanation": "10+20+30=60"},
                ],
                "hint": "Dùng biến sum=0, cộng dồn từng phần tử",
            },
        },
        # ── MEDIUM: 2-3 KC, có điều kiện logic, 10-20 dòng ───────────
        "Medium": {
            "description": (
                "Bài Medium kết hợp 2-3 KC, có điều kiện lọc, đếm hoặc tìm kiếm. "
                "Cần suy nghĩ về logic, nhưng chưa cần thuật toán phức tạp. "
                "Solution 10-20 dòng."
            ),
            "example": {
                "problem_description": (
                    "Viết hàm `countWords(String[] words)` đếm số lần xuất hiện "
                    "của mỗi từ trong mảng. Trả về HashMap<String, Integer>."
                ),
                "signature_function": "public HashMap<String, Integer> countWords(String[] words)",
                "sample_solution": (
                    "public HashMap<String, Integer> countWords(String[] words) {\n"
                    "    HashMap<String, Integer> count = new HashMap<>();\n"
                    "    for (String w : words) {\n"
                    "        if (count.containsKey(w)) {\n"
                    "            count.put(w, count.get(w) + 1);\n"
                    "        } else {\n"
                    "            count.put(w, 1);\n"
                    "        }\n"
                    "    }\n"
                    "    return count;\n"
                    "}"
                ),
                "test_cases": [
                    {"input": '["a","b","a","c","b","a"]', "expected_output": "{a=3, b=2, c=1}", "explanation": "Đếm tần suất"},
                    {"input": '["x","y","x"]',              "expected_output": "{x=2, y=1}",     "explanation": "x xuất hiện 2 lần"},
                ],
                "hint": "Dùng containsKey() trước khi put()",
            },
        },
        # ── HARD: 3+ KC, thuật toán, OOP hoặc lồng ghép, 20-40 dòng ──
        "Hard": {
            "description": (
                "Bài Hard yêu cầu kết hợp nhiều KC, có thể cần thuật toán "
                "(2 con trỏ, đệ quy, nested loop có chủ đích) hoặc OOP. "
                "Sinh viên phải thiết kế logic, không chỉ code theo mẫu. "
                "Solution 20-40 dòng."
            ),
            "example": {
                "problem_description": (
                    "Viết hàm `groupByLength(String[] words)` nhóm các từ theo độ dài ký tự. "
                    "Trả về HashMap<Integer, List<String>> với key là độ dài, "
                    "value là danh sách từ có độ dài đó."
                ),
                "signature_function": "public HashMap<Integer, List<String>> groupByLength(String[] words)",
                "sample_solution": (
                    "public HashMap<Integer, List<String>> groupByLength(String[] words) {\n"
                    "    HashMap<Integer, List<String>> map = new HashMap<>();\n"
                    "    for (String w : words) {\n"
                    "        int len = w.length();\n"
                    "        if (!map.containsKey(len)) {\n"
                    "            map.put(len, new ArrayList<>());\n"
                    "        }\n"
                    "        map.get(len).add(w);\n"
                    "    }\n"
                    "    return map;\n"
                    "}"
                ),
                "test_cases": [
                    {"input": '["hi","bye","ok","yes","no"]', "expected_output": "{2=[hi, ok, no], 3=[bye, yes]}", "explanation": "Nhóm theo độ dài"},
                    {"input": '["a","bb","ccc","dd"]',        "expected_output": "{1=[a], 2=[bb, dd], 3=[ccc]}",  "explanation": "3 nhóm khác nhau"},
                ],
                "hint": "Dùng containsKey() để tạo list mới nếu key chưa có",
            },
        },
    },

    "Python": {
        "Easy": {
            "description": (
                "Bài Easy chỉ dùng 1 cấu trúc cơ bản (loop, if, list), "
                "logic thẳng, không lồng ghép phức tạp. Solution 3-8 dòng."
            ),
            "example": {
                "problem_description": "Viết hàm `is_even(n)` trả về True nếu n là số chẵn, False nếu là số lẻ.",
                "signature_function":  "def is_even(n: int) -> bool",
                "sample_solution":     "def is_even(n):\n    return n % 2 == 0",
                "test_cases": [
                    {"input": "n=4", "expected_output": "True",  "explanation": "4 là số chẵn"},
                    {"input": "n=7", "expected_output": "False", "explanation": "7 là số lẻ"},
                ],
                "hint": "Dùng n % 2 == 0",
            },
        },
        "Medium": {
            "description": (
                "Bài Medium kết hợp 2-3 cấu trúc (loop + dict, list + condition...), "
                "cần xử lý logic rõ ràng. Solution 8-15 dòng."
            ),
            "example": {
                "problem_description": (
                    "Viết hàm `group_by_parity(nums)` nhận list số nguyên, "
                    "trả về dict {'even': [...], 'odd': [...]} phân loại số chẵn/lẻ."
                ),
                "signature_function": "def group_by_parity(nums: list) -> dict",
                "sample_solution": (
                    "def group_by_parity(nums):\n"
                    "    result = {'even': [], 'odd': []}\n"
                    "    for n in nums:\n"
                    "        if n % 2 == 0:\n"
                    "            result['even'].append(n)\n"
                    "        else:\n"
                    "            result['odd'].append(n)\n"
                    "    return result"
                ),
                "test_cases": [
                    {"input": "[1,2,3,4,5]",  "expected_output": "{'even': [2,4], 'odd': [1,3,5]}", "explanation": "Phân loại chẵn lẻ"},
                    {"input": "[2,4,6]",       "expected_output": "{'even': [2,4,6], 'odd': []}",   "explanation": "Toàn số chẵn"},
                ],
                "hint": "Dùng dict với 2 key 'even' và 'odd'",
            },
        },
        "Hard": {
            "description": (
                "Bài Hard yêu cầu thuật toán rõ ràng hoặc kết hợp nhiều cấu trúc dữ liệu. "
                "Sinh viên phải tự thiết kế giải pháp. Solution 15-30 dòng."
            ),
            "example": {
                "problem_description": (
                    "Viết hàm `find_duplicates(nums)` tìm tất cả phần tử xuất hiện "
                    "nhiều hơn 1 lần trong list. Trả về list các phần tử đó, "
                    "không trùng, theo thứ tự xuất hiện lần đầu."
                ),
                "signature_function": "def find_duplicates(nums: list) -> list",
                "sample_solution": (
                    "def find_duplicates(nums):\n"
                    "    count = {}\n"
                    "    for n in nums:\n"
                    "        count[n] = count.get(n, 0) + 1\n"
                    "    result = []\n"
                    "    seen = set()\n"
                    "    for n in nums:\n"
                    "        if count[n] > 1 and n not in seen:\n"
                    "            result.append(n)\n"
                    "            seen.add(n)\n"
                    "    return result"
                ),
                "test_cases": [
                    {"input": "[1,2,3,2,4,1]", "expected_output": "[1, 2]", "explanation": "1 và 2 xuất hiện 2 lần"},
                    {"input": "[1,2,3]",        "expected_output": "[]",    "explanation": "Không có trùng"},
                ],
                "hint": "Dùng dict đếm tần suất, sau đó duyệt lại để giữ thứ tự",
            },
        },
    },

    "C++": {
        "Easy": {
            "description": "1 vòng lặp đơn, 1 KC, không lồng ghép. Solution 5-10 dòng.",
            "example": {
                "problem_description": "Viết hàm `sumArray` tính tổng các phần tử trong mảng số nguyên.",
                "signature_function":  "int sumArray(int arr[], int n)",
                "sample_solution":     "int sumArray(int arr[], int n) {\n    int sum = 0;\n    for (int i = 0; i < n; i++) sum += arr[i];\n    return sum;\n}",
                "test_cases": [
                    {"input": "arr=[1,2,3,4,5], n=5", "expected_output": "15", "explanation": "Tổng 1..5"},
                ],
                "hint": "Biến sum=0, cộng dồn từng phần tử",
            },
        },
        "Medium": {
            "description": "2 KC kết hợp, có điều kiện, 10-20 dòng.",
            "example": {
                "problem_description": "Viết hàm `countEven` đếm số phần tử chẵn trong mảng và tính tổng của chúng. Trả về tổng, in ra màn hình số lượng.",
                "signature_function":  "int countAndSumEven(int arr[], int n)",
                "sample_solution":     "int countAndSumEven(int arr[], int n) {\n    int count = 0, sum = 0;\n    for (int i = 0; i < n; i++) {\n        if (arr[i] % 2 == 0) {\n            count++;\n            sum += arr[i];\n        }\n    }\n    cout << \"Count: \" << count << endl;\n    return sum;\n}",
                "test_cases": [
                    {"input": "arr=[1,2,3,4,5,6], n=6", "expected_output": "sum=12, count=3", "explanation": "2+4+6=12, có 3 số chẵn"},
                ],
                "hint": "Dùng 2 biến count và sum",
            },
        },
        "Hard": {
            "description": "Thuật toán rõ ràng, nested loop có chủ đích, 20-35 dòng.",
            "example": {
                "problem_description": "Viết hàm `bubbleSort` sắp xếp mảng số nguyên tăng dần bằng Bubble Sort. In ra mảng sau mỗi lần pass.",
                "signature_function":  "void bubbleSort(int arr[], int n)",
                "sample_solution":     "void bubbleSort(int arr[], int n) {\n    for (int i = 0; i < n-1; i++) {\n        for (int j = 0; j < n-i-1; j++) {\n            if (arr[j] > arr[j+1]) {\n                int temp = arr[j];\n                arr[j] = arr[j+1];\n                arr[j+1] = temp;\n            }\n        }\n    }\n}",
                "test_cases": [
                    {"input": "arr=[64,34,25,12,22], n=5", "expected_output": "[12,22,25,34,64]", "explanation": "Sắp xếp tăng dần"},
                ],
                "hint": "2 vòng lặp lồng nhau, hoán đổi khi arr[j] > arr[j+1]",
            },
        },
    },
}

# Chủ đề đa dạng để bài không trùng nhau
TOPIC_POOL = {
    "Java":   ["quản lý sinh viên","cửa hàng","thư viện sách","điểm danh",
               "bài toán số học","xử lý chuỗi","thống kê","kho hàng","hình học"],
    "Python": ["phân tích điểm","danh bạ","thống kê văn bản","mua hàng",
               "số học","phân loại","tồn kho","xử lý chuỗi","hình học"],
    "C++":    ["xử lý mảng","hình học","quản lý sinh viên","thống kê","số học"],
}


def _build_prompt(language: str, difficulty: str, kc_names: List[str],
                  kc_ids: List[str], avoid_ids: List[str], attempt: int) -> str:
    """
    Xây dựng prompt với few-shot example.
    attempt > 1 → yêu cầu chủ đề khác, tăng temperature.
    """
    shot  = FEW_SHOT.get(language, FEW_SHOT["Java"]).get(difficulty, FEW_SHOT["Java"]["Medium"])
    topic = random.choice(TOPIC_POOL.get(language, TOPIC_POOL["Java"]))
    kc_list = "\n".join(f"  - {name}" for name in kc_names)

    avoid_note = ""
    if attempt > 1:
        avoid_note = (
            f"\n⚠️  Lần thử {attempt}: Bài phải có CHỦ ĐỀ và CÁCH TIẾP CẬN "
            f"HOÀN TOÀN KHÁC so với bài trước. Không lặp lại bài tương tự."
        )

    example_json = json.dumps(shot["example"], ensure_ascii=False, indent=2)

    return f"""Bạn là giáo viên lập trình {language}. Tạo 1 bài tập mức {difficulty}.{avoid_note}

━━━ ĐỊNH NGHĨA ĐỘ KHÓ {difficulty.upper()} ━━━
{shot["description"]}

━━━ VÍ DỤ MẪU (few-shot) — Đây là bài {difficulty} chuẩn ━━━
{example_json}

━━━ YÊU CẦU BÀI MỚI ━━━
Ngôn ngữ   : {language}
Độ khó     : {difficulty}  ← PHẢI giống độ phức tạp ví dụ mẫu trên
Chủ đề     : {topic}
KC cần dùng:
{kc_list}

Tạo 1 bài tập KHÁC HOÀN TOÀN về nội dung so với ví dụ mẫu,
nhưng CÙNG ĐỘ KHÓ và CÙNG CẤU TRÚC JSON.

Trả về JSON (chỉ JSON, không markdown, không giải thích):
{{
  "problem_description": "<đề bài tiếng Việt rõ ràng>",
  "signature_function":  "<function signature {language}>",
  "sample_solution":     "<code mẫu đầy đủ, đúng cú pháp {language}>",
  "test_cases": [
    {{"input": "<input>", "expected_output": "<output>", "explanation": "<giải thích>"}},
    {{"input": "<input khác>", "expected_output": "<output>", "explanation": "<giải thích>"}}
  ],
  "kc_ids_used": {json.dumps(kc_ids[:2])},
  "hint":        "<gợi ý nhỏ không lộ đáp án>",
  "difficulty":  "{difficulty}",
  "language":    "{language}",
  "topic":       "{topic}"
}}"""


def _build_quality_prompt(exercise: Dict, difficulty: str) -> str:
    shot = FEW_SHOT.get(exercise.get("language","Java"), FEW_SHOT["Java"]).get(difficulty, FEW_SHOT["Java"]["Medium"])
    return f"""So sánh bài tập dưới đây với ví dụ mẫu để đánh giá chất lượng.

━━━ VÍ DỤ MẪU ({difficulty}) ━━━
{json.dumps(shot["example"], ensure_ascii=False, indent=2)}

━━━ BÀI CẦN ĐÁNH GIÁ ━━━
Đề bài   : {exercise.get("problem_description","")}
Signature: {exercise.get("signature_function","")}
Solution : {exercise.get("sample_solution","")}
Tests    : {json.dumps(exercise.get("test_cases",[]), ensure_ascii=False)}

Chấm điểm dựa trên so sánh với mẫu:
- clarity (0-3)      : Đề bài có rõ ràng như mẫu không?
- difficulty_match (0-3): Độ khó có đúng mức {difficulty} không?
- test_validity (0-2): Test case có hợp lệ và đủ không?
- completeness (0-2) : Code mẫu có đầy đủ và đúng cú pháp không?

Trả về JSON (chỉ JSON):
{{"clarity":<0-3>,"difficulty_match":<0-3>,"test_validity":<0-2>,"completeness":<0-2>,"total_score":<0-10>,"issues":[],"passed":<true/false>}}"""


# ──────────────────────────────────────────────────────────────────────────────
# ExerciseAgent
# ──────────────────────────────────────────────────────────────────────────────

class ExerciseAgent:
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
                logger.warning("Agent2: GROQ_API_KEY not set — dùng template")
                return
            from groq import Groq
            self._client = Groq(api_key=key)
            self._llm_available = True
            logger.info(f"Agent2: LLM ready ({self.model})")
        except Exception as e:
            logger.warning(f"Agent2: LLM setup failed ({e})")

    # ── Interface ──────────────────────────────────────────────────────

    async def generate_exercise(self, payload: Dict) -> Dict:
        language   = payload.get("language", "Java")
        difficulty = payload.get("difficulty", "Easy")
        kc_ids     = payload.get("target_kc_ids", [])
        kc_names   = payload.get("weak_kc_names", kc_ids)
        avoid_ids  = payload.get("exercise_history", [])

        # ── Validate: KC phải đúng ngôn ngữ ──────────────────────────
        # Prefix map: Java → "java.", Python → "py.", C++ → "cpp."
        lang_prefix = {"Java": "java.", "Python": "py.", "C++": "cpp.",
                       "JavaScript": "js.", "C#": "cs."}
        prefix = lang_prefix.get(language, "")

        # Lọc KC đúng ngôn ngữ
        valid_kc_ids   = [k for k in kc_ids   if not prefix or k.startswith(prefix)]
        valid_kc_names = [n for n in kc_names  if True]  # names không cần filter

        if not valid_kc_ids:
            # Không có KC phù hợp → dùng KC generic của ngôn ngữ hiện tại
            logger.warning(f"Agent2: KC {kc_ids} không khớp ngôn ngữ {language}, dùng general")
            valid_kc_ids   = ["general"]
            valid_kc_names = ["Kỹ năng lập trình tổng quát"]

        kc_ids    = valid_kc_ids
        kc_names  = valid_kc_names[:len(kc_ids)]

        logger.info(f"Agent2: {difficulty} | lang={language} | KCs={kc_ids} | LLM={self._llm_available}")

        for attempt in range(1, MAX_RETRIES + 1):
            if self._llm_available:
                raw = await self._generate_llm(language, difficulty, kc_names, kc_ids, avoid_ids, attempt)
            else:
                raw = self._generate_template(language, difficulty, kc_ids, attempt)

            if not raw:
                continue

            quality = await self._check_quality(raw, difficulty, language)
            logger.info(f"Agent2: attempt={attempt} quality={quality.get('total_score',0):.1f} passed={quality.get('passed')}")

            if quality.get("passed", False) or attempt == MAX_RETRIES:
                return {
                    "exercise_id":         str(uuid.uuid4())[:8],
                    "language":            language,
                    "difficulty":          difficulty,
                    "problem_description": raw.get("problem_description", ""),
                    "signature_function":  raw.get("signature_function", ""),
                    "sample_solution":     raw.get("sample_solution", ""),
                    "test_cases":          raw.get("test_cases", []),
                    "kc_ids":              raw.get("kc_ids_used", kc_ids[:2]),
                    "hint":                raw.get("hint", ""),
                    "topic":               raw.get("topic", ""),
                    "quality_score":       quality.get("total_score", 0),
                    "generation_attempts": attempt,
                }

        return self._generate_template(language, difficulty, kc_ids, 1)

    # ── LLM ────────────────────────────────────────────────────────────

    async def _generate_llm(self, language, difficulty, kc_names, kc_ids,
                             avoid_ids, attempt) -> Optional[Dict]:
        prompt = _build_prompt(language, difficulty, kc_names, kc_ids, avoid_ids, attempt)
        # Temperature tăng theo attempt để bài đa dạng hơn
        temp = 0.6 + (attempt - 1) * 0.15
        try:
            system = (
                "Bạn là giáo viên lập trình. "
                "Tạo bài tập đúng độ khó như ví dụ mẫu. "
                "Chỉ trả về JSON hợp lệ, không markdown, không giải thích."
            )
            raw_text = await self._call_llm(system, prompt, temperature=temp, max_tokens=2000)
            result   = self._parse_json(raw_text)
            if isinstance(result, dict) and "problem_description" in result:
                return result
            logger.warning("Agent2: LLM response invalid structure")
        except Exception as e:
            logger.error(f"Agent2 LLM error: {e}")
        return None

    async def _check_quality(self, exercise: Dict, difficulty: str, language: str) -> Dict:
        if not self._llm_available:
            return self._check_quality_rule(exercise, difficulty)
        try:
            system = "Bạn đánh giá chất lượng bài tập lập trình. Chỉ trả về JSON."
            prompt = _build_quality_prompt(exercise, difficulty)
            raw    = await self._call_llm(system, prompt, temperature=0.1, max_tokens=300)
            result = self._parse_json(raw)
            if isinstance(result, dict) and "total_score" in result:
                return result
        except Exception as e:
            logger.warning(f"Agent2 quality error: {e}")
        return {"total_score": 7.0, "passed": True, "issues": []}

    def _check_quality_rule(self, exercise: Dict, difficulty: str) -> Dict:
        """Rule-based: kiểm tra độ dài solution có khớp mức độ không."""
        desc     = exercise.get("problem_description", "")
        sig      = exercise.get("signature_function", "")
        solution = exercise.get("sample_solution", "")
        tests    = exercise.get("test_cases", [])
        score    = 0

        if len(desc) > 50:  score += 2
        if len(desc) > 100: score += 1
        if len(sig)  > 10:  score += 1
        if len(tests) >= 2: score += 2
        elif len(tests) == 1: score += 1

        lines = len([l for l in solution.split("\n") if l.strip()])
        # Kiểm tra số dòng code có đúng mức độ không
        expected = {"Easy": (3, 12), "Medium": (8, 22), "Hard": (18, 50)}
        lo, hi   = expected.get(difficulty, (5, 20))
        if lo <= lines <= hi: score += 4
        elif lines > 0:       score += 1

        score = min(score, 10)
        return {"total_score": float(score), "passed": score >= MIN_QUALITY, "issues": []}

    # ── Template fallback (không cần LLM) ─────────────────────────────

    def _generate_template(self, language: str, difficulty: str,
                            kc_ids: List[str], attempt: int = 1) -> Dict:
        """Dùng few-shot examples làm template khi không có LLM."""
        lang_shots = FEW_SHOT.get(language, FEW_SHOT["Java"])
        shot       = lang_shots.get(difficulty, lang_shots["Easy"])
        ex         = shot["example"].copy()

        # Nếu attempt > 1, thêm ghi chú vào problem để tránh trùng hoàn toàn
        if attempt > 1:
            variants = self._get_template_variants(language, difficulty, kc_ids)
            if variants:
                ex = random.choice(variants)

        return {
            "problem_description": ex.get("problem_description", ""),
            "signature_function":  ex.get("signature_function", ""),
            "sample_solution":     ex.get("sample_solution", ""),
            "test_cases":          ex.get("test_cases", []),
            "kc_ids_used":         kc_ids[:2],
            "hint":                ex.get("hint", ""),
            "difficulty":          difficulty,
            "language":            language,
            "topic":               "template",
        }

    def _get_template_variants(self, language: str, difficulty: str,
                                kc_ids: List[str]) -> List[Dict]:
        """Bài tập variant khi template gốc bị trùng."""
        kc_id = kc_ids[0] if kc_ids else "general"
        variants = {
            ("Java", "Easy"): [
                {
                    "problem_description": "Viết hàm `findMin(int[] arr)` tìm phần tử nhỏ nhất trong mảng.",
                    "signature_function":  "public int findMin(int[] arr)",
                    "sample_solution":     "public int findMin(int[] arr) {\n    int min = arr[0];\n    for (int x : arr) if (x < min) min = x;\n    return min;\n}",
                    "test_cases": [
                        {"input": "[3,1,4,1,5]", "expected_output": "1", "explanation": "1 là nhỏ nhất"},
                        {"input": "[9,7,2,8]",   "expected_output": "2", "explanation": "2 là nhỏ nhất"},
                    ],
                    "hint": "Khởi tạo min=arr[0], so sánh từng phần tử",
                },
                {
                    "problem_description": "Viết hàm `countNegative(int[] arr)` đếm số phần tử âm trong mảng.",
                    "signature_function":  "public int countNegative(int[] arr)",
                    "sample_solution":     "public int countNegative(int[] arr) {\n    int count = 0;\n    for (int x : arr) if (x < 0) count++;\n    return count;\n}",
                    "test_cases": [
                        {"input": "[-1,2,-3,4,-5]", "expected_output": "3", "explanation": "3 số âm"},
                        {"input": "[1,2,3]",         "expected_output": "0", "explanation": "Không có số âm"},
                    ],
                    "hint": "Kiểm tra x < 0",
                },
            ],
            ("Java", "Medium"): [
                {
                    "problem_description": "Viết hàm `reverseList(List<Integer> nums)` đảo ngược thứ tự phần tử trong list.",
                    "signature_function":  "public ArrayList<Integer> reverseList(List<Integer> nums)",
                    "sample_solution":     "public ArrayList<Integer> reverseList(List<Integer> nums) {\n    ArrayList<Integer> result = new ArrayList<>();\n    for (int i = nums.size()-1; i >= 0; i--) {\n        result.add(nums.get(i));\n    }\n    return result;\n}",
                    "test_cases": [
                        {"input": "[1,2,3,4,5]", "expected_output": "[5,4,3,2,1]", "explanation": "Đảo ngược"},
                        {"input": "[1,2]",        "expected_output": "[2,1]",       "explanation": "2 phần tử"},
                    ],
                    "hint": "Duyệt từ cuối về đầu",
                },
            ],
            ("Python", "Easy"): [
                {
                    "problem_description": "Viết hàm `count_positives(nums)` đếm số phần tử dương trong list.",
                    "signature_function":  "def count_positives(nums: list) -> int",
                    "sample_solution":     "def count_positives(nums):\n    count = 0\n    for n in nums:\n        if n > 0:\n            count += 1\n    return count",
                    "test_cases": [
                        {"input": "[-1,2,-3,4,5]", "expected_output": "3", "explanation": "2,4,5 là dương"},
                        {"input": "[-1,-2,-3]",     "expected_output": "0", "explanation": "Không có số dương"},
                    ],
                    "hint": "Kiểm tra n > 0",
                },
            ],
            ("Python", "Medium"): [
                {
                    "problem_description": "Viết hàm `word_lengths(sentence)` trả về dict ánh xạ mỗi từ với độ dài của nó.",
                    "signature_function":  "def word_lengths(sentence: str) -> dict",
                    "sample_solution":     "def word_lengths(sentence):\n    result = {}\n    for word in sentence.split():\n        result[word] = len(word)\n    return result",
                    "test_cases": [
                        {"input": '"Hello World"', "expected_output": "{'Hello': 5, 'World': 5}", "explanation": "Độ dài từng từ"},
                        {"input": '"Hi"',          "expected_output": "{'Hi': 2}",                "explanation": "1 từ"},
                    ],
                    "hint": "Dùng split() và len()",
                },
            ],
        }
        return variants.get((language, difficulty), [])

    # ── LLM helper ─────────────────────────────────────────────────────

    async def _call_llm(self, system: str, user: str,
                        temperature: float, max_tokens: int) -> str:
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
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
        return json.loads(text)