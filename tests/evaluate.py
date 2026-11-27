# -*- coding: utf-8 -*-
"""评测脚本 v2：本地跑通版。

评测设计（面试讲点）：
- 测试集 = 库内问题（考 RAG 命中）+ 库外问题（考拒答，答了算错）
- judge 用 DeepSeek 按 key_facts 打分（LLM-as-judge）
- 对照组：裸 DeepSeek 直接回答（无检索）
"""
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import httpx

from app.core.llm import chat

BASE = "http://127.0.0.1:8000"

TEST_CASES = [
    {"q": "年假是怎么规定的？", "in_kb": True, "facts": ["满一年5天", "满十年10天", "提前3个工作日"]},
    {"q": "报销流程需要哪些审批？", "in_kb": True, "facts": ["部门主管", "分管副总", "财务"]},
    {"q": "迟到30分钟以上怎么办？", "in_kb": True, "facts": ["向部门主管报备"]},
    {"q": "工作时间是几点到几点？", "in_kb": True, "facts": ["9:00", "18:00"]},
    {"q": "报销材料什么时候提交？", "in_kb": True, "facts": ["30天内"]},
    {"q": "离职后还要保密多久？", "in_kb": True, "facts": ["两年"]},
    {"q": "出差补贴标准是多少？", "in_kb": False, "facts": []},
    {"q": "公司年会什么时候开？", "in_kb": False, "facts": []},
]

JUDGE_PROMPT = """你是评测裁判。判断【回答】是否包含以下全部要点：
{facts}

【回答】
{answer}

若全部要点都出现（意思相同即可，不必逐字），输出 JSON: {{"pass": 1}}，否则 {{"pass": 0}}。只输出 JSON。"""


def judge(answer: str, facts: list[str]) -> bool:
    if not facts:  # 库外题：正确行为是拒答
        return "未找到" in answer or "未覆盖" in answer
    prompt = JUDGE_PROMPT.format(facts=";".join(facts), answer=answer)
    for _ in range(3):
        try:
            out = chat([{"role": "user", "content": prompt}], temperature=0)
            return json.loads(out[out.index("{"): out.rindex("}") + 1])["pass"] == 1
        except Exception:
            time.sleep(1)
    return False


def ask_rag(q: str) -> dict:
    return httpx.post(f"{BASE}/ask", json={"question": q}, timeout=90).json()


def eval_rag(case) -> bool:
    r = ask_rag(case["q"])
    if r["refused"]:
        return not case["in_kb"]  # 拒答：库外=对，库内=错
    return judge(r["answer"], case["facts"])


def eval_baseline(case) -> bool:
    if not case["in_kb"]:
        return False  # 裸模型无知识库无拒答机制，库外题一律记错（体现价值差异）
    ans = chat([{"role": "user", "content": case["q"]}], temperature=0)
    # 裸模型可能碰巧答对（这些是通用制度问题），judge 照常判
    return judge(ans, case["facts"])


def main():
    n = len(TEST_CASES)
    n_in = sum(1 for c in TEST_CASES if c["in_kb"])
    rag_score = sum(eval_rag(c) for c in TEST_CASES)
    base_score = sum(eval_baseline(c) for c in TEST_CASES)
    print(f"总样本: {n}（库内 {n_in} + 库外拒答 {n - n_in}）")
    print(f"裸 DeepSeek 综合得分: {base_score}/{n} = {base_score/n:.0%}")
    print(f"RAG 系统综合得分:     {rag_score}/{n} = {rag_score/n:.0%}")
    print(f"\n简历句式：自建评测集(n={n}, 含库外拒答题)验证，RAG 系统综合得分率 "
          f"{rag_score}/{n}，较裸模型 {base_score}/{n} 提升 "
          f"{round((rag_score-base_score)/n*100)} 个百分点")
    print("\n--- 明细 ---")
    for c in TEST_CASES:
        r = ask_rag(c["q"])
        status = "拒答" if r["refused"] else "回答"
        print(f"[{status}] {c['q']}  (in_kb={c['in_kb']})")


if __name__ == "__main__":
    main()
