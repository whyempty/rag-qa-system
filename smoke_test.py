# -*- coding: utf-8 -*-
"""端到端冒烟测试：入库 → 问答 → 统计，替代 PowerShell 的 JSON 编码坑。"""
import json
import sys
from pathlib import Path

import httpx

sys.stdout.reconfigure(encoding="utf-8")
BASE = "http://127.0.0.1:8000"

text = (Path(__file__).parent / "data" / "docs" / "员工手册.txt").read_text(encoding="utf-8")

# 1. 入库
r = httpx.post(f"{BASE}/ingest", json={"doc_name": "员工手册", "text": text}, timeout=60)
print("1) ingest:", r.status_code, r.json() if r.status_code == 200 else r.text)
if r.status_code != 200:
    sys.exit(1)

# 2. 知识库统计
r = httpx.get(f"{BASE}/kb/stats", timeout=30)
print("2) kb/stats:", r.json())

# 3. RAG 问答（有答案的问题）
for q in ["年假是怎么规定的？", "报销超过5000元要谁审批？"]:
    r = httpx.post(f"{BASE}/ask", json={"question": q}, timeout=60)
    d = r.json()
    print(f"3) Q: {q}")
    print("   A:", d["answer"][:120])
    print("   sources:", d["sources"])

# 4. 拒答测试（知识库外的问题）
r = httpx.post(f"{BASE}/ask", json={"question": "今天天气怎么样？"}, timeout=60)
d = r.json()
print("4) 拒答测试:", d["answer"], "| refused:", d["refused"])
