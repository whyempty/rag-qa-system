# -*- coding: utf-8 -*-
"""Agent 模式冒烟测试：自然语言 → SQL → 只读执行 → 回填生成。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import httpx

r = httpx.post("http://127.0.0.1:8000/agent",
               json={"question": "知识库里现在有几个文档？一共多少个文本块？"}, timeout=90)
d = r.json()
print("answer:", d["answer"])
print("sql:", d.get("sql"))
