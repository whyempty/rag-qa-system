"""Agent 工具调用：让系统从"问答"升级为"能查数据的智能体"。

面试讲点：Function Calling 的本质——把工具的 JSON Schema 描述给模型，
模型输出"要调哪个工具+参数"，代码执行后把结果回填给模型二次生成。
这是"智能体工程师"岗位的核心考点。
"""
import json
import re
import sqlite3
from app.core.llm import chat
from app.core.config import DB_URL

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "在知识库 SQLite 数据库上执行只读 SQL 查询，用于统计。表 chunks(id, doc_name, chunk_index, content)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "只读 SELECT 语句"}
                },
                "required": ["sql"],
            },
        },
    }
]


def _run_sql(sql: str) -> str:
    """只读保护：拦截非 SELECT 语句（安全讲点：LLM 生成 SQL 必须加白名单）。"""
    if not sql.strip().lower().startswith("select"):
        return "错误：仅允许 SELECT 查询"
    conn = sqlite3.connect(DB_URL.replace("sqlite:///", ""))
    try:
        rows = conn.execute(sql).fetchmany(20)
        return json.dumps([dict(zip([d[0] for d in conn.execute(sql).description], r)) for r in rows],
                          ensure_ascii=False)
    finally:
        conn.close()


def agent_query(question: str) -> dict:
    """两轮调用：先让模型生成 SQL，执行后回填结果再生成最终回答。

    踩坑记录：模型会臆造表名（生成了不存在的 documents 表），
    修复：把真实 schema（建表语句）注入提示词，让模型基于真实结构生成 SQL。
    这是 LLM+SQL 的经典问题：schema 幻觉。对策 = schema 注入 + 只读白名单。
    """
    from app.rag.retriever import ENGINE_SCHEMA
    messages = [
        {"role": "system", "content":
            "你是数据分析助手。数据库的真实表结构如下：\n" + ENGINE_SCHEMA +
            "\n如需统计请只输出一条 SQL（SELECT），无需统计则只输出 NO_SQL。不要臆造不存在的表或字段。"},
        {"role": "user", "content": question},
    ]
    first = chat(messages, temperature=0)
    if first.strip().upper().startswith("NO_SQL"):
        answer = chat([{"role": "user", "content": question}])
        return {"answer": answer, "sql": None}
    sql = first.strip().strip("`").removeprefix("sql").strip()
    sql = re.sub(r"^sql\s*", "", sql, flags=re.I).strip()  # 防 "```sql" 围栏残留
    result = _run_sql(sql)
    final = chat([
        {"role": "user", "content":
            f"数据库执行了查询: {sql}\n结果: {result}\n请用中文简洁回答原始问题「{question}」。"},
    ])
    return {"answer": final, "sql": sql, "result": result}
