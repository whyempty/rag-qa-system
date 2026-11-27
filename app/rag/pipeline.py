"""RAG 问答编排：检索 → 组装提示词 → 生成 → 带来源引用返回。

面试讲点（防幻觉三板斧，简历可写）：
1. 提示词强约束：只允许根据检索内容作答，不知道就说不知道。
2. 阈值过滤：最高相似度低于阈值直接回"知识库未覆盖"，不硬答。
3. 来源引用：回答附带命中块，用户可溯源验证，降低信任成本。
"""
from app.core.llm import chat
from app.core.config import TOP_K
from app.rag.retriever import retrieve

SIM_THRESHOLD = 0.15  # 语义分阈值。实测调参记录：n-gram 哈希向量分普遍低于语义 embedding（0.35 会误杀「年假」问题，top1 仅 0.23~0.33），下调至 0.15 后正常问题通过、库外问题仍被拒——阈值要用评测集校准，不能拍脑袋。

PROMPT_TEMPLATE = """你是企业知识库问答助手。严格根据下面的【参考资料】回答问题。
规则：
1. 只使用参考资料中的信息，不得编造。
2. 若参考资料不足以回答，明确回答"知识库中未找到相关信息"。
3. 回答简洁，用中文。

【参考资料】
{context}

【问题】
{question}
"""


def ask(question: str) -> dict:
    hits = retrieve(question, top_k=TOP_K)
    if not hits or hits[0]["score"] < SIM_THRESHOLD:
        return {"answer": "知识库中未找到相关信息。", "sources": [], "refused": True}

    context = "\n\n".join(
        f"[来源{i+1}] ({h['doc_name']} 第{h['chunk_index']+1}段)\n{h['content']}"
        for i, h in enumerate(hits)
    )
    messages = [
        {"role": "system", "content": PROMPT_TEMPLATE.format(context=context, question=question)}
    ]
    answer = chat(messages)
    return {
        "answer": answer,
        "sources": [{"doc": h["doc_name"], "chunk": h["chunk_index"], "score": h["score"]} for h in hits],
        "refused": False,
    }
