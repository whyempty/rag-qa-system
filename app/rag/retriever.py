"""RAG 核心三件套：切分 → 向量化存储 → 检索。

面试讲点清单：
1. 为什么按字符数+重叠切分？——固定长度简单可控；overlap 防止关键句被切断。
   升级方向：按标题/段落语义切分（后续可自己实现作为"改进点"讲）。
2. 为什么向量存 SQLite 而不用向量库（Milvus/FAISS）？——数据量小（几千块），
   numpy 暴力余弦足够快（<10ms），架构决策要匹配规模，不过度设计。
3. 混合检索：向量召回语义相关，关键词（BM25 简化版）兜底专有名词，
   两者加权融合——这是简历"工程细节"的核心亮点。
"""
import json
import re
import numpy as np
from sqlalchemy import create_engine, Column, Integer, String, Text, LargeBinary
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import DB_URL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
from app.core.llm import embed

engine = create_engine(DB_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_name = Column(String(255), index=True)   # 来源文档（用于回答引用溯源）
    chunk_index = Column(Integer)                # 块在原文档中的序号
    content = Column(Text)                       # 块文本
    vector = Column(LargeBinary)                 # 向量的 json 序列化（SQLite 不支持原生向量）


Base.metadata.create_all(engine)

# 真实表结构描述（给 Agent 的 SQL 生成用，防 schema 幻觉）
ENGINE_SCHEMA = "表 chunks(id INTEGER 主键, doc_name TEXT 文档名, chunk_index INTEGER 块序号, content TEXT 文本内容)。无其他表。"


# ---------- 1. 文档切分 ----------
def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """滑动窗口切分。先按段落粗切，超长段落再按窗口细切。"""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= size:
            chunks.append(para)
            continue
        step = size - overlap
        for i in range(0, len(para), step):
            chunks.append(para[i : i + size])
            if i + size >= len(para):
                break
    return chunks


# ---------- 2. 入库向量化 ----------
def ingest(doc_name: str, text: str, replace: bool = True) -> int:
    """文档入库：切分 → 向量化 → 存储。返回块数。

    幂等性修复（踩坑记录）：同名文档重复入库会产生重复块，检索时同一块
    出现两次。默认 replace=True 先删旧块再入库，保证幂等。
    """
    chunks = split_text(text)
    if not chunks:
        return 0
    vectors = embed(chunks)
    with SessionLocal() as s:
        if replace:
            from sqlalchemy import delete
            s.execute(delete(Chunk).where(Chunk.doc_name == doc_name))
        for idx, (c, v) in enumerate(zip(chunks, vectors)):
            s.add(Chunk(doc_name=doc_name, chunk_index=idx,
                        content=c, vector=json.dumps(v).encode()))
        s.commit()
    return len(chunks)


# ---------- 3. 检索 ----------
def _cosine(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """余弦相似度：归一化后点积 = 余弦，一次算完所有块。"""
    a_n = a / np.linalg.norm(a)
    B_n = B / np.linalg.norm(B, axis=1, keepdims=True)
    return B_n @ a_n


def _keyword_score(query: str, content: str) -> float:
    """简化关键词匹配：查询词在块中的命中率。专有名词兜底用。"""
    terms = [t for t in re.split(r"[\s,，。？?、]+", query) if len(t) >= 2]
    if not terms:
        return 0.0
    hit = sum(1 for t in terms if t in content)
    return hit / len(terms)


def retrieve(query: str, top_k: int = TOP_K, semantic_weight: float = 0.7) -> list[dict]:
    """混合检索：0.7*余弦相似度 + 0.3*关键词命中率，加权排序取 top_k。

    面试讲点：纯向量检索对"精确术语"（如接口名、型号）会漂移，
    关键词分正好补上；权重可调，是可讲的调优点。
    """
    with SessionLocal() as s:
        rows = s.query(Chunk).all()
        if not rows:
            return []
        contents = [r.content for r in rows]
        q_vec = np.array(embed([query])[0])
        mat = np.array([json.loads(r.vector) for r in rows])
        sem = _cosine(q_vec, mat)
        kw = np.array([_keyword_score(query, c) for c in contents])
        scores = semantic_weight * sem + (1 - semantic_weight) * kw
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            {"doc_name": rows[i].doc_name, "chunk_index": rows[i].chunk_index,
             "content": contents[i], "score": round(float(scores[i]), 4)}
            for i in top_idx
        ]
