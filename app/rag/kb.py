"""知识库管理：列出/删除文档，统计块数。"""
from sqlalchemy import func, delete
from app.rag.retriever import SessionLocal, Chunk


def stats() -> list[dict]:
    with SessionLocal() as s:
        rows = s.query(Chunk.doc_name, func.count(Chunk.id)).group_by(Chunk.doc_name).all()
    return [{"doc_name": name, "chunks": cnt} for name, cnt in rows]


def remove_doc(doc_name: str) -> int:
    with SessionLocal() as s:
        n = s.execute(delete(Chunk).where(Chunk.doc_name == doc_name)).rowcount
        s.commit()
    return n
