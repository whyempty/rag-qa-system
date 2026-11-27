"""FastAPI 入口：REST 接口层。

接口清单：
POST /ingest      上传文档入库
POST /ask         RAG 问答
POST /agent       智能体模式（可查库统计）
GET  /kb/stats    知识库统计
DELETE /kb/{name} 删除指定文档
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.rag.retriever import ingest
from app.rag.pipeline import ask
from app.rag.kb import stats as kb_stats, remove_doc
from app.agent.tools import agent_query

app = FastAPI(title="RAG 智能问答系统")


class IngestReq(BaseModel):
    doc_name: str
    text: str


class AskReq(BaseModel):
    question: str


@app.post("/ingest")
def ingest_doc(req: IngestReq):
    n = ingest(req.doc_name, req.text)
    return {"doc": req.doc_name, "chunks": n}


@app.post("/ask")
def ask_q(req: AskReq):
    return ask(req.question)


@app.post("/agent")
def agent(req: AskReq):
    return agent_query(req.question)


@app.get("/kb/stats")
def kb_stat():
    return kb_stats()


@app.delete("/kb/{doc_name}")
def kb_delete(doc_name: str):
    n = remove_doc(doc_name)
    if n == 0:
        raise HTTPException(404, "文档不存在")
    return {"deleted_chunks": n}
