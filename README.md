# RAG 智能问答系统

基于大模型的检索增强问答系统（RAG），支持混合检索、防幻觉策略、来源引用与 SQL 工具调用的智能体模式。

## 架构

```
文档 → 切分(chunk+overlap) → 向量化(智谱 embedding-3) → SQLite 存储
提问 → 混合检索(0.7*余弦 + 0.3*关键词) → 提示词组装 → GLM 生成 → 带来源回答
智能体模式 → 模型生成 SQL → 只读执行 → 结果回填 → 二次生成
评测 → 自建测试集 → LLM-as-judge → 裸模型 vs RAG 准确率对比
```

## 启动

```bash
pip install -r requirements.txt
copy .env.example .env   # 填入 ZHIPU_API_KEY
uvicorn app.api.main:app --reload
```

## 快速验证

```bash
# 入库示例文档
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d "{\"doc_name\":\"员工手册\",\"text\":\"（粘贴文档内容）\"}"
# 问答
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"年假怎么规定？\"}"
# 评测
python -m tests.evaluate
```
