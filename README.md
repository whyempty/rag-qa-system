# RAG 智能问答系统（RAG + Agent）

基于大模型的检索增强问答系统，支持**混合检索**、**三层防幻觉**、**来源引用溯源**与 **SQL 工具调用的智能体模式**，并内置 **LLM-as-judge 自动评测**。

> 个人项目 · 2026.10 起 · Python 3.13 · 已完成端到端评测验证

## 架构

```
                ┌─────────────────────────────────────────┐
                │                 离线入库                  │
 文档 ──▶ 滑动窗口切分(chunk 400/overlap 50) ──▶ n-gram 哈希向量化 ──▶ SQLite
                └─────────────────────────────────────────┘
                ┌─────────────────────────────────────────┐
                │                 在线问答                  │
 提问 ──▶ 混合检索(0.7×余弦 + 0.3×关键词) ──▶ 阈值校验 ──▶ 提示词组装
      ──▶ DeepSeek 生成 ──▶ 带来源引用的回答
                └─────────────────────────────────────────┘
                ┌─────────────────────────────────────────┐
                │               智能体模式                  │
 问题 ──▶ LLM 生成 SQL(schema 注入) ──▶ 只读白名单执行 ──▶ 结果回填二次生成
                └─────────────────────────────────────────┘
```

## 核心设计（面试讲点）

| 模块 | 方案 | 为什么 |
|---|---|---|
| 对话生成 | DeepSeek API（OpenAI 兼容协议） | 换厂商只改 base_url，业务代码零改动 |
| 向量化 | 本地字符 n-gram 哈希（256 维） | 零成本零延迟离线可用；小规模知识库质量足够，架构匹配规模不过度设计 |
| 检索 | 0.7×余弦 + 0.3×关键词加权融合 | 纯向量对精确术语会漂移，关键词分兜底专有名词 |
| 防幻觉 | 提示词强约束 + 阈值拒答 + 来源引用 | 阈值经评测集校准（0.35→0.15 实测修复误杀） |
| Agent | SQL 生成 + schema 注入 + 只读白名单 | 防 schema 幻觉与注入风险 |
| 评测 | 自建测试集（库内+库外拒答）+ LLM-as-judge | 评测驱动调参，拒绝盲调 |

## 评测结果

```
测试集: 8 题（6 库内 + 2 库外拒答）· judge: LLM-as-judge
裸 DeepSeek 综合得分:  4/8 = 50%
RAG 系统综合得分:      8/8 = 100%（库内命中 6/6，库外拒答 2/2）
```

## 启动

```bash
pip install -r requirements.txt
copy .env.example .env      # 填入 DEEPSEEK_API_KEY
uvicorn app.api.main:app --port 8000
```

## 快速验证

```bash
# 冒烟测试：入库 → 统计 → 问答 → 拒答
python -X utf8 smoke_test.py

# 智能体模式：自然语言查库统计
python -X utf8 agent_test.py

# 评测：裸模型 vs RAG
python -X utf8 -c "import sys; sys.path.insert(0,'.'); import runpy; runpy.run_path('tests/evaluate.py', run_name='__main__')"

# 或打开 Swagger 页面手动调全部接口
# http://127.0.0.1:8000/docs
```

## 接口一览

| 方法 | 路径 | 功能 |
|---|---|---|
| POST | /ingest | 文档入库（幂等，同名覆盖） |
| POST | /ask | RAG 问答（带来源引用） |
| POST | /agent | 智能体模式（自然语言 SQL 统计） |
| GET | /kb/stats | 知识库统计 |
| DELETE | /kb/{doc_name} | 删除指定文档 |

## 项目结构

```
app/
├── api/main.py        # FastAPI 接口层
├── core/
│   ├── config.py      # 配置中心（.env）
│   └── llm.py         # DeepSeek 封装 + 本地 n-gram 哈希向量
├── rag/
│   ├── retriever.py   # 切分 / 向量化 / 混合检索
│   ├── pipeline.py    # 问答编排 / 防幻觉三层
│   └── kb.py          # 知识库管理
├── agent/tools.py     # SQL 工具调用（schema 注入 + 白名单）
tests/evaluate.py     # LLM-as-judge 评测
smoke_test.py         # 端到端冒烟测试
```
