"""全局配置：从 .env 读取，集中管理（面试讲点：配置与代码分离）。

踩坑记录：原方案用智谱 API 做向量化，但 DeepSeek 不提供 embedding 接口，
于是把「对话」和「向量化」拆成两条技术路线：
- 对话 → DeepSeek API（质量优先，联网调用）
- 向量化 → 本地字符 n-gram 哈希（可用性优先，零成本零延迟）
这是一个可讲的真实权衡：embedding 对精度要求低于生成，本地哈希在
小规模知识库（几千块）下检索质量足够，还省掉一次外部依赖。
"""
import os
from dotenv import load_dotenv

load_dotenv()

# LLM 提供方：DeepSeek（兼容 OpenAI 协议）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# 向量化：本地 n-gram 哈希（不依赖外部 API），轻量场景常用方案
LOCAL_EMBED = os.getenv("LOCAL_EMBED", "1") == "1"
EMBED_DIM = 256          # 哈希向量维度
NGRAM_MIN = 1            # 一元 + 二元字符组
NGRAM_MAX = 2

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "3"))

DB_URL = "sqlite:///./data/kb.db"
