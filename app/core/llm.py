"""LLM 与向量化统一出口。

架构变更记录（面试讲点）：
1. 为什么用 openai SDK 连 DeepSeek？——DeepSeek 兼容 OpenAI 协议，
   换厂商只改 base_url 和 key，业务代码零改动（解耦，可迁移性）。
2. 为什么向量化走本地 n-gram 哈希？——DeepSeek 无 embedding API；
   本地方案零成本、零网络延迟、离线可用；小规模知识库下检索质量足够。
   （对照方案：语义向量模型如 bge/text-embedding，精度更高但有部署成本，
   数据量大时再升级——这叫「架构决策匹配规模」。）

n-gram 哈希向量原理（面试常追问）：
- 文本切成 1/2 元字符组，每组哈希到 0..255 的桶，桶内计数 +1，最后归一化
- 本质是「词袋思想的多粒度版」：不理解语义，但保留字面特征
- 对中文短文档检索够用；代价是「同义不同字」召回差——这正是我们
  再叠加关键词分数和让 LLM 兜底的原因。
"""
import hashlib
import math

from openai import OpenAI

from app.core.config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, LLM_MODEL,
    LOCAL_EMBED, EMBED_DIM, NGRAM_MIN, NGRAM_MAX,
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("请先在 .env 中配置 DEEPSEEK_API_KEY")
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def chat(messages: list[dict], temperature: float = 0.3) -> str:
    """调用大模型生成回答。temperature 低 = 稳定，问答场景要事实不要发散。"""
    resp = _get_client().chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=temperature
    )
    return resp.choices[0].message.content


# ---------- 本地向量：字符 n-gram 哈希 ----------
def _ngrams(text: str):
    for n in range(NGRAM_MIN, NGRAM_MAX + 1):
        for i in range(len(text) - n + 1):
            yield text[i : i + n]


def _hash_bucket(term: str) -> int:
    """稳定哈希（md5 截断），保证同一词永远落同一桶——重启后向量不变。"""
    return int(hashlib.md5(term.encode("utf-8")).hexdigest(), 16) % EMBED_DIM


def _local_embed_one(text: str) -> list[float]:
    vec = [0.0] * EMBED_DIM
    for g in _ngrams(text):
        vec[_hash_bucket(g)] += 1.0
    # L2 归一化：使余弦相似度退化为点积，计算更快
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed(texts: list[str]) -> list[list[float]]:
    """向量化出口。LOCAL_EMBED=1 走本地哈希；=0 预留 API 模型升级位。"""
    if LOCAL_EMBED:
        return [_local_embed_one(t) for t in texts]
    raise NotImplementedError("API embedding 预留扩展位：接入 bge/text-embedding 时实现")
