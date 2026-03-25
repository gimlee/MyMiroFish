"""
MiniMax 嵌入模型客户端

MiniMax 的嵌入 API 与 OpenAI 格式不完全兼容：
  - 请求参数用 `texts` 而不是 `input`
  - 需要额外的 `type` 参数 ("db" 用于存储, "query" 用于查询)
  - 响应中用 `vectors` 而不是 `data[].embedding`

此客户端实现了 Graphiti 的 EmbedderClient 接口，
直接通过 HTTP 调用 MiniMax API。
"""

import logging
from collections.abc import Iterable
from typing import Optional

import httpx

from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig

logger = logging.getLogger(__name__)


class MiniMaxEmbedderConfig(EmbedderConfig):
    """MiniMax 嵌入模型配置"""
    api_key: str
    base_url: str = "https://api.minimaxi.com/v1"
    embedding_model: str = "embo-01"
    embedding_dim: int = 1536


class MiniMaxEmbedder(EmbedderClient):
    """MiniMax 嵌入模型客户端

    使用 MiniMax 原生 API 格式调用嵌入接口。
    """

    def __init__(self, config: MiniMaxEmbedderConfig):
        self.config = config
        self._client = httpx.AsyncClient(timeout=30)

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        """生成单个文本的嵌入向量"""
        if isinstance(input_data, str):
            texts = [input_data]
        elif isinstance(input_data, list) and all(isinstance(t, str) for t in input_data):
            texts = input_data if input_data else [""]
        else:
            # 对于 token 序列，转为字符串处理
            texts = [str(input_data)]

        vectors = await self._call_api(texts)
        if vectors and len(vectors) > 0:
            return vectors[0][: self.config.embedding_dim]
        raise ValueError("MiniMax embedding API returned no vectors")

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        """批量生成嵌入向量"""
        if not input_data_list:
            return []
        vectors = await self._call_api(input_data_list)
        return [v[: self.config.embedding_dim] for v in vectors]

    async def _call_api(self, texts: list[str]) -> list[list[float]]:
        """调用 MiniMax 嵌入 API"""
        url = f"{self.config.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "texts": texts,
            "model": self.config.embedding_model,
            "type": "db",
        }

        try:
            resp = await self._client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

            if "vectors" in data and data["vectors"]:
                return data["vectors"]

            # 检查错误
            base_resp = data.get("base_resp", {})
            if base_resp.get("status_code", 0) != 0:
                raise ValueError(
                    f"MiniMax API error: {base_resp.get('status_msg', 'unknown')}"
                )

            raise ValueError("MiniMax embedding API returned no vectors")
        except httpx.HTTPError as e:
            logger.error(f"MiniMax embedding HTTP error: {e}")
            raise
