import ast
import asyncio
import json
import logging
import re
import uuid
from typing import Any, Dict, List

import openai
from neo4j import GraphDatabase

from app.config import Config
from app.services.kg_adapter import KnowledgeGraphAdapter

logger = logging.getLogger(__name__)


class LightweightKGAdapter(KnowledgeGraphAdapter):
    """
    Lightweight one-shot knowledge graph adapter.
    It bypasses Graphiti multi-round reasoning/dedup and writes extracted
    nodes/edges to Neo4j directly.
    """

    def __init__(self):
        super().__init__()
        self._driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=(Config.NEO4J_USER, Config.NEO4J_PASSWORD),
        )
        self._llm_api_key = Config.LLM_API_KEY
        self._llm_base_url = Config.LLM_BASE_URL
        logger.info("LightweightKGAdapter initialized")

    def _create_llm_client(self) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(
            api_key=self._llm_api_key,
            base_url=self._llm_base_url,
            max_retries=getattr(Config, "LLM_OPENAI_MAX_RETRIES", 1),
        )

    async def _chat_with_retry(self, client: openai.AsyncOpenAI, **kwargs) -> Any:
        """Retry transient LLM failures with exponential backoff."""
        attempts = max(1, int(getattr(Config, "LLM_REQUEST_ATTEMPTS", 3)))
        base_sleep = float(getattr(Config, "LLM_RETRY_BASE_SECONDS", 0.8))
        timeout_seconds = int(getattr(Config, "LLM_REQUEST_TIMEOUT_SECONDS", 120))

        req = dict(kwargs)
        req.setdefault("timeout", timeout_seconds)
        last_err: Exception | None = None

        for i in range(attempts):
            try:
                return await client.chat.completions.create(**req)
            except (
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
                openai.RateLimitError,
            ) as e:
                last_err = e
                if i >= attempts - 1:
                    break
                wait_s = base_sleep * (2 ** i)
                logger.warning(
                    "Transient LLM failure (%s/%s): %s; retrying in %.1fs",
                    i + 1,
                    attempts,
                    e.__class__.__name__,
                    wait_s,
                )
                await asyncio.sleep(wait_s)

        raise last_err if last_err is not None else RuntimeError("LLM request failed")

    def _run_async(self, coro):
        """Run coroutine from sync context, including nested-loop callers."""
        try:
            asyncio.get_running_loop()
            loop_running = True
        except RuntimeError:
            loop_running = False

        if loop_running:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                return pool.submit(lambda: asyncio.run(coro)).result()
        return asyncio.run(coro)

    def _get_group(self, graph_id: str) -> str:
        return f"mirofish_{graph_id}"

    def _extract_json_object_text(self, text: str) -> str:
        """Extract first balanced JSON object from mixed output."""
        if not text:
            return ""
        start = text.find("{")
        if start < 0:
            return ""

        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return ""

    def _close_unbalanced_json(self, text: str) -> str:
        """Best-effort completion for truncated JSON."""
        if not text:
            return ""

        stack: List[str] = []
        in_string = False
        escaped = False
        for ch in text:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif ch == "]" and stack and stack[-1] == "[":
                stack.pop()

        if not stack:
            return text
        closers: List[str] = []
        for opener in reversed(stack):
            closers.append("}" if opener == "{" else "]")
        return text + "".join(closers)

    def _parse_llm_json(self, raw_text: str) -> Dict[str, Any]:
        """Parse LLM output into dict with graceful fallbacks."""
        text = (raw_text or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        candidates = [text]
        extracted = self._extract_json_object_text(text)
        if extracted and extracted != text:
            candidates.append(extracted)
        completed = self._close_unbalanced_json(text)
        if completed and completed != text:
            candidates.append(completed)

        for candidate in candidates:
            if not candidate:
                continue
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

            repaired = re.sub(r",(\s*[}\]])", r"\1", candidate)
            try:
                data = json.loads(repaired)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

            try:
                data = ast.literal_eval(repaired)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

        logger.error("LLM output parse failed, fallback to empty graph. text=%r", text)
        return {"nodes": [], "edges": []}

    def _normalize_kg_payload(self, data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        """Normalize provider-specific JSON shapes into {nodes, edges}."""
        if not isinstance(data, dict):
            return {"nodes": [], "edges": []}

        for key in ("result", "data", "graph", "knowledge_graph", "kg"):
            child = data.get(key)
            if isinstance(child, dict):
                data = child
                break

        node_keys = ("nodes", "entities", "vertexes", "vertices")
        edge_keys = ("edges", "relationships", "relations", "links")

        raw_nodes: Any = []
        raw_edges: Any = []
        for k in node_keys:
            if k in data:
                raw_nodes = data.get(k)
                break
        for k in edge_keys:
            if k in data:
                raw_edges = data.get(k)
                break

        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []

        if isinstance(raw_nodes, dict):
            for name, meta in raw_nodes.items():
                if not name:
                    continue
                if isinstance(meta, dict):
                    nodes.append(
                        {
                            "name": str(name),
                            "label": str(meta.get("label", meta.get("type", "Entity"))),
                            "summary": str(meta.get("summary", meta.get("desc", meta.get("description", "")))),
                        }
                    )
                else:
                    nodes.append({"name": str(name), "label": "Entity", "summary": ""})
        elif isinstance(raw_nodes, list):
            for n in raw_nodes:
                if isinstance(n, dict):
                    name = n.get("name") or n.get("entity") or n.get("id")
                    if not name:
                        continue
                    nodes.append(
                        {
                            "name": str(name),
                            "label": str(n.get("label", n.get("type", "Entity"))),
                            "summary": str(n.get("summary", n.get("desc", n.get("description", "")))),
                        }
                    )
                elif isinstance(n, str) and n.strip():
                    nodes.append({"name": n.strip(), "label": "Entity", "summary": ""})

        if isinstance(raw_edges, list):
            for e in raw_edges:
                if isinstance(e, dict):
                    source = e.get("source") or e.get("from") or e.get("head")
                    target = e.get("target") or e.get("to") or e.get("tail")
                    if not source or not target:
                        continue
                    edges.append(
                        {
                            "source": str(source),
                            "target": str(target),
                            "type": str(e.get("type", e.get("relation", "RELATES_TO"))),
                            "fact": str(e.get("fact", e.get("evidence", e.get("summary", "")))),
                        }
                    )
                elif isinstance(e, (list, tuple)) and len(e) >= 2:
                    edges.append(
                        {
                            "source": str(e[0]),
                            "target": str(e[1]),
                            "type": str(e[2]) if len(e) >= 3 else "RELATES_TO",
                            "fact": str(e[3]) if len(e) >= 4 else "",
                        }
                    )

        return {"nodes": nodes, "edges": edges}

    def _extract_response_text(self, response: Any) -> str:
        """Extract text from different OpenAI-compatible response shapes."""
        try:
            choice = response.choices[0] if getattr(response, "choices", None) else None
            if not choice:
                return self._extract_response_text_from_dump(response)

            message = getattr(choice, "message", None)
            if message is None:
                text = getattr(choice, "text", None)
                if isinstance(text, str) and text.strip():
                    return text.strip()
                dumped = self._extract_response_text_from_dump(choice)
                if dumped:
                    return dumped
                return self._extract_response_text_from_dump(response)

            content = getattr(message, "content", None)
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, dict):
                return json.dumps(content, ensure_ascii=False)
            if isinstance(content, list):
                parts: List[str] = []
                for item in content:
                    if isinstance(item, dict):
                        txt = (
                            item.get("text")
                            or item.get("content")
                            or item.get("value")
                            or (json.dumps(item.get("json"), ensure_ascii=False) if item.get("json") is not None else "")
                            or ""
                        )
                    else:
                        txt = getattr(item, "text", None) or getattr(item, "content", None) or ""
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
                return "\n".join(parts).strip()

            refusal = getattr(message, "refusal", None)
            if isinstance(refusal, str) and refusal.strip():
                return refusal.strip()

            dumped = self._extract_response_text_from_dump(message)
            if dumped:
                return dumped
            dumped = self._extract_response_text_from_dump(choice)
            if dumped:
                return dumped
        except Exception:
            return self._extract_response_text_from_dump(response)

        return self._extract_response_text_from_dump(response)

    def _extract_response_text_from_dump(self, obj: Any) -> str:
        """Best-effort extraction from raw dict/model_dump payloads."""
        try:
            if obj is None:
                return ""

            if isinstance(obj, dict):
                data = obj
            elif hasattr(obj, "model_dump"):
                data = obj.model_dump()
            elif hasattr(obj, "dict"):
                data = obj.dict()
            else:
                data = None

            if not isinstance(data, dict):
                return ""

            def _content_to_text(content_obj: Any) -> str:
                if isinstance(content_obj, str):
                    return content_obj.strip()
                if isinstance(content_obj, dict):
                    return json.dumps(content_obj, ensure_ascii=False)
                if isinstance(content_obj, list):
                    parts: List[str] = []
                    for item in content_obj:
                        if isinstance(item, str) and item.strip():
                            parts.append(item.strip())
                            continue
                        if isinstance(item, dict):
                            txt = (
                                item.get("text")
                                or item.get("content")
                                or item.get("value")
                                or (json.dumps(item.get("json"), ensure_ascii=False) if item.get("json") is not None else "")
                                or ""
                            )
                        else:
                            txt = getattr(item, "text", None) or getattr(item, "content", None) or ""
                        if isinstance(txt, str) and txt.strip():
                            parts.append(txt.strip())
                    return "\n".join(parts).strip()
                return ""

            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg = first.get("message")
                    if isinstance(msg, dict):
                        for key in ("content", "output_text", "text"):
                            txt = _content_to_text(msg.get(key))
                            if txt:
                                return txt
                    for key in ("text", "content", "output_text"):
                        txt = _content_to_text(first.get(key))
                        if txt:
                            return txt

            for key in ("output_text", "content", "text", "result", "answer"):
                txt = _content_to_text(data.get(key))
                if txt:
                    return txt

            return ""
        except Exception:
            return ""

    def create_graph(self, graph_id: str, name: str = "") -> Any:
        group = self._get_group(graph_id)
        with self._driver.session() as session:
            try:
                session.run("CREATE INDEX entity_group_id_idx IF NOT EXISTS FOR (e:Entity) ON (e.group_id)")
            except Exception as e:
                logger.warning("Failed to create index: %s", e)
        logger.info("Lightweight Adapter: initialized graph %s", graph_id)
        return True

    def add_episodes_batch(self, graph_id: str, texts: List[str], batch_size: int = 10) -> List[Any]:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        group = self._get_group(graph_id)

        async def process_chunk(chunk_texts: List[str], chunk_offset: int):
            tasks = []
            for i, text in enumerate(chunk_texts):
                episode_idx = chunk_offset + i
                episode_name = f"episode_{now.strftime('%Y%m%d%H%M%S')}_{episode_idx}"
                # Do not enforce an outer asyncio.wait_for timeout here.
                # Timeout is handled inside LLM request calls.
                tasks.append(self._extract_and_save(text, group, episode_name, now))
            return await asyncio.gather(*tasks, return_exceptions=True)

        try:
            effective_batch_size = max(1, int(batch_size or getattr(Config, "EMBEDDING_BATCH_SIZE", 1)))
            results: List[Any] = []
            for start in range(0, len(texts), effective_batch_size):
                chunk = texts[start : start + effective_batch_size]
                chunk_results = self._run_async(process_chunk(chunk, start))
                results.extend(chunk_results)

            final_results = []
            for i, result in enumerate(results):
                episode_name = f"episode_{now.strftime('%Y%m%d%H%M%S')}_{i}"
                if isinstance(result, Exception):
                    import traceback

                    tb_str = "".join(traceback.format_exception(type(result), result, result.__traceback__))
                    logger.error("Lightweight Adapter concurrent task failed: %s\n%s", str(result), tb_str)
                    continue
                if isinstance(result, dict):
                    ep_uuid = result.get("uuid") or result.get("uuid_") or episode_name
                    ep_name = result.get("name") or episode_name
                else:
                    ep_uuid = getattr(result, "uuid", None) or getattr(result, "uuid_", None) or episode_name
                    ep_name = getattr(result, "name", None) or episode_name
                final_results.append({"uuid": ep_uuid, "name": ep_name})
            return final_results
        except Exception as e:
            logger.error("Lightweight batch add episodes failed: %s", str(e))
            raise e

    async def _extract_and_save(self, text: str, group: str, episode_name: str, now) -> Dict[str, Any]:
        prompt = f"""
请阅读以下文本并提取实体与关系。

输出要求：
1. 只能返回一个 JSON 对象，顶层字段必须且只能是 "nodes" 和 "edges"。
2. JSON 字段名必须保持英文（nodes/edges/name/label/summary/source/target/type/fact），除此之外的内容必须使用中文。
3. 如文本包含明确的人物、组织、地点、事件、产品等实体，不要返回空 nodes。
4. 不要输出任何解释、注释、代码块标记，只输出 JSON 对象本体。

输出结构：
{{
  "nodes": [{{"name": "中文", "label": "中文", "summary": "中文"}}],
  "edges": [{{"source": "中文", "target": "中文", "type": "中文", "fact": "中文"}}]
}}

待处理文本：
{text}
"""
        try:
            llm_timeout = int(getattr(Config, "LLM_REQUEST_TIMEOUT_SECONDS", 120))
            client = self._create_llm_client()
            try:
                response = await self._chat_with_retry(
                    client,
                    model=Config.LLM_MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=Config.LLM_MAX_TOKENS,
                    response_format={"type": "json_object"},
                    timeout=llm_timeout,
                )
                logger.info(f"大模型LLM返回的结果：{response}")
                result = self._extract_response_text(response)

                if not result:
                    logger.warning("LLM returned empty content with json_object; retrying without response_format")
                    retry_resp = await self._chat_with_retry(
                        client,
                        model=Config.LLM_MODEL_NAME,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=Config.LLM_MAX_TOKENS,
                        timeout=llm_timeout,
                    )
                    result = self._extract_response_text(retry_resp)
                    if not result:
                        debug_shape = ""
                        try:
                            if hasattr(retry_resp, "model_dump"):
                                dumped = retry_resp.model_dump()
                                if isinstance(dumped, dict):
                                    debug_shape = f" top_keys={list(dumped.keys())[:12]}"
                        except Exception:
                            pass
                        logger.warning("LLM retry still returned empty content.%s", debug_shape)
            finally:
                try:
                    await client.close()
                except Exception:
                    pass

            result = re.sub(r"<think>.*?</think>", "", result or "", flags=re.DOTALL).strip()
            if result.startswith("```json"):
                result = result[7:]
            elif result.startswith("```"):
                result = result[3:]
            if result.endswith("```"):
                result = result[:-3]
            result = result.strip()

            if result:
                preview = result[:300].replace("\n", "\\n")
                logger.debug("LLM raw extraction preview: %s", preview)

            parsed = self._parse_llm_json(result) if result else {"nodes": [], "edges": []}
            data = self._normalize_kg_payload(parsed)

            if not data.get("nodes") and text and text.strip():
                logger.warning("First extraction returned 0 nodes; retrying with stricter instruction")
                rescue_prompt = f"""
你上一次返回了空 nodes。请重新提取并严格按要求返回：
1. 只返回 JSON 对象，顶层字段必须是 "nodes" 和 "edges"。
2. JSON 字段名保持英文；字段值必须全部为中文。
3. 若文本中存在明确实体（人物/组织/地点/事件/产品等），至少返回 1 个 node。
4. 不要返回任何解释文字。

待处理文本：
{text}
"""
                client = self._create_llm_client()
                try:
                    rescue_resp = await self._chat_with_retry(
                        client,
                        model=Config.LLM_MODEL_NAME,
                        messages=[{"role": "user", "content": rescue_prompt}],
                        temperature=0.0,
                        max_tokens=Config.LLM_MAX_TOKENS,
                        timeout=llm_timeout,
                    )
                    rescue_text = self._extract_response_text(rescue_resp)
                finally:
                    try:
                        await client.close()
                    except Exception:
                        pass
                rescue_text = re.sub(r"<think>.*?</think>", "", rescue_text or "", flags=re.DOTALL).strip()
                rescue_parsed = self._parse_llm_json(rescue_text) if rescue_text else {"nodes": [], "edges": []}
                rescue_data = self._normalize_kg_payload(rescue_parsed)
                if len(rescue_data.get("nodes", [])) > len(data.get("nodes", [])):
                    data = rescue_data
                    logger.info("Rescue extraction improved node count")
        except Exception as e:
            logger.error("LLM extraction or JSON parsing failed: %s", e)
            data = {"nodes": [], "edges": []}

        nodes = data.get("nodes", [])
        if not isinstance(nodes, list):
            nodes = []
        edges = data.get("edges", [])
        if not isinstance(edges, list):
            edges = []

        logger.info("One-shot extraction finished: %s nodes, %s edges", len(nodes), len(edges))

        with self._driver.session() as session:
            episode_uuid = str(uuid.uuid4())
            session.run(
                """
                MERGE (ep:Episodic {uuid: $uuid})
                SET ep.name = $name, ep.content = $content,
                    ep.group_id = $group_id, ep.created_at = $now, ep.valid_at = $now
                """,
                uuid=episode_uuid,
                name=episode_name,
                content=text,
                group_id=group,
                now=now,
            )

            for node in nodes:
                if not isinstance(node, dict):
                    continue
                node_name = node.get("name")
                if not node_name:
                    continue

                label = str(node.get("label", "Entity")).strip()
                if not label.isalnum():
                    label = "Entity"

                node_uuid = str(uuid.uuid4())
                try:
                    session.run(
                        f"""
                        MERGE (n:Entity {{name: $name, group_id: $group_id}})
                        ON CREATE SET n.uuid = $uuid, n.summary = $summary, n.created_at = $now
                        SET n:{label}
                        WITH n
                        MATCH (ep:Episodic {{uuid: $ep_uuid}})
                        MERGE (ep)-[:MENTIONS]->(n)
                        """,
                        name=node_name,
                        group_id=group,
                        uuid=node_uuid,
                        summary=node.get("summary", ""),
                        now=now,
                        ep_uuid=episode_uuid,
                    )
                except Exception as e:
                    logger.error("Node upsert failed [%s]: %s", node_name, e)

            for edge in edges:
                if not isinstance(edge, dict):
                    continue
                source = edge.get("source")
                target = edge.get("target")
                rel_type = str(edge.get("type", "RELATES_TO")).upper().replace(" ", "_").replace("-", "_")
                if not rel_type.replace("_", "").isalnum():
                    rel_type = "RELATES_TO"

                if not source or not target:
                    continue
                edge_uuid = str(uuid.uuid4())
                try:
                    session.run(
                        f"""
                        MATCH (s:Entity {{name: $source, group_id: $group_id}})
                        MATCH (t:Entity {{name: $target, group_id: $group_id}})
                        MERGE (s)-[r:{rel_type}]->(t)
                        ON CREATE SET r.uuid = $uuid, r.fact = $fact,
                                      r.created_at = $now, r.valid_at = $now
                        """,
                        source=source,
                        target=target,
                        group_id=group,
                        uuid=edge_uuid,
                        fact=edge.get("fact", ""),
                        now=now,
                    )
                except Exception as e:
                    logger.error("Relationship upsert failed [%s->%s]: %s", source, target, e)

        return {"uuid": episode_uuid, "name": episode_name, "processed": True}

    def get_episode(self, episode_uuid: str) -> Any:
        with self._driver.session() as session:
            query = """
            MATCH (e:Episodic {uuid: $uuid})
            RETURN e.content as content, e.created_at as created_at,
                   e.valid_at as valid_at, e.uuid as uuid,
                   e.name as name, e.group_id as group_id
            """
            result = session.run(query, uuid=episode_uuid)
            record = result.single()
            if record:
                data = dict(record)
                data["processed"] = True
                return data
        return None

    def get_nodes(self, graph_id: str, limit: int = 100, cursor: str = None) -> List[Any]:
        group_id = self._get_group(graph_id)
        with self._driver.session() as session:
            query = """
            MATCH (e:Entity {group_id: $group_id})
            WHERE $cursor IS NULL OR e.uuid > $cursor
            RETURN e.uuid as uuid_, e.name as name, labels(e) as labels,
                   e.summary as summary, e.created_at as created_at
            ORDER BY e.uuid ASC
            LIMIT $limit
            """
            result = session.run(query, group_id=group_id, limit=limit, cursor=cursor)
            nodes = []
            for record in result:
                node = dict(record)
                node["attributes"] = {"entity_type": "Entity"}
                nodes.append(node)
            return nodes

    def get_edges(self, graph_id: str, limit: int = 100, cursor: str = None) -> List[Any]:
        group_id = self._get_group(graph_id)
        with self._driver.session() as session:
            query = """
            MATCH (e1:Entity {group_id: $group_id})-[r]-(e2:Entity {group_id: $group_id})
            WHERE $cursor IS NULL OR r.uuid > $cursor
            RETURN r.uuid as uuid_, type(r) as name, r.fact as fact,
                   e1.uuid as source_node_uuid, e2.uuid as target_node_uuid,
                   e1.name as source_node_name, e2.name as target_node_name,
                   r.created_at as created_at, r.valid_at as valid_at,
                   r.invalid_at as invalid_at, r.expired_at as expired_at
            ORDER BY r.uuid ASC
            LIMIT $limit
            """
            result = session.run(query, group_id=group_id, limit=limit, cursor=cursor)
            return [dict(record) for record in result]

    # -------------------------------------------------------------
    # Minimal implementations required by KnowledgeGraphAdapter.
    # -------------------------------------------------------------

    def add_episode(self, graph_id: str, text: str) -> Any:
        return self.add_episodes_batch(graph_id, [text], batch_size=1)[0]

    def delete(self, graph_id: str) -> bool:
        group_id = self._get_group(graph_id)
        with self._driver.session() as session:
            session.run("MATCH (n {group_id: $group_id}) DETACH DELETE n", group_id=group_id)
        return True

    def get_graph_info(self, graph_id: str) -> Dict[str, Any]:
        nodes = len(self.get_nodes(graph_id, limit=10000))
        edges = len(self.get_edges(graph_id, limit=10000))
        return {"graph_id": graph_id, "node_count": nodes, "edge_count": edges}

    def get_node(self, node_uuid: str) -> Any:
        with self._driver.session() as session:
            result = session.run("MATCH (n:Entity {uuid: $uuid}) RETURN n.uuid as uuid_, n.name as name", uuid=node_uuid)
            rec = result.single()
            return dict(rec) if rec else None

    def get_node_edges(self, node_uuid: str, limit: int = 100) -> List[Any]:
        return []

    def search(self, graph_id: str, query: str, limit: int = 10) -> List[Any]:
        return []

    def set_ontology(self, graph_id: str, ontology: Dict[str, Any]) -> bool:
        logger.info("Lightweight Adapter: skip ontology binding for graph %s", graph_id)
        return True
