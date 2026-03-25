import json
import logging
import asyncio
import uuid
import re
import ast
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase

from app.config import Config
from app.services.kg_adapter import KnowledgeGraphAdapter
import openai

logger = logging.getLogger(__name__)

class LightweightKGAdapter(KnowledgeGraphAdapter):
    """
    轻量级的一键提取 (One-Shot) 适配器。
    绕过 Graphiti 的所有多轮推理和去重，单次 LLM 调用提取所有节点和边，直接用 Cypher 强制合并。
    """
    def __init__(self):
        super().__init__()
        # 初始化 Neo4j 驱动
        self._driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
        )
        
        # 直接初始化 AsyncOpenAI 原生客户端
        self.llm_client = openai.AsyncOpenAI(
            api_key=Config.LLM_API_KEY,
            base_url=Config.LLM_BASE_URL
        )
        logger.info("LightweightKGAdapter 初始化完成")
        
    def _run_async(self, coro):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
            
        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                return pool.submit(lambda: asyncio.run(coro)).result()
        return asyncio.run(coro)

    def _get_group(self, graph_id: str) -> str:
        """获取图谱分组标识，兼容原有逻辑"""
        return f"mirofish_{graph_id}"

    def _extract_json_object_text(self, text: str) -> str:
        """Extract the first balanced JSON object from mixed model output."""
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
                    return text[start:i + 1]
        return ""

    def _parse_llm_json(self, raw_text: str) -> Dict[str, Any]:
        """Parse LLM output into a dict with graceful fallbacks."""
        text = (raw_text or "").strip()
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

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

        for candidate in candidates:
            if not candidate:
                continue
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

            repaired = re.sub(r',(\s*[}\]])', r'\1', candidate)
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

        preview = (text[:200] + "...") if len(text) > 200 else text
        logger.error(f"LLM output parse failed, fallback to empty graph. preview={preview!r}")
        return {"nodes": [], "edges": []}

    def create_graph(self, graph_id: str, name: str = "") -> Any:
        """创建最小索引"""
        group = self._get_group(graph_id)
        with self._driver.session() as session:
            # Note: Graphiti sets up certain constraints, we can set up simple ones for Entity.
            try:
                session.run("CREATE INDEX entity_group_id_idx IF NOT EXISTS FOR (e:Entity) ON (e.group_id)")
            except Exception as e:
                logger.warning(f"Failed to create index: {e}")
        logger.info(f"Lightweight Adapter: 标记图谱 {graph_id}")
        return True

    def add_episodes_batch(self, graph_id: str, texts: List[str], batch_size: int = 10) -> List[Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        group = self._get_group(graph_id)
        
        async def process_batch(batch_texts):
            tasks = []
            for i, text in enumerate(batch_texts):
                episode_name = f"episode_{now.strftime('%Y%m%d%H%M%S')}_{i}"
                tasks.append(self._extract_and_save(text, group, episode_name, now))
            return await asyncio.gather(*tasks, return_exceptions=True)
            
        try:
            results = self._run_async(process_batch(texts))
            final_results = []
            for i, result in enumerate(results):
                episode_name = f"episode_{now.strftime('%Y%m%d%H%M%S')}_{i}"
                if isinstance(result, Exception):
                    import traceback
                    tb_str = ''.join(traceback.format_exception(type(result), result, result.__traceback__))
                    logger.error(f"Lightweight Adapter 并发执行失败: {str(result)}\n{tb_str}")
                    raise Exception(f"构建知识图谱失败: {str(result)}")
                final_results.append({"uuid": episode_name, "name": episode_name})
            return final_results
        except Exception as e:
            logger.error(f"Lightweight 批量添加 episode 发生致命错误: {str(e)}")
            raise e
            
    async def _extract_and_save(self, text: str, group: str, episode_name: str, now) -> bool:
        prompt = f"""
阅读以下文本，并提取其中的核心实体(Entity)以及实体之间的关联关系(Edge)。
请严格返回 JSON 格式，包含 `nodes` 和 `edges` 两个列表。

如果文本中没有明显的信息，可以返回空列表。

例子返回结构：
{{
  "nodes": [
    {{"name": "张三", "label": "Person", "summary": "软件工程师"}},
    {{"name": "苹果公司", "label": "Company", "summary": "位于加州的科技公司"}}
  ],
  "edges": [
    {{"source": "张三", "target": "苹果公司", "type": "WORKS_AT", "fact": "张三在苹果公司担任软件工程师"}}
  ]
}}

要处理的文本内容如下：
{text}
"""
        try:
            response = await self.llm_client.chat.completions.create(
                model=Config.LLM_MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=Config.LLM_MAX_TOKENS,
                response_format={'type': 'json_object'}
            )
            result = response.choices[0].message.content or ""
            
            # 移除推理模型（如 DeepSeek R1 / MiniMax）的 <think> 块
            result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
            
            if result.startswith("```json"):
                result = result[7:]
            elif result.startswith("```"):
                result = result[3:]
            if result.endswith("```"):
                result = result[:-3]
            result = result.strip()
            
            data = self._parse_llm_json(result)
        except Exception as e:
            logger.error(f"LLM 提取或 JSON 解析失败: {e}")
            data = {"nodes": [], "edges": []}
            
        nodes = data.get("nodes", [])
        if not isinstance(nodes, list): nodes = []
        edges = data.get("edges", [])
        if not isinstance(edges, list): edges = []
        
        logger.info(f"One-shot 提取完成，发现 {len(nodes)} 个节点，{len(edges)} 条边")
        
        # Save to Neo4j
        with self._driver.session() as session:
            # 1. 创建 Episode 节点 (为了兼容 UI 和 Graphiti 格式)
            episode_uuid = str(uuid.uuid4())
            session.run('''
                MERGE (ep:Episodic {uuid: $uuid})
                SET ep.name = $name, ep.content = $content, 
                    ep.group_id = $group_id, ep.created_at = $now, ep.valid_at = $now
            ''', uuid=episode_uuid, name=episode_name, content=text, group_id=group, now=now)
            
            # 2. 插入节点
            for node in nodes:
                if not isinstance(node, dict): continue
                node_name = node.get("name")
                if not node_name: continue
                
                label = str(node.get("label", "Entity")).strip()
                if not label.isalnum(): label = "Entity"
                
                node_uuid = str(uuid.uuid4())
                try:
                    session.run(f'''
                        // 极简合并法：同一组内同名的实体直接合并
                        MERGE (n:Entity {{name: $name, group_id: $group_id}})
                        ON CREATE SET n.uuid = $uuid, n.summary = $summary, n.created_at = $now
                        SET n:{label}
                        WITH n
                        MATCH (ep:Episodic {{uuid: $ep_uuid}})
                        MERGE (ep)-[:MENTIONS]->(n)
                    ''', name=node_name, group_id=group, uuid=node_uuid, 
                         summary=node.get("summary", ""), now=now, ep_uuid=episode_uuid)
                except Exception as e:
                    logger.error(f"节点入库失败 [{node_name}]: {e}")
                     
            # 3. 插入边
            for edge in edges:
                if not isinstance(edge, dict): continue
                source = edge.get("source")
                target = edge.get("target")
                rel_type = str(edge.get("type", "RELATES_TO")).upper().replace(" ", "_").replace("-", "_")
                if not rel_type.replace("_", "").isalnum(): rel_type = "RELATES_TO"
                
                if not source or not target: continue
                edge_uuid = str(uuid.uuid4())
                try:
                    session.run(f'''
                        MATCH (s:Entity {{name: $source, group_id: $group_id}})
                        MATCH (t:Entity {{name: $target, group_id: $group_id}})
                        MERGE (s)-[r:{rel_type}]->(t)
                        ON CREATE SET r.uuid = $uuid, r.fact = $fact, 
                                      r.created_at = $now, r.valid_at = $now
                    ''', source=source, target=target, group_id=group, 
                         uuid=edge_uuid, fact=edge.get("fact", ""), now=now)
                except Exception as e:
                    logger.error(f"创建边入库失败 [{source}->{target}]: {e}")
                    
        return True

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
                return dict(record)
        return None

    def get_nodes(self, graph_id: str, limit: int = 100) -> List[Any]:
        group_id = self._get_group(graph_id)
        with self._driver.session() as session:
            query = """
            MATCH (e:Entity {group_id: $group_id})
            RETURN e.uuid as uuid_, e.name as name, labels(e) as labels,
                   e.summary as summary, e.created_at as created_at
            LIMIT $limit
            """
            result = session.run(query, group_id=group_id, limit=limit)
            nodes = []
            for record in result:
                node = dict(record)
                node["attributes"] = {"entity_type": "Entity"}
                nodes.append(node)
            return nodes

    def get_edges(self, graph_id: str, limit: int = 100) -> List[Any]:
        group_id = self._get_group(graph_id)
        with self._driver.session() as session:
            query = """
            MATCH (e1:Entity {group_id: $group_id})-[r]-(e2:Entity {group_id: $group_id})
            RETURN r.uuid as uuid_, type(r) as name, r.fact as fact,
                   e1.uuid as source_node_uuid, e2.uuid as target_node_uuid,
                   e1.name as source_node_name, e2.name as target_node_name,
                   r.created_at as created_at, r.valid_at as valid_at,
                   r.invalid_at as invalid_at, r.expired_at as expired_at
            LIMIT $limit
            """
            result = session.run(query, group_id=group_id, limit=limit)
            return [dict(record) for record in result]

    # -------------------------------------------------------------
    # 以下方法为满足 KnowledgeGraphAdapter 抽象类约束的极简占位/实现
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
        # Lightweight mode does not enforce ontology at write time.
        # Keep this as a no-op while matching the common adapter interface.
        logger.info(f"Lightweight Adapter: skip ontology binding for graph {graph_id}")
        return True
