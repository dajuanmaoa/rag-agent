
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Optional, Type
import requests


class LightRAGInput(BaseModel):
    query: str = Field(description="查询问题")
    mode: str = Field(default="mix", description="检索模式: mix/local/global/naive/hybrid")
    only_need_context: bool = Field(default=False, description="是否只返回上下文")


class LightRAGTool(BaseTool):
    name: str = "lightrag_query"
    description: str = "使用 LightRAG 知识图谱查询文档内容"
    args_schema: Type[BaseModel] = LightRAGInput
    
    base_url: str = "http://192.168.7.34:9623"
    
    def _run(self, query: str, mode: str = "mix", only_need_context: bool = False) -> str:
        resp = requests.post(
            f"{self.base_url}/query",
            json={
                "query": query,
                "mode": mode,
                "only_need_context": only_need_context
            },
            timeout=60
        )
        resp.raise_for_status()
        return resp.json()["response"]