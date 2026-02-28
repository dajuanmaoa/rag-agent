# tools/lightrag_tool.py
import requests
from typing import Optional, Dict, Any


class LightRAGTool:
    """LightRAG Query API 工具"""
    
    def __init__(
        self, 
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        timeout: int = 30
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
    
    def query(
        self, 
        text: str, 
        mode: str = "hybrid",
        only_need_context: bool = False
    ) -> Dict[str, Any]:
        """
        查询LightRAG知识库
        
        Args:
            text: 查询文本
            mode: 检索模式 (naive/local/global/hybrid)
            only_need_context: 是否只返回上下文（不生成答案）
        
        Returns:
            包含答案或上下文的字典
        """
        payload = {
            "query": text,
            "mode": mode,
            "only_need_context": only_need_context
        }
        
        # 如果API需要api_key_header_value参数
        if self.api_key:
            payload["api_key_header_value"] = self.api_key
        
        try:
            response = requests.post(
                f"{self.base_url}/query",
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {
                "error": str(e),
                "status": "failed",
                "answer": None,
                "context": None
            }
    
    def __call__(self, query: str, **kwargs) -> str:
        """简化调用，直接返回答案字符串"""
        result = self.query(query, **kwargs)
        
        if "error" in result:
            return f"检索失败: {result['error']}"
        
        # 优先返回生成的答案，否则返回上下文
        if result.get("answer"):
            return result["answer"]
        
        if result.get("context"):
            return result["context"][:2000]  # 截断防止过长
        
        return "未找到相关信息"


# 便捷函数
def create_lightrag_tool(
    base_url: str = "http://localhost:8000",
    api_key: Optional[str] = None
) -> LightRAGTool:
    """创建LightRAG工具实例"""
    return LightRAGTool(base_url=base_url, api_key=api_key)