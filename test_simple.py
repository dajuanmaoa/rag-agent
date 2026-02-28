from datasets import load_dataset

# 加载 SQuAD v2.0 数据集
squad_v2 = load_dataset("squad_v2")

# 分离训练集和验证集 (我们主要用验证集来测试 Agent)
train_data = squad_v2["train"]
validation_data = squad_v2["validation"]

print(f"训练集大小: {len(train_data)}")
print(f"验证集大小: {len(validation_data)}")
print("\n验证集示例 (可回答问题):")
# 查找一个可回答问题示例
answerable_example = next(item for item in validation_data if item['answers']['text'])
print(answerable_example)

print("\n验证集示例 (不可回答问题):")
# 查找一个不可回答问题示例
unanswerable_example = next(item for item in validation_data if not item['answers']['text'])
print(unanswerable_example)






# agent/simple_rag_agent.py
from typing import TypedDict, Annotated, List, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from tools.lightrag_tool import LightRAGTool


class AgentState(TypedDict):
    """Agent状态"""
    question: str
    messages: Annotated[List[dict], add_messages]
    retrieved_context: str
    answer: str
    needs_retrieval: bool


class SimpleRAGAgent:
    """简单RAG Agent - 基于LightRAG工具"""
    
    def __init__(self, lightrag_base_url: str = "http://localhost:8000"):
        # 工具
        self.rag_tool = LightRAGTool(base_url=lightrag_base_url)
        
        # LLM
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        
        # 构建图
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """构建Agent状态图"""
        builder = StateGraph(AgentState)
        
        # 节点
        builder.add_node("analyze", self._analyze_question)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("answer", self._generate_answer)
        
        # 边
        builder.set_entry_point("analyze")
        
        # 条件路由：需要检索则检索，否则直接回答
        builder.add_conditional_edges(
            "analyze",
            self._route_decision,
            {
                "retrieve": "retrieve",
                "answer": "answer"
            }
        )
        
        builder.add_edge("retrieve", "answer")
        builder.add_edge("answer", END)
        
        return builder.compile()
    
    def _analyze_question(self, state: AgentState):
        """分析问题：是否需要检索"""
        prompt = f"""
        分析以下问题是否需要从知识库检索信息：
        
        问题: {state['question']}
        
        如果问题涉及具体事实、数据、历史、人物等需要外部知识的内容，回答"需要检索"。
        如果是闲聊、问候、或纯逻辑推理，回答"直接回答"。
        
        只输出: "需要检索" 或 "直接回答"
        """
        
        response = self.llm.invoke(prompt)
        needs_retrieval = "需要检索" in response.content
        
        return {
            "needs_retrieval": needs_retrieval,
            "messages": [{"role": "system", "content": f"分析结果: {'需要检索' if needs_retrieval else '直接回答'}"}]
        }
    
    def _retrieve(self, state: AgentState):
        """检索节点：调用LightRAG工具"""
        context = self.rag_tool(
            query=state['question'],
            mode="hybrid",
            only_need_context=True  # 获取原始上下文，让LLM生成答案
        )
        
        return {
            "retrieved_context": context,
            "messages": [{"role": "system", "content": f"检索到的上下文: {context[:1000]}..."}]
        }
    
    def _generate_answer(self, state: AgentState):
        """生成答案"""
        if state.get("retrieved_context"):
            # 基于检索上下文回答
            prompt = f"""
            基于以下上下文回答问题。如果上下文不包含答案，请明确说明。
            
            上下文: {state['retrieved_context']}
            
            问题: {state['question']}
            
            请给出简洁准确的答案。
            """
        else:
            # 直接回答
            prompt = state['question']
        
        response = self.llm.invoke(prompt)
        
        return {
            "answer": response.content,
            "messages": [{"role": "assistant", "content": response.content}]
        }
    
    def _route_decision(self, state: AgentState) -> Literal["retrieve", "answer"]:
        """路由决策"""
        return "retrieve" if state.get("needs_retrieval") else "answer"
    
    def run(self, question: str) -> dict:
        """运行Agent"""
        initial_state = {
            "question": question,
            "messages": [{"role": "user", "content": question}],
            "retrieved_context": "",
            "answer": "",
            "needs_retrieval": False
        }
        
        result = self.graph.invoke(initial_state)
        return {
            "question": question,
            "answer": result["answer"],
            "used_retrieval": result.get("needs_retrieval", False),
            "context": result.get("retrieved_context", "")[:500] if result.get("retrieved_context") else None
        }


# 快速使用函数
def create_agent(lightrag_url: str = "http://localhost:8000") -> SimpleRAGAgent:
    """创建Agent实例"""
    return SimpleRAGAgent(lightrag_base_url=lightrag_url)


# 直接运行示例
if __name__ == "__main__":
    # 初始化
    agent = create_agent("http://localhost:8000")
    
    # 测试问题
    questions = [
        "什么是LightRAG？",  # 需要检索
        "你好，请介绍一下自己",  # 直接回答
        "SQuAD数据集是什么？"  # 需要检索
    ]
    
    for q in questions:
        print(f"\n{'='*50}")
        print(f"问题: {q}")
        result = agent.run(q)
        print(f"答案: {result['answer']}")
        print(f"使用检索: {result['used_retrieval']}")
