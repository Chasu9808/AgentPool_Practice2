from llm.inference import llm_chat
from rag.vectorstore import query_top_k
from tools.base import Tool


class DocSearchTool(Tool):
    name = "doc_search"
    description = "ChromaDB 기반으로 내부 문서를 검색하고 요약"

    def run(self, query: str) -> str:
        docs = query_top_k(query, k=4)
        if not docs:
            return "관련 문서를 찾지 못했습니다."

        context_blocks = []
        for idx, doc in enumerate(docs, 1):
            content = (doc.page_content or "").strip()
            if not content:
                continue
            source = str(doc.metadata.get("source", f"chunk_{idx}"))
            context_blocks.append(f"[{idx}] source={source}\n{content}")

        if not context_blocks:
            return "관련 문서를 찾지 못했습니다."

        context = "\n\n".join(context_blocks)

        prompt = f"""
다음 검색 문서 조각들을 바탕으로 질문에 답해줘.
핵심만 2~3문장으로 간결하게 정리해줘.

질문:
{query}

문서 조각:
{context}

답변:
""".strip()

        answer = llm_chat(prompt, max_new_tokens=64).strip()

        stop_markers = [
            "\n사용 가능한 문법",
            "\n위 행동을 결정하고",
            "\n위 형식을 따라",
            "\nThought:",
            "\nThoughts:",
            "\n생각:",
            "\nAction:",
            "\n행동:",
        ]
        for marker in stop_markers:
            idx = answer.find(marker)
            if idx != -1:
                answer = answer[:idx].strip()
                break

        return answer
