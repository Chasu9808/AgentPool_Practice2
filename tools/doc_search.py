from llm.inference import llm_chat
from rag.vectorstore import query_top_k
from tools.base import Tool


class DocSearchTool(Tool):
    name = "doc_search"
    description = "ChromaDB 기반 내부 문서 검색"

    @staticmethod
    def _clean_answer(answer: str) -> str:
        cleaned = (answer or "").strip()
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
            marker_idx = cleaned.find(marker)
            if marker_idx != -1:
                cleaned = cleaned[:marker_idx].strip()
                break
        return cleaned

    @staticmethod
    def _is_bad_answer(answer: str) -> bool:
        text = (answer or "").strip()
        if not text:
            return True

        bad_markers = [
            "Thought:",
            "Action:",
            "Action Input:",
            "생각:",
            "행동:",
            "위 형식을 따라",
            "위 행동을 결정하고",
            "출처:",
            "[문서",
        ]
        return any(marker in text for marker in bad_markers)

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join((text or "").split()).strip()

    @classmethod
    def _normalize_title(cls, text: str) -> str:
        normalized = cls._normalize_text(text).lower()
        return normalized.replace("(", " ").replace(")", " ").replace("-", " ")

    @classmethod
    def _normalize_query_terms(cls, query: str) -> list[str]:
        normalized = cls._normalize_text(query).lower()
        replacements = [
            "이란?",
            "란?",
            "이란",
            "란",
            "정의와 직관적인 설명 찾습니다.",
            "정의와 직관적인 설명",
            "정의",
            "설명",
            "?",
        ]
        for token in replacements:
            normalized = normalized.replace(token, " ")

        raw_terms = [term.strip() for term in normalized.split() if term.strip()]
        compact = normalized.replace(" ", "").strip()
        particles = (
            "으로는",
            "에서는",
            "에게는",
            "에서의",
            "으로의",
            "들의",
            "에서",
            "으로",
            "에게",
            "까지",
            "부터",
            "처럼",
            "보다",
            "조차",
            "마저",
            "의",
            "은",
            "는",
            "이",
            "가",
            "을",
            "를",
            "와",
            "과",
            "도",
            "만",
        )

        candidates: list[str] = []
        for term in [compact, *raw_terms]:
            if not term:
                continue
            if term not in candidates:
                candidates.append(term)
            for particle in particles:
                if term.endswith(particle) and len(term) > len(particle) + 1:
                    stripped = term[: -len(particle)].strip()
                    if stripped and stripped not in candidates:
                        candidates.append(stripped)
        return candidates

    @classmethod
    def _extract_definition(cls, content: str, query: str) -> str:
        query_terms = cls._normalize_query_terms(query)

        if not query_terms:
            return ""

        blocks = [block.strip() for block in (content or "").split("\n\n") if block.strip()]
        for block in blocks:
            lines = [cls._normalize_text(line) for line in block.splitlines() if cls._normalize_text(line)]
            if len(lines) < 2:
                continue

            title = lines[0]
            definition = " ".join(lines[1:]).strip()
            normalized_title = cls._normalize_title(title)
            compact_title = normalized_title.replace(" ", "")

            if any(term and (term in normalized_title or term in compact_title) for term in query_terms):
                return definition

        lines = [line.strip() for line in (content or "").splitlines() if line.strip()]
        for idx, line in enumerate(lines):
            normalized_line = cls._normalize_text(line).lower()
            if any(term and term in normalized_line for term in query_terms) and idx + 1 < len(lines):
                return cls._normalize_text(lines[idx + 1])

        return ""

    @classmethod
    def _fallback_from_docs(cls, docs, query: str) -> str:
        for doc in docs:
            definition = cls._extract_definition(doc.page_content or "", query)
            if definition:
                return definition

        return "관련 문서를 찾았지만 정확한 정의를 추출하지 못했습니다."

    def run(self, query: str) -> str:
        docs = query_top_k(query, k=4)

        if not docs:
            return "관련 문서를 찾지 못했습니다."

        direct_answer = self._fallback_from_docs(docs, query)
        if direct_answer != "관련 문서를 찾았지만 정확한 정의를 추출하지 못했습니다.":
            return direct_answer

        context_blocks = []
        for idx, doc in enumerate(docs, start=1):
            content = (doc.page_content or "").strip()
            if not content:
                continue
            context_blocks.append(f"[문서 {idx}]\n{content}")

        if not context_blocks:
            return "관련 문서를 찾지 못했습니다."

        context = "\n\n".join(context_blocks)

        prompt = f"""
아래 검색 문맥만 바탕으로 사용자 질문에 자연스러운 한국어 1~2문장으로 답변해줘.
문서 번호, 출처, 메타 설명은 쓰지 마.
Thought, Action, Action Input 같은 형식 문구는 절대 출력하지 마.
질문과 직접 관련된 핵심 정의만 간단히 말해줘.

질문:
{query}

검색 문맥:
{context}

답변:
""".strip()

        answer = llm_chat(prompt, max_new_tokens=64).strip()
        answer = self._clean_answer(answer)

        if self._is_bad_answer(answer):
            return self._fallback_from_docs(docs, query)

        return answer
