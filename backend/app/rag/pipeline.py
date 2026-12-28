import re
from backend.app.rag.retriever import DocumentRetriever
from backend.app.rag.generator import LLMGenerator
from backend.app.services.citation_service import CitationService
from backend.app.vector_store.faiss_store import FAISSIndexStore
from backend.app.core.logger import logger
from backend.app.core.config import settings


class RAGPipeline:

    def __init__(self, vector_store: FAISSIndexStore):

        self.generator = LLMGenerator(provider=settings.LLM_PROVIDER)

        self.retriever = DocumentRetriever(
            vector_store,
            llm=self.generator.llm
        )

        logger.info("Production RAG Pipeline Initialized")

    def _clean_text(self, text: str):
        from backend.app.services.text_cleaner import TextCleaner
        # Remove Answer prefix and perform robust deduplication
        text = re.sub(r"(?i)^answer:\s*", "", text)
        return TextCleaner.remove_repeated_phrases(text)

    def _prepare_context(self, question: str):

        with self.retriever.store.lock:
            docs = self.retriever.retrieve(question)

        if not docs:
            return None, []

        citations = CitationService.extract_citations(
            docs,
            question,
            self.retriever.store.embeddings
        )

        context_blocks = []

        for doc in docs:
            title = doc.metadata.get("title", "Unknown")
            # 4. Improved Context Formatting
            context_blocks.append(
                f"Paper Title: {title}\nRelevant Passage:\n{doc.page_content}"
            )

        # Separate chunks with blank lines
        context = "\n\n".join(context_blocks)

        return context, citations

    def _format_sources(self, citations):
        if not citations:
            return ""

        unique = list({c["title"]: c for c in citations}.values())
        
        sources_list = [f"* **{c['title']}**" for c in unique]
        return "\n\n---\n**Sources:**\n" + "\n".join(sources_list)

    def _generate_followups(self, question, answer):

        prompt = f"""
Generate 3 follow-up research questions.

Question:
{question}

Current Answer:
{answer}

Return each question on a new line.
"""

        try:

            response = self.generator.llm.invoke(prompt)

            return [
                q.strip("- ").strip()
                for q in response.content.split("\n")
                if q.strip()
            ][:3]

        except Exception:
            return []

    def research_mode(self, question):

        context, citations = self._prepare_context(question)

        if not context:
            return {
                "answer": "No relevant documents found.",
                "citations": []
            }

        initial = self.generator.generate_response(question, context)

        followups = self._generate_followups(question, initial)

        extra_docs = []

        for q in followups:

            docs = self.retriever.retrieve(q)

            extra_docs.extend(docs)

        combined = self.retriever._deduplicate(extra_docs)

        research_context = "\n\n".join(
            [doc.page_content for doc in combined[:6]]
        )

        prompt = f"""
Write a comprehensive research answer.

Question:
{question}

Context:
{research_context}
"""

        final = self.generator.llm.invoke(prompt).content

        final = self._clean_text(final)

        return {
            "answer": final + self._format_sources(citations),
            "citations": citations
        }

    def answer_question(self, question: str, history=None):

        context, citations = self._prepare_context(question)

        if not context:
            return {
                "answer": "Information not found in database.",
                "citations": []
            }

        raw = self.generator.generate_response(question, context, history)

        clean = self._clean_text(raw)

        return {
            "answer": clean + self._format_sources(citations),
            "citations": citations
        }

    async def answer_question_stream(self, question: str, history=None):
        import json
        from starlette.concurrency import run_in_threadpool

        context, citations = await run_in_threadpool(self._prepare_context, question)

        # 1. Send initial citations
        yield f"data: {json.dumps({'citations': citations, 'chunk': ''})}\n\n"

        if not context:
            yield f"data: {json.dumps({'chunk': 'Information not found in database.', 'is_final': True})}\n\n"
            return

        full_response = ""
        # 2. Stream tokens as they arrive
        async for chunk in self.generator.generate_response_stream(question, context, history):
            if chunk:
                full_response += chunk
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        
        # 3. Perform final cleanup on the accumulated response
        cleaned_answer = self._clean_text(full_response)
        sources_text = self._format_sources(citations)
        
        # 4. Yield the single final authoritative version
        # The 'final' key tells the frontend to replace the text instead of appending
        final_payload = {
            "final": cleaned_answer + sources_text,
            "citations": citations,
            "is_final": True
        }
        yield f"data: {json.dumps(final_payload)}\n\n"
