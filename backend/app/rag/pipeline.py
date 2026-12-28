import json
import re

from starlette.concurrency import run_in_threadpool

from backend.app.core.constants import INSUFFICIENT_EVIDENCE
from backend.app.rag.generator import GenerationRateLimited, LLMGenerator
from backend.app.rag.retriever import DocumentRetriever
from backend.app.services.citation_service import PASSAGE_MARKER, passage_evidence
from backend.app.vector_store.faiss_store import FAISSIndexStore

CLAIM = re.compile(r"(.+?)\s+((?:\[P-[0-9a-f]{12}\]\s*)+)")


def accepted_claim(line: str, evidence: dict) -> tuple[str, list[str]] | None:
    match = CLAIM.fullmatch(line.strip())
    if not match or "[" in match[1] or "]" in match[1]:
        return None
    ids = list(dict.fromkeys(PASSAGE_MARKER.findall(match[2])))
    if not all(identifier in evidence for identifier in ids):
        return None
    return f"{match[1]} {' '.join(f'[{identifier}]' for identifier in ids)}", ids


def answer_payload(claims: list, evidence: dict) -> dict:
    ids = dict.fromkeys(identifier for _, identifiers in claims for identifier in identifiers)
    return {
        "answer": "\n\n".join(line for line, _ in claims) or INSUFFICIENT_EVIDENCE,
        "citations": [evidence[identifier] for identifier in ids],
        "abstained": not claims,
    }


def event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


class RAGPipeline:
    def __init__(self, vector_store: FAISSIndexStore):
        self.generator = LLMGenerator()
        self.retriever = DocumentRetriever(vector_store)

    def _prepare_context(self, question: str, mode=None):
        docs = self.retriever.retrieve(question, mode=mode)
        return {item["id"]: item for item in map(passage_evidence, docs)}

    @staticmethod
    def _format_context(evidence: dict):
        return json.dumps(list(evidence.values()), ensure_ascii=False)

    def answer_question(self, question: str, history=None, *, mode=None):
        evidence = self._prepare_context(question, mode)
        if not evidence:
            return answer_payload([], evidence)
        raw = self.generator.generate_response(question, self._format_context(evidence), history)
        claims = [claim for line in raw.splitlines() if (claim := accepted_claim(line, evidence))]
        return answer_payload(claims, evidence)

    async def answer_question_stream(self, question: str, history=None, *, mode=None, on_first_token=None):
        evidence = await run_in_threadpool(self._prepare_context, question, mode)
        claims = []
        pending = ""
        first_token = True
        if evidence:
            try:
                async for delta in self.generator.generate_response_stream(
                    question, self._format_context(evidence), history
                ):
                    if first_token:
                        first_token = False
                        if on_first_token is not None:
                            on_first_token()
                    lines = (pending + delta).split("\n")
                    pending = lines.pop()
                    for line in lines:
                        if claim := accepted_claim(line, evidence):
                            payload = answer_payload([claim], evidence)
                            yield event({"chunk": ("\n\n" if claims else "") + claim[0],
                                         "citations": payload["citations"]})
                            claims.append(claim)
            except GenerationRateLimited as exc:
                yield event({"error": str(exc), "code": "rate_limited",
                             "retry_after": exc.retry_after, "is_final": True})
                return
            except RuntimeError:
                yield event({"error": "Answer generation failed. Please try again.", "is_final": True})
                return
            if claim := accepted_claim(pending, evidence):
                payload = answer_payload([claim], evidence)
                yield event({"chunk": ("\n\n" if claims else "") + claim[0],
                             "citations": payload["citations"]})
                claims.append(claim)

        payload = answer_payload(claims, evidence)
        yield event({"final": payload["answer"], "citations": payload["citations"],
                     "abstained": payload["abstained"], "is_final": True})
