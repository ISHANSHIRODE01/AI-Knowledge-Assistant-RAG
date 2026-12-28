from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from backend.app.core.constants import QA_PROMPT_TEMPLATE
from backend.app.core.config import settings
from backend.app.core.logger import logger
from backend.app.services.text_cleaner import TextCleaner

class LLMGenerator:
    def __init__(self, provider: str = "groq"):
        self.provider = provider
        logger.info("Initializing Groq model %s", settings.GROQ_MODEL)
        model_options = {}
        if settings.GROQ_MODEL in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
            model_options = {"reasoning_effort": "low", "model_kwargs": {"include_reasoning": False}}
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            temperature=0.0,
            timeout=30,
            groq_api_key=settings.GROQ_API_KEY,
            max_tokens=512,
            **model_options,
        )

    def _build_messages(self, question: str, context: str, history=None):
        prompt = QA_PROMPT_TEMPLATE.format(retrieved_chunks=context, user_query=question)
        messages = [
            SystemMessage(content="You are a precise AI Research Assistant. Provide a short, direct, and non-repetitive response. Do NOT repeat yourself.")
        ]
        
        if history:
            for msg in history:
                # Clean history to prevent the model from copying previous repetitive outputs
                cleaned_content = TextCleaner.remove_repeated_phrases(msg.content)
                if msg.role == 'user':
                    messages.append(HumanMessage(content=cleaned_content))
                elif msg.role == 'assistant':
                    messages.append(AIMessage(content=cleaned_content))
                    
        messages.append(HumanMessage(content=prompt))
        return messages

    def generate_response(self, question: str, context: str, history=None):
        try:
            return self.llm.invoke(self._build_messages(question, context, history)).content
        except Exception as exc:
            logger.warning("Groq generation failed: %s", type(exc).__name__)
            raise RuntimeError("Answer generation failed") from exc

    async def generate_response_stream(self, question: str, context: str, history=None):
        try:
            async for chunk in self.llm.astream(self._build_messages(question, context, history)):
                if chunk.content:
                    yield chunk.content
        except Exception as exc:
            logger.warning("Groq streaming failed: %s", type(exc).__name__)
            raise RuntimeError("Answer generation failed") from exc
