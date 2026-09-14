import json
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from backend.app.core.constants import QA_PROMPT_TEMPLATE
from backend.app.core.config import settings
from backend.app.core.logger import logger
from backend.app.services.text_cleaner import TextCleaner

class LLMGenerator:
    def __init__(self, provider: str = "groq"):
        self.provider = provider
        # Always use Llama-3.3-70b as it is the most stable production model on Groq currently
        logger.info("Initializing Groq Llama-3.3-70b Chat Model (Stream Enabled).")
        self.llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.0,
            groq_api_key=settings.GROQ_API_KEY,
            model_kwargs={
                "frequency_penalty": 0.8, # Increased to aggressively prevent word repeats
                "presence_penalty": 0.5
            }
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

    def _clean_response(self, text: str) -> str:
        """Surgical cleaning of the LLM response to ensure zero repetition."""
        if not text:
            return ""
        # Apply ultra-aggressive cleaning
        return TextCleaner.remove_repeated_phrases(text)

    def expand_query(self, question: str, history=None) -> str:
        instructions = (
            "Rewrite the user's latest query into a standalone search query. "
            "Incorporate context from the conversation history if necessary. "
            "Output only the expanded query text."
        )
        messages = [SystemMessage(content=instructions)]
        if history:
            for msg in history:
                if msg.role == 'user':
                    messages.append(HumanMessage(content=msg.content))
                elif msg.role == 'assistant':
                    messages.append(AIMessage(content=msg.content))
        messages.append(HumanMessage(content=f"Rewrite: '{question}'"))
        response = self.llm.invoke(messages)
        return response.content.strip()

    def generate_response(self, question: str, context: str, history=None):
        messages = self._build_messages(question, context, history)
        try:
            response = self.llm.invoke(messages)
            return self._clean_response(response.content)
        except Exception as e:
            logger.error(f"Groq API Error: {e}")
            return f"Error: {e}"

    async def generate_response_stream(self, question: str, context: str, history=None):
        messages = self._build_messages(question, context, history)
        try:
            full_content = ""
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    # In Groq, chunk.content is the delta
                    # We send it, but we also check if the ACCUMULATED content is starting to repeat
                    full_content += chunk.content
                    
                    # If the most recent 15 characters are already in the previous content, 
                    # we might have a loop. We'll let the frontend handle the visual stream,
                    # but we clean the chunk if it's a direct doubling.
                    
                    delta = chunk.content
                    # Very simple local dedup: if delta is "that" and last word was "that", skip.
                    if delta.strip().lower() in full_content[:-len(delta)].strip().lower().split()[-1:]:
                        continue
                        
                    yield delta
                    
        except Exception as e:
            logger.error(f"Groq Invocation Error: {e}")
            yield f"\n[Error: {e}]"
