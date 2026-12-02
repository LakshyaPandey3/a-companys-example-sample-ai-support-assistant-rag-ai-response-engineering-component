from openai import OpenAI

from app.core.config import settings


class GroqClient:
    """Manage communication with the Groq LLM API."""

    def __init__(self, client=None) -> None:
        api_key = settings.groq_api_key.get_secret_value()

        if client is None and not api_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.model = settings.llm_model

        self.client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                base_url=settings.groq_base_url,
            )
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a response using the configured Groq model."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise RuntimeError("The LLM returned an empty response.")

        return content.strip()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()
