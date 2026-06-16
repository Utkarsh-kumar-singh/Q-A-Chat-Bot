from google import genai

from app.config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL
)


class GeminiClient:

    def __init__(self):

        self.client = genai.Client(
            api_key=GOOGLE_API_KEY
        )

    def generate(self, prompt):

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return response.text