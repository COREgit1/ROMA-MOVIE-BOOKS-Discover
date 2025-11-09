from agents.base_agent import ROMAAgent
from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    base_url="https://api.fireworks.ai/inference/v1"
)

class FilterAgent(ROMAAgent):
    def execute(self, task_input):
        consolidated = task_input.get("items_text", "")
        
        if not consolidated:
            return {"type": "filtered", "raw": "No data to filter"}
        
        prompt = (
            "You are a smart recommendation filter and curator. Analyze these raw book and movie recommendations carefully.\n\n"
            "Your tasks:\n"
            "1. Remove exact duplicates and near-duplicates (same title, different years/versions)\n"
            "2. Prioritize highly-rated, well-known, and critically acclaimed titles\n"
            "3. Ensure variety in themes and styles within each category\n"
            "4. Keep the most relevant recommendations to the user's query\n"
            "5. Maintain chronological and quality balance\n\n"
            "Return a cleaned JSON object with 'books' and 'movies' arrays. Each item should have: title, year, and a brief note on why it's recommended.\n\n"
            "Raw data to filter:\n" + consolidated
        )
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            resp = response.choices[0].message.content
            return {"type": "filtered", "raw": resp}
        except Exception as e:
            return {"type": "filtered", "error": f"Fireworks AI error: {str(e)}", "raw": consolidated}
