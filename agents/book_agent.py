from agents.base_agent import ROMAAgent
import requests
from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    base_url="https://api.fireworks.ai/inference/v1"
)

class BookAgent(ROMAAgent):
    def __init__(self, top_n=10):
        self.top_n = top_n

    def execute(self, task_input):
        q = task_input.get("query", "")
        
        try:
            url = "https://openlibrary.org/search.json"
            params = {"q": q, "limit": 10}
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            docs = r.json().get("docs", [])[:10]
        except Exception as e:
            return {"type": "books", "error": f"OpenLibrary API error: {str(e)}", "candidates": []}

        candidates = []
        for d in docs:
            title = d.get("title")
            authors = ", ".join(d.get("author_name", [])) if d.get("author_name") else "Unknown"
            year = d.get("first_publish_year", "")
            candidates.append(f"{title} — {authors} ({year})")

        if not candidates:
            return {"type": "books", "raw": "No books found", "candidates": []}

        prompt = (
            f"You are an expert book curator. From these candidate books related to '{q}', "
            f"select the {self.top_n} most compelling, highly-rated, and relevant books. "
            "Prioritize variety in themes, authors, and publication years. Include classics and modern hits.\n\n"
            "Return a JSON array with these fields:\n"
            "- title: book title\n"
            "- authors: author name(s)\n"
            "- year: publication year\n"
            "- short_summary: 2-3 sentences explaining why this book is special and who would enjoy it\n\n"
            "Candidate books:\n" + "\n".join(candidates)
        )
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            resp = response.choices[0].message.content
            return {"type": "books", "raw": resp, "candidates": candidates}
        except Exception as e:
            return {"type": "books", "error": f"Fireworks AI error: {str(e)}", "raw": "\n".join(candidates[:self.top_n]), "candidates": candidates}
