from agents.base_agent import ROMAAgent
import requests
from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    base_url="https://api.fireworks.ai/inference/v1"
)
OMDB_KEY = os.getenv("OMDB_API_KEY")

class MovieAgent(ROMAAgent):
    def __init__(self, top_n=10):
        self.top_n = top_n

    def execute(self, task_input):
        q = task_input.get("query", "")
        
        genre_keywords = {
            "science fiction": ["star wars", "blade runner", "interstellar", "matrix", "alien", "inception", "arrival"],
            "sci-fi": ["star wars", "blade runner", "interstellar", "matrix", "alien", "inception", "arrival"],
            "scifi": ["star wars", "blade runner", "interstellar", "matrix", "alien", "inception", "arrival"],
            "space": ["interstellar", "gravity", "martian", "star wars", "star trek", "apollo"],
            "horror": ["halloween", "exorcist", "shining", "conjuring", "scream", "hereditary", "quiet place"],
            "scary": ["halloween", "exorcist", "shining", "conjuring", "scream", "hereditary", "quiet place"],
            "comedy": ["bridesmaids", "hangover", "superbad", "anchorman", "groundhog", "tropic thunder"],
            "funny": ["bridesmaids", "hangover", "superbad", "anchorman", "groundhog", "tropic thunder"],
            "action": ["die hard", "terminator", "john wick", "bourne", "mad max", "mission impossible"],
            "romance": ["notebook", "titanic", "pride prejudice", "love actually", "when harry met", "500 days"],
            "romantic": ["notebook", "titanic", "pride prejudice", "love actually", "when harry met", "500 days"],
            "love": ["notebook", "titanic", "pride prejudice", "love actually", "when harry met", "500 days"],
            "thriller": ["silence lambs", "shutter island", "gone girl", "prestige", "memento", "seven"],
            "suspense": ["silence lambs", "shutter island", "gone girl", "prestige", "memento", "seven"],
            "mystery": ["zodiac", "knives out", "shutter island", "detective", "murder orient express"],
            "detective": ["zodiac", "knives out", "shutter island", "sherlock", "detective", "murder"],
            "fantasy": ["lord rings", "harry potter", "hobbit", "chronicles narnia", "wizard oz", "princess bride"],
            "magic": ["harry potter", "lord rings", "wizard oz", "fantastic beasts", "chronicles narnia"],
            "adventure": ["indiana jones", "pirates caribbean", "jurassic", "avatar", "treasure", "uncharted"],
            "drama": ["shawshank", "forrest gump", "goodfellas", "fight club", "departed", "green mile"],
            "war": ["saving private ryan", "dunkirk", "1917", "platoon", "apocalypse", "hacksaw ridge"],
            "superhero": ["avengers", "batman", "spider-man", "iron man", "dark knight", "guardians"],
            "marvel": ["avengers", "iron man", "thor", "captain america", "guardians", "black panther"],
            "dc": ["batman", "dark knight", "superman", "wonder woman", "aquaman", "joker"],
            "animated": ["toy story", "lion king", "finding nemo", "shrek", "frozen", "incredibles"],
            "animation": ["toy story", "lion king", "finding nemo", "shrek", "frozen", "incredibles"],
            "disney": ["lion king", "frozen", "moana", "aladdin", "beauty beast", "toy story"]
        }
        
        search_terms = [q]
        q_lower = q.lower()
        for genre, keywords in genre_keywords.items():
            if genre in q_lower:
                search_terms = keywords[:3]
                break
        
        all_candidates = []
        for term in search_terms[:3]:
            try:
                url = "http://www.omdbapi.com/"
                params = {"apikey": OMDB_KEY, "s": term, "type": "movie", "page": 1}
                r = requests.get(url, params=params, timeout=10)
                r.raise_for_status()
                data = r.json()
                
                if data.get("Response") != "False":
                    results = data.get("Search", [])
                    all_candidates.extend(results)
            except Exception:
                continue
        
        if not all_candidates:
            return {"type": "movies", "error": f"No movies found for '{q}'", "candidates": []}

        candidates = []
        for m in all_candidates[:15]:
            candidates.append(f"{m.get('Title')} ({m.get('Year')}) - imdbID:{m.get('imdbID')}")

        if not candidates:
            return {"type": "movies", "raw": "No movies found", "candidates": []}

        prompt = (
            f"You are an expert film curator. From these candidate movies related to '{q}', "
            f"select the {self.top_n} most compelling, critically acclaimed, and entertaining films. "
            "Prioritize variety in themes, directors, and release years. Include classics and modern favorites.\n\n"
            "Return a JSON array with these fields:\n"
            "- title: movie title\n"
            "- year: release year\n"
            "- short_summary: 2-3 sentences capturing what makes this film special and worth watching\n\n"
            "Candidate movies:\n" + "\n".join(candidates)
        )
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            resp = response.choices[0].message.content
            return {"type": "movies", "raw": resp, "candidates": candidates}
        except Exception as e:
            return {"type": "movies", "error": f"Fireworks AI error: {str(e)}", "raw": "\n".join(candidates[:self.top_n]), "candidates": candidates}
