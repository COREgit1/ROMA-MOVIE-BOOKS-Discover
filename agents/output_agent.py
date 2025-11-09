from agents.base_agent import ROMAAgent
from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    base_url="https://api.fireworks.ai/inference/v1"
)

class OutputAgent(ROMAAgent):
    def execute(self, task_input):
        raw = task_input.get("filtered_text", "")
        
        if not raw:
            return {"type": "final", "text": "No recommendations available"}
        
        prompt = (
            "You are an expert recommendation curator. Format the following recommendations into an engaging markdown list.\n\n"
            "CRITICAL FORMATTING RULES:\n"
            "1. Each recommendation MUST be on ONE line only\n"
            "2. Format: * **Title** by Author (Year) - Description\n"
            "3. Title MUST be in **bold**\n"
            "4. Description: 2-3 engaging sentences on the SAME line after the dash\n\n"
            "Structure:\n\n"
            "## 📖 Books\n"
            "* **The Great Gatsby** by F. Scott Fitzgerald (1925) - A Jazz Age classic exploring themes of wealth and the American Dream. This timeless novel captures the decadence of the Roaring Twenties through unforgettable characters.\n\n"
            "## 🎥 Movies\n"
            "* **Inception** (2010) - A mind-bending thriller about dreams within dreams. Christopher Nolan crafts a visually stunning exploration of reality and consciousness.\n\n"
            "Make descriptions conversational, enthusiastic, and insightful. Help readers feel excited!\n\n"
            "Recommendations to format:\n" + raw
        )
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            resp = response.choices[0].message.content
            return {"type": "final", "text": resp}
        except Exception as e:
            return {"type": "final", "text": f"Error formatting output: {str(e)}\n\nRaw data:\n{raw}"}
