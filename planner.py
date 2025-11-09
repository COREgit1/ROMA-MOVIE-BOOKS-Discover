from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.getenv("FIREWORKS_API_KEY"),
    base_url="https://api.fireworks.ai/inference/v1"
)

class RecommendationPlanner:
    def plan(self, task_description):
        prompt = (
            "Decompose this user request into subtasks for a recommendation system. "
            "You MUST return all 4 agents in order: BookAgent, MovieAgent, FilterAgent, OutputAgent. "
            "Output JSON array like: [{\"agent\":\"BookAgent\",\"input\":{\"query\":\"...\"}}, "
            "{\"agent\":\"MovieAgent\",\"input\":{\"query\":\"...\"}}, "
            "{\"agent\":\"FilterAgent\",\"input\":{}}, "
            "{\"agent\":\"OutputAgent\",\"input\":{}}]\n\n"
            f"User request: {task_description}"
        )
        default_plan = [
            {"agent": "BookAgent", "input": {"query": task_description}},
            {"agent": "MovieAgent", "input": {"query": task_description}},
            {"agent": "FilterAgent", "input": {}},
            {"agent": "OutputAgent", "input": {}}
        ]
        
        try:
            response = client.chat.completions.create(
                model="accounts/fireworks/models/llama-v3p1-70b-instruct",
                messages=[{"role": "user", "content": prompt}]
            )
            content = response.choices[0].message.content
            if content:
                text = content.strip()
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, list) and len(parsed) >= 4:
                        agent_names = [step.get("agent") for step in parsed]
                        if "BookAgent" in agent_names or "MovieAgent" in agent_names:
                            if "FilterAgent" not in agent_names:
                                parsed.append({"agent": "FilterAgent", "input": {}})
                            if "OutputAgent" not in agent_names:
                                parsed.append({"agent": "OutputAgent", "input": {}})
                            return parsed
                except Exception:
                    pass
        except Exception:
            pass
        return default_plan
