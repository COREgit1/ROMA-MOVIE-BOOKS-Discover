from agents.book_agent import BookAgent
from agents.movie_agent import MovieAgent
from agents.filter_agent import FilterAgent
from agents.output_agent import OutputAgent
from planner import RecommendationPlanner
import json

class ROMAOrchestrator:
    def __init__(self):
        self.book_agent = BookAgent(top_n=10)
        self.movie_agent = MovieAgent(top_n=10)
        self.filter_agent = FilterAgent()
        self.output_agent = OutputAgent()
        self.planner = RecommendationPlanner()

    def run(self, user_query: str):
        plan = self.planner.plan(user_query)
        intermediate_text = ""
        error_messages = []
        results = {}
        for step in plan:
            agent_name = step.get("agent")
            inp = step.get("input", {})
            if agent_name == "BookAgent":
                out = self.book_agent.execute(inp)
                results['books'] = out
                if out.get("error"):
                    error_messages.append(f"📚 Books: {out.get('error')}")
                intermediate_text += "BOOKS_RAW:\n" + out.get("raw","") + "\n\n"
            elif agent_name == "MovieAgent":
                out = self.movie_agent.execute(inp)
                results['movies'] = out
                if out.get("error"):
                    error_messages.append(f"🎬 Movies: {out.get('error')}")
                intermediate_text += "MOVIES_RAW:\n" + out.get("raw","") + "\n\n"
            elif agent_name == "FilterAgent":
                out = self.filter_agent.execute({"items_text": intermediate_text})
                results['filtered'] = out
                if out.get("error"):
                    error_messages.append(f"🔍 Filter: {out.get('error')}")
            elif agent_name == "OutputAgent":
                filtered_text = results.get('filtered', {}).get('raw', intermediate_text)
                out = self.output_agent.execute({"filtered_text": filtered_text})
                results['final'] = out
                if out.get("error"):
                    error_messages.append(f"📝 Output: {out.get('error')}")
        
        final_result = results.get('final', {'text': 'Sorry, could not produce recommendations.'})
        if error_messages:
            error_summary = "\n\n⚠️  Issues Found:\n" + "\n".join(error_messages)
            final_result['text'] = final_result.get('text', '') + error_summary
        
        return final_result
