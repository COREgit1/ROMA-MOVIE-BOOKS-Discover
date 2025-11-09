import os
import json
from dotenv import load_dotenv
from roma_runner import ROMAOrchestrator

load_dotenv()

def run_cli():
    orchestrator = ROMAOrchestrator()
    print("Book & Movie Recommendation Bot (ROMA + Dobby)")
    q = input("Enter your topic or request: ").strip()
    if not q:
        q = "space exploration"
    result = orchestrator.run(q)
    if isinstance(result, dict):
        print(result.get("text") or result.get("final") or json.dumps(result, indent=2))
    else:
        print(result)

if __name__ == "__main__":
    run_cli()
