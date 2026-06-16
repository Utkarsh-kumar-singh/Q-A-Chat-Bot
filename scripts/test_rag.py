import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from app.rag import ask_question

result = ask_question(
    "How do I reverse a Python list?"
)

print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print("-", source)