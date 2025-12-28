from transformers import pipeline

class QueryFilterAgent:
    def __init__(self):
        self.llm = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=150
        )

    def is_relevant(self, query, event_text):
        prompt = f"""
User query:
{query}

Event:
{event_text}

Question:
Does this event satisfy the query?
Answer only YES or NO.
"""
        result = self.llm(prompt)[0]["generated_text"].strip()
        return result.upper().startswith("YES")
