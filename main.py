from frames.frames_source import load_frames
from vlm.blip_vlm import VLMAnalyzer
from agent.context_manager import ContextManager
from agent.alert_agent import AlertAgent
from indexing.document_builder import build_documents
from indexing.faiss_index import build_faiss_index

# COMPONENTS
vlm = VLMAnalyzer()
memory = ContextManager()
alert_agent = AlertAgent()

records = []

#  PIPELINE
for frame in load_frames():
    caption = vlm.analyze(frame["image"])

    memory.update(
        caption=caption,
        time=frame["time"],
        location=frame["location"]
    )

    records.append({
        "caption": caption,
        "time": frame["time"],
        "location": frame["location"]
    })

    print(f"LOG: {caption} | {frame}")

#ALERT 
alert = alert_agent.evaluate(memory.get_context_text())

print("\n ALERT OUTPUT:")
print(alert)

#  INDEXING
chunks = build_documents(records)
vectorstore = build_faiss_index(chunks)

# USER QUERY

from agent.query_filter_agent import QueryFilterAgent

filter_agent = QueryFilterAgent()

query = "Blue truck events only"
results = vectorstore.similarity_search(query, k=10)

final_results = []

for r in results:
    if filter_agent.is_relevant(query, r.page_content):
        final_results.append(r)

for r in final_results:
    print(r.page_content, r.metadata)
