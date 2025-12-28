from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def build_documents(records):
    docs = []

    for r in records:
        docs.append(
            Document(
                page_content=r["caption"],
                metadata={
                    "time": r["time"],
                    "location": r["location"]
                }
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    all_chunks = []
    for doc in docs:
        chunks = splitter.create_documents(
            texts=[doc.page_content],
            metadatas=[doc.metadata]
        )
        all_chunks.extend(chunks)

    return all_chunks
