import re
from pymongo import MongoClient, WriteConcern
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import ollama

# -------------------------------
# Configuration
# -------------------------------
MONGODB_URI = "mongodb+srv://hardikdhameligenerate:4M4TSmwWQD9TtJ92@hospitalaiassistant.ymlflcl.mongodb.net/"
DB_NAME = "Hospital_AI_Assistant"
COLLECTION_NAME = "home_remedies"
OLLAMA_MODEL = "llama3.1"
OLLAMA_HOST = "https://f3a722e26db6.ngrok-free.app"
TEXT_FILE = r"C:\Users\Sujal\Desktop\HOSPITAL_AI_NURSE_FINAL_CODE\remedies.txt"

client = MongoClient(MONGODB_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME].with_options(write_concern=WriteConcern(w="majority"))
embedder = SentenceTransformer("all-MiniLM-L6-v2")
ollama_client = ollama.Client(host=OLLAMA_HOST)

# -------------------------------
# Parse Remedies File
# -------------------------------
def parse_remedies(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    entries = []
    pattern = re.compile(
        r"(\d+)\.\s*(.*?)\n\nWhy:\s*(.*?)\n\nRemedies:\n((?:- .*?\n)+)\nPrecautions:\s*(.*?)(?=\n\d+\.|\Z)",
        re.DOTALL
    )
    for match in pattern.finditer(text):
        category = match.group(2).strip()
        why = match.group(3).strip()
        remedies_text = match.group(4).strip()
        remedies_list = [r.strip("- ").strip() for r in remedies_text.split("\n") if r.strip()]
        precautions = match.group(5).strip()
        entries.append({
            "category": category,
            "why": why,
            "remedies": remedies_list,
            "precautions": precautions
        })
    return entries

# -------------------------------
# Insert Documents With Embeddings
# -------------------------------
def insert_documents(entries: List[Dict[str, Any]]):
    collection.delete_many({})
    print("🧹 Cleared existing documents")

    for entry in entries:
        embedding = embedder.encode(
            entry["category"] + " " + entry["why"] + " " + " ".join(entry["remedies"]) + " " + entry["precautions"]
        ).tolist()
        entry["embedding"] = embedding
        collection.insert_one(entry)
        print(f"✅ Stored: {entry['category']}")

# -------------------------------
# Vector Search
# -------------------------------
def get_relevant_entries(query: str, top_k: int = 3):
    query_embedding = embedder.encode(query).tolist()
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",  # Your Atlas Vector Index Name
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": 100,
                "limit": top_k
            }
        },
        {
            "$project": {
                "category": 1,
                "why": 1,
                "remedies": 1,
                "precautions": 1,
                "score": {"$meta": "vectorSearchScore"},
                "_id": 0
            }
        }
    ]
    return list(collection.aggregate(pipeline))

# -------------------------------
# Generate Answer
# -------------------------------
def generate_answer(query: str, context: str) -> str:
    prompt = f"""Answer the question based on the following context.
If you don't know the answer, say "I don't know".

Context: {context}

Question: {query}
Answer:"""
    try:
        response = ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        return response['message']['content']
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":
    entries = parse_remedies(TEXT_FILE)
    insert_documents(entries)

    print("\n🤖 RAG System Ready! Enter 'exit' to quit.")
    while True:
        query = input("\nYour question: ").strip()
        if query.lower() in ['exit', 'quit', 'q']:
            break

        relevant_entries = get_relevant_entries(query)
        if not relevant_entries:
            print("No relevant information found.")
            continue

        context = "\n\n".join(
            [f"{e['category']}: {', '.join(e['remedies'])}" for e in relevant_entries]
        )
        answer = generate_answer(query, context)
        print("\nAnswer:", answer)
