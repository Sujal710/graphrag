from graphrag.neo4j_graphrag import Neo4jGraphRAG
from sentence_transformers import SentenceTransformer

# Initialize your local SentenceTransformer embedder
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts):
    return embedder.encode(texts, convert_to_numpy=True).tolist()

# Initialize the GraphRAG pipeline
graphrag = Neo4jGraphRAG(
    root=r"C:\Users\Sujal\Desktop\big_tech_docs",  # Folder containing your documents
    neo4j_uri="neo4j://127.0.0.1:7687",
    neo4j_user="neo4j",
    neo4j_password="sujal710"
)

# Override the embeddings function
graphrag.embeddings.embed_documents = embed_texts

# Index your documents
print("Indexing documents...")
graphrag.index()

# Query the system
print("\nRunning queries...")
local_answer = graphrag.query("Your question here", method="local")
print("Local search answer:", local_answer)

global_answer = graphrag.query("Your question here", method="global")
print("Global search answer:", global_answer)