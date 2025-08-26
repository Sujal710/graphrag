from pymongo import MongoClient
from pprint import pprint

# Connect to MongoDB
client = MongoClient("mongodb+srv://sujalthakkar56:sujal@cluster0.l1cdexi.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
db = client["agentic-ai"]
collection = db["rag1"]

# Get one document to understand the structure
sample_doc = collection.find_one()
print("\nSample Document Structure:")
print(sample_doc)

# Get document count
doc_count = collection.count_documents({})
print(f"\nTotal documents in collection: {doc_count}")

# Check if we have embeddings
has_embeddings = "embedding" in sample_doc
print(f"\nDocument has embeddings: {has_embeddings}")
if has_embeddings:
    print(f"Embedding vector length: {len(sample_doc['embedding'])}")

# Check for other important fields
print("\nAvailable fields in documents:")
if sample_doc:
    for key in sample_doc.keys():
        print(f"- {key}: {type(sample_doc[key]).__name__}")

print("\nKnowledge Graph Schema Design:")
print("""
Proposed Knowledge Graph Structure:

1. Node Types:
   - Document: Represents each source document
     Properties: doc_id, title, source_file, processed_at
   
   - Chunk: Text chunks from documents
     Properties: chunk_id, text, chunk_index, embedding
   
   - Entity: Extracted entities (people, organizations, locations, etc.)
     Properties: entity_id, name, type, description

2. Relationship Types:
   - HAS_CHUNK: (Document)-[HAS_CHUNK]->(Chunk)
   - CONTAINS_ENTITY: (Chunk)-[CONTAINS_ENTITY]->(Entity)
   - RELATED_TO: (Entity)-[RELATED_TO]->(Entity)
     Properties: relation_type, confidence

3. Implementation Options:
   a. Use MongoDB's graph lookup (using $graphLookup)
   b. Use Neo4j for native graph operations
   c. Store graph structure in MongoDB using adjacency lists
""")
