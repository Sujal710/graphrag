from graphrag.llm import OllamaLLM
from graphrag.vector_store import MongoDBVectorStore
from graphrag.retriever import Retriever
from pymongo import MongoClient, UpdateOne
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import time
import os

class KnowledgeGraph:
    def __init__(self, mongo_uri: str, ollama_host: str):
        """Initialize the KnowledgeGraph with MongoDB and GraphRAG."""
        try:
            # Initialize MongoDB client
            self.client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=30000,
                socketTimeoutMS=30000
            )
            
            # Test the connection
            self.client.admin.command('ping')
            self.db = self.client["agentic-ai"]
            
            # Initialize GraphRAG components
            self.llm = OllamaLLM(
                model_name="mistral:7b-instruct",
                base_url=ollama_host
            )
            
            # Initialize vector store
            self.vector_store = MongoDBVectorStore(
                mongo_client=self.client,
                db_name="agentic-ai",
                collection_name="embeddings"
            )
            
            # Initialize retriever
            self.retriever = Retriever(
                llm=self.llm,
                vector_store=self.vector_store
            )
            
            self.setup_collections()
            print("✅ Successfully initialized KnowledgeGraph with GraphRAG")
            
        except Exception as e:
            print(f"❌ Error initializing KnowledgeGraph: {str(e)}")
            raise

    def setup_collections(self):
        """Initialize collections with proper indexes."""
        try:
            self.documents = self.db.rag1
            self.entities = self.db.kg_entities
            self.relationships = self.db.kg_relationships
            
            # Create indexes
            self.entities.create_index([("name", 1), ("type", 1)], background=True)
            self.relationships.create_index([("source", 1), ("target", 1)], background=True)
            self.relationships.create_index("type", background=True)
            
        except Exception as e:
            print(f"❌ Error setting up collections: {str(e)}")
            raise

    def extract_knowledge(self, text: str) -> dict:
        """Extract entities and relationships using GraphRAG."""
        try:
            # Use the retriever to get relevant context
            context = self.retriever.retrieve(text, top_k=3)
            
            # Extract entities and relationships using the LLM
            prompt = f"""Extract entities and relationships from the following text:
            
            {text}
            
            Return the results in this JSON format:
            {{
                "entities": [
                    {{"name": "entity1", "type": "PERSON|ORG|LOCATION|etc"}},
                    ...
                ],
                "relationships": [
                    {{
                        "source": "entity1",
                        "target": "entity2",
                        "type": "relationship_type",
                        "evidence": "sentence showing the relationship"
                    }}
                ]
            }}"""
            
            response = self.llm.generate(prompt)
            
            # Parse the response
            try:
                return eval(response)  # Be careful with eval in production
            except:
                print("⚠️ Failed to parse LLM response")
                return {"entities": [], "relationships": []}
                
        except Exception as e:
            print(f"⚠️ Error in knowledge extraction: {str(e)}")
            return {"entities": [], "relationships": []}

    def process_documents(self, limit: Optional[int] = None, batch_size: int = 5):
        """Process documents and build knowledge graph."""
        try:
            total_docs = self.documents.count_documents({} if limit is None else {})
            if limit:
                total_docs = min(total_docs, limit)
                
            print(f"📊 Found {total_docs} documents to process")
            
            processed = 0
            while processed < total_docs:
                batch_limit = min(batch_size, total_docs - processed)
                try:
                    batch = list(self.documents.find({}).skip(processed).limit(batch_limit))
                    if not batch:
                        break
                        
                    for doc in tqdm(batch, desc=f"Processing batch {processed//batch_size + 1}"):
                        try:
                            text = doc.get('text', '')
                            if not text.strip():
                                continue
                                
                            knowledge = self.extract_knowledge(text)
                            
                            # Process entities
                            entity_ops = []
                            for entity in knowledge.get('entities', []):
                                entity_ops.append(UpdateOne(
                                    {"name": entity['name'], "type": entity['type']},
                                    {"$inc": {"mentions": 1}},
                                    upsert=True
                                ))
                            
                            # Process relationships
                            rel_ops = []
                            for rel in knowledge.get('relationships', []):
                                if not all(k in rel for k in ['source', 'target']):
                                    continue
                                rel_ops.append(UpdateOne(
                                    {
                                        "source": rel['source'],
                                        "target": rel['target'],
                                        "type": rel.get('type', 'RELATED_TO')
                                    },
                                    {
                                        "$addToSet": {"evidence": {"$each": [e for e in rel.get('evidence', []) if e]}},
                                        "$inc": {"strength": 1}
                                    },
                                    upsert=True
                                ))
                            
                            # Bulk write operations
                            if entity_ops:
                                self.entities.bulk_write(entity_ops, ordered=False)
                            if rel_ops:
                                self.relationships.bulk_write(rel_ops, ordered=False)
                                
                        except Exception as e:
                            print(f"⚠️ Error processing document {doc.get('_id')}: {str(e)}")
                            continue
                            
                        processed += 1
                        
                except Exception as e:
                    print(f"⚠️ Error in batch processing: {str(e)}")
                    time.sleep(1)
                    
        except Exception as e:
            print(f"❌ Fatal error in process_documents: {str(e)}")
            raise

# Usage
if __name__ == "__main__":
    try:
        print("🚀 Initializing KnowledgeGraph...")
        kg = KnowledgeGraph(
            mongo_uri="mongodb+srv://sujalthakkar56:sujal@cluster0.l1cdexi.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0",
            ollama_host="https://a8975b779a2e.ngrok-free.app"
        )
        
        print("\n🔄 Processing documents...")
        kg.process_documents(limit=5, batch_size=1)  # Start with a small batch
        
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
    finally:
        print("\n🏁 Processing complete!")