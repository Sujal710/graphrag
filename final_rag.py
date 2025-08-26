from pymongo import MongoClient, UpdateOne
from neo4j import GraphDatabase
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.llm import LLMInterface, LLMResponse
from neo4j_graphrag.embeddings import OllamaEmbeddings
import ollama
from typing import List, Dict, Optional, Any
import json
from tqdm import tqdm
from dotenv import load_dotenv
from datetime import datetime
import os
from pathlib import Path

# Load environment variables
load_dotenv()

class OllamaLLM(LLMInterface):
    """Ollama LLM implementation for Neo4j GraphRAG."""
    
    def __init__(self, model_name: str = "mistral:7b-instruct", base_url: str = None):
        self.model_name = model_name
        self.base_url = base_url or "http://localhost:11434"
    
    def invoke(self, *args, **kwargs) -> LLMResponse:
        """Synchronous call to Ollama API."""
        try:
            client = ollama.Client(host=self.base_url)
            
            # Handle different calling patterns
            if len(args) >= 1:
                input_text = args[0]
            else:
                input_text = kwargs.get('input', '')
            
            # Extract system instruction from args or kwargs
            system_instruction = None
            if len(args) >= 2:
                system_instruction = args[1]
            elif 'system_instruction' in kwargs:
                system_instruction = kwargs['system_instruction']
            
            # Build messages array
            messages = []
            if system_instruction:
                messages.append({
                    'role': 'system',
                    'content': system_instruction
                })
            
            messages.append({
                'role': 'user',
                'content': input_text,
            })
            
            response = client.chat(
                model=self.model_name,
                messages=messages
            )
            return LLMResponse(content=response["message"]["content"])
        except Exception as e:
            print(f"Error calling Ollama: {e}")
            return LLMResponse(content="")
    
    async def ainvoke(self, *args, **kwargs) -> LLMResponse:
        """Asynchronous call to Ollama API."""
        return self.invoke(*args, **kwargs)

class MongoDBGraphStorage:
    """Handles MongoDB storage for graph data."""
    
    def __init__(self, mongo_uri: str, db_name: str = "graph_rag_db"):
        """Initialize MongoDB connection."""
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self._init_collections()
    
    def _init_collections(self):
        """Initialize MongoDB collections with indexes."""
        self.db.documents.create_index("doc_id", unique=True)
        self.db.nodes.create_index("node_id", unique=True)
        self.db.nodes.create_index("labels")
        self.db.relationships.create_index([("start_node", 1), ("end_node", 1)])
        self.db.relationships.create_index("type")
    
    def _serialize_neo4j_data(self, data):
        """Convert Neo4j data types to MongoDB-compatible formats."""
        if isinstance(data, dict):
            return {k: self._serialize_neo4j_data(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._serialize_neo4j_data(item) for item in data]
        elif hasattr(data, '__class__') and 'neo4j.time' in str(data.__class__):
            # Handle Neo4j DateTime objects
            if hasattr(data, 'isoformat'):
                return data.isoformat()
            else:
                return str(data)
        elif hasattr(data, '__class__') and 'neo4j' in str(data.__class__):
            # Handle other Neo4j types
            return str(data)
        else:
            return data
    
    def store_graph_data(self, neo4j_driver, batch_size: int = 1000):
        """Extract and store graph data from Neo4j to MongoDB."""
        with neo4j_driver.session() as session:
            # Export nodes
            nodes = session.run("""
                MATCH (n) 
                RETURN elementId(n) as node_id, 
                       labels(n) as labels, 
                       properties(n) as properties
            """)
            node_batch = []
            
            for node in tqdm(nodes, desc="Exporting nodes"):
                node_data = {
                    "node_id": node["node_id"],
                    "labels": node["labels"],
                    "properties": self._serialize_neo4j_data(dict(node["properties"]))
                }
                node_batch.append(node_data)
                
                if len(node_batch) >= batch_size:
                    self._upsert_nodes(node_batch)
                    node_batch = []
            
            if node_batch:
                self._upsert_nodes(node_batch)
            
            # Export relationships
            relationships = session.run("""
                MATCH (s)-[r]->(e)
                RETURN elementId(s) as start_node, 
                       elementId(e) as end_node, 
                       type(r) as type, 
                       properties(r) as properties
            """)
            
            rel_batch = []
            for rel in tqdm(relationships, desc="Exporting relationships"):
                rel_data = {
                    "start_node": rel["start_node"],
                    "end_node": rel["end_node"],
                    "type": rel["type"],
                    "properties": self._serialize_neo4j_data(dict(rel["properties"]))
                }
                rel_batch.append(rel_data)
                
                if len(rel_batch) >= batch_size:
                    self._upsert_relationships(rel_batch)
                    rel_batch = []
            
            if rel_batch:
                self._upsert_relationships(rel_batch)
    
    def _upsert_nodes(self, nodes: List[Dict]):
        """Upsert nodes into MongoDB."""
        if not nodes:
            return
            
        bulk_ops = [
            UpdateOne(
                {"node_id": node["node_id"]},
                {"$set": node},
                upsert=True
            )
            for node in nodes
        ]
        
        if bulk_ops:
            self.db.nodes.bulk_write(bulk_ops)
    
    def _upsert_relationships(self, relationships: List[Dict]):
        """Upsert relationships into MongoDB."""
        if not relationships:
            return
            
        bulk_ops = []
        for rel in relationships:
            rel_id = f"{rel['start_node']}_{rel['type']}_{rel['end_node']}"
            rel_data = rel.copy()
            rel_data["_id"] = rel_id
            
            bulk_ops.append(
                UpdateOne(
                    {"_id": rel_id},
                    {"$set": rel_data},
                    upsert=True
                )
            )
        
        if bulk_ops:
            self.db.relationships.bulk_write(bulk_ops)
    
    def close(self):
        """Close MongoDB connection."""
        self.client.close()

class Neo4jGraphRAGSystem:
    def __init__(self, 
                 ollama_model: str = "mistral:7b-instruct",
                 mongo_uri: str = None,
                 ollama_base_url: str = None):
        """Initialize the RAG system with Neo4j, MongoDB, and Ollama."""
        # Neo4j connection
        self.neo4j_uri = "neo4j://127.0.0.1:7687"
        self.neo4j_username = "neo4j"
        self.neo4j_password = "sujal710"
        
        self.driver = GraphDatabase.driver(
            self.neo4j_uri,
            auth=(self.neo4j_username, self.neo4j_password),
            connection_timeout=15,
            max_connection_lifetime=3600
        )
        
        # MongoDB storage
        self.mongo_storage = None
        if mongo_uri:
            self.mongo_storage = MongoDBGraphStorage(mongo_uri)
        
        # Initialize LLM
        self.ollama_model = ollama_model
        self.ollama_base_url = ollama_base_url or "http://localhost:11434"
        self.llm = OllamaLLM(model_name=ollama_model, base_url=ollama_base_url)
        
        # Initialize Embedder
        self.embedder = OllamaEmbeddings(model=ollama_model)
        
        # Create vector index in Neo4j if it doesn't exist
        self._create_vector_index()
        
        # Initialize Retriever
        self.retriever = VectorRetriever(
            driver=self.driver,
            index_name="chunk_embeddings",
            embedder=self.embedder
        )
        
        # Initialize RAG
        self.rag = GraphRAG(
            retriever=self.retriever,
            llm=self.llm
        )
    
    def _create_vector_index(self):
        """Create vector index in Neo4j for chunk embeddings."""
        with self.driver.session() as session:
            try:
                # Check if index exists
                result = session.run("SHOW INDEXES YIELD name WHERE name = 'chunk_embeddings'")
                if not result.single():
                    # Create vector index for chunk embeddings
                    session.run("""
                        CREATE VECTOR INDEX chunk_embeddings 
                        FOR (c:Chunk) ON (c.embedding)
                        OPTIONS {
                            indexConfig: {
                                `vector.dimensions`: 4096,
                                `vector.similarity_function`: 'cosine'
                            }
                        }
                    """)
                    print("Created vector index 'chunk_embeddings'")
            except Exception as e:
                print(f"Note: Vector index creation failed or already exists: {e}")
    
    def add_document(self, text: str, metadata: Optional[Dict] = None) -> str:
        """Add a document to the RAG system."""
        if metadata is None:
            metadata = {}
        
        # Generate a unique document ID
        doc_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        # Create document node in Neo4j
        with self.driver.session() as session:
            # Create document node
            session.run("""
                CREATE (d:Document {
                    id: $doc_id,
                    text: $text,
                    metadata: $metadata,
                    timestamp: datetime()
                })
            """, doc_id=doc_id, text=text, metadata=json.dumps(metadata))
            
            # Create text chunks for better retrieval
            chunk_size = 1000  # Adjust as needed
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
            
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{i}"
                
                # Generate embedding for the chunk
                embedding = self.embedder.embed_query(chunk)
                
                # Create chunk node with embedding
                session.run("""
                    CREATE (c:Chunk {
                        id: $chunk_id,
                        text: $chunk,
                        document_id: $doc_id,
                        chunk_index: $chunk_index,
                        embedding: $embedding
                    })
                """, chunk_id=chunk_id, chunk=chunk, doc_id=doc_id, 
                   chunk_index=i, embedding=embedding)
                
                # Create relationship between document and chunk
                session.run("""
                    MATCH (d:Document {id: $doc_id})
                    MATCH (c:Chunk {id: $chunk_id})
                    CREATE (d)-[:HAS_CHUNK]->(c)
                """, doc_id=doc_id, chunk_id=chunk_id)
        
        return doc_id

    def query(self, question: str, top_k: int = 3) -> Dict:
        """Query the RAG system."""
        try:
            response = self.rag.search(
                query_text=question,
                retriever_config={"top_k": top_k}
            )
            
            # Handle different response structures safely
            result = {
                "answer": getattr(response, 'answer', 'No answer available'),
                "context": []
            }
            
            # Try different possible attribute names for context
            context_data = None
            for attr_name in ['context', 'contexts', 'retrieved_documents', 'documents', 'nodes']:
                if hasattr(response, attr_name):
                    context_data = getattr(response, attr_name)
                    break
            
            if context_data:
                if isinstance(context_data, list):
                    result["context"] = [
                        {"content": str(item)} for item in context_data
                    ]
                else:
                    result["context"] = [{"content": str(context_data)}]
            
            # Add any other available attributes for debugging
            result["response_attributes"] = [attr for attr in dir(response) if not attr.startswith('_')]
            
            return result
            
        except Exception as e:
            print(f"Error during query: {e}")
            return {
                "answer": "An error occurred during the query.",
                "context": [],
                "error": str(e)
            }
    
    def export_to_mongodb(self):
        """Export the current graph to MongoDB."""
        if not self.mongo_storage:
            raise ValueError("MongoDB storage not initialized. Provide a MongoDB URI in the constructor.")
        
        print("Exporting graph data to MongoDB...")
        self.mongo_storage.store_graph_data(self.driver)
        print("Graph data exported to MongoDB successfully!")
    
    def close(self):
        """Close all connections."""
        self.driver.close()
        if self.mongo_storage:
            self.mongo_storage.close()
def add_documents_from_folder(rag_system: Neo4jGraphRAGSystem, folder_path: str, file_extension: str = ".md"):
    """
    Read all files with the given extension from a folder and add them to the RAG system.
    """
    folder = Path(folder_path)
    print(f"\n--- Debug Info ---")
    print(f"Looking for files in: {folder.absolute()}")
    print(f"Does folder exist? {folder.exists()}")
    
    if folder.exists():
        print(f"Is it a directory? {folder.is_dir()}")
        print("Files in directory:")
        for f in folder.iterdir():
            print(f"  - {f.name} (is file: {f.is_file()})")
    else:
        print(f"Error: Folder not found: {folder_path}")
        return []
    
    # Make sure the file extension starts with a dot
    if not file_extension.startswith('.'):
        file_extension = f".{file_extension}"
    
    # Find all files with the given extension (case-insensitive)
    file_paths = list(folder.rglob(f"*{file_extension}"))
    
    # If no files found, try case-insensitive search
    if not file_paths:
        file_paths = [f for f in folder.rglob('*') 
                     if f.is_file() and f.suffix.lower() == file_extension.lower()]
    
    print(f"\nFound {len(file_paths)} files with extension '{file_extension}':")
    for f in file_paths:
        print(f"  - {f.relative_to(folder)}")
    
    if not file_paths:
        print(f"No {file_extension} files found in {folder_path}")
        return []
    
    document_ids = []
    for file_path in file_paths:
        try:
            print(f"\nProcessing file: {file_path.name}")
            # Read file content
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            print(f"File size: {len(content)} characters")
            
            # Create metadata
            metadata = {
                "source": str(file_path.name),
                "file_path": str(file_path),
                "file_size": os.path.getsize(file_path),
                "file_type": file_extension.lstrip('.')
            }
            
            # Add document to RAG system
            doc_id = rag_system.add_document(content, metadata)
            document_ids.append(doc_id)
            print(f"Successfully added document: {file_path.name} (ID: {doc_id})")
            
        except Exception as e:
            print(f"Error processing {file_path.name}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    return document_ids

# Example usage
if __name__ == "__main__":
    # Initialize RAG system
    rag_system = Neo4jGraphRAGSystem(
        ollama_model="mistral:7b-instruct",
        mongo_uri="mongodb+srv://sujalthakkar56:sujal@cluster0.l1cdexi.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0",
        ollama_base_url="https://b509ddce8ab0.ngrok-free.app"
    )
    
    try:
        # Path to your folder containing files
        folder_path = r"C:\Users\Sujal\Desktop\big_tech_docs"  # Update this path
        # Add all .md5 files from the folder
        print(f"Processing files from: {folder_path}")
        document_ids = add_documents_from_folder(rag_system, folder_path, ".md")
        
        if document_ids:
            print(f"\nSuccessfully processed {len(document_ids)} files")
            
            # Example query
            print("\nQuerying the system about the documents...")
            results = rag_system.query("What information is in these documents?")
            print("\nQuery Results:")
            print(json.dumps(results, indent=2, default=str))
            
            # Export to MongoDB if configured
            if rag_system.mongo_storage:
                print("\nExporting to MongoDB...")
                rag_system.export_to_mongodb()
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        
    finally:
        print("\nClosing connections...")
        rag_system.close()
        print("Done.")