import networkx as nx
import matplotlib.pyplot as plt
from pymongo import MongoClient
from tqdm import tqdm
from plotly.offline import plot
import plotly.graph_objects as go

class KnowledgeGraphVisualizer:
    def __init__(self, mongo_uri: str):
        """Initialize with MongoDB connection"""
        self.mongo_client = MongoClient(mongo_uri)
        self.db = self.mongo_client["agentic-ai"]
        self.graph = nx.DiGraph()
        
    def build_graph(self):
        """Build graph from MongoDB data"""
        # Add nodes (entities)
        entities = list(self.db.kg_entities.find())
        for entity in tqdm(entities, desc="Adding entities"):
            self.graph.add_node(
                str(entity['_id']),
                name=entity.get('name', ''),
                type=entity.get('type', 'UNKNOWN'),
                mentions=entity.get('mentions', 1)
            )
        
        # Add edges (relationships)
        relationships = list(self.db.kg_relationships.find())
        for rel in tqdm(relationships, desc="Adding relationships"):
            self.graph.add_edge(
                str(rel.get('source', '')),
                str(rel.get('target', '')),
                type=rel.get('type', 'RELATED_TO'),
                strength=rel.get('strength', 1),
                evidence=rel.get('evidence', [''])[0] if rel.get('evidence') else ''
            )
    
    def draw_with_matplotlib(self, output_file="knowledge_graph.png"):
        """Draw graph using Matplotlib"""
        plt.figure(figsize=(20, 15))
        pos = nx.spring_layout(self.graph, k=0.5, iterations=50)
        
        # Draw nodes
        nx.draw_networkx_nodes(self.graph, pos, node_size=100, node_color='skyblue')
        
        # Draw edges
        nx.draw_networkx_edges(self.graph, pos, edge_color='gray', arrows=True, arrowsize=10)
        
        # Draw labels
        node_labels = {n: f"{data.get('name', n)}\n({data.get('type', '?')})" 
                      for n, data in self.graph.nodes(data=True)}
        nx.draw_networkx_labels(self.graph, pos, labels=node_labels, font_size=8)
        
        # Draw edge labels
        edge_labels = {(u, v): d.get('type', '') 
                      for u, v, d in self.graph.edges(data=True)}
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=6)
        
        plt.title("Knowledge Graph")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ Graph saved as {output_file}")
        plt.close()
    
    def draw_interactive(self, output_file="knowledge_graph.html"):
        """Create interactive visualization using Plotly"""
        pos = nx.spring_layout(self.graph, dim=2)
        
        # Create edge traces
        edge_x = []
        edge_y = []
        for edge in self.graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines')
        
        # Create node traces
        node_x = []
        node_y = []
        node_text = []
        for node in self.graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_data = self.graph.nodes[node]
            node_text.append(
                f"Name: {node_data.get('name', 'N/A')}<br>" +
                f"Type: {node_data.get('type', 'N/A')}<br>" +
                f"Mentions: {node_data.get('mentions', 0)}"
            )
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=[self.graph.nodes[n].get('name', '') for n in self.graph.nodes()],
            textposition="bottom center",
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                showscale=True,
                colorscale='YlGnBu',
                size=10,
                color=[],
                line_width=2))
        
        # Create figure
        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title=dict(
                    text='Knowledge Graph',
                    font=dict(size=16)
                ),
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
            )
        )
        
        # Save to HTML
        plot(fig, filename=output_file)
        print(f"✅ Interactive graph saved as {output_file}")
    
    def close(self):
        """Close database connections"""
        self.mongo_client.close()
        print("🔌 MongoDB connection closed.")

if __name__ == "__main__":
    try:
        # Initialize visualizer
        print("🚀 Initializing Knowledge Graph Visualizer...")
        visualizer = KnowledgeGraphVisualizer(
            mongo_uri="mongodb+srv://sujalthakkar56:sujal@cluster0.l1cdexi.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
        )
        
        # Build and visualize graph
        print("🔄 Building knowledge graph...")
        visualizer.build_graph()
        
        # Save visualizations
        print("🎨 Creating visualizations...")
        visualizer.draw_with_matplotlib()
        visualizer.draw_interactive()
        
        print("\n✅ All done!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    finally:
        if 'visualizer' in locals():
            visualizer.close()