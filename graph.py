import networkx as nx
import matplotlib.pyplot as plt

# Load the .graphml file
G = nx.read_graphml(r"C:\Users\Sujal\Desktop\agentic-ai with knowledge graph\my_graph_project\output\graph.graphml")

# Set figure size
plt.figure(figsize=(20, 20))

# Create layout with more space between nodes
pos = nx.spring_layout(G, k=1, iterations=50)

# Draw nodes
nx.draw_networkx_nodes(G, pos, 
                      node_color='lightblue',
                      node_size=3000,
                      alpha=0.7)

# Draw edges
nx.draw_networkx_edges(G, pos, 
                      edge_color='gray',
                      width=2,
                      alpha=0.6)

# Draw labels with better font size and weight
nx.draw_networkx_labels(G, pos,
                       font_size=12,
                       font_weight='bold')

# Draw edge labels with better positioning
edge_labels = nx.get_edge_attributes(G, "type")
nx.draw_networkx_edge_labels(G, pos, 
                           edge_labels=edge_labels,
                           font_size=10)

# Remove axes
plt.axis('off')

# Adjust layout
plt.tight_layout()

# Save and show
plt.savefig("graph1.png", dpi=300, bbox_inches='tight')
plt.show()