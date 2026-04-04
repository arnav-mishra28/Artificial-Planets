import matplotlib.pyplot as plt
import networkx as nx

def plot_internal_structure(body_type="planet"):
    G = nx.Graph()
    
    if body_type == "planet":
        nodes = ["Core", "Outer Core", "Mantle", "Crust", "Atmosphere"]
        edges = [("Core", "Outer Core"), ("Outer Core", "Mantle"), ("Mantle", "Crust"), ("Crust", "Atmosphere")]
    else: # Star
        nodes = ["Core", "Radiative Zone", "Convective Zone", "Photosphere", "Corona"]
        edges = [("Core", "Radiative Zone"), ("Radiative Zone", "Convective Zone"), ("Convective Zone", "Photosphere"), ("Photosphere", "Corona")]

    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    
    pos = nx.spring_layout(G)
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=3000, font_size=12, font_weight='bold')
    plt.title(f"Internal Structural Mapping of {body_type.capitalize()}")
    plt.show()