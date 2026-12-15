
def get_shared_neighbors(working_graph, walk):
    if walk is None:
        return set()
    
    trans = set()
    nodes_to_remove = set()
    for ss, dd in zip(walk[:-1], walk[1:]):
        t1 = set(working_graph.successors(ss)) & set(working_graph.predecessors(dd))
        t2 = {t^1 for t in t1}
        trans = trans | t1 | t2
    nodes_to_remove.update(trans)
    nodes_to_remove.update(set(walk))
    nodes_to_remove.update({node ^ 1 for node in walk})

    return nodes_to_remove

def get_1_hop_neighbors(working_graph, walk):
    nodes_to_remove = set()
    
    for node in walk:
        nodes_to_remove.update(working_graph.successors(node))
        nodes_to_remove.update(working_graph.predecessors(node))
    
    nodes_to_remove.update(set(walk))
    nodes_to_remove.update({node ^ 1 for node in nodes_to_remove})
    
    return nodes_to_remove

def get_2_hop_neighbors(working_graph, walk):
    nodes_to_remove = set()
    
    one_hop_nodes = set()
    
    for node in walk:
        one_hop_nodes.update(working_graph.successors(node))
        one_hop_nodes.update(working_graph.predecessors(node))
    
    one_hop_nodes.update(set(walk))
    
    for node in one_hop_nodes:
        nodes_to_remove.update(working_graph.successors(node))
        nodes_to_remove.update(working_graph.predecessors(node))
    
    nodes_to_remove.update(one_hop_nodes)
    
    nodes_to_remove.update({node ^ 1 for node in nodes_to_remove})
    
    return nodes_to_remove