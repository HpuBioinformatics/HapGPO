import networkx as nx
import GMP_Graph_Pruning
import GMP_Path_Search
import GMP_Visited_Mask


def _mark_visited_safe(g, walk, strategy):
    """Mark walk nodes (and their reverse complements) as visited safely for small components."""
    if strategy == "full_component":
        return set(g.nodes())
    try:
        if strategy == "shared_neighbors":
            vis = set(GMP_Visited_Mask.get_shared_neighbors(g, walk))
        elif strategy == "2-hop":
            vis = set(GMP_Visited_Mask.get_2_hop_neighbors(g, walk))
        elif strategy == "1-hop":
            vis = set(GMP_Visited_Mask.get_1_hop_neighbors(g, walk))
        else:
            vis = set(walk)
    except Exception:
        vis = set(walk)
    vis.update(walk)
    for n in walk:
        rc = n ^ 1
        if rc in g:
            vis.add(rc)
    return vis


def _find_paths_small_component(nx_graph, hap, config, graphic_preds=None):
    """Extract paths or long single-unitig contigs from small but long components."""
    working_graph = nx_graph.copy()
    min_len = float(config["min_walk_length"])
    strategy = config.get("mark_as_visited", "2-hop")
    walks = []

    while working_graph.number_of_nodes() > 0:
        if hap in ("m", "p"):
            elig_edges = [
                (u, v) for u, v in working_graph.edges()
                if working_graph.nodes[u].get(f"yak_{hap}", 0) != -1
                and working_graph.nodes[v].get(f"yak_{hap}", 0) != -1
            ]
        else:
            elig_edges = list(working_graph.edges())

        walk, walk_length = None, 0.0
        if elig_edges:
            walk, walk_length = GMP_Path_Search.get_walk(
                working_graph, hap, config, walk_mode="beamsearch", graphic_preds=graphic_preds
            )

        if walk is not None and len(walk) > 0 and walk_length >= min_len:
            walks.append(walk)
            if strategy == "full_component":
                return walks
            working_graph.remove_nodes_from(_mark_visited_safe(working_graph, walk, strategy))
            continue

        elig_nodes = [
            (float(working_graph.nodes[u].get("read_length", 0)), u)
            for u in working_graph.nodes()
            if (hap not in ("m", "p") or working_graph.nodes[u].get(f"yak_{hap}", 0) != -1)
        ]
        elig_nodes = [(L, u) for L, u in elig_nodes if L >= min_len]
        if not elig_nodes:
            break
        elig_nodes.sort(reverse=True)
        _, best_u = elig_nodes[0]
        walk = [best_u]
        walks.append(walk)
        if strategy == "full_component":
            return walks
        working_graph.remove_nodes_from(_mark_visited_safe(working_graph, walk, strategy))

    return walks


def find_paths(nx_graph, hap, config, symmetry=True, graphic_preds=None):
    if nx_graph.number_of_nodes() < config['min_component_size']:
        return _find_paths_small_component(nx_graph, hap, config, graphic_preds=graphic_preds)

    working_graph = nx_graph.copy()
    walks = []
    while working_graph.number_of_nodes() > config['min_path_length']:

        walk, walk_length = GMP_Path_Search.get_walk(
            working_graph, hap, config, walk_mode="beamsearch", graphic_preds=graphic_preds
        )
        min_length_threshold = config['min_walk_length']

        if walk_length < min_length_threshold:
            print(f"Path not added: length {walk_length:,} is less than {min_length_threshold:,.0f}")
            return walks

        if walk is None or len(walk) == 0:
            continue

        walks.append(walk)
        mark_as_visited_strategy = config['mark_as_visited']
        if mark_as_visited_strategy == 'shared_neighbors':
            visited_nodes = GMP_Visited_Mask.get_shared_neighbors(working_graph, walk)
        elif mark_as_visited_strategy == '1-hop':
            visited_nodes = GMP_Visited_Mask.get_1_hop_neighbors(working_graph, walk)
        elif mark_as_visited_strategy == '2-hop':
            visited_nodes = GMP_Visited_Mask.get_2_hop_neighbors(working_graph, walk)
        elif mark_as_visited_strategy == 'full_component':
            return walks
        else:
            raise ValueError(f"Invalid mark as visited strategy: {mark_as_visited_strategy}")
        working_graph.remove_nodes_from(visited_nodes)
    return walks


def find_components(nx_graph, min_component_size=1, min_component_bp=None):
    if min_component_bp is not None:
        print(f"Analyzing graph components (nodes >= {min_component_size} OR bp >= {min_component_bp:,})...")
    else:
        print("Analyzing graph components...")

    components = list(nx.weakly_connected_components(nx_graph))
    original_component_count = len(components)
    print(f"   - Total components: {original_component_count:,}")

    kept = []
    rescued = 0
    for comp in components:
        if len(comp) >= min_component_size:
            kept.append(comp)
        elif min_component_bp is not None:
            bp = sum(float(nx_graph.nodes[u].get("read_length", 0)) for u in comp)
            if bp >= min_component_bp:
                kept.append(comp)
                rescued += 1

    components = kept
    if len(components) != original_component_count:
        removed_count = original_component_count - len(components)
        print(f"   - Removed {removed_count:,} small components")
        if rescued > 0:
            print(f"   - Rescued {rescued:,} small components with total length >= {min_component_bp:,} bp")
        print(f"   - Remaining components: {len(components):,}")

    sizes = [len(comp) for comp in components]
    if sizes:
        print("   - Component size stats:")
        print(f"     * Minimum: {min(sizes):,} nodes")
        print(f"     * Maximum: {max(sizes):,} nodes")
        print(f"     * Average: {sum(sizes)/len(sizes):,.1f} nodes")

    complement_components = []
    unique_components = []
    seen_sizes = {}
    for comp in components:
        comp_size = len(comp)
        comp_set = set(comp)

        if comp_size in seen_sizes:
            is_complement = False
            comp_complements = {node ^ 1 for node in comp_set}
            for prev_comp in seen_sizes[comp_size]:
                if comp_complements == prev_comp:
                    complement_components.append((prev_comp, comp_set))
                    is_complement = True
                    break
            if not is_complement:
                unique_components.append(comp_set)
                seen_sizes[comp_size].append(comp_set)
        else:
            unique_components.append(comp_set)
            seen_sizes[comp_size] = [comp_set]

    components = [set(comp) for comp in unique_components]
    print("\nPartition Statistics:")
    print(f"Final components: {len(components)} (removed {len(complement_components)} complement pairs)")
    print("Component sizes:")
    for i, comp in enumerate(components):
        print(f"  Component {i+1}: {len(comp)} nodes")
    print()

    return components


def get_walks(nx_graph, config, diploid=False, symmetry=True, graphic_scores=False):
    """
    Run path decoding on the scored NetworkX assembly graph.

    Args:
        nx_graph: NetworkX graph with edge scores
        config: Decoding strategy configuration dictionary
        diploid: Whether to decode maternal and paternal haplotypes separately
    """
    print("Node attributes:")
    if nx_graph.number_of_nodes() > 0:
        sample_node = next(iter(nx_graph.nodes()))
        for attr in nx_graph.nodes[sample_node].keys():
            print(f"  - {attr}")
    else:
        print("  - No nodes in graph")

    print("\nEdge attributes:")
    if nx_graph.number_of_edges() > 0:
        sample_edge = next(iter(nx_graph.edges()))
        for attr in nx_graph.edges[sample_edge].keys():
            print(f"  - {attr}")
    else:
        print("  - No edges in graph")

    print(f"Starting inference with {nx_graph.number_of_nodes()} nodes and {nx_graph.number_of_edges()} edges")

    initial_edges = nx_graph.number_of_edges()

    nx_graph = GMP_Graph_Pruning.reduction(
        nx_graph, config, diploid, symmetry, score_attr='to_cut', threshold=config['c_t']
    )
    nx_graph = GMP_Graph_Pruning.reduction(
        nx_graph, config, diploid, symmetry, score_attr='score', threshold=config['c_b']
    )

    after_reduction = nx_graph.number_of_edges()
    print(f"Removed {initial_edges - after_reduction} edges during reduction ({initial_edges} -> {after_reduction})")

    min_component_bp = int(config.get('min_walk_length', 100000))
    components = find_components(
        nx_graph,
        min_component_size=config['min_component_size'],
        min_component_bp=min_component_bp,
    )

    if diploid:
        mat_walks = []
        pat_walks = []
    else:
        walks = []

    total_components = len(components)
    print(f"\nProcessing {total_components} components:")
    print("----------------------------------------")

    for components_processed, component in enumerate(components, start=1):
        print(f"\nComponent {components_processed}/{total_components} ({len(component)} nodes)")
        subG = nx.DiGraph(nx_graph.subgraph(component).copy())

        if graphic_scores:
            graphic_preds = nx.get_node_attributes(subG, 'graphic_score')
            graphic_preds_flipped = {k: -v for k, v in graphic_preds.items()}
        else:
            graphic_preds = None
            graphic_preds_flipped = None

        if diploid:
            print("\n----------------------------------------")
            print("Finding paths for paternal haplotype")
            comp_paths_p = find_paths(subG, hap='p', config=config, symmetry=symmetry, graphic_preds=graphic_preds)
            print("\n----------------------------------------")
            print("Finding paths for maternal haplotype")
            comp_paths_m = find_paths(subG, hap='m', config=config, symmetry=symmetry, graphic_preds=graphic_preds_flipped)
            mat_walks.extend(comp_paths_m)
            pat_walks.extend(comp_paths_p)
        else:
            comp_paths = find_paths(subG, hap=None, config=config, symmetry=symmetry)
            walks.extend(comp_paths)

    if diploid:
        return (mat_walks, pat_walks)
    return walks
