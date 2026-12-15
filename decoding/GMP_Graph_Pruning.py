import numpy as np
import networkx as nx


def cut_with_threshold(nx_graph, score_attr='score', prob_threshold=0.9, higher_means_correct=True):
    """
    Create a new graph containing only edges with scores above/below the given threshold.

    Args:
        nx_graph: Input NetworkX graph
        score_attr: Edge attribute containing the score
        prob_threshold: Threshold value to keep an edge
        higher_means_correct: If True, keep edges with scores >= threshold.
                              If False, keep edges with scores <= threshold.

    Returns:
        NetworkX graph with filtered edges
    """
    filtered_graph = nx.DiGraph()
    filtered_graph.add_nodes_from(nx_graph.nodes(data=True))

    for u, v, data in nx_graph.edges(data=True):
        if higher_means_correct:
            if data[score_attr] >= prob_threshold:
                filtered_graph.add_edge(u, v, **data)
        else:
            if data[score_attr] <= prob_threshold:
                filtered_graph.add_edge(u, v, **data)

    return filtered_graph


def reduction(nx_graph, config, diploid, symmetry=True, reduce_complements=True,
              score_attr=None, threshold=None, higher_means_correct=False):
    if score_attr is None:
        score_attr = config['reduction_score']
    if threshold is None:
        threshold = config['cut_higher_than']

    print(f"Before, graph: {nx_graph.number_of_nodes():,} nodes, {nx_graph.number_of_edges():,} edges")

    edges_before = nx_graph.number_of_edges()

    vals = np.array([d[score_attr] for _, _, d in nx_graph.edges(data=True)], dtype=np.float32)
    if vals.size > 0:
        qs = np.quantile(vals, [0.5, 0.9, 0.95, 0.99, 0.999])
        if higher_means_correct:
            cut_ratio = float((vals < threshold).mean()) * 100.0
        else:
            cut_ratio = float((vals > threshold).mean()) * 100.0
        print(
            f"[{score_attr}] quantiles (50/90/95/99/99.9%/max): "
            f"{qs[0]:.4f} / {qs[1]:.4f} / {qs[2]:.4f} / {qs[3]:.4f} / {qs[4]:.4f} / {vals.max():.4f} "
            f"| thr={threshold} (pre-sym cut={cut_ratio:.2f}%)"
        )

    nx_graph = cut_with_threshold(
        nx_graph,
        prob_threshold=threshold,
        score_attr=score_attr,
        higher_means_correct=higher_means_correct,
    )

    if symmetry:
        edges_after_reduction = nx_graph.number_of_edges()
        edges_removed = edges_before - edges_after_reduction

        edges_after = set(nx_graph.edges())
        edges_without_complement = [
            (src, dst) for (src, dst) in edges_after
            if (dst ^ 1, src ^ 1) not in edges_after
        ]

        if reduce_complements:
            print("\nRemoving edges without complements...")
            nx_graph.remove_edges_from(edges_without_complement)
            print(f"Removed {len(edges_without_complement):,} edges without complements")
        else:
            print("\nReintroducing complement edges...")
            reintroduced_edges_count = 0
            for src, dst in edges_without_complement:
                comp_src = dst ^ 1
                comp_dst = src ^ 1
                edge_data = nx_graph[src][dst].copy()
                nx_graph.add_edge(comp_src, comp_dst, **edge_data)
                reintroduced_edges_count += 1

            print(f"Reintroduced {reintroduced_edges_count:,} complement edges")

        print(f"- {nx_graph.number_of_nodes():,} total nodes")
        print(f"- {nx_graph.number_of_edges():,} total edges")

        print("Summary:")
        print(f"- Edges before reduction: {edges_before:,}")
        print(f"- Edges removed during reduction: {edges_removed:,}")

    print(f"- Edges after all operations: {nx_graph.number_of_edges():,}")

    return nx_graph