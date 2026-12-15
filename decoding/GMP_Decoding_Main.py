import os
import sys
import time
import gzip
import pickle
import yaml
import argparse
from datetime import datetime

import torch
import dgl
import networkx as nx
from Bio import SeqIO
from Bio.Seq import Seq

import GMP_Eval_Metrics
import GMP_Decode_Pipeline

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.utils import get_num_nodes_per_cluster, extract_normalized_graph_features
from training.GAM import GAMModel


def get_timestamp():
    """Return a formatted timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message):
    """Print a message with a timestamp."""
    print(f"[{get_timestamp()}] {message}")


def preprocess_graph(g, x_attr, gt=False):
    """Preprocess graph features with unified scale-invariant 4D node & 4D edge features."""
    support_norm, read_length_norm, e = extract_normalized_graph_features(g)
    pe_in = g.in_degrees().float().unsqueeze(1)
    pe_out = g.out_degrees().float().unsqueeze(1)
    x = torch.cat((pe_in, pe_out, support_norm.unsqueeze(1), read_length_norm.unsqueeze(1)), dim=1)
    return x, e


def _detect_arch_mode(state_dict):
    """Auto-detect model arch_mode ('dual', 'linegat_only', 'mamba_only') from checkpoint keys."""
    if any(k.startswith('score_branch.') for k in state_dict):
        return 'dual'
    if any(k.startswith('cut_head.') for k in state_dict):
        return 'linegat_only'
    if any(k.startswith('score_head.') for k in state_dict):
        return 'mamba_only'
    return 'dual'


def compute_scores(dgl_path, model_path, config, output_path, device='cuda:0'):
    """
    Compute edge scores for a graph using the dual-branch or single-backbone ablation model.
    - Runs on CUDA (required by mamba-ssm) with automatic bfloat16 AMP.
    - Automatically partitions large graphs with METIS to prevent OOM and match training scale.
    """
    if device == 'cpu' and torch.cuda.is_available():
        device = 'cuda:0'
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError(
            "GraphMambaCut relies on mamba-ssm CUDA operators and must run on GPU (please ensure CUDA is available and specify --device cuda:0)."
        )

    print(f"Loading graph from {dgl_path} (inference device: {device})")
    g = dgl.load_graphs(dgl_path)[0][0].long()
    num_edges = g.num_edges()

    x_full, e_full = preprocess_graph(g, 'h')

    train_config = config['training']
    state = torch.load(model_path, map_location=torch.device(device))
    arch_mode = _detect_arch_mode(state)

    print(f"Loading model (arch_mode={arch_mode}) from {model_path}...")
    model = GAMModel(
        train_config['node_features'],
        train_config['edge_features'],
        train_config['hidden_features'],
        train_config['hidden_edge_features'],
        train_config['num_gnn_layers'],
        train_config['hidden_edge_scores'],
        train_config['nb_pos_enc'],
        train_config['nr_classes'],
        dropout=train_config['dropout'],
        pred_dropout=train_config.get('pred_dropout', 0),
        norm=train_config.get('norm', 'layer'),
        arch_mode=arch_mode,
    )

    model.load_state_dict(state)
    model.eval()
    model.to(device)

    use_bf16 = torch.cuda.is_bf16_supported()
    num_clusters = get_num_nodes_per_cluster(g, train_config)
    extra_hops = max(2, int(train_config.get('k_extra_hops', 2)))

    score_logits_sum = torch.zeros(num_edges, dtype=torch.float32)
    cut_logits_sum = torch.zeros(num_edges, dtype=torch.float32)
    edge_counts = torch.zeros(num_edges, dtype=torch.float32)

    print(
        f"Computing edge scores (nodes={g.num_nodes()}, edges={num_edges}, "
        f"clusters={num_clusters}, extra_hops={extra_hops}, bf16={use_bf16})..."
    )

    with torch.no_grad():
        if num_clusters <= 1:
            sub_gs = [dgl.node_subgraph(g, torch.arange(g.num_nodes()))]
        else:
            partitions = dgl.metis_partition(g, num_clusters, extra_cached_hops=extra_hops)
            if partitions is None:
                sub_gs = [dgl.node_subgraph(g, torch.arange(g.num_nodes()))]
            else:
                sub_gs = list(partitions.values())

        for sub_g in sub_gs:
            if sub_g.num_edges() == 0:
                continue

            node_ids = sub_g.ndata['_ID']
            edge_ids = sub_g.edata['_ID']

            x_sub = x_full[node_ids].to(device)
            e_sub = e_full[edge_ids].to(device)

            x_sub[:, 0] = sub_g.in_degrees().float().to(device)
            x_sub[:, 1] = sub_g.out_degrees().float().to(device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                s_log, c_log = model(sub_g, x_sub, e_sub)

            s_log_cpu = s_log.squeeze(-1).float().cpu()
            c_log_cpu = c_log.squeeze(-1).float().cpu()
            e_ids_cpu = edge_ids.cpu()

            score_logits_sum.index_add_(0, e_ids_cpu, s_log_cpu)
            cut_logits_sum.index_add_(0, e_ids_cpu, c_log_cpu)
            edge_counts.index_add_(0, e_ids_cpu, torch.ones_like(s_log_cpu))

            del x_sub, e_sub, s_log, c_log

    uncovered = (edge_counts == 0).sum().item()
    if uncovered > 0:
        print(f"Warning: {uncovered} edges were not covered by METIS partitions, defaulting logits to 0.")

    denom = edge_counts.clamp(min=1.0)
    score_logits = (score_logits_sum / denom).unsqueeze(-1)
    cut_logits = (cut_logits_sum / denom).unsqueeze(-1)

    save_dict = {
        'score_logits': score_logits,
        'cut_logits': cut_logits,
    }

    src_list = g.edges()[0].tolist()
    dst_list = g.edges()[1].tolist()
    score_probs = torch.sigmoid(score_logits.squeeze(-1)).tolist()
    cut_probs = torch.sigmoid(cut_logits.squeeze(-1)).tolist()

    edge_scores = {(u, v): p for u, v, p in zip(src_list, dst_list, score_probs)}
    cut_scores = {(u, v): p for u, v, p in zip(src_list, dst_list, cut_probs)}

    print(f"Initial edge scores: {len(edge_scores)} edges")

    complement_pairs_found = 0
    visited_edges = set()
    for (src, dst) in list(edge_scores.keys()):
        if (src, dst) in visited_edges:
            continue
        comp_key = (dst ^ 1, src ^ 1)
        if comp_key in edge_scores and comp_key != (src, dst):
            avg_score = (edge_scores[(src, dst)] + edge_scores[comp_key]) / 2.0
            edge_scores[(src, dst)] = avg_score
            edge_scores[comp_key] = avg_score

            avg_cut = (cut_scores[(src, dst)] + cut_scores[comp_key]) / 2.0
            cut_scores[(src, dst)] = avg_cut
            cut_scores[comp_key] = avg_cut

            visited_edges.add((src, dst))
            visited_edges.add(comp_key)
            complement_pairs_found += 1

    print(f"Found and averaged {complement_pairs_found} complement edge pairs")
    print(f"Final edge scores: {len(edge_scores)} edges")

    save_dict['edge_scores'] = edge_scores
    save_dict['cut_scores'] = cut_scores

    return save_dict


def load_reads(reads_path):
    """
    Load reads from a FASTA/FASTQ file.
    """
    print(f"Loading reads from {reads_path}")
    sequences = {}

    if os.path.exists(reads_path):
        handle = open(reads_path, "rt") if not reads_path.endswith('.gz') else gzip.open(reads_path, "rt")
    elif os.path.exists(reads_path + '.gz'):
        handle = gzip.open(reads_path + '.gz', "rt")
    else:
        raise FileNotFoundError(f"Could not find reads file at {reads_path} or {reads_path}.gz")

    file_format = "fasta"
    if reads_path.lower().endswith(('.fastq', '.fq', '.fastq.gz', '.fq.gz')):
        file_format = "fastq"

    for record in SeqIO.parse(handle, file_format):
        sequences[record.id] = str(record.seq)
    handle.close()

    print(f"Loaded {len(sequences)} reads")
    return sequences


def walk_to_sequence(walks, graph, n2s):
    """Convert walks to sequences using NetworkX graph attributes."""
    contigs = []
    prefix_length = nx.get_edge_attributes(graph, 'prefix_length')
    for i, walk in enumerate(walks):
        prefixes = []
        for src, dst in zip(walk[:-1], walk[1:]):
            if (src, dst) not in prefix_length:
                print(f"Warning: Edge ({src}, {dst}) not found in graph")
                continue
            prefixes.append((src, prefix_length[src, dst]))
        res = []
        for (src, prefix) in prefixes:
            seq = str(n2s[str(src)])
            res.append(seq[:prefix])

        contig = Seq(''.join(res) + str(n2s[str(walk[-1])]))
        contig = SeqIO.SeqRecord(contig)
        contig.id = f'contig_{i+1}'
        contig.description = f'length={len(contig)}'
        contigs.append(contig)

    return contigs


def save_walks_and_sequences(nx_graph, walks, n2s, diploid, out_path):
    if diploid:
        mat_walks, pat_walks = walks
        print(f"\nFound {len(mat_walks)} maternal and {len(pat_walks)} paternal paths")

        os.makedirs(out_path, exist_ok=True)

        pickle.dump(mat_walks, open(os.path.join(out_path, 'walks_maternal.pkl'), 'wb'))
        pickle.dump(pat_walks, open(os.path.join(out_path, 'walks_paternal.pkl'), 'wb'))

        mat_contigs = walk_to_sequence(mat_walks, nx_graph, n2s)
        pat_contigs = walk_to_sequence(pat_walks, nx_graph, n2s)

        hap2_path = os.path.join(out_path, 'hap2.fasta')
        SeqIO.write(mat_contigs, hap2_path, 'fasta')

        hap1_path = os.path.join(out_path, 'hap1.fasta')
        SeqIO.write(pat_contigs, hap1_path, 'fasta')

        GMP_Eval_Metrics.save_assembly(mat_contigs, out_path, 0, '_maternal')
        GMP_Eval_Metrics.save_assembly(pat_contigs, out_path, 0, '_paternal')

        print(f"\nSaved diploid assemblies to: {out_path}")
        print(f"  Maternal -> hap2.fasta")
        print(f"  Paternal -> hap1.fasta")
    else:
        hap_dir = os.path.join(out_path)
        os.makedirs(hap_dir, exist_ok=True)
        pickle.dump(walks, open(os.path.join(out_path, 'walks.pkl'), 'wb'))

        contigs = walk_to_sequence(walks, nx_graph, n2s)
        GMP_Eval_Metrics.save_assembly(contigs, out_path, 0)


def evaluate_synthetic(graph, config, out_path, diploid):
    if not nx.get_edge_attributes(graph, 'gt_bin'):
        return

    if diploid:
        walks_p = pickle.load(open(os.path.join(out_path, 'walks_paternal.pkl'), 'rb'))
        walks_m = pickle.load(open(os.path.join(out_path, 'walks_maternal.pkl'), 'rb'))
        print(f"Loaded {len(walks_p)} paternal walks and {len(walks_m)} maternal walks")
    else:
        walks = pickle.load(open(os.path.join(out_path, 'walks.pkl'), 'rb'))

    if diploid:
        print("Eval correctness of edges Haplo p")
        GMP_Eval_Metrics.synthetic_edge_correctness(graph, walks_p)
        print("Eval correctness of edges Haplo m")
        GMP_Eval_Metrics.synthetic_edge_correctness(graph, walks_m)
        node_gt = nx.get_node_attributes(graph, 'yak_p')
        print("Eval correctness Phasing Haplo p")
        GMP_Eval_Metrics.synthetic_phasing_errors(walks_p, node_gt)
        node_gt = nx.get_node_attributes(graph, 'yak_m')
        print("Eval correctness Phasing Haplo m")
        GMP_Eval_Metrics.synthetic_phasing_errors(walks_m, node_gt)

        node_length = nx.get_node_attributes(graph, 'read_length')
        overlap_length = nx.get_edge_attributes(graph, 'overlap_length')
        kmer_hits_m = nx.get_node_attributes(graph, 'kmer_count_m')
        kmer_hits_p = nx.get_node_attributes(graph, 'kmer_count_p')
        GMP_Eval_Metrics.synthetic_kmer_evaluation(walks_p, kmer_hits_p, kmer_hits_m, node_length, overlap_length)
        GMP_Eval_Metrics.synthetic_kmer_evaluation(walks_m, kmer_hits_m, kmer_hits_p, node_length, overlap_length)
    else:
        print("Eval correctness of edges")
        GMP_Eval_Metrics.synthetic_edge_correctness(graph, walks)


def main_entry(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    start_time = time.time()
    log("Starting inference process")

    parser = argparse.ArgumentParser(description='Compute edge scores for a graph')
    parser.add_argument('--model', type=str, help='Path to the trained model')
    parser.add_argument('--strategy_config', type=str, default='decoding/GMP_Decode_Config.yml', help='Path to the strategy config file')
    parser.add_argument('--config', type=str, default='configs/config.yml', help='Path to the model config file')
    parser.add_argument('--strategy', type=str, default='ppo', choices=['ppo'], help='Decoding strategy (ppo)')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device for model inference (GraphMamba requires CUDA)')

    parser.add_argument('--dataset', type=str, help='Dataset directory containing dgl_graphs, nx_graphs, etc.')
    parser.add_argument('--filename', type=str, help='Base filename without extension')
    parser.add_argument('--label', action='store_true', default=False, help='Use label information instead of computing scores')
    parser.add_argument('--skip_synthetic_eval', action='store_true', default=False, help='Skip synthetic evaluation')
    parser.add_argument('--skip_decode', action='store_true', default=False, help='Skip decoding')
    parser.add_argument('--ass_out_dir', type=str, default=None, help='Output directory for assemblies')
    parser.add_argument('--load_node_scores', type=str, default=None, help='Path to pickled dictionary of node scores')
    args = parser.parse_args(argv)
    log(f"Arguments parsed: {vars(args)}")

    if not args.model and not args.label:
        parser.error("--model is required when not using --label")
    if not args.ass_out_dir:
        parser.error("--ass_out_dir is required")
    os.makedirs(args.ass_out_dir, exist_ok=True)
    log(f"Created output directory: {args.ass_out_dir}")

    model_name = os.path.splitext(os.path.basename(args.model))[0] if args.model else "label_based"
    log(f"Using model: {model_name}")

    if args.dataset and args.filename:
        dgl_path = os.path.join(args.dataset, 'dgl_graphs', args.filename + '.dgl')
        nx_path = os.path.join(args.dataset, 'nx_utg_graphs', args.filename + '.pkl')
        reads_path = os.path.join(args.dataset, 'reduced_reads', args.filename + '.fasta')
        log(f"Processing dataset: {args.dataset}")
        log(f"File: {args.filename}")
        log(f"DGL graph path: {dgl_path}")
        log(f"NetworkX graph path: {nx_path}")
        log(f"Reads path: {reads_path}")

        model_scores_dir = os.path.join(args.dataset, 'model_scores')
        os.makedirs(model_scores_dir, exist_ok=True)
        out_score_path = os.path.join(model_scores_dir, f"{model_name}_{args.filename}.pt")
        log(f"Output scores will be saved to: {out_score_path}")
    else:
        raise ValueError("Please set 'dataset' and 'filename' arguments")

    log(f"Loading configuration from {args.config}")
    with open(args.config) as file:
        config = yaml.safe_load(file)
    with open(args.strategy_config) as file:
        strategies = yaml.safe_load(file)

    strategy_config = strategies[args.strategy]
    log(f"Strategy '{args.strategy}' uses reduction: '{strategy_config.get('reduction')}'")

    log(f"Loading NetworkX graph from {nx_path}")
    load_start = time.time()
    with open(nx_path, 'rb') as file:
        nx_graph = pickle.load(file)
    log(f"Graph loaded in {time.time() - load_start:.2f} seconds")
    log(f"Graph has {nx_graph.number_of_nodes()} nodes and {nx_graph.number_of_edges()} edges")

    graphic_scores = False
    if args.load_node_scores:
        log(f"Loading node scores from {args.load_node_scores}")
        with open(args.load_node_scores, 'rb') as file:
            node_scores_raw = pickle.load(file)
        log(f"Loaded node scores for {len(node_scores_raw)} nodes")

        node_scores = {}
        for k, score in node_scores_raw.items():
            node_scores[2 * k] = score
            node_scores[2 * k + 1] = score

        log(f"Transformed node scores to cover {len(node_scores)} nodes")
        nx.set_node_attributes(nx_graph, node_scores, 'graphic_score')
        graphic_scores = True
        log("Node scores added to graph as 'graphic_score' attribute")

    if args.label:
        log("Using ground truth labels instead of computing scores")
        gt_bin_scores = nx.get_edge_attributes(nx_graph, 'hifiasm_result')
        print(sum(gt_bin_scores.values()))

        log("Using double model with ground truth labels: gt_bin -> score, malicious -> to_cut")
        scores = nx.get_edge_attributes(nx_graph, 'hifiasm_result')
        for edge in nx_graph.edges():
            if edge not in scores:
                scores[edge] = 0
        if strategy_config.get('flip_score', False):
            print("Flipping scores: 1 - score")
            scores = {edge: 1 - score for edge, score in scores.items()}

        nx.set_edge_attributes(nx_graph, scores, 'score')

        malicious_scores = nx.get_edge_attributes(nx_graph, 'malicious')
        to_cut_scores = {edge: malicious_scores[edge] for edge in nx_graph.edges()}
        nx.set_edge_attributes(nx_graph, to_cut_scores, 'to_cut')

        log(f"Set {len(scores)} edges with 'score' from gt_bin")
        log(f"Set {len(to_cut_scores)} edges with 'to_cut' from malicious")
    else:
        if os.path.exists(out_score_path) and os.path.getmtime(out_score_path) >= os.path.getmtime(args.model):
            log(f"Loading cached scores from {out_score_path}")
            save_dict = torch.load(out_score_path, map_location='cpu')
        else:
            save_dict = compute_scores(dgl_path, args.model, config, out_score_path, device=args.device)
            torch.save(save_dict, out_score_path)
            log(f"Saved computed scores cache to {out_score_path}")

        print("Adding scores to NetworkX graph")
        edge_scores = save_dict['edge_scores']

        print(f"DGL graph provided scores for {len(edge_scores)} edges")
        print(f"NetworkX graph has {nx_graph.number_of_edges()} edges")

        missing_edges = [edge for edge in nx_graph.edges() if edge not in edge_scores]

        if missing_edges:
            print(f"Warning: {len(missing_edges)} edges missing scores")
            print(f"First few missing edges: {missing_edges[:5]}")

            sample_missing_edges = missing_edges[:10]
            print("\nChecking attributes of missing edges:")
            for edge in sample_missing_edges:
                src, dst = edge
                edge_data = nx_graph[src][dst]
                has_overlap_length = 'overlap_length' in edge_data
                has_overlap_similarity = 'overlap_similarity' in edge_data
                has_prefix_length = 'prefix_length' in edge_data
                print(
                    f"Edge {edge}: overlap_length={has_overlap_length}, "
                    f"overlap_similarity={has_overlap_similarity}, prefix_length={has_prefix_length}"
                )

            print(f"Assigning default score of 0.5 to {len(missing_edges)} missing edges")
            for edge in missing_edges:
                edge_scores[edge] = 0.5
                if 'cut_scores' in save_dict:
                    save_dict['cut_scores'][edge] = 0.5

        if strategy_config.get('flip_score', False):
            print("Flipping edge scores: 1 - score")
            edge_scores = {edge: 1 - score for edge, score in edge_scores.items()}

        nx.set_edge_attributes(nx_graph, edge_scores, 'score')

        if 'cut_scores' in save_dict:
            cut_scores = save_dict['cut_scores']
            nx.set_edge_attributes(nx_graph, cut_scores, 'to_cut')
            print("Added 'to_cut' scores from malicious head")

    diploid = bool(nx.get_node_attributes(nx_graph, 'yak_region'))
    print(f"Diploid mode: {diploid}")

    if not args.skip_decode:
        walks = GMP_Decode_Pipeline.get_walks(nx_graph, strategies[args.strategy], diploid, graphic_scores=graphic_scores)
        reads = load_reads(reads_path)
        save_walks_and_sequences(nx_graph, walks, reads, diploid, args.ass_out_dir)

    if not args.skip_synthetic_eval:
        evaluate_synthetic(nx_graph, config, args.ass_out_dir, diploid)

    log(f"Done! Total time: {time.time() - start_time:.2f}s")


if __name__ == '__main__':
    main_entry()