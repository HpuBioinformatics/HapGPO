import os
import sys
import math
import yaml
import pickle
import numpy as np
import networkx as nx
import gymnasium as gym
from gymnasium import spaces

DECODING_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DECODING_DIR)
for _p in (DECODING_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import GMP_Graph_Pruning

FEAT_DIM = 17


def _rc(node):
    return (int(node) ^ 1) if isinstance(node, (int, np.integer)) else None


def _include_rc(values):
    result = set(values)
    for n in tuple(result):
        mate = _rc(n)
        if mate is not None:
            result.add(mate)
    return result


def _k(data, name):
    value = float(data.get(name, 0.0))
    return max(value, 0.0) if math.isfinite(value) else 0.0


def identify_global_anchors(graph, threshold=15.0):
    """Normalized 2D k-mer prototypes for maternal / paternal haplotypes."""
    groups = {"m": [], "p": []}
    for _, data in graph.nodes(data=True):
        km = _k(data, "kmer_count_m")
        kp = _k(data, "kmer_count_p")
        norm = math.hypot(km, kp)
        if norm < 1e-8:
            continue
        if km >= threshold and kp <= 2:
            groups["m"].append(np.array([km / norm, kp / norm]))
        elif kp >= threshold and km <= 2:
            groups["p"].append(np.array([km / norm, kp / norm]))
    anchors = {}
    for h, fallback in (("m", [1.0, 0.0]), ("p", [0.0, 1.0])):
        center = np.mean(groups[h], axis=0) if groups[h] else np.array(fallback)
        anchors[h] = center / max(float(np.linalg.norm(center)), 1e-8)
    return anchors


def compute_contrastive_score(dst_data, target_hap, anchors):
    if anchors is None or target_hap not in ("m", "p"):
        return 0.0
    km = _k(dst_data, "kmer_count_m")
    kp = _k(dst_data, "kmer_count_p")
    total = km + kp
    if total <= 0:
        return 0.0
    vec = np.array([km, kp]) / max(math.hypot(km, kp), 1e-8)
    other = "p" if target_hap == "m" else "m"
    raw = np.dot(vec, anchors[target_hap]) - np.dot(vec, anchors[other])
    confidence = min(1.0, total / 20.0) * abs(km - kp) / total
    return float(np.clip(raw * confidence, -1.0, 1.0))


def _compute_or_load_gnn_scores(dgl_path, model_path, config_path, cache_path, device=None):
    import torch
    if cache_path and os.path.isfile(cache_path):
        print(f"[Cache Hit] Loading GNN edge scores from {cache_path}")
        return torch.load(cache_path, map_location="cpu")

    import dgl
    from training.GAM import GAMModel
    from training.utils import extract_normalized_graph_features

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        try:
            dgl.graph(([0], [1])).to(device)
        except Exception:
            print("[GNN] CPU-only DGL detected; falling back to CPU for one-time edge scoring.")
            device = "cpu"

    state = torch.load(model_path, map_location=device)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    train_config = config["training"]

    print(f"[GNN] Computing edge scores on {device} for {os.path.basename(dgl_path)} ...")
    g = dgl.load_graphs(dgl_path)[0][0].int().to(device)
    support_norm, read_length_norm, e_norm = extract_normalized_graph_features(g)
    pe_in = g.in_degrees().float().unsqueeze(1)
    pe_out = g.out_degrees().float().unsqueeze(1)
    x = torch.cat((pe_in, pe_out, support_norm.unsqueeze(1), read_length_norm.unsqueeze(1)), dim=1).to(device)
    e = e_norm.to(device)

    model = GAMModel(
        train_config["node_features"],
        train_config["edge_features"],
        train_config["hidden_features"],
        train_config["hidden_edge_features"],
        train_config["num_gnn_layers"],
        train_config["hidden_edge_scores"],
        train_config["nb_pos_enc"],
        train_config["nr_classes"],
        dropout=train_config["dropout"],
        pred_dropout=train_config.get("pred_dropout", 0),
        norm=train_config["norm"],
    )
    model.load_state_dict(state)
    model.eval().to(device)

    with torch.no_grad():
        score_logits, cut_logits = model(g, x, e)

    srcs, dsts = g.edges()[0].cpu().tolist(), g.edges()[1].cpu().tolist()
    s_probs = torch.sigmoid(score_logits).reshape(-1).cpu().tolist()
    def _symmetrize_dict(d):
        visited = set()
        for edge in list(d.keys()):
            if edge in visited:
                continue
            ck = (edge[1] ^ 1, edge[0] ^ 1)
            if ck in d and ck != edge:
                avg = 0.5 * (d[edge] + d[ck])
                d[edge] = avg
                d[ck] = avg
                visited.add(edge)
                visited.add(ck)
        return d

    edge_scores = _symmetrize_dict({(u, v): p for u, v, p in zip(srcs, dsts, s_probs)})
    save_dict = {"edge_scores": edge_scores}
    if cut_logits is not None:
        c_probs = torch.sigmoid(cut_logits).reshape(-1).cpu().tolist()
        cut_scores = _symmetrize_dict({(u, v): p for u, v, p in zip(srcs, dsts, c_probs)})
        save_dict["cut_scores"] = cut_scores

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(save_dict, cache_path)
        print(f"[GNN] Saved edge score cache to {cache_path}")
    return save_dict


def load_and_prepare_graph(
    nx_path,
    dgl_path,
    model_path,
    config_path,
    score_cache_path,
    c_t=0.5,
    c_b=0.95,
    device=None,
):
    """Load nx graph, inject real SymGatedGCN score/to_cut, and run official 2-stage pruning."""
    with open(nx_path, "rb") as f:
        nx_graph = pickle.load(f)

    save_dict = _compute_or_load_gnn_scores(
        dgl_path, model_path, config_path, score_cache_path, device=device
    )
    edge_scores = dict(save_dict["edge_scores"])
    cut_scores = dict(save_dict.get("cut_scores", {}))

    for edge in nx_graph.edges():
        if edge not in edge_scores:
            edge_scores[edge] = 0.5
        if edge not in cut_scores:
            cut_scores[edge] = 0.0

    nx.set_edge_attributes(nx_graph, edge_scores, "score")
    nx.set_edge_attributes(nx_graph, cut_scores, "to_cut")

    strat_cfg = {
        "c_t": c_t,
        "c_b": c_b,
        "reduction_score": "score",
        "cut_higher_than": c_b,
        "reduce_complements": True,
    }
    init_e = nx_graph.number_of_edges()
    nx_graph = GMP_Graph_Pruning.reduction(
        nx_graph, strat_cfg, diploid=True, symmetry=True, score_attr="to_cut", threshold=c_t
    )
    nx_graph = GMP_Graph_Pruning.reduction(
        nx_graph, strat_cfg, diploid=True, symmetry=True, score_attr="score", threshold=c_b
    )
    print(f"[Prepare] Pruned {os.path.basename(nx_path)}: edges {init_e:,} -> {nx_graph.number_of_edges():,}")
    return nx_graph


class CandidateFeatureExtractor:
    """
    Shared 17-dim candidate edge feature extractor for BC, PPO, and Inference.
    Optimized: pre-indexed adjacency, per-hap static node cache, zero-copy 2-hop lookahead.
    """

    def __init__(self, graph, max_out_degree=16, anchors=None, mamba_scorer=None):
        self.graph = graph
        self.max_out_degree = max_out_degree
        self.anchors = anchors if anchors is not None else identify_global_anchors(graph)
        self.mamba_scorer = mamba_scorer

        self._adj = {}
        self._out_nbrs = {}
        for u in graph.nodes():
            edges = list(graph.out_edges(u, data=True))
            if edges:
                self._adj[u] = [
                    (
                        u,
                        v,
                        d,
                        _rc(v),
                        float(d.get("score", 0.5)),
                    )
                    for _, v, d in edges
                ]
                self._out_nbrs[u] = [
                    (v, _rc(v), float(d.get("score", 0.5))) for _, v, d in edges
                ]

        self._node_static_cache = {"m": {}, "p": {}, None: {}}
        self.feature_mode = os.getenv("DIPGNOME_PPO_FEATURE_MODE", "v04_aligned")

    def _get_node_static(self, hap_norm, v):
        cache = self._node_static_cache[hap_norm]
        cached = cache.get(v)
        if cached is not None:
            return cached
        dst_data = self.graph.nodes[v]
        read_len = max(float(dst_data.get("read_length", 1.0)), 1.0)
        rl_norm = min(read_len / 50000.0, 5.0)
        support_log = min(math.log1p(max(float(dst_data.get("support", 0.0)), 0.0)) / 5.0, 3.0)
        if hap_norm in ("m", "p"):
            other = "p" if hap_norm == "m" else "m"
            k_t = _k(dst_data, f"kmer_count_{hap_norm}")
            k_o = _k(dst_data, f"kmer_count_{other}")
            yak_match = float(dst_data.get(f"yak_{hap_norm}", 0.0))
            cl_val = compute_contrastive_score(dst_data, hap_norm, self.anchors)
            k_t_log = min(math.log1p(k_t) / 6.0, 3.0)
            k_o_log = min(math.log1p(k_o) / 6.0, 3.0)
            k_bal = (k_t - k_o) / (k_t + k_o + 1.0)
        else:
            k_t_log, k_o_log, k_bal, yak_match, cl_val = 0.0, 0.0, 0.0, 0.0, 0.0
        val = (read_len, rl_norm, support_log, k_t_log, k_o_log, k_bal, yak_match, cl_val)
        cache[v] = val
        return val

    def get_valid_candidates(self, curr, visited):
        adj_list = self._adj.get(curr)
        if not adj_list:
            return []
        valid = []
        for u, v, d, rc_v, err in adj_list:
            if v not in visited and (rc_v is None or rc_v not in visited):
                valid.append((u, v, d, err))
        if len(valid) > self.max_out_degree:
            valid.sort(key=lambda item: item[3])
            valid = valid[: self.max_out_degree]
        return [(u, v, d) for u, v, d, _ in valid]

    def _two_hop_stats(self, dst, rc_dst, visited):
        nbrs = self._out_nbrs.get(dst)
        if not nbrs:
            return 0.0, 1.0, 1.0, 1.0

        next_valid = []
        best_next_err = 1.0
        for w, rc_w, err in nbrs:
            if (
                w != dst
                and w != rc_dst
                and w not in visited
                and (rc_w is None or rc_w not in visited)
            ):
                next_valid.append((w, rc_w))
                if err < best_next_err:
                    best_next_err = err

        n_next = len(next_valid)
        if n_next == 0:
            return 0.0, 1.0, 1.0, 1.0

        deg_norm = min(n_next / 4.0, 2.0)
        has_2hop = False
        out_nbrs = self._out_nbrs
        for w, rc_w in next_valid[:4]:
            wnbrs = out_nbrs.get(w)
            if not wnbrs:
                continue
            for z, rc_z, _ in wnbrs:
                if (
                    z != w
                    and z != rc_w
                    and z != dst
                    and z != rc_dst
                    and z not in visited
                    and (rc_z is None or rc_z not in visited)
                ):
                    has_2hop = True
                    break
            if has_2hop:
                break

        return deg_norm, best_next_err, 0.0, (0.0 if has_2hop else 1.0)

    def build_obs_and_mask(self, curr, hap, visited, path=None, precomputed_mamba=None, precomputed_valid=None):
        obs = np.zeros((self.max_out_degree, FEAT_DIM), dtype=np.float32)
        mask = np.zeros((self.max_out_degree,), dtype=bool)

        if precomputed_valid is not None:
            valid_edges = precomputed_valid
            if len(valid_edges) > self.max_out_degree:
                valid_edges = sorted(valid_edges, key=lambda item: float(item[2].get("score", 0.5)))[: self.max_out_degree]
                precomputed_mamba = None
        else:
            valid_edges = self.get_valid_candidates(curr, visited)

        if not valid_edges:
            return obs, mask, valid_edges

        if self.feature_mode == "v04_aligned":
            hap_norm = {"maternal": "m", "paternal": "p"}.get(hap, hap)
            if hap_norm not in ("m", "p"):
                hap_norm = None

            max_sup = 0.0
            min_err = 1e9
            min_cut = 1e9
            max_added = -1e18
            tmp = []
            nodes_view = self.graph.nodes
            for u, v, data in valid_edges:
                nd = nodes_view[v]
                err = float(data.get("score", 0.5))
                cut = float(data.get("to_cut", 0.0))
                rl = max(float(nd.get("read_length", 1.0)), 1.0)
                added = rl - float(data.get("overlap_length", 0.0))
                sup = max(float(nd.get("support", 0.0)), 0.0)
                ym = float(nd.get(f"yak_{hap_norm}", 0.0)) if hap_norm is not None else 0.0
                if sup > max_sup:
                    max_sup = sup
                if err < min_err:
                    min_err = err
                if cut < min_cut:
                    min_cut = cut
                if added > max_added:
                    max_added = added
                tmp.append((v, err, cut, rl, added, sup, ym))

            inv_sup = 1.0 / (max_sup + 1e-6) if max_sup > 0.0 else 0.0
            for i, (v, err, cut, rl, added, sup, ym) in enumerate(tmp):
                rl_norm = min(rl / 50000.0, 5.0)
                added_norm = added / 50000.0
                if added_norm < -1.0:
                    added_norm = -1.0
                elif added_norm > 5.0:
                    added_norm = 5.0
                added_frac = added / rl
                if added_frac < -1.0:
                    added_frac = -1.0
                elif added_frac > 1.0:
                    added_frac = 1.0

                rel_sup = sup * inv_sup if max_sup > 0.0 else 0.0
                rel_err = err - min_err
                rel_cut = cut - min_cut
                rel_add = (added - max_added) / 50000.0
                if rel_add < -2.0:
                    rel_add = -2.0

                is_tgt = 1.0 if ym > 0.0 else 0.0
                is_conf = 1.0 if ym < 0.0 else 0.0
                deg_norm, best_next_err, is_1d, is_2d = self._two_hop_stats(v, _rc(v), visited)

                row = obs[i]
                row[0] = err
                row[1] = cut
                row[2] = rl_norm
                row[3] = added_norm
                row[4] = added_frac
                row[5] = rel_sup
                row[6] = rel_err
                row[7] = rel_cut
                row[8] = rel_add
                row[9] = ym
                row[10] = is_tgt
                row[11] = is_conf
                row[12] = deg_norm
                row[13] = best_next_err
                row[14] = is_1d
                row[15] = is_2d
                row[16] = 1.0
                mask[i] = True
            return obs, mask, valid_edges

        if precomputed_mamba is not None:
            m_vals = precomputed_mamba
        elif (
            self.mamba_scorer is not None
            and path is not None
            and len(valid_edges) >= 2
            and hap in ("m", "p")
        ):
            m_vals = self.mamba_scorer.score_next(path, [v for _, v, _ in valid_edges])
        else:
            m_vals = [0.0] * len(valid_edges)

        hap_norm = {"maternal": "m", "paternal": "p"}.get(hap, hap)
        if hap_norm not in ("m", "p"):
            hap_norm = None

        for i, (u, v, data) in enumerate(valid_edges):
            read_len, rl_norm, support_log, k_t_log, k_o_log, k_bal, yak_match, cl_val = self._get_node_static(hap_norm, v)
            overlap_len = float(data.get("overlap_length", 0.0))
            added = read_len - overlap_len
            added_frac = added / read_len
            if added_frac < -1.0:
                added_frac = -1.0
            elif added_frac > 1.0:
                added_frac = 1.0
            added_norm = added / 50000.0
            if added_norm < -1.0:
                added_norm = -1.0
            elif added_norm > 5.0:
                added_norm = 5.0

            gnn_err = float(data.get("score", 0.5))
            gnn_cut = float(data.get("to_cut", 0.0))
            deg_norm, best_next_err, is_1d, is_2d = self._two_hop_stats(v, _rc(v), visited)

            row = obs[i]
            row[0] = gnn_err
            row[1] = gnn_cut
            row[2] = rl_norm
            row[3] = added_norm
            row[4] = added_frac
            row[5] = support_log
            row[6] = k_t_log
            row[7] = k_o_log
            row[8] = k_bal
            row[9] = yak_match
            row[10] = cl_val
            row[11] = float(m_vals[i])
            row[12] = deg_norm
            row[13] = best_next_err
            row[14] = is_1d
            row[15] = is_2d
            row[16] = 1.0
            mask[i] = True

        return obs, mask, valid_edges


class DipGNNomeSemiMDPEnv(gym.Env):
    """
    Branch-Point Semi-MDP environment for diploid genome assembly.
    - Agent only makes decisions at true branching points (valid_out_degree >= 2).
    - Linear chains (valid_out_degree == 1) auto-fast-forward within one macro-step.
    - Alternates maternal ('m') and paternal ('p') haplotypes symmetrically.
    """

    def __init__(
        self,
        graph,
        max_out_degree=16,
        haplotype="both",
        anchors=None,
        mamba_scorer=None,
        max_decisions_per_ep=64,
        max_linear_hops=300,
        min_component_size=25,
    ):
        super().__init__()
        self.graph = graph
        self.max_out_degree = max_out_degree
        self.haplotype_mode = haplotype
        self.max_decisions_per_ep = max_decisions_per_ep
        self.max_linear_hops = max_linear_hops

        self.extractor = CandidateFeatureExtractor(
            graph, max_out_degree=max_out_degree, anchors=anchors, mamba_scorer=mamba_scorer
        )
        self.action_space = spaces.Discrete(self.max_out_degree)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.max_out_degree, FEAT_DIM), dtype=np.float32
        )

        large_nodes = set()
        for comp in nx.weakly_connected_components(graph):
            if len(comp) >= min_component_size:
                large_nodes.update(comp)
        if not large_nodes:
            large_nodes = set(graph.nodes())

        self.branch_nodes = {"m": [], "p": []}
        for n in large_nodes:
            if graph.out_degree(n) < 2:
                continue
            yp = graph.nodes[n].get("yak_p", 0)
            ym = graph.nodes[n].get("yak_m", 0)
            if ym != -1:
                self.branch_nodes["m"].append(n)
            if yp != -1:
                self.branch_nodes["p"].append(n)

        for h in ("m", "p"):
            if not self.branch_nodes[h]:
                self.branch_nodes[h] = [n for n in large_nodes if graph.out_degree(n) >= 2] or list(large_nodes)

        self.current_hap = "m"
        self.current_node = None
        self.visited = set()
        self.path = []
        self.decisions = 0
        self.current_obs = np.zeros((self.max_out_degree, FEAT_DIM), dtype=np.float32)
        self.current_mask = np.zeros((self.max_out_degree,), dtype=bool)
        self.current_candidates = []

    def _build_predecessor_history(self, start_node, hap, max_back=20):
        """Reconstruct a realistic upstream path history before start_node for Mamba context."""
        hist = [start_node]
        seen = _include_rc({start_node})
        curr = start_node
        for _ in range(max_back):
            preds = []
            for p, _, data in self.graph.in_edges(curr, data=True):
                rc_p = _rc(p)
                if p in seen or (rc_p is not None and rc_p in seen):
                    continue
                gt = int(data.get("gt_bin", 0))
                ymatch = float(self.graph.nodes[p].get(f"yak_{hap}", 0))
                err = float(data.get("score", 0.5))
                preds.append((gt, ymatch != -1, -err, p))
            if not preds:
                break
            preds.sort(reverse=True)
            best_p = preds[0][3]
            hist.append(best_p)
            seen = _include_rc(seen | {best_p})
            curr = best_p
        hist.reverse()
        return hist, seen

    def _edge_step_reward(self, u, v, data, hap):
        dst_data = self.graph.nodes[v]
        read_len = max(float(dst_data.get("read_length", 1.0)), 1.0)
        overlap = float(data.get("overlap_length", 0.0))
        added = max(0.0, read_len - overlap)
        frac = added / read_len

        r = 0.8 * (added / 50000.0)

        gt = int(data.get("gt_bin", 1))
        if gt == 1:
            r += 0.35
        else:
            r -= 2.5

        if (
            int(data.get("malicious", 0)) == 1
            or int(data.get("cross_chr", 0)) == 1
            or int(data.get("cross_strand", 0)) == 1
        ):
            r -= 4.0

        if int(data.get("dead_end", 0)) == 1:
            r -= 2.0

        other = "p" if hap == "m" else "m"
        k_other = _k(dst_data, f"kmer_count_{other}")
        yak_h = int(dst_data.get(f"yak_{hap}", 0))
        r -= 0.25 * min(k_other, 50.0) * frac
        if yak_h == -1:
            r -= 3.0
        elif yak_h == 1:
            r += 0.25

        return float(r), added

    def _refresh_state(self):
        self.current_obs, self.current_mask, self.current_candidates = (
            self.extractor.build_obs_and_mask(
                self.current_node, self.current_hap, self.visited, path=self.path
            )
        )

    def reset(self, seed=None, start_node=None, hap=None, options=None):
        super().reset(seed=seed)
        if hap is not None:
            self.current_hap = {"maternal": "m", "paternal": "p"}.get(hap, hap)
        elif self.haplotype_mode == "both":
            self.current_hap = "m" if self.np_random.random() < 0.5 else "p"
        else:
            self.current_hap = {"maternal": "m", "paternal": "p"}.get(self.haplotype_mode, self.haplotype_mode)

        for _ in range(16):
            if start_node is not None:
                node = start_node
            else:
                pool = self.branch_nodes[self.current_hap]
                node = pool[int(self.np_random.integers(0, len(pool)))]

            hist, vis = self._build_predecessor_history(node, self.current_hap, max_back=16)
            self.current_node = node
            self.path = hist
            self.visited = vis
            self.decisions = 0
            self._refresh_state()
            if int(self.current_mask.sum()) >= 2 or start_node is not None:
                break

        return self.current_obs.copy(), {"hap": self.current_hap, "node": self.current_node}

    def action_masks(self):
        return self.current_mask.copy()

    def step(self, action):
        action = int(action)
        if action < 0 or action >= len(self.current_candidates) or not self.current_mask[action]:
            return self.current_obs.copy(), -5.0, True, False, {"reason": "invalid_action"}

        self.decisions += 1
        u, v, data = self.current_candidates[action]
        total_reward, macro_added = self._edge_step_reward(u, v, data, self.current_hap)

        self.current_node = v
        self.path.append(v)
        self.visited = _include_rc(self.visited | {v})
        transitive = set(self.graph.successors(u)) & set(self.graph.predecessors(v))
        self.visited.update(_include_rc(transitive))

        hops = 0
        terminated = False
        truncated = False
        reason = "branch"

        while hops < self.max_linear_hops:
            valid = self.extractor.get_valid_candidates(self.current_node, self.visited)
            if len(valid) == 0:
                if macro_added < 100000.0:
                    total_reward -= 2.5
                terminated = True
                reason = "dead_end"
                break
            if len(valid) >= 2:
                reason = "next_branch"
                break

            lu, lv, ldata = valid[0]
            step_r, step_added = self._edge_step_reward(lu, lv, ldata, self.current_hap)
            total_reward += 0.25 * step_r
            macro_added += step_added

            self.current_node = lv
            self.path.append(lv)
            self.visited = _include_rc(self.visited | {lv})
            l_trans = set(self.graph.successors(lu)) & set(self.graph.predecessors(lv))
            self.visited.update(_include_rc(l_trans))
            hops += 1

        if not terminated and (hops >= self.max_linear_hops or self.decisions >= self.max_decisions_per_ep):
            truncated = True
            reason = "horizon"

        total_reward = float(np.clip(total_reward, -15.0, 15.0))
        self._refresh_state()

        if not terminated and int(self.current_mask.sum()) == 0:
            terminated = True
            reason = "no_valid_actions"

        return (
            self.current_obs.copy(),
            total_reward,
            terminated,
            truncated,
            {"reason": reason, "macro_added": macro_added, "linear_hops": hops},
        )


DipGNNomeEnv = DipGNNomeSemiMDPEnv