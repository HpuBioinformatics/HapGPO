import os
import sys
import yaml
import numpy as np
import gymnasium as gym
from gymnasium import spaces

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
DECODING_DIR = os.path.join(REPO_ROOT, "decoding")
if DECODING_DIR not in sys.path:
    sys.path.insert(0, DECODING_DIR)

FEAT_DIM = 17


def parse_split_config(split_yml_path, dgl_dir):
    with open(split_yml_path, "r") as f:
        cfg = yaml.safe_load(f)

    def _collect(section_dict, offset_start):
        paths = []
        idx = offset_start
        for key, count in section_dict.items():
            prefix = key.replace(".", "_")
            for _ in range(int(count)):
                p = os.path.join(dgl_dir, f"{prefix}_{idx}.dgl")
                if not os.path.isfile(p):
                    raise FileNotFoundError(f"Missing DGL graph: {p}")
                paths.append(p)
                idx += 1
        return paths, idx

    val_paths, next_idx = _collect(cfg["validation"], 0)
    train_paths, _ = _collect(cfg["training"], next_idx)
    return train_paths, val_paths


def _preprocess_bippo_graph(g):
    """Exact graph-level non-zero median + log1p normalization matching decoding/GMP_Decoding_Main.py."""
    import torch
    from training.utils import extract_normalized_graph_features

    support_norm, read_length_norm, e = extract_normalized_graph_features(g)
    pe_in = g.in_degrees().float().unsqueeze(1)
    pe_out = g.out_degrees().float().unsqueeze(1)
    x = torch.cat((pe_in, pe_out, support_norm.unsqueeze(1), read_length_norm.unsqueeze(1)), dim=1)
    return x, e


def _load_bippo_model(model_path, config_path, device):
    """Load the dual-branch BIPPO model (DirectedLineGATv2 + GraphMambaCut)."""
    import torch
    from training.GAM import GAMModel

    with open(config_path, "r") as f:
        train_config = yaml.safe_load(f)["training"]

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
        norm=train_config.get("norm", "layer"),
    )
    state = torch.load(model_path, map_location=torch.device(device))
    model.load_state_dict(state)
    model.eval().to(device)
    return model, train_config


def _symmetrize_rc_edge_array(srcs, dsts, vals):
    """Exact RC averaging: (u, v) <-> (v^1, u^1)."""
    n_edges = len(srcs)
    edge_idx = {}
    for i in range(n_edges):
        edge_idx[(int(srcs[i]), int(dsts[i]))] = i
    out = vals.astype(np.float32, copy=True)
    for i in range(n_edges):
        ck = (int(dsts[i]) ^ 1, int(srcs[i]) ^ 1)
        j = edge_idx.get(ck)
        if j is not None and j > i:
            avg = 0.5 * (out[i] + out[j])
            out[i] = avg
            out[j] = avg
    return out


def ensure_gnn_score_caches(dgl_paths, model_path, config_path, cache_dir):
    import torch
    import dgl
    from training.utils import get_num_nodes_per_cluster

    os.makedirs(cache_dir, exist_ok=True)
    missing = []
    cache_paths = []
    for p in dgl_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        cp = os.path.join(cache_dir, f"{stem}_scores.npz")
        cache_paths.append(cp)
        if not os.path.isfile(cp):
            missing.append((p, cp))

    if not missing:
        print(f"[BIPPO Cache] All {len(dgl_paths)} graphs hit cache in {cache_dir}")
        return cache_paths

    if not torch.cuda.is_available():
        raise RuntimeError("BIPPO dual-branch inference (GraphMambaCut) requires CUDA.")
    device = "cuda:0"
    use_bf16 = torch.cuda.is_bf16_supported()

    print(f"[BIPPO Cache] Computing scores for {len(missing)} graphs on {device} (bf16={use_bf16})...")
    model, train_config = _load_bippo_model(model_path, config_path, device)
    extra_hops = max(2, int(train_config.get("k_extra_hops", 2)))

    for idx, (dgl_path, cp) in enumerate(missing, 1):
        g = dgl.load_graphs(dgl_path)[0][0].long()
        num_edges = g.num_edges()
        x_full, e_full = _preprocess_bippo_graph(g)
        num_clusters = get_num_nodes_per_cluster(g, train_config)

        score_logits_sum = torch.zeros(num_edges, dtype=torch.float32)
        cut_logits_sum = torch.zeros(num_edges, dtype=torch.float32)
        edge_counts = torch.zeros(num_edges, dtype=torch.float32)

        with torch.no_grad():
            if num_clusters <= 1:
                sub_gs = [dgl.node_subgraph(g, torch.arange(g.num_nodes()))]
            else:
                partitions = dgl.metis_partition(g, num_clusters, extra_cached_hops=extra_hops)
                sub_gs = (
                    [dgl.node_subgraph(g, torch.arange(g.num_nodes()))]
                    if partitions is None
                    else list(partitions.values())
                )

            for sub_g in sub_gs:
                if sub_g.num_edges() == 0:
                    continue
                node_ids = sub_g.ndata["_ID"]
                edge_ids = sub_g.edata["_ID"]
                x_sub = x_full[node_ids].to(device)
                e_sub = e_full[edge_ids].to(device)
                x_sub[:, 0] = sub_g.in_degrees().float().to(device)
                x_sub[:, 1] = sub_g.out_degrees().float().to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    s_log, c_log = model(sub_g, x_sub, e_sub)

                e_ids_cpu = edge_ids.cpu()
                s_cpu = s_log.squeeze(-1).float().cpu()
                score_logits_sum.index_add_(0, e_ids_cpu, s_cpu)
                if c_log is not None:
                    cut_logits_sum.index_add_(0, e_ids_cpu, c_log.squeeze(-1).float().cpu())
                edge_counts.index_add_(0, e_ids_cpu, torch.ones_like(s_cpu))
                del x_sub, e_sub, s_log, c_log

        denom = edge_counts.clamp(min=1.0)
        s_probs = torch.sigmoid(score_logits_sum / denom).numpy().astype(np.float32)
        c_probs = torch.sigmoid(cut_logits_sum / denom).numpy().astype(np.float32)

        srcs = g.edges()[0].numpy().astype(np.int32)
        dsts = g.edges()[1].numpy().astype(np.int32)
        s_probs = _symmetrize_rc_edge_array(srcs, dsts, s_probs)
        c_probs = _symmetrize_rc_edge_array(srcs, dsts, c_probs)

        tmp_cp = cp + ".tmp.npz"
        np.savez_compressed(tmp_cp, score=s_probs.astype(np.float16), to_cut=c_probs.astype(np.float16))
        os.replace(tmp_cp, cp)
        torch.cuda.empty_cache()
        print(
            f"  [{idx:02d}/{len(missing):02d}] Cached BIPPO scores: {os.path.basename(cp)} "
            f"(E={num_edges:,}, clusters={num_clusters})"
        )

    return cache_paths


class CSRAssemblyGraph:
    """Compact NumPy CSR representation of a DGL assembly graph (~10 MB per graph)."""

    def __init__(self, dgl_path, score_cache_path, prune_cut_thr=0.5):
        import dgl

        self.name = os.path.basename(dgl_path)
        g = dgl.load_graphs(dgl_path)[0][0]
        n_nodes = g.num_nodes()
        self.num_nodes = n_nodes

        self.read_length = g.ndata["read_length"].numpy().astype(np.float32)
        self.support = g.ndata["support"].numpy().astype(np.float32)
        self.yak_m = g.ndata["yak_m"].numpy().astype(np.int8)
        self.yak_p = g.ndata["yak_p"].numpy().astype(np.int8)

        u_raw, v_raw = g.edges()
        u_arr = u_raw.numpy().astype(np.int32)
        v_arr = v_raw.numpy().astype(np.int32)

        sc = np.load(score_cache_path)
        score_arr = sc["score"].astype(np.float32)
        cut_arr = sc["to_cut"].astype(np.float32)

        ol_arr = g.edata["overlap_length"].numpy().astype(np.float32)
        pref_arr = g.edata["prefix_length"].numpy().astype(np.float32)
        gt_bin = g.edata["gt_bin"].numpy().astype(np.int8)
        gt_nd = g.edata["gt_no_deadend"].numpy().astype(np.int8)
        mal = g.edata["malicious"].numpy().astype(np.int8)
        cchr = g.edata["cross_chr"].numpy().astype(np.int8)
        cstr = g.edata["cross_strand"].numpy().astype(np.int8)

        if prune_cut_thr is not None:
            keep = cut_arr < prune_cut_thr
        else:
            keep = np.ones(len(u_arr), dtype=bool)

        u_arr = u_arr[keep]
        v_arr = v_arr[keep]
        score_arr = score_arr[keep]
        cut_arr = cut_arr[keep]
        ol_arr = ol_arr[keep]
        pref_arr = pref_arr[keep]
        gt_bin = gt_bin[keep]
        gt_nd = gt_nd[keep]
        mal = mal[keep]
        cchr = cchr[keep]
        cstr = cstr[keep]

        order = np.argsort(u_arr, kind="mergesort")
        self.src = u_arr[order]
        self.dst = v_arr[order]
        self.score = score_arr[order]
        self.to_cut = cut_arr[order]
        self.overlap_length = ol_arr[order]
        self.prefix_length = pref_arr[order]
        self.gt_bin = gt_bin[order]
        self.gt_no_deadend = gt_nd[order]
        self.malicious = mal[order]
        self.cross_chr = cchr[order]
        self.cross_strand = cstr[order]

        counts = np.bincount(self.src, minlength=n_nodes)
        self.indptr = np.zeros(n_nodes + 1, dtype=np.int32)
        np.cumsum(counts, out=self.indptr[1:])
        self.num_edges = len(self.dst)

        clean_gt = (
            (self.gt_bin == 1)
            & (self.malicious == 0)
            & (self.cross_chr == 0)
            & (self.cross_strand == 0)
            & (self.gt_no_deadend == 0)
        )
        m_mask = clean_gt & (self.yak_m[self.dst] >= 0)
        p_mask = clean_gt & (self.yak_p[self.dst] >= 0)
        self.good_starts = {
            "m": np.unique(self.src[m_mask]).astype(np.int32),
            "p": np.unique(self.src[p_mask]).astype(np.int32),
        }

    def get_valid_edge_indices(self, curr, visited, max_out_degree=16):
        s, e = int(self.indptr[curr]), int(self.indptr[curr + 1])
        if s == e:
            return []
        dsts = self.dst
        valid = []
        for ei in range(s, e):
            v = int(dsts[ei])
            if v not in visited and (v ^ 1) not in visited:
                valid.append(ei)
        if len(valid) > max_out_degree:
            sc = self.score
            valid.sort(key=lambda ei: float(sc[ei]))
            valid = valid[:max_out_degree]
        return valid

    def _two_hop_stats(self, dst, visited):
        rc_dst = dst ^ 1
        s, e = int(self.indptr[dst]), int(self.indptr[dst + 1])
        if s == e:
            return 0.0, 1.0, 1.0, 1.0

        dsts = self.dst
        scores = self.score
        indptr = self.indptr

        next_valid = []
        best_next_err = 1.0
        for ei in range(s, e):
            w = int(dsts[ei])
            rc_w = w ^ 1
            if w != dst and w != rc_dst and w not in visited and rc_w not in visited:
                next_valid.append((w, rc_w))
                err = float(scores[ei])
                if err < best_next_err:
                    best_next_err = err

        n_next = len(next_valid)
        if n_next == 0:
            return 0.0, 1.0, 1.0, 1.0

        deg_norm = min(n_next / 4.0, 2.0)
        has_2hop = False
        for w, rc_w in next_valid[:4]:
            ws, we = int(indptr[w]), int(indptr[w + 1])
            for wei in range(ws, we):
                z = int(dsts[wei])
                rc_z = z ^ 1
                if (
                    z != w
                    and z != rc_w
                    and z != dst
                    and z != rc_dst
                    and z not in visited
                    and rc_z not in visited
                ):
                    has_2hop = True
                    break
            if has_2hop:
                break

        return deg_norm, best_next_err, 0.0, (0.0 if has_2hop else 1.0)

    def build_aligned_obs_and_mask(self, curr, hap, visited, max_out_degree=16):
        """
        17-dim v04_aligned candidate features — 100% identical to HG002 inference when
        DIPGNOME_PPO_FEATURE_MODE=v04_aligned is set.
        """
        obs = np.zeros((max_out_degree, FEAT_DIM), dtype=np.float32)
        mask = np.zeros((max_out_degree,), dtype=bool)
        valid_eids = self.get_valid_edge_indices(curr, visited, max_out_degree=max_out_degree)
        if not valid_eids:
            return obs, mask, valid_eids

        n_c = len(valid_eids)
        dsts = self.dst
        scores = self.score
        cuts = self.to_cut
        ols = self.overlap_length
        rls = self.read_length
        sups = self.support
        yak_arr = self.yak_m if hap == "m" else self.yak_p

        max_sup = 0.0
        min_err = 1e9
        min_cut = 1e9
        max_added = -1e18
        tmp = []

        for ei in valid_eids:
            v = int(dsts[ei])
            err = float(scores[ei])
            cut = float(cuts[ei])
            rl = max(float(rls[v]), 1.0)
            added = rl - float(ols[ei])
            sup = max(float(sups[v]), 0.0)
            if sup > max_sup:
                max_sup = sup
            if err < min_err:
                min_err = err
            if cut < min_cut:
                min_cut = cut
            if added > max_added:
                max_added = added
            tmp.append((v, err, cut, rl, added, sup))

        inv_sup = 1.0 / (max_sup + 1e-6) if max_sup > 0.0 else 0.0

        for i in range(n_c):
            v, err, cut, rl, added, sup = tmp[i]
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

            ym = float(yak_arr[v])
            is_tgt = 1.0 if ym > 0.0 else 0.0
            is_conf = 1.0 if ym < 0.0 else 0.0

            deg_norm, best_next_err, is_1d, is_2d = self._two_hop_stats(v, visited)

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

        return obs, mask, valid_eids


class MultiGraphDipGNNomeEnv(gym.Env):
    """
    Fast CSR Multi-Graph Semi-MDP environment cycling across multiple assembly graphs.
    Reward directly penalizes cross_chr, cross_strand, malicious, opposite-haplotype switches,
    and premature dead-ends while rewarding clean genomic extension.
    """

    metadata = {"render_modes": []}

    def __init__(self, graphs, max_out_degree=16, max_branch_steps=64, max_linear_hops=1024, seed=42):
        super().__init__()
        self.graphs = graphs
        self.max_out_degree = max_out_degree
        self.max_branch_steps = max_branch_steps
        self.max_linear_hops = max_linear_hops
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(max_out_degree, FEAT_DIM), dtype=np.float32
        )
        self.action_space = spaces.Discrete(max_out_degree)

        self._g = None
        self._hap = "m"
        self._curr = 0
        self._visited = set()
        self._branch_steps = 0
        self._total_bp = 0.0
        self._mis_count = 0
        self._switch_count = 0
        self._obs = np.zeros((max_out_degree, FEAT_DIM), dtype=np.float32)
        self._mask = np.zeros((max_out_degree,), dtype=bool)
        self._valid_eids = []

    def action_masks(self):
        return self._mask

    def _edge_penalty(self, ei):
        g = self._g
        v = int(g.dst[ei])
        yak_v = int(g.yak_m[v] if self._hap == "m" else g.yak_p[v])
        pen = 0.0
        is_mis = False
        is_sw = False

        if g.cross_chr[ei] == 1:
            pen -= 4.0
            is_mis = True
        elif g.malicious[ei] == 1 or g.cross_strand[ei] == 1:
            pen -= 3.0
            is_mis = True
        elif g.gt_bin[ei] == 0:
            pen -= 1.5
            is_mis = True

        if yak_v < 0:
            pen -= 2.0
            is_sw = True

        if g.gt_no_deadend[ei] == 1:
            pen -= 1.5

        return pen, is_mis, is_sw

    def _advance_linear(self):
        """Auto-walk forced 1-choice linear chains until branch point or dead end."""
        g = self._g
        added_bp = 0.0
        chain_pen = 0.0
        hops = 0
        while hops < self.max_linear_hops:
            valid_eids = g.get_valid_edge_indices(self._curr, self._visited, self.max_out_degree)
            if len(valid_eids) != 1:
                return valid_eids, added_bp, chain_pen
            ei = valid_eids[0]
            v = int(g.dst[ei])
            self._visited.add(v)
            self._visited.add(v ^ 1)
            self._curr = v
            added_bp += float(g.prefix_length[ei])
            pen, is_mis, is_sw = self._edge_penalty(ei)
            chain_pen += 0.5 * pen
            if is_mis:
                self._mis_count += 1
            if is_sw:
                self._switch_count += 1
            hops += 1
        return g.get_valid_edge_indices(self._curr, self._visited, self.max_out_degree), added_bp, chain_pen

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        for _ in range(200):
            g_idx = int(self.rng.integers(0, len(self.graphs)))
            self._g = self.graphs[g_idx]
            self._hap = "m" if int(self.rng.integers(0, 2)) == 0 else "p"
            starts = self._g.good_starts[self._hap]
            if len(starts) == 0:
                continue
            start_node = int(starts[int(self.rng.integers(0, len(starts)))])
            self._curr = start_node
            self._visited = {start_node, start_node ^ 1}
            self._branch_steps = 0
            self._total_bp = float(self._g.read_length[start_node])
            self._mis_count = 0
            self._switch_count = 0

            valid_eids, bp, _ = self._advance_linear()
            self._total_bp += bp
            if len(valid_eids) >= 2:
                self._obs, self._mask, self._valid_eids = self._g.build_aligned_obs_and_mask(
                    self._curr, self._hap, self._visited, self.max_out_degree
                )
                if np.any(self._mask):
                    return self._obs.copy(), {}

        self._mask[:] = False
        self._mask[0] = True
        return self._obs.copy(), {}

    def step(self, action):
        act = int(action)
        if act < 0 or act >= len(self._valid_eids):
            act = 0

        g = self._g
        ei = self._valid_eids[act]
        v = int(g.dst[ei])
        self._visited.add(v)
        self._visited.add(v ^ 1)
        self._curr = v
        self._branch_steps += 1

        step_bp = float(g.prefix_length[ei])
        pen, is_mis, is_sw = self._edge_penalty(ei)
        if is_mis:
            self._mis_count += 1
        if is_sw:
            self._switch_count += 1

        clean_bonus = 0.3 if (not is_mis and not is_sw and g.gt_no_deadend[ei] == 0) else 0.0

        next_valid, chain_bp, chain_pen = self._advance_linear()
        step_bp += chain_bp
        self._total_bp += step_bp

        len_reward = min(step_bp / 200000.0, 2.0) if (not is_mis and not is_sw) else 0.0
        reward = len_reward + clean_bonus + pen + chain_pen

        terminated = False
        truncated = False
        dead_end = False

        if len(next_valid) == 0:
            terminated = True
            dead_end = True
            if self._total_bp < 2_000_000.0:
                reward -= 1.0
            self._obs = np.zeros((self.max_out_degree, FEAT_DIM), dtype=np.float32)
            self._mask = np.zeros((self.max_out_degree,), dtype=bool)
            self._mask[0] = True
            self._valid_eids = []
        else:
            if self._branch_steps >= self.max_branch_steps:
                truncated = True
            self._obs, self._mask, self._valid_eids = g.build_aligned_obs_and_mask(
                self._curr, self._hap, self._visited, self.max_out_degree
            )
            if not np.any(self._mask):
                terminated = True
                dead_end = True
                self._mask[0] = True

        info = {
            "total_bp": self._total_bp,
            "dead_end": dead_end,
            "mis_count": self._mis_count,
            "switch_count": self._switch_count,
            "branch_steps": self._branch_steps,
        }
        return self._obs.copy(), float(reward), terminated, truncated, info
