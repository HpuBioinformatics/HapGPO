
import os
import sys
import math
import random
from functools import lru_cache
import networkx as nx
import numpy as np
from tqdm import tqdm

DECODING_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DECODING_DIR)
for _p in (DECODING_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VARIANTS = {
    "V3": (False, False, 2.5),
    "V4-A": (True, False, 2.5),
    "V4-B": (False, True, 2.5),
    "V4-C": (True, True, 2.5),
    "V4-D": (True, True, 1.5),
    "V4-D-RL-PPO": (True, True, 1.5),
}


def _settings(config):
    variant = str(os.getenv("DIPGNOME_ABLATION_VARIANT",
                            config.get("ablation_variant", "V3"))).upper()
    if variant not in VARIANTS:
        raise ValueError(f"Invalid ablation variant: {variant}")
    cl, mamba, beta_multiplier = VARIANTS[variant]
    if variant in ("V4-D", "V4-D-RL-PPO"):
        beta_multiplier = float(os.getenv("DIPGNOME_BETA_D_FACTOR",
                                          config.get("beta_d_multiplier", 1.5)))
    use_ppo = (
        variant == "V4-D-RL-PPO"
        or str(config.get("walk_algorithm", "")).lower() == "ppo"
        or str(config.get("reduction", "")).lower() == "ppo"
    )
    return {
        "variant": variant,
        "use_ppo": use_ppo,
        "ppo_mode": str(os.getenv("DIPGNOME_PPO_MODE",
                                  config.get("ppo_mode", "guided_beam"))).lower(),
        "lambda_ppo": float(os.getenv("DIPGNOME_LAMBDA_PPO",
                                      config.get("lambda_ppo", 6.0))),
        "cl": cl,
        "mamba": mamba,
        "beta_multiplier": beta_multiplier,
        "width_multiplier": 2,
        "cl_weight": float(os.getenv("DIPGNOME_LAMBDA_CL",
                                     config.get("lambda_cl", 5.0))),
        "mamba_weight": float(os.getenv("DIPGNOME_LAMBDA_MAMBA",
                                        config.get("lambda_mamba", 5.0))),
        "seed": int(os.getenv("DIPGNOME_ABLATION_SEED",
                              config.get("ablation_seed", 42))),
        "ppo_weights": os.getenv("DIPGNOME_PPO_WEIGHTS",
                                 config.get("ppo_weights", "model_weights/ppo_bippo_32g_agent.zip")),
        "ppo_max_degree_path": os.getenv("DIPGNOME_PPO_MAX_DEGREE",
                                         config.get("ppo_max_degree_file", "model_weights/max_out_degree.txt")),
    }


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
        if not groups[h]:
            print(f"WARNING: No {h} anchors, using fallback direction.")
        center = np.mean(groups[h], axis=0) if groups[h] else np.array(fallback)
        anchors[h] = center / max(float(np.linalg.norm(center)), 1e-8)
    return anchors


def compute_contrastive_score(dst_data, target_hap, anchors):
    if anchors is None or target_hap not in ("m", "p"):
        return 0.0
    km = _k(dst_data, "kmer_count_m")
    kp = _k(dst_data, "kmer_count_p")
    total = km + kp
    if total <= 0.0:
        return 0.0
    inv_norm = 1.0 / max(math.hypot(km, kp), 1e-8)
    vx, vy = km * inv_norm, kp * inv_norm
    a_t = anchors[target_hap]
    a_o = anchors["p" if target_hap == "m" else "m"]
    raw = (vx * float(a_t[0]) + vy * float(a_t[1])) - (vx * float(a_o[0]) + vy * float(a_o[1]))
    confidence = min(1.0, total * 0.05) * abs(km - kp) / total
    val = raw * confidence
    if val < -1.0:
        return -1.0
    if val > 1.0:
        return 1.0
    return float(val)


@lru_cache(maxsize=4)
def _load_mamba(model_path, device, d_model, n_layers):
    import torch
    try:
        from decoding.mamba_model import PathMambaModel
    except ImportError:
        from mamba_model import PathMambaModel
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Mamba checkpoint not found: {model_path}")
    model = PathMambaModel(input_dim=4, d_model=d_model, n_layers=n_layers).to(device)
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Mamba loaded OK: {model_path} ({device})")
    return model


@lru_cache(maxsize=2)
def _load_ppo_agent(ppo_weights_path, max_degree_path):
    import torch
    from sb3_contrib import MaskablePPO
    from ppo_policy import MaskableCandidateEdgePolicy

    if not os.path.isfile(ppo_weights_path):
        raise FileNotFoundError(f"PPO weights not found: {ppo_weights_path}")
    if not os.path.isfile(max_degree_path):
        raise FileNotFoundError(f"PPO max_out_degree file not found: {max_degree_path}")
    with open(max_degree_path, "r") as f:
        max_out_degree = int(f.read().strip())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rl_model = MaskablePPO.load(
        ppo_weights_path,
        device=device,
        custom_objects={"policy_class": MaskableCandidateEdgePolicy},
    )
    rl_model.policy.eval()
    print(f"MaskablePPO (Permutation-Equivariant) loaded OK: {ppo_weights_path} (K={max_out_degree}, {device})")
    return rl_model, max_out_degree


def _ppo_log_probs(rl_model, obs, mask):
    """Compute masked log pi_theta(a | s) for all candidate slots in a single forward pass."""
    import torch
    policy = rl_model.policy
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=policy.device).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=policy.device).unsqueeze(0)
    with torch.inference_mode():
        feats = policy.extract_features(obs_t)
        logits = policy.action_net(policy.mlp_extractor.forward_actor(feats))
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        log_probs = torch.log_softmax(masked_logits, dim=-1)[0].cpu().numpy()
    return log_probs


def _ppo_log_probs_batch(rl_model, obs_batch, mask_batch, max_batch=2048):
    """Batched masked log pi_theta(a | s) across all branching beams in a chunk."""
    import torch
    policy = rl_model.policy
    n = obs_batch.shape[0]
    if n <= max_batch:
        obs_t = torch.from_numpy(obs_batch).to(policy.device)
        mask_t = torch.from_numpy(mask_batch).to(policy.device)
        with torch.inference_mode():
            feats = policy.extract_features(obs_t)
            logits = policy.action_net(policy.mlp_extractor.forward_actor(feats))
            masked_logits = logits.masked_fill(~mask_t, -1e9)
            lp = torch.log_softmax(masked_logits, dim=-1)
            if os.getenv("DIPGNOME_PPO_CENTER", "1") != "0":
                lp = lp - lp.max(dim=-1, keepdim=True).values
            return lp.cpu().numpy()
    out = np.empty((n, obs_batch.shape[1]), dtype=np.float32)
    with torch.inference_mode():
        for b0 in range(0, n, max_batch):
            b1 = min(b0 + max_batch, n)
            obs_t = torch.from_numpy(obs_batch[b0:b1]).to(policy.device)
            mask_t = torch.from_numpy(mask_batch[b0:b1]).to(policy.device)
            feats = policy.extract_features(obs_t)
            logits = policy.action_net(policy.mlp_extractor.forward_actor(feats))
            masked_logits = logits.masked_fill(~mask_t, -1e9)
            lp = torch.log_softmax(masked_logits, dim=-1)
            if os.getenv("DIPGNOME_PPO_CENTER", "1") != "0":
                lp = lp - lp.max(dim=-1, keepdim=True).values
            out[b0:b1] = lp.cpu().numpy()
    return out


class MambaEdgeScorer:
    def __init__(self, graph, config):
        import torch
        self.graph = graph
        self.device = str(config.get("mamba_device", os.getenv(
            "DIPGNOME_MAMBA_DEVICE",
            "cuda" if torch.cuda.is_available() else "cpu")))
        path = str(os.getenv("DIPGNOME_MAMBA_WEIGHTS",
                             config.get("mamba_weights",
                                        config.get("mamba_model_path",
                                                   "model_weights/path_mamba_ic002_trained.pt"))))
        if not os.path.isabs(path) and not os.path.exists(path):
            repo_cand = os.path.join(REPO_ROOT, path)
            if os.path.exists(repo_cand):
                path = repo_cand
        self.window = int(config.get("mamba_window", 30))
        self.min_window = int(config.get("mamba_min_window", 5))
        self.temperature = float(config.get("mamba_temperature", 5.0))
        if self.window < self.min_window or self.min_window < 2:
            raise ValueError("Invalid Mamba window length")
        if self.temperature <= 0:
            raise ValueError("Mamba temperature must be > 0")
        self.model = _load_mamba(os.path.abspath(path), self.device,
                                 int(config.get("mamba_d_model", 128)),
                                 int(config.get("mamba_n_layers", 3)))
        self.feature_cache = {}

    def features(self, node):
        arr = self.feature_cache.get(node)
        if arr is None:
            data = self.graph.nodes[node]
            arr = np.array([
                _k(data, "kmer_count_m"), _k(data, "kmer_count_p"),
                float(data.get("read_length", 1000.0)) / 10000.0,
                float(self.graph.out_degree(node)) / 5.0,
            ], dtype=np.float32)
            self.feature_cache[node] = arr
        return arr

    def score_next(self, path, candidates):
        if not candidates:
            return []
        if len(path) + 1 < self.min_window:
            return [0.0] * len(candidates)
        return self.score_batch([(path, candidates)])[0]

    def score_batch(self, path_cand_pairs, max_batch=2048):
        """Batched numpy-buffered Mamba scoring across all beams & lockstep samples."""
        results = [[0.0] * len(cands) for _, cands in path_cand_pairs]
        groups = {}
        for idx, (path, cands) in enumerate(path_cand_pairs):
            if not cands or len(path) + 1 < self.min_window:
                continue
            prefix = path[-(self.window - 1):]
            groups.setdefault(len(prefix), []).append((idx, prefix, cands))
        if not groups:
            return results

        import torch
        inv_t = 1.0 / self.temperature
        feat_fn = self.features

        for plen, items in groups.items():
            total_seqs = sum(len(cands) for _, _, cands in items)
            arr = np.empty((total_seqs, plen + 1, 4), dtype=np.float32)
            spans = []
            row = 0
            for idx, prefix, cands in items:
                p_mat = np.stack([feat_fn(n) for n in prefix], axis=0)
                n_c = len(cands)
                end = row + n_c
                arr[row:end, :-1] = p_mat
                for k, dst in enumerate(cands):
                    arr[row + k, -1] = feat_fn(dst)
                spans.append((idx, row, end))
                row = end

            logits = []
            with torch.inference_mode():
                for b0 in range(0, total_seqs, max_batch):
                    x = torch.from_numpy(arr[b0:b0 + max_batch]).to(self.device)
                    out = self.model(x)
                    if not isinstance(out, torch.Tensor) or out.numel() != x.shape[0]:
                        raise RuntimeError(f"Mamba must return 1 logit per path, got {getattr(out, 'shape', None)}")
                    logits.extend(out.reshape(-1).float().cpu().tolist())

            if not all(math.isfinite(v) for v in logits):
                raise FloatingPointError("Nonfinite Mamba logit")
            scaled = [math.tanh(v * inv_t) for v in logits]
            for idx, start, end in spans:
                results[idx] = scaled[start:end]
        return results


def compute_beam_edge_score(nx_graph, src, dst, data, hap=None, graphic_preds=None,
                            alpha=0.00001, beta=10, gamma=10, thr_graphic=None,
                            anchors=None, mamba_model=None, current_path=None,
                            lambda_cl=0.0, lambda_mamba=0.0, mamba_value=None,
                            score_attr="score"):
    read_length = float(nx_graph.nodes[dst]["read_length"])
    if read_length <= 0:
        raise ValueError(f"read_length <= 0 for node {dst}")
    added = read_length - float(data["overlap_length"])
    fraction = added / read_length
    penalty = 0.0
    if hap in ("m", "p"):
        if graphic_preds is None:
            not_hap = "p" if hap == "m" else "m"
            penalty = beta * _k(nx_graph.nodes[dst], f"kmer_count_{not_hap}") * fraction
        else:
            if thr_graphic is None:
                raise ValueError("thr_graphic required with graphic_preds")
            pred = float(graphic_preds[dst])
            if pred < -float(thr_graphic):
                penalty = -pred * beta
    score = alpha * added - penalty - (gamma * float(data[score_attr])) ** 2
    if anchors is not None and lambda_cl:
        score += lambda_cl * compute_contrastive_score(nx_graph.nodes[dst], hap, anchors)
    if lambda_mamba:
        if mamba_value is not None:
            score += lambda_mamba * mamba_value
        elif mamba_model is not None and current_path is not None:
            score += lambda_mamba * mamba_model.score_next(current_path, [dst])[0]
    return float(score)


def compute_graph_wrong_kmer_fraction(nx_graph, hap):
    if hap not in ("m", "p"):
        return 0.0
    other = "p" if hap == "m" else "m"
    wrong = sum(_k(d, f"kmer_count_{other}") for _, d in nx_graph.nodes(data=True))
    length = sum(float(d.get("read_length", 0)) for _, d in nx_graph.nodes(data=True))
    return wrong / length if length > 0 else 0.0


def sample_edges(nx_graph, hap, sample_size, sampling_by_score=False,
                 score_attr="score", largest_component_only=False, rng=None):
    rng = rng or random
    if sample_size <= 0:
        return []
    edges = list(nx_graph.edges())
    if hap in ("m", "p"):
        edges = [(u, v) for u, v in edges
                 if nx_graph.nodes[u][f"yak_{hap}"] != -1
                 and nx_graph.nodes[v][f"yak_{hap}"] != -1]
    if largest_component_only and edges:
        largest = max(nx.weakly_connected_components(nx_graph),
                      key=lambda nodes: sum(float(nx_graph.nodes[n].get("read_length", 0)) for n in nodes))
        edges = [(u, v) for u, v in edges if u in largest and v in largest]
    if not edges:
        return []
    if not sampling_by_score:
        return edges if len(edges) <= sample_size else rng.sample(edges, sample_size)
    pairs = [((u, v), float(nx_graph[u][v].get(score_attr, 0))) for u, v in edges]
    pairs = [(edge, w) for edge, w in pairs if w > 0 and math.isfinite(w)]
    if len(pairs) <= sample_size:
        return [edge for edge, _ in pairs]
    keys = [(-math.log(max(rng.random(), 1e-12)) / w, edge) for edge, w in pairs]
    keys.sort(key=lambda e: e[0])
    return [edge for _, edge in keys[:sample_size]]


def merge_beams(beam1, beam2, common_node, nx_graph, score_attr="score",
                hap=None, graphic_preds=None, alpha=0.00001,
                beta=10, gamma=10, thr_graphic=None):
    return beam1 if beam1[2] >= beam2[2] else beam2


def walk_ppo_pure(nx_graph, start_node, extractor, rl_model, hap=None, visited=None, trace=None):
    """Pure single-path (B=1) deterministic traversal using Permutation-Equivariant MaskablePPO."""
    if start_node not in nx_graph:
        return [], 0.0, set()

    vis = _include_rc(set(visited or ()) | {start_node})
    path = [start_node]
    length = 0.0

    while True:
        curr = path[-1]
        valid = extractor.get_valid_candidates(curr, vis)
        if not valid:
            break

        if len(valid) == 1:
            u, v, data = valid[0]
        else:
            if trace is not None:
                trace["branch_steps"] += 1
            obs, mask, valid = extractor.build_obs_and_mask(curr, hap, vis, path=path)
            if not np.any(mask):
                break
            log_probs = _ppo_log_probs(rl_model, obs, mask)
            action = int(np.argmax(log_probs))
            if action >= len(valid):
                break
            u, v, data = valid[action]

        path.append(v)
        length += float(data.get("prefix_length", 0.0))
        vis = _include_rc(vis | {v})
        transitive = set(nx_graph.successors(curr)) & set(nx_graph.predecessors(v))
        vis.update(_include_rc(transitive))

    return path, length, vis


def _reconstruct_vis(nx_graph, initial_visited, path):
    vis = set(initial_visited)
    succ_map = nx_graph._succ
    pred_map = nx_graph._pred
    for u, v in zip(path, path[1:]):
        vis.add(v)
        rc_v = _rc(v)
        if rc_v is not None:
            vis.add(rc_v)
        for t in (succ_map[u].keys() & pred_map[v].keys()):
            vis.add(t)
            rc_t = _rc(t)
            if rc_t is not None:
                vis.add(rc_t)
    return vis


def walk_beamsearch_batch(nx_graph, start_vis_pairs, hap=None, score_attr="score",
                          beam_width=3, use_best_intermediate=True,
                          graphic_preds=None, alpha=0.00001, beta=10, gamma=10,
                          thr_graphic=None, *, settings=None, anchors=None,
                          mamba_model=None, ppo_model=None, ppo_extractor=None,
                          trace=None, chunk_size=32, desc=None):
    """
    Mathematically equivalent lockstep-batched Beam Search across multiple start nodes.
    - Batches Mamba & PPO GPU calls across all branching beams in a chunk (100x+ fewer GPU launches).
    - Zero-copy in-place visited updates on linear (non-branching) steps.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    settings = settings or _settings({})
    n_total = len(start_vis_pairs)
    results = [([], 0, set()) for _ in range(n_total)]
    if n_total == 0:
        return results

    succ_map = nx_graph._succ
    pred_map = nx_graph._pred
    use_cl_cfg = settings["cl"] and hap in ("m", "p")
    use_mamba_cfg = settings["mamba"] and hap in ("m", "p") and mamba_model is not None
    use_ppo_cfg = ppo_model is not None and ppo_extractor is not None and settings["lambda_ppo"] != 0.0
    lambda_ppo = settings["lambda_ppo"]
    lambda_cl = settings["cl_weight"]
    lambda_mamba = settings["mamba_weight"]
    beta_mult = settings["beta_multiplier"]

    pbar = tqdm(total=n_total, desc=desc) if desc else None

    for c0 in range(0, n_total, chunk_size):
        c1 = min(c0 + chunk_size, n_total)
        c_len = c1 - c0

        beams_list = [None] * c_len
        init_vis_store = [None] * c_len
        best_inter = [None] * c_len
        done = [False] * c_len

        for i in range(c_len):
            start_node, visited = start_vis_pairs[c0 + i]
            if start_node not in nx_graph:
                done[i] = True
                continue
            iv = _include_rc(set(visited or ()) | {start_node})
            init_vis_store[i] = iv
            beams_list[i] = [([start_node], iv.copy(), 0.0, 0.0, 0)]

        while True:
            active_tasks = [i for i in range(c_len) if not done[i]]
            if not active_tasks:
                break

            next_beams_map = {i: [] for i in active_tasks}
            expanded_map = {i: False for i in active_tasks}
            complex_map = {i: False for i in active_tasks}

            active_items = []
            mamba_reqs = []
            mamba_slots = []

            # Phase 1: Collect valid expansions across all active samples in the chunk
            for ti in active_tasks:
                for path, vis, total_score, length, count in beams_list[ti]:
                    curr = path[-1]
                    nbr_dict = succ_map.get(curr)
                    if not nbr_dict:
                        next_beams_map[ti].append((path, vis, total_score, length, count))
                        continue
                    valid = [(curr, v, d) for v, d in nbr_dict.items() if v not in vis]
                    if not valid:
                        next_beams_map[ti].append((path, vis, total_score, length, count))
                        continue

                    is_branch = len(valid) > 1
                    if is_branch:
                        complex_map[ti] = True
                        if trace is not None:
                            trace["branch_steps"] += 1

                    cl_on = is_branch and use_cl_cfg
                    m_on = is_branch and use_mamba_cfg
                    if trace is not None:
                        if cl_on:
                            trace["cl_candidates"] += len(valid)
                        if m_on and len(path) + 1 >= mamba_model.min_window:
                            trace["mamba_candidates"] += len(valid)

                    slot = len(active_items)
                    active_items.append((ti, path, vis, total_score, length, count, curr, valid, is_branch, cl_on, m_on))
                    if m_on:
                        mamba_reqs.append((path, [v for _, v, _ in valid]))
                        mamba_slots.append(slot)

            if not active_items:
                break

            # Phase 2: One batched Mamba GPU pass for the whole chunk
            m_values_by_slot = [None] * len(active_items)
            if mamba_reqs:
                batched_m = mamba_model.score_batch(mamba_reqs)
                for slot, vals in zip(mamba_slots, batched_m):
                    m_values_by_slot[slot] = vals

            # Phase 3: One batched PPO GPU pass for all branching beams in the chunk
            ppo_bonus_by_slot = {}
            if use_ppo_cfg:
                obs_batch = []
                mask_batch = []
                ppo_meta = []
                max_deg = ppo_extractor.max_out_degree
                for slot, item in enumerate(active_items):
                    _, path, vis, _, _, _, curr, valid, is_branch, _, _ = item
                    if not is_branch:
                        continue
                    if len(valid) <= max_deg:
                        pre_m = m_values_by_slot[slot] if m_values_by_slot[slot] is not None else [0.0] * len(valid)
                        obs, mask, ppo_valid = ppo_extractor.build_obs_and_mask(
                            curr, hap, vis, path=path, precomputed_mamba=pre_m, precomputed_valid=valid
                        )
                    else:
                        obs, mask, ppo_valid = ppo_extractor.build_obs_and_mask(
                            curr, hap, vis, path=path, precomputed_mamba=None
                        )
                    if np.any(mask):
                        obs_batch.append(obs)
                        mask_batch.append(mask)
                        ppo_meta.append((slot, ppo_valid))

                if obs_batch:
                    lps_batch = _ppo_log_probs_batch(
                        ppo_model, np.stack(obs_batch, axis=0), np.stack(mask_batch, axis=0)
                    )
                    for (slot, ppo_valid), lps in zip(ppo_meta, lps_batch):
                        ppo_bonus_by_slot[slot] = {pv: float(lps[idx]) for idx, (_, pv, _) in enumerate(ppo_valid)}
                    if trace is not None:
                        trace["ppo_branches"] = trace.get("ppo_branches", 0) + len(ppo_meta)

            # Phase 4: Score and expand with zero-copy in-place visited updates on linear steps
            for slot, (ti, path, vis, total_score, length, count, curr, valid, is_branch, cl_on, m_on) in enumerate(active_items):
                local_limit = beam_width * 2 if is_branch else 1
                dynamic_beta = beta * beta_mult if is_branch else beta
                m_values = m_values_by_slot[slot] if m_values_by_slot[slot] is not None else [0.0] * len(valid)
                ppo_bonus_map = ppo_bonus_by_slot.get(slot)

                if len(valid) == 1:
                    u, v, data = valid[0]
                    edge_score = compute_beam_edge_score(
                        nx_graph, u, v, data, hap, graphic_preds,
                        alpha, dynamic_beta, gamma, thr_graphic,
                        anchors=None, lambda_cl=0.0, lambda_mamba=0.0,
                        mamba_value=0.0, score_attr=score_attr,
                    )
                    chosen = [(u, v, data, edge_score)]
                else:
                    ranked = []
                    for (u, v, data), m_val in zip(valid, m_values):
                        s = compute_beam_edge_score(
                            nx_graph, u, v, data, hap, graphic_preds,
                            alpha, dynamic_beta, gamma, thr_graphic,
                            anchors=anchors if cl_on else None,
                            lambda_cl=lambda_cl if cl_on else 0.0,
                            lambda_mamba=lambda_mamba if m_on else 0.0,
                            mamba_value=m_val,
                            score_attr=score_attr,
                        )
                        if ppo_bonus_map is not None and v in ppo_bonus_map:
                            s += lambda_ppo * ppo_bonus_map[v]
                        ranked.append((u, v, data, s))
                    ranked.sort(key=lambda item: item[3], reverse=True)
                    chosen = ranked[:local_limit]

                expanded_map[ti] = True
                curr_succ_keys = succ_map[curr].keys()
                nb_ti = next_beams_map[ti]
                n_chosen = len(chosen)

                # Copy vis for children 1..n-1 first, then reuse vis in-place for child 0
                vis_targets = [vis] + [vis.copy() for _ in range(n_chosen - 1)]
                for (u, v, data, edge_score), c_vis in zip(chosen, vis_targets):
                    c_vis.add(v)
                    rc_v = _rc(v)
                    if rc_v is not None:
                        c_vis.add(rc_v)
                    for t in (curr_succ_keys & pred_map[v].keys()):
                        c_vis.add(t)
                        rc_t = _rc(t)
                        if rc_t is not None:
                            c_vis.add(rc_t)
                    nb_ti.append(
                        (path + [v], c_vis, total_score + edge_score,
                         length + float(data["prefix_length"]), count + 1)
                    )

            # Phase 5: Prune beams per sample
            for ti in active_tasks:
                if not expanded_map[ti]:
                    done[ti] = True
                    continue
                nb = next_beams_map[ti]
                nb.sort(key=lambda b: b[2], reverse=True)
                limit = beam_width * 2 if complex_map[ti] else beam_width
                beams_list[ti] = nb[:limit]
                if use_best_intermediate:
                    eligible = [b for b in beams_list[ti] if b[4] >= 2]
                    if eligible:
                        cand = max(eligible, key=lambda b: b[2])
                        if best_inter[ti] is None or cand[2] > best_inter[ti][1]:
                            best_inter[ti] = (cand[0], cand[2], cand[3], cand[4])

        # Finalize winners for this chunk
        for i in range(c_len):
            bs = beams_list[i]
            if not bs:
                continue
            winner = max(bs, key=lambda b: b[2])
            bi = best_inter[i]
            if use_best_intermediate and bi is not None and bi[1] > winner[2]:
                w_path, w_len = bi[0], bi[2]
                w_vis = _reconstruct_vis(nx_graph, init_vis_store[i], w_path)
            else:
                w_path, w_len, w_vis = winner[0], winner[3], winner[1]
            results[c0 + i] = (w_path, w_len, w_vis)

        if pbar is not None:
            pbar.update(c_len)

    if pbar is not None:
        pbar.close()
    return results


def walk_beamsearch(nx_graph, start_node, hap=None, score_attr="score",
                    beam_width=3, use_best_intermediate=True, visited=None,
                    graphic_preds=None, alpha=0.00001, beta=10, gamma=10,
                    thr_graphic=None, *, settings=None, anchors=None,
                    mamba_model=None, ppo_model=None, ppo_extractor=None, trace=None):
    return walk_beamsearch_batch(
        nx_graph, [(start_node, visited)], hap=hap, score_attr=score_attr,
        beam_width=beam_width, use_best_intermediate=use_best_intermediate,
        graphic_preds=graphic_preds, alpha=alpha, beta=beta, gamma=gamma,
        thr_graphic=thr_graphic, settings=settings, anchors=anchors,
        mamba_model=mamba_model, ppo_model=ppo_model, ppo_extractor=ppo_extractor,
        trace=trace, chunk_size=1,
    )[0]


def _path_is_valid(graph, path):
    return bool(path) and all(graph.has_edge(u, v) for u, v in zip(path, path[1:]))


def get_walk(nx_graph, hap, config, random_mode=False,
             walk_mode=None, graphic_preds=None):
    """V2-compatible entry point; supports Beam Search, Pure PPO, and Lockstep-Batched PPO-Guided Beam Search."""
    if walk_mode is None:
        walk_mode = "random" if random_mode else "greedy"
    s = _settings(config)

    if not s["use_ppo"]:
        if s["mamba"] and s["mamba_weight"] == 0:
            raise ValueError("Mamba variant selected with zero mamba weight")
        if s["cl"] and s["cl_weight"] == 0:
            raise ValueError("CL variant selected with zero CL weight")

    reverse_graph = nx_graph.reverse(copy=False)
    anchors = identify_global_anchors(nx_graph) if (s["cl"] or s["use_ppo"]) else None
    mamba = MambaEdgeScorer(nx_graph, config) if s["mamba"] else None

    ppo_model = None
    ppo_ext_fwd = None
    ppo_ext_bwd = None

    if s["use_ppo"]:
        from rl_env import CandidateFeatureExtractor
        _ppo_w = s["ppo_weights"]
        if not os.path.isabs(_ppo_w) and not os.path.exists(_ppo_w) and os.path.exists(os.path.join(REPO_ROOT, _ppo_w)):
            _ppo_w = os.path.join(REPO_ROOT, _ppo_w)
        _ppo_k = s["ppo_max_degree_path"]
        if not os.path.isabs(_ppo_k) and not os.path.exists(_ppo_k) and os.path.exists(os.path.join(REPO_ROOT, _ppo_k)):
            _ppo_k = os.path.join(REPO_ROOT, _ppo_k)
        ppo_model, max_out_degree = _load_ppo_agent(
            os.path.abspath(_ppo_w),
            os.path.abspath(_ppo_k),
        )
        ppo_ext_fwd = CandidateFeatureExtractor(
            nx_graph, max_out_degree=max_out_degree, anchors=anchors, mamba_scorer=mamba
        )
        ppo_ext_bwd = CandidateFeatureExtractor(
            reverse_graph, max_out_degree=max_out_degree, anchors=anchors, mamba_scorer=mamba
        )
        print(
            f"[{s['variant']}] PPO Mode={s['ppo_mode']} | hap={hap}, K={max_out_degree}, "
            f"lambda_ppo={s['lambda_ppo']}, CL={s['cl']}, Mamba={s['mamba']}"
        )
    else:
        print(
            f"[{s['variant']}] beam_width_factor=2, beta_branch_factor={s['beta_multiplier']}, "
            f"base_beta={config['beta']}, beam_width={config['beam_width']}, "
            f"CL={s['cl']}, Mamba={s['mamba']}"
        )

    rng = random.Random(s["seed"])
    sampled = sample_edges(
        nx_graph, hap, config["sample_size"],
        sampling_by_score=config["sample_by_score"],
        score_attr="score", rng=rng,
    )
    if not sampled:
        print(f"[{s['variant']}] No candidate edges.")
        return [], 0

    best_path, best_length = [], 0.0
    trace = {"branch_steps": 0, "cl_candidates": 0, "mamba_candidates": 0,
             "ppo_branches": 0, "invalid_paths": 0}

    is_pure_ppo = s["use_ppo"] and s["ppo_mode"] == "pure"
    desc_str = f"{s['variant']} ({s['ppo_mode']})" if s["use_ppo"] else f"{s['variant']} beam search"

    if is_pure_ppo:
        for src, dst in tqdm(sampled, desc=desc_str):
            init_vis = _include_rc({src})
            forward, _, forward_vis = walk_ppo_pure(
                nx_graph, dst, ppo_ext_fwd, ppo_model, hap=hap, visited=init_vis, trace=trace
            )
            if not forward:
                continue
            rc_src = _rc(src)
            oriented = rc_src is not None and rc_src in nx_graph
            back_graph = nx_graph if oriented else reverse_graph
            back_start = rc_src if oriented else src
            active_bwd_ext = ppo_ext_fwd if oriented else ppo_ext_bwd
            backward, _, _ = walk_ppo_pure(
                back_graph, back_start, active_bwd_ext, ppo_model,
                hap=hap, visited=forward_vis, trace=trace,
            )
            left = ([_rc(n) for n in backward[::-1]] if oriented else backward[::-1]) if backward else [src]
            if any(n is None for n in left):
                trace["invalid_paths"] += 1
                continue
            candidate = left + forward
            if not _path_is_valid(nx_graph, candidate):
                trace["invalid_paths"] += 1
                continue
            assembled_len = (
                sum(float(nx_graph[u][v]["prefix_length"]) for u, v in zip(candidate, candidate[1:]))
                + float(nx_graph.nodes[candidate[-1]]["read_length"])
            )
            if assembled_len > best_length:
                best_path, best_length = candidate, assembled_len
    else:
        chunk_size = int(os.getenv("DIPGNOME_BEAM_CHUNK", "32"))
        fwd_tasks = [(dst, _include_rc({src})) for src, dst in sampled]
        fwd_results = walk_beamsearch_batch(
            nx_graph, fwd_tasks, hap=hap, score_attr="score",
            beam_width=config["beam_width"],
            use_best_intermediate=config["beam_intermediate"],
            graphic_preds=graphic_preds,
            alpha=config["alpha"], beta=config["beta"],
            gamma=config["gamma"], thr_graphic=config["thr_graphic"],
            settings=s, anchors=anchors, mamba_model=mamba,
            ppo_model=ppo_model, ppo_extractor=ppo_ext_fwd,
            trace=trace, chunk_size=chunk_size, desc=f"{desc_str} [fwd]",
        )

        bwd_oriented_idx, bwd_oriented_tasks = [], []
        bwd_rev_idx, bwd_rev_tasks = [], []
        for i, ((src, _), (fwd_path, _, fwd_vis)) in enumerate(zip(sampled, fwd_results)):
            if not fwd_path:
                continue
            rc_src = _rc(src)
            if rc_src is not None and rc_src in nx_graph:
                bwd_oriented_idx.append(i)
                bwd_oriented_tasks.append((rc_src, fwd_vis))
            else:
                bwd_rev_idx.append(i)
                bwd_rev_tasks.append((src, fwd_vis))

        bwd_map = {}
        if bwd_oriented_tasks:
            bwd_res = walk_beamsearch_batch(
                nx_graph, bwd_oriented_tasks, hap=hap, score_attr="score",
                beam_width=config["beam_width"],
                use_best_intermediate=config["beam_intermediate"],
                graphic_preds=graphic_preds,
                alpha=config["alpha"], beta=config["beta"],
                gamma=config["gamma"], thr_graphic=config["thr_graphic"],
                settings=s, anchors=anchors, mamba_model=mamba,
                ppo_model=ppo_model, ppo_extractor=ppo_ext_fwd,
                trace=trace, chunk_size=chunk_size, desc=f"{desc_str} [bwd]",
            )
            for idx, res in zip(bwd_oriented_idx, bwd_res):
                bwd_map[idx] = (True, res[0])

        if bwd_rev_tasks:
            bwd_res = walk_beamsearch_batch(
                reverse_graph, bwd_rev_tasks, hap=hap, score_attr="score",
                beam_width=config["beam_width"],
                use_best_intermediate=config["beam_intermediate"],
                graphic_preds=graphic_preds,
                alpha=config["alpha"], beta=config["beta"],
                gamma=config["gamma"], thr_graphic=config["thr_graphic"],
                settings=s, anchors=anchors, mamba_model=mamba,
                ppo_model=ppo_model, ppo_extractor=ppo_ext_bwd,
                trace=trace, chunk_size=chunk_size, desc=f"{desc_str} [bwd-rev]",
            )
            for idx, res in zip(bwd_rev_idx, bwd_res):
                bwd_map[idx] = (False, res[0])

        for i, ((src, _), (forward, _, _)) in enumerate(zip(sampled, fwd_results)):
            if not forward:
                continue
            oriented, backward = bwd_map.get(i, (False, []))
            if backward:
                left = [_rc(n) for n in backward[::-1]] if oriented else backward[::-1]
            else:
                left = [src]
            if any(n is None for n in left):
                trace["invalid_paths"] += 1
                continue
            candidate = left + forward
            if not _path_is_valid(nx_graph, candidate):
                trace["invalid_paths"] += 1
                continue
            assembled_len = (
                sum(float(nx_graph[u][v]["prefix_length"]) for u, v in zip(candidate, candidate[1:]))
                + float(nx_graph.nodes[candidate[-1]]["read_length"])
            )
            if assembled_len > best_length:
                best_path, best_length = candidate, assembled_len

    print(
        f"[{s['variant']}] best_length={best_length:.0f}, path_nodes={len(best_path)}, "
        f"branches={trace['branch_steps']}, CL_scores={trace['cl_candidates']}, "
        f"Mamba_scores={trace['mamba_candidates']}, PPO_branches={trace['ppo_branches']}, "
        f"invalid_paths={trace['invalid_paths']}"
    )
    return best_path, int(round(best_length))
