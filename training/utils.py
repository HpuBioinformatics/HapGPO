import yaml
import torch
import random
import numpy as np


def set_seed(seed=42):
    """Set random seed to enable reproducibility.

    Parameters
    ----------
    seed : int, optional
        A number used to set the random seed

    Returns
    -------
    None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_num_nodes_per_cluster(g, config):
    num_nodes_per_cluster_min = int(config['num_nodes_per_cluster'] * config['npc_lower_bound'])
    num_nodes_per_cluster_max = int(config['num_nodes_per_cluster'] * config['npc_upper_bound']) + 1
    num_nodes_for_g = torch.LongTensor(1).random_(num_nodes_per_cluster_min,
                                                  num_nodes_per_cluster_max).item()
    num_clusters = g.num_nodes() // num_nodes_for_g + 1
    return num_clusters


def create_dataset_dicts(data_config='dataset.yml'):
    with open(data_config) as file:
        config_file = yaml.safe_load(file)
    train_dataset = config_file['training']
    val_dataset = config_file['validation']

    full_dataset = {}
    for key, value in train_dataset.items():
        full_dataset[key] = value
    if val_dataset is not None:
        for key, value in val_dataset.items():
            if key in full_dataset:
                full_dataset[key] += value
            else:
                full_dataset[key] = value

    return full_dataset, val_dataset, train_dataset


def get_numbered_graphs(graph_dict, starting_counts=None):
    if graph_dict is None:
        return []
    numbered_graph_list = []
    if starting_counts is None:
        starting_counts = {}
    for chr, amount in graph_dict.items():
        if chr in starting_counts.keys():
            start_index = starting_counts[chr]
        else:
            start_index = 0
        for i in range(start_index, start_index + amount):
            chr_id = f'{chr.replace(".", "_")}_{i}'
            numbered_graph_list.append(chr_id)

    return numbered_graph_list


def extract_normalized_graph_features(g, return_rev: bool = False):
    """
    跨数据集尺度不变的节点基础特征 + 4 维几何/分叉竞争边特征：
    - 节点基础特征: support_norm, read_length_norm (整图非零中位数 log1p 归一化)
    - 4 维边特征 [E, 4]:
        0: overlap_length_norm  = log1p(ol / median_{>0}(ol))
        1: prefix_length_ratio  = clip(prefix_length / read_length[src], 0, 1)
        2: ol_rel_out           = ol(u,v) / max_{w in N+(u)} ol(u,w)
        3: ol_rel_in            = ol(u,v) / max_{w in N-(v)} ol(w,v)
    当 return_rev=True 时，额外返回反向图严格对称边特征 e_rev [E, 4]。
    """
    support = torch.nan_to_num(g.ndata["support"].float(), nan=0.0).clamp(min=0.0)
    nz_s = support[support > 0]
    med_s = nz_s.median().clamp(min=1e-6) if nz_s.numel() > 0 else torch.tensor(1.0, device=support.device)
    support_norm = torch.log1p(support / med_s)

    read_length = torch.nan_to_num(g.ndata["read_length"].float(), nan=0.0).clamp(min=0.0)
    nz_r = read_length[read_length > 0]
    med_r = nz_r.median().clamp(min=1.0) if nz_r.numel() > 0 else torch.tensor(100000.0, device=read_length.device)
    read_length_norm = torch.log1p(read_length / med_r)

    num_edges = g.num_edges()
    num_nodes = g.num_nodes()
    device = support.device
    if num_edges == 0:
        empty_e = torch.zeros((0, 4), dtype=torch.float32, device=device)
        if return_rev:
            return support_norm, read_length_norm, empty_e, empty_e.clone()
        return support_norm, read_length_norm, empty_e

    if "overlap_length" in g.edata:
        ol_raw = torch.nan_to_num(g.edata["overlap_length"].float(), nan=0.0).clamp(min=0.0)
    else:
        ol_raw = torch.zeros(num_edges, dtype=torch.float32, device=device)

    nz_ol = ol_raw[ol_raw > 0]
    med_ol = nz_ol.median().clamp(min=1.0) if nz_ol.numel() > 0 else torch.tensor(10000.0, device=device)
    ol_norm = torch.log1p(ol_raw / med_ol)

    src, dst = g.edges()
    src_idx = src.long()
    dst_idx = dst.long()

    src_len = read_length[src_idx].clamp(min=1.0)
    if "prefix_length" in g.edata:
        pref_raw = torch.nan_to_num(g.edata["prefix_length"].float(), nan=0.0).clamp(min=0.0)
    else:
        pref_raw = (src_len - ol_raw).clamp(min=0.0)
    pref_ratio = (pref_raw / src_len).clamp(0.0, 1.0)

    max_out_ol = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    max_out_ol.scatter_reduce_(0, src_idx, ol_raw, reduce="amax", include_self=True)
    ol_rel_out = (ol_raw / max_out_ol[src_idx].clamp(min=1.0)).clamp(0.0, 1.0)

    max_in_ol = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    max_in_ol.scatter_reduce_(0, dst_idx, ol_raw, reduce="amax", include_self=True)
    ol_rel_in = (ol_raw / max_in_ol[dst_idx].clamp(min=1.0)).clamp(0.0, 1.0)

    e_norm = torch.stack([ol_norm, pref_ratio, ol_rel_out, ol_rel_in], dim=-1)

    if return_rev:
        dst_len = read_length[dst_idx].clamp(min=1.0)
        pref_ratio_rev = ((dst_len - ol_raw).clamp(min=0.0) / dst_len).clamp(0.0, 1.0)
        e_rev = torch.stack([ol_norm, pref_ratio_rev, ol_rel_in, ol_rel_out], dim=-1)
        return support_norm, read_length_norm, e_norm, e_rev

    return support_norm, read_length_norm, e_norm
