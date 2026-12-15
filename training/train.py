import copy
import os
import random
import argparse
from datetime import datetime

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import dgl
import wandb

import utils
from GAM import GAMModel

try:
    from sklearn.metrics import average_precision_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def compute_pr_auc(y_true: torch.Tensor, y_prob: torch.Tensor) -> float:
    """计算 PR-AUC（若无 sklearn 则使用纯 PyTorch 精确计算）"""
    if y_true.numel() == 0 or y_true.sum().item() == 0:
        return 0.0
    if HAS_SKLEARN:
        return float(average_precision_score(y_true.numpy(), y_prob.numpy()))
    order = torch.argsort(y_prob, descending=True)
    y_sorted = y_true[order].float()
    tps = torch.cumsum(y_sorted, dim=0)
    ranks = torch.arange(1, y_sorted.numel() + 1, dtype=torch.float32)
    precisions = tps / ranks
    return float((precisions * y_sorted).sum().item() / y_sorted.sum().item())


class DualTaskSymmetryLoss(nn.Module):
    """
    双任务差异化对称损失：
    - Score Head (gt_bin):     Weighted SymBCE + 双向分叉点 Margin Ranking Loss
    - Cut Head   (malicious):  Focal Loss + 条件 Tversky Loss + 对称一致性损失
    """
    def __init__(
        self,
        pos_weight_gt_bin: torch.Tensor,
        sym_alpha: float = 0.1,
        ranking_weight: float = 0.2,
        ranking_margin: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.4,
        tversky_beta: float = 0.6,
        tversky_weight: float = 0.5,
    ):
        super().__init__()
        self.criterion_gt_bin = nn.BCEWithLogitsLoss(pos_weight=pos_weight_gt_bin)
        self.sym_alpha = sym_alpha
        self.ranking_weight = ranking_weight
        self.ranking_margin = ranking_margin

        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.tversky_weight = tversky_weight

    def _fork_ranking_loss(self, logits: torch.Tensor, labels: torch.Tensor, group_nodes: torch.Tensor) -> torch.Tensor:
        """
        在同时包含错误边(label=1)与正确边(label=0)的分叉节点上，
        强迫错误边 logit 高于正确边 logit 至少 ranking_margin。
        """
        pos_mask = labels > 0.5
        neg_mask = ~pos_mask
        if not (pos_mask.any() and neg_mask.any()):
            return logits.new_tensor(0.0)

        pos_nodes = group_nodes[pos_mask]
        neg_nodes = group_nodes[neg_mask]
        common_nodes = torch.unique(pos_nodes[torch.isin(pos_nodes, neg_nodes)])
        if common_nodes.numel() == 0:
            return logits.new_tensor(0.0)

        if common_nodes.numel() > 256:
            perm = torch.randperm(common_nodes.numel(), device=logits.device)[:256]
            common_nodes = common_nodes[perm]

        losses = []
        for u in common_nodes:
            u_mask = (group_nodes == u)
            u_logits = logits[u_mask]
            u_pos = labels[u_mask] > 0.5
            p_log = u_logits[u_pos].unsqueeze(1)
            n_log = u_logits[~u_pos].unsqueeze(0)
            losses.append(F.relu(self.ranking_margin - (p_log - n_log)).mean())
        return torch.stack(losses).mean()

    def _focal_tversky_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        targets_fp32 = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits_fp32, targets_fp32, reduction="none")
        probs = torch.sigmoid(logits_fp32)
        p_t = probs * targets_fp32 + (1.0 - probs) * (1.0 - targets_fp32)
        alpha_t = self.focal_alpha * targets_fp32 + (1.0 - self.focal_alpha) * (1.0 - targets_fp32)
        focal = (alpha_t * ((1.0 - p_t) ** self.focal_gamma) * bce).mean()

        if targets_fp32.sum() > 0:
            tp = (probs * targets_fp32).sum()
            fp = (probs * (1.0 - targets_fp32)).sum()
            fn = ((1.0 - probs) * targets_fp32).sum()
            tversky_idx = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
            tversky = 1.0 - tversky_idx
            return focal + self.tversky_weight * tversky

        return focal

    def forward(
        self,
        predictions_gt_bin: torch.Tensor,
        rev_predictions_gt_bin: torch.Tensor,
        labels_gt_bin: torch.Tensor,
        predictions_malicious: torch.Tensor,
        rev_predictions_malicious: torch.Tensor,
        labels_malicious: torch.Tensor,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
    ):
        labels_gt_bin = labels_gt_bin.float()
        labels_malicious = labels_malicious.float()

        bce_org = self.criterion_gt_bin(predictions_gt_bin.float(), labels_gt_bin)
        bce_rev = self.criterion_gt_bin(rev_predictions_gt_bin.float(), labels_gt_bin)
        sym_gt = torch.abs(predictions_gt_bin.float() - rev_predictions_gt_bin.float()).mean()

        loss_gt_bin = bce_org + bce_rev + self.sym_alpha * sym_gt
        if self.ranking_weight > 0.0:
            rank_fwd = self._fork_ranking_loss(predictions_gt_bin.float(), labels_gt_bin, src_nodes)
            rank_rev = self._fork_ranking_loss(rev_predictions_gt_bin.float(), labels_gt_bin, dst_nodes)
            loss_gt_bin = loss_gt_bin + self.ranking_weight * 0.5 * (rank_fwd + rank_rev)

        cut_org = self._focal_tversky_loss(predictions_malicious, labels_malicious)
        cut_rev = self._focal_tversky_loss(rev_predictions_malicious, labels_malicious)
        sym_mal = torch.abs(predictions_malicious.float() - rev_predictions_malicious.float()).mean()
        loss_malicious = cut_org + cut_rev + self.sym_alpha * sym_mal

        total_loss = loss_gt_bin + loss_malicious
        return total_loss, loss_gt_bin, loss_malicious


def normalize_graph_features(g):
    """调用 utils 中统一的 4 维节点/边特征提取（同时返回反向图对称边特征）。"""
    return utils.extract_normalized_graph_features(g, return_rev=True)


def get_edge_labels(g, edge_ids=None):
    """
    统一提取边级监督标签（兼容官方 i002c_v04 与自建 i002c_v07）：
    - y_bin=1 表示错误边（高分剪枝，与 decoding/GMP_Graph_Pruning.py 极性一致）
      官方 i002c_v04 中 gt_bin==1 为正确边，因此取 (gt_bin == 0)
    - y_malicious=1 表示恶意边（官方定义为 cross_strand + cross_chr）
    """
    if 'gt_bin' in g.edata:
        gt_bin_raw = g.edata['gt_bin'] if edge_ids is None else g.edata['gt_bin'][edge_ids]
        y_bin = (gt_bin_raw == 0).float()
    else:
        n_e = g.num_edges()
        skip = g.edata.get('skip', torch.zeros(n_e))
        unknown = g.edata.get('unknown', torch.zeros(n_e))
        cross_strand = g.edata.get('cross_strand', torch.zeros(n_e))
        cross_chr = g.edata.get('cross_chr', torch.zeros(n_e))
        if edge_ids is not None:
            skip = skip[edge_ids]
            unknown = unknown[edge_ids]
            cross_strand = cross_strand[edge_ids]
            cross_chr = cross_chr[edge_ids]
        y_bin = ((skip + unknown + cross_strand + cross_chr) > 0).float()

    if 'malicious' in g.edata:
        mal_raw = g.edata['malicious'] if edge_ids is None else g.edata['malicious'][edge_ids]
        y_malicious = (mal_raw > 0).float()
    else:
        n_e = g.num_edges()
        cross_chr = g.edata.get('cross_chr', torch.zeros(n_e))
        cross_strand = g.edata.get('cross_strand', torch.zeros(n_e))
        if edge_ids is not None:
            cross_chr = cross_chr[edge_ids]
            cross_strand = cross_strand[edge_ids]
        y_malicious = ((cross_chr + cross_strand) > 0).float()

    return y_bin, y_malicious


def prepare_subgraph(g, sub_g, device, support_norm, read_length_norm, e_norm, e_rev_norm, augment=False):
    """
    适配 CPU 版 DGL：在 CPU 完成子图索引与度数提取，仅将张量移至 GPU。
    同时构造反向图对应的对称节点特征 pe_rev 与边特征 e_rev。
    """
    edge_ids = sub_g.edata['_ID']
    node_ids = sub_g.ndata['_ID']

    e = e_norm[edge_ids]
    e_rev = e_rev_norm[edge_ids]
    pe_in = sub_g.in_degrees().float().unsqueeze(1)
    pe_out = sub_g.out_degrees().float().unsqueeze(1)

    support = support_norm[node_ids]
    read_length = read_length_norm[node_ids]

    if augment:
        s_scale = 0.85 + 0.30 * random.random()
        r_scale = 0.85 + 0.30 * random.random()
        support = (support * s_scale + 0.03 * torch.randn_like(support)).clamp(min=0.0)
        read_length = (read_length * r_scale + 0.03 * torch.randn_like(read_length)).clamp(min=0.0)

    y_bin, y_malicious = get_edge_labels(g, edge_ids)

    pe = torch.cat((pe_in, pe_out, support.unsqueeze(1), read_length.unsqueeze(1)), dim=1)
    pe_rev = torch.cat((pe_out, pe_in, support.unsqueeze(1), read_length.unsqueeze(1)), dim=1)
    return sub_g, e.to(device), e_rev.to(device), pe.to(device), pe_rev.to(device), y_bin.to(device), y_malicious.to(device)


def compute_binary_stats(metrics_dict):
    tp, fp, fn, tn = metrics_dict['tp'], metrics_dict['fp'], metrics_dict['fn'], metrics_dict['tn']
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return precision, recall, f1, fpr, fnr


def train(model, data_path, train_selection, valid_selection, device, config,
          diploid=False, mode='default', loss_weight_gt_bin=1.0, loss_weight_malicious=1.0):
    compute_metrics_every_n_train = 1
    compute_metrics_every_n_valid = 1
    overfit = not bool(valid_selection)
    arch_mode = getattr(model, 'arch_mode', 'dual')
    is_dual = (arch_mode == 'dual')

    use_bf16 = (str(device).startswith('cuda') and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    print(f"Training arch_mode: {arch_mode} | AMP bfloat16: {use_bf16}")

    criterion = DualTaskSymmetryLoss(
        pos_weight_gt_bin=torch.tensor([loss_weight_gt_bin], dtype=torch.float32, device=device),
        sym_alpha=config.get('sym_alpha', 0.1),
        ranking_weight=config.get('ranking_weight', 0.2),
        ranking_margin=config.get('ranking_margin', 1.0),
        focal_alpha=config.get('focal_alpha', 0.75),
        focal_gamma=config.get('focal_gamma', 2.0),
        tversky_alpha=config.get('tversky_alpha', 0.4),
        tversky_beta=config.get('tversky_beta', 0.6),
        tversky_weight=config.get('tversky_weight', 0.5),
    )

    if is_dual:
        lr_score = config.get('lr_score', config['lr'])
        lr_cut = config.get('lr_cut', config['lr'])

        optimizer_score = torch.optim.AdamW(model.score_branch.parameters(), lr=lr_score, weight_decay=1e-4)
        optimizer_cut = torch.optim.AdamW(model.cut_branch.parameters(), lr=lr_cut, weight_decay=1e-4)

        scheduler_score = ReduceLROnPlateau(
            optimizer_score, mode='min', factor=config['decay'], patience=config['patience'], min_lr=1e-5
        )
        scheduler_cut = ReduceLROnPlateau(
            optimizer_cut, mode='min', factor=config['decay'], patience=config['patience'], min_lr=1e-5
        )

        best_score_f1 = -1.0
        best_cut_pr_auc = -1.0
        best_score_state = copy.deepcopy(model.score_branch.state_dict())
        best_cut_state = copy.deepcopy(model.cut_branch.state_dict())
    else:
        optimizer_shared = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)
        scheduler_shared = ReduceLROnPlateau(
            optimizer_shared, mode='min', factor=config['decay'], patience=config['patience'], min_lr=1e-5
        )
        best_joint_metric = -1.0

    time_start = datetime.now()

    with wandb.init(project=wandb_project, config=config, mode=config['wandb_mode'], name=run_name):
        wandb.watch(model, criterion, log='all', log_freq=1000)

        for epoch in range(config['num_epochs']):
            print(f'===> TRAINING EPOCH {epoch}')
            model.train()
            random.shuffle(train_selection)
            train_loss, train_loss_gt, train_loss_mal = [], [], []
            train_metrics = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            train_metrics_malicious = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}

            for idx, graph_name in enumerate(train_selection):
                g = dgl.load_graphs(os.path.join(data_path, graph_name + '.dgl'))[0][0]
                num_clusters = utils.get_num_nodes_per_cluster(g, config)
                g = g.long()
                support_norm, read_length_norm, e_norm, e_rev_norm = normalize_graph_features(g)
                full_graph = bool(num_clusters <= 1)
                if not full_graph:
                    d = dgl.metis_partition(g, num_clusters, extra_cached_hops=config['k_extra_hops'])
                    if d is None:
                        all_nodes = torch.arange(g.number_of_nodes())
                        sub_gs = [dgl.node_subgraph(g, all_nodes)]
                    else:
                        sub_gs = list(d.values())
                        random.shuffle(sub_gs)
                else:
                    all_nodes = torch.arange(g.number_of_nodes())
                    sub_gs = [dgl.node_subgraph(g, all_nodes)]

                for sub_g in sub_gs:
                    sub_g, e, e_rev, x, x_rev, y_bin, y_malicious = prepare_subgraph(
                        g, sub_g, device, support_norm, read_length_norm, e_norm, e_rev_norm, augment=True
                    )
                    if sub_g.num_edges() == 0:
                        continue
                    src_nodes, dst_nodes = sub_g.edges()
                    src_nodes, dst_nodes = src_nodes.to(device), dst_nodes.to(device)
                    sub_g_reverse = dgl.reverse(sub_g, copy_ndata=True, copy_edata=True)

                    if is_dual:
                        optimizer_score.zero_grad()
                        optimizer_cut.zero_grad()
                    else:
                        optimizer_shared.zero_grad()

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                        edge_pred_gt, edge_pred_mal = model(sub_g, x, e)
                        edge_pred_gt = edge_pred_gt.squeeze(-1)
                        edge_pred_mal = edge_pred_mal.squeeze(-1)

                        rev_pred_gt, rev_pred_mal = model(sub_g_reverse, x_rev, e_rev)
                        rev_pred_gt = rev_pred_gt.squeeze(-1)
                        rev_pred_mal = rev_pred_mal.squeeze(-1)

                        loss, loss_gt_bin, loss_malicious = criterion(
                            edge_pred_gt, rev_pred_gt, y_bin,
                            edge_pred_mal, rev_pred_mal, y_malicious,
                            src_nodes, dst_nodes
                        )

                    if is_dual:
                        loss_gt_bin.backward()
                        loss_malicious.backward()
                        torch.nn.utils.clip_grad_norm_(model.score_branch.parameters(), max_norm=1.0)
                        torch.nn.utils.clip_grad_norm_(model.cut_branch.parameters(), max_norm=1.0)
                        optimizer_score.step()
                        optimizer_cut.step()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer_shared.step()

                    train_loss.append(loss.item())
                    train_loss_gt.append(loss_gt_bin.item())
                    train_loss_mal.append(loss_malicious.item())

                    if epoch % compute_metrics_every_n_train == 0:
                        with torch.no_grad():
                            preds_gt = (torch.sigmoid(edge_pred_gt.float()) > 0.5).float()
                            train_metrics['tp'] += ((preds_gt == 1) & (y_bin == 1)).sum().item()
                            train_metrics['fp'] += ((preds_gt == 1) & (y_bin == 0)).sum().item()
                            train_metrics['fn'] += ((preds_gt == 0) & (y_bin == 1)).sum().item()
                            train_metrics['tn'] += ((preds_gt == 0) & (y_bin == 0)).sum().item()

                            preds_mal = (torch.sigmoid(edge_pred_mal.float()) > 0.5).float()
                            train_metrics_malicious['tp'] += ((preds_mal == 1) & (y_malicious == 1)).sum().item()
                            train_metrics_malicious['fp'] += ((preds_mal == 1) & (y_malicious == 0)).sum().item()
                            train_metrics_malicious['fn'] += ((preds_mal == 0) & (y_malicious == 1)).sum().item()
                            train_metrics_malicious['tn'] += ((preds_mal == 0) & (y_malicious == 0)).sum().item()

            precision, recall, f1_score, fpr, fnr = compute_binary_stats(train_metrics)
            precision_mal, recall_mal, f1_mal, _, _ = compute_binary_stats(train_metrics_malicious)

            cur_lr_s = optimizer_score.param_groups[0]['lr'] if is_dual else optimizer_shared.param_groups[0]['lr']
            cur_lr_c = optimizer_cut.param_groups[0]['lr'] if is_dual else optimizer_shared.param_groups[0]['lr']

            val_pr_auc_mal = 0.0
            if not overfit:
                print('===> VALIDATION')
                model.eval()
                valid_loss, valid_loss_gt, valid_loss_mal = [], [], []
                valid_metrics = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
                valid_metrics_malicious = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
                val_mal_probs_all = []
                val_mal_labels_all = []

                with torch.no_grad():
                    for idx, graph_name in enumerate(valid_selection):
                        g = dgl.load_graphs(os.path.join(data_path, graph_name + '.dgl'))[0][0]
                        num_clusters = utils.get_num_nodes_per_cluster(g, config)
                        g = g.long()
                        support_norm, read_length_norm, e_norm, e_rev_norm = normalize_graph_features(g)
                        full_graph = bool(num_clusters <= 1)
                        if not full_graph:
                            d = dgl.metis_partition(g, num_clusters, extra_cached_hops=config['k_extra_hops'])
                            if d is None:
                                all_nodes = torch.arange(g.number_of_nodes())
                                sub_gs = [dgl.node_subgraph(g, all_nodes)]
                            else:
                                sub_gs = list(d.values())
                        else:
                            all_nodes = torch.arange(g.number_of_nodes())
                            sub_gs = [dgl.node_subgraph(g, all_nodes)]

                        for sub_g in sub_gs:
                            sub_g, e, e_rev, x, x_rev, y_bin, y_malicious = prepare_subgraph(
                                g, sub_g, device, support_norm, read_length_norm, e_norm, e_rev_norm, augment=False
                            )
                            if sub_g.num_edges() == 0:
                                continue
                            src_nodes, dst_nodes = sub_g.edges()
                            src_nodes, dst_nodes = src_nodes.to(device), dst_nodes.to(device)
                            sub_g_reverse = dgl.reverse(sub_g, copy_ndata=True, copy_edata=True)

                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                                edge_pred_gt, edge_pred_mal = model(sub_g, x, e)
                                edge_pred_gt = edge_pred_gt.squeeze(-1)
                                edge_pred_mal = edge_pred_mal.squeeze(-1)

                                rev_pred_gt, rev_pred_mal = model(sub_g_reverse, x_rev, e_rev)
                                rev_pred_gt = rev_pred_gt.squeeze(-1)
                                rev_pred_mal = rev_pred_mal.squeeze(-1)

                                loss, loss_gt_bin, loss_malicious = criterion(
                                    edge_pred_gt, rev_pred_gt, y_bin,
                                    edge_pred_mal, rev_pred_mal, y_malicious,
                                    src_nodes, dst_nodes
                                )

                            valid_loss.append(loss.item())
                            valid_loss_gt.append(loss_gt_bin.item())
                            valid_loss_mal.append(loss_malicious.item())

                            if epoch % compute_metrics_every_n_valid == 0:
                                probs_gt = torch.sigmoid(edge_pred_gt.float())
                                preds_gt = (probs_gt > 0.5).float()
                                valid_metrics['tp'] += ((preds_gt == 1) & (y_bin == 1)).sum().item()
                                valid_metrics['fp'] += ((preds_gt == 1) & (y_bin == 0)).sum().item()
                                valid_metrics['fn'] += ((preds_gt == 0) & (y_bin == 1)).sum().item()
                                valid_metrics['tn'] += ((preds_gt == 0) & (y_bin == 0)).sum().item()

                                probs_mal = torch.sigmoid(edge_pred_mal.float())
                                preds_mal = (probs_mal > 0.5).float()
                                valid_metrics_malicious['tp'] += ((preds_mal == 1) & (y_malicious == 1)).sum().item()
                                valid_metrics_malicious['fp'] += ((preds_mal == 1) & (y_malicious == 0)).sum().item()
                                valid_metrics_malicious['fn'] += ((preds_mal == 0) & (y_malicious == 1)).sum().item()
                                valid_metrics_malicious['tn'] += ((preds_mal == 0) & (y_malicious == 0)).sum().item()

                                val_mal_probs_all.append(probs_mal.detach().cpu())
                                val_mal_labels_all.append(y_malicious.detach().cpu())

                val_precision, val_recall, val_f1_score, val_fpr, val_fnr = compute_binary_stats(valid_metrics)
                val_precision_mal, val_recall_mal, val_f1_mal, _, _ = compute_binary_stats(valid_metrics_malicious)

                if val_mal_probs_all:
                    all_mal_probs = torch.cat(val_mal_probs_all, dim=0)
                    all_mal_labels = torch.cat(val_mal_labels_all, dim=0)
                    val_pr_auc_mal = compute_pr_auc(all_mal_labels, all_mal_probs)
                    mal_max_p = all_mal_probs.max().item()
                else:
                    mal_max_p = 0.0

                print(f'Validation metrics (Epoch {epoch}) | lr_s={cur_lr_s:.1e}, lr_c={cur_lr_c:.1e}:')
                print(f'  GT_BIN    - F1: {val_f1_score:.4f} | P: {val_precision:.4f} | R: {val_recall:.4f} '
                      f'(TP={valid_metrics["tp"]}, FP={valid_metrics["fp"]}, FN={valid_metrics["fn"]})')
                print(f'  MALICIOUS - PR-AUC: {val_pr_auc_mal:.4f} | F1: {val_f1_mal:.4f} | P: {val_precision_mal:.4f} | R: {val_recall_mal:.4f} '
                      f'(TP={valid_metrics_malicious["tp"]}, FP={valid_metrics_malicious["fp"]}, FN={valid_metrics_malicious["fn"]}, max_p={mal_max_p:.4f})')

                mean_val_loss = sum(valid_loss) / len(valid_loss) if valid_loss else float('inf')
                mean_val_loss_gt = sum(valid_loss_gt) / len(valid_loss_gt) if valid_loss_gt else float('inf')
                mean_val_loss_mal = sum(valid_loss_mal) / len(valid_loss_mal) if valid_loss_mal else float('inf')

                if is_dual:
                    scheduler_score.step(mean_val_loss_gt)
                    scheduler_cut.step(mean_val_loss_mal)
                else:
                    scheduler_shared.step(mean_val_loss)

            metrics_dict = {
                'loss': sum(train_loss) / len(train_loss) if train_loss else 0.0,
                'loss_gt_bin': sum(train_loss_gt) / len(train_loss_gt) if train_loss_gt else 0.0,
                'loss_malicious': sum(train_loss_mal) / len(train_loss_mal) if train_loss_mal else 0.0,
                'gt_bin_precision': precision,
                'gt_bin_recall': recall,
                'gt_bin_fpr': fpr,
                'gt_bin_fnr': fnr,
                'gt_bin_f1': f1_score,
                'malicious_precision': precision_mal,
                'malicious_recall': recall_mal,
                'malicious_f1': f1_mal,
                'lr_score': cur_lr_s,
                'lr_cut': cur_lr_c,
                'epoch': epoch,
            }

            if not overfit:
                metrics_dict.update({
                    'val_loss': mean_val_loss,
                    'val_loss_gt_bin': mean_val_loss_gt,
                    'val_loss_malicious': mean_val_loss_mal,
                    'val_gt_bin_precision': val_precision,
                    'val_gt_bin_recall': val_recall,
                    'val_gt_bin_fpr': val_fpr,
                    'val_gt_bin_fnr': val_fnr,
                    'val_gt_bin_f1': val_f1_score,
                    'val_malicious_precision': val_precision_mal,
                    'val_malicious_recall': val_recall_mal,
                    'val_malicious_f1': val_f1_mal,
                    'val_malicious_pr_auc': val_pr_auc_mal,
                })

            wandb.log(metrics_dict)

            current_score_metric = val_f1_score if not overfit else f1_score
            current_cut_metric = val_pr_auc_mal if not overfit else f1_mal

            if is_dual:
                updated = False
                if current_score_metric > best_score_f1:
                    best_score_f1 = current_score_metric
                    best_score_state = copy.deepcopy(model.score_branch.state_dict())
                    updated = True
                    print(f"[Best Score Branch] Updated! GT_BIN F1 = {best_score_f1:.4f}")

                if current_cut_metric > best_cut_pr_auc:
                    best_cut_pr_auc = current_cut_metric
                    best_cut_state = copy.deepcopy(model.cut_branch.state_dict())
                    updated = True
                    print(f"[Best Cut Branch]   Updated! MALICIOUS PR-AUC/F1 = {best_cut_pr_auc:.4f}")

                if updated:
                    merged_state = {}
                    for k, v in best_score_state.items():
                        merged_state[f'score_branch.{k}'] = v
                    for k, v in best_cut_state.items():
                        merged_state[f'cut_branch.{k}'] = v
                    model_path = os.path.join(save_model_path, f'{args.run_name}_best.pt')
                    torch.save(merged_state, model_path)
                    print(f"Saved merged dual-best model to {model_path}")
            else:
                joint_metric = current_score_metric + current_cut_metric
                if joint_metric > best_joint_metric:
                    best_joint_metric = joint_metric
                    model_path = os.path.join(save_model_path, f'{args.run_name}_best.pt')
                    torch.save(model.state_dict(), model_path)
                    print(
                        f"[Best Single-Backbone ({arch_mode})] Updated! "
                        f"GT_BIN F1={current_score_metric:.4f} + MAL PR-AUC={current_cut_metric:.4f} "
                        f"= {best_joint_metric:.4f} -> {model_path}"
                    )

            if epoch % 10 == 0:
                checkpoint_path = os.path.join(save_model_path, f'{args.run_name}_epoch_{epoch}.pt')
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Saved checkpoint at epoch {epoch}")

            print(f"Epoch {epoch} completed in {datetime.now() - time_start}")
            time_start = datetime.now()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="experiment eval script")
    parser.add_argument("--load_checkpoint", type=str, default='', help="checkpoint path")
    parser.add_argument("--save_model_path", type=str, default='./model_weights', help="save path")
    parser.add_argument("--data_path", type=str, default='data', help="dataset path")
    parser.add_argument("--run_name", type=str, default='test', help="run name")
    parser.add_argument("--device", type=str, default='cuda:0', help="device (GraphMamba requires CUDA)")
    parser.add_argument("--data_config", type=str, default='configs/GMP_Simulation.yml', help="data config")
    parser.add_argument("--hyper_config", type=str, default='configs/config.yml', help="hyper config")
    parser.add_argument('--diploid', action='store_true', default=False, help="Enable diploid mode")
    parser.add_argument("--wandb", type=str, default='debug', help="wandb project")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument('--mode', type=str, default='default')
    parser.add_argument(
        '--arch_mode',
        type=str,
        default='dual',
        choices=['dual', 'linegat_only', 'mamba_only'],
        help="Model architecture mode: 'dual' (default), 'linegat_only', or 'mamba_only'",
    )

    args = parser.parse_args()

    wandb_project = args.wandb
    run_name = args.run_name
    load_checkpoint = args.load_checkpoint
    save_model_path = args.save_model_path
    data_path = args.data_path
    device = args.device
    data_config = args.data_config
    diploid = args.diploid
    hyper_config = args.hyper_config
    mode = args.mode

    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError("GraphMambaCut requires CUDA for mamba-ssm kernels. Please pass --device cuda:0.")

    full_dataset, valid_selection, train_selection = utils.create_dataset_dicts(data_config=data_config)
    valid_data = utils.get_numbered_graphs(valid_selection)
    train_data = utils.get_numbered_graphs(train_selection, starting_counts=valid_selection)

    if not os.path.exists(args.save_model_path):
        os.makedirs(args.save_model_path)

    with open(hyper_config) as file:
        config = yaml.safe_load(file)['training']

    utils.set_seed(args.seed)

    node_features = config['node_features']
    edge_features = config['edge_features']

    model = GAMModel(
        node_features,
        edge_features,
        config['hidden_features'],
        config['hidden_edge_features'],
        config['num_gnn_layers'],
        config['hidden_edge_scores'],
        config['nb_pos_enc'],
        config['nr_classes'],
        dropout=config['dropout'],
        pred_dropout=config.get('pred_dropout', 0),
        norm=config.get('norm', 'layer'),
        arch_mode=args.arch_mode,
    )

    total_edges = 0
    gt_bin_edges = malicious_edges = 0
    train_nodes = train_degree_sum = valid_nodes = valid_degree_sum = 0

    for graph_name in train_data:
        g = dgl.load_graphs(os.path.join(data_path, graph_name + '.dgl'))[0][0]
        total_edges += g.num_edges()
        train_nodes += g.num_nodes()
        train_degree_sum += (g.in_degrees() + g.out_degrees()).sum().item()

        y_bin_g, y_mal_g = get_edge_labels(g)
        gt_bin_edges += int(y_bin_g.sum().item())
        malicious_edges += int(y_mal_g.sum().item())

    for graph_name in valid_data:
        g = dgl.load_graphs(os.path.join(data_path, graph_name + '.dgl'))[0][0]
        total_edges += g.num_edges()
        valid_nodes += g.num_nodes()
        valid_degree_sum += (g.in_degrees() + g.out_degrees()).sum().item()

        y_bin_g, y_mal_g = get_edge_labels(g)
        gt_bin_edges += int(y_bin_g.sum().item())
        malicious_edges += int(y_mal_g.sum().item())

    total_nodes = train_nodes + valid_nodes
    total_degree_sum = train_degree_sum + valid_degree_sum
    print(f"\nDataset Statistics:")
    print(f"Total nodes: {total_nodes} (Train: {train_nodes}, Valid: {valid_nodes})")
    print(f"Avg degree: {total_degree_sum / max(total_nodes, 1):.2f}")
    print(f"Total edges: {total_edges}")
    print(f"GT_BIN=1 (error edges): {gt_bin_edges} ({gt_bin_edges / max(total_edges, 1) * 100:.2f}%)")
    print(f"MALICIOUS=1 (cross_strand + cross_chr): {malicious_edges} ({malicious_edges / max(total_edges, 1) * 100:.2f}%)\n")

    if gt_bin_edges == 0 or malicious_edges == 0:
        print("ERROR: Missing positive samples in gt_bin or malicious labels.")
        exit(1)

    pos_weight_gt_bin = (total_edges - gt_bin_edges) / gt_bin_edges
    pos_weight_malicious = (total_edges - malicious_edges) / malicious_edges

    model.to(device)
    if load_checkpoint:
        model.load_state_dict(torch.load(load_checkpoint, map_location=device))
        print(f"Loaded model from {load_checkpoint}")

    train(
        model, data_path, train_data, valid_data, device, config,
        diploid, mode=mode,
        loss_weight_gt_bin=pos_weight_gt_bin,
        loss_weight_malicious=pos_weight_malicious,
    )