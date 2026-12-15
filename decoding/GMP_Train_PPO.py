import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

DECODING_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DECODING_DIR)
for p in (REPO_ROOT, DECODING_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from GMP_Multi_Graph_Env import (
    parse_split_config,
    ensure_gnn_score_caches,
    CSRAssemblyGraph,
    MultiGraphDipGNNomeEnv,
)
from GMP_PPO_Policy import MaskableCandidateEdgePolicy


def extract_bc_samples(graphs, max_out_degree=16, max_per_graph_hap=6000, seed=42):
    rng = np.random.default_rng(seed)
    obs_list, mask_list, y_list = [], [], []

    for g in graphs:
        for hap in ("m", "p"):
            starts = g.good_starts[hap]
            if len(starts) == 0:
                continue
            yak_arr = g.yak_m if hap == "m" else g.yak_p
            cand_nodes = starts if len(starts) <= max_per_graph_hap * 2 else rng.choice(
                starts, size=max_per_graph_hap * 2, replace=False
            )
            taken = 0
            for u in cand_nodes:
                u = int(u)
                visited = {u, u ^ 1}
                obs, mask, valid_eids = g.build_aligned_obs_and_mask(
                    u, hap, visited, max_out_degree=max_out_degree
                )
                if len(valid_eids) < 2:
                    continue

                pos_idx = []
                for idx, ei in enumerate(valid_eids):
                    v = int(g.dst[ei])
                    if (
                        g.gt_bin[ei] == 1
                        and g.malicious[ei] == 0
                        and g.cross_chr[ei] == 0
                        and g.cross_strand[ei] == 0
                        and g.gt_no_deadend[ei] == 0
                        and int(yak_arr[v]) >= 0
                    ):
                        pos_idx.append(idx)

                if not pos_idx or len(pos_idx) == len(valid_eids):
                    continue

                best_i = max(
                    pos_idx,
                    key=lambda idx: (
                        1 if int(yak_arr[int(g.dst[valid_eids[idx]])]) > 0 else 0,
                        -float(g.score[valid_eids[idx]]),
                        float(g.prefix_length[valid_eids[idx]]),
                    ),
                )
                obs_list.append(obs)
                mask_list.append(mask)
                y_list.append(best_i)
                taken += 1
                if taken >= max_per_graph_hap:
                    break

    X = np.stack(obs_list, axis=0).astype(np.float32)
    M = np.stack(mask_list, axis=0).astype(bool)
    Y = np.array(y_list, dtype=np.int64)
    return X, M, Y


def run_bc_pretrain(train_graphs, val_graphs, args, out_dir, device):
    print("\n" + "=" * 70)
    print("[Stage 1/3] Extracting Multi-Graph BC Branch Dataset...")
    t0 = time.time()
    X_tr, M_tr, Y_tr = extract_bc_samples(
        train_graphs, args.max_out_degree, args.bc_per_graph_hap, seed=args.seed
    )
    X_va, M_va, Y_va = extract_bc_samples(
        val_graphs, args.max_out_degree, args.bc_per_graph_hap * 2, seed=args.seed + 1
    )
    print(
        f"[BC] Extracted train={len(Y_tr):,} ({len(train_graphs)} graphs), val={len(Y_va):,} ({len(val_graphs)} graphs) "
        f"in {time.time() - t0:.1f}s"
    )

    dummy_env = MultiGraphDipGNNomeEnv([train_graphs[0]], max_out_degree=args.max_out_degree)
    model = MaskablePPO(
        MaskableCandidateEdgePolicy,
        dummy_env,
        policy_kwargs=dict(hidden_dim=args.hidden_dim),
        device=device,
        verbose=0,
    )
    policy = model.policy
    policy.train()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(M_tr), torch.from_numpy(Y_tr)),
        batch_size=args.bc_batch_size,
        shuffle=True,
        drop_last=False,
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(M_va), torch.from_numpy(Y_va)),
        batch_size=args.bc_batch_size * 2,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.bc_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.bc_epochs)

    best_acc = -1.0
    best_state = None

    for epoch in range(1, args.bc_epochs + 1):
        policy.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for xb, mb, yb in tr_loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            feats = policy.extract_features(xb)
            logits = policy.action_net(policy.mlp_extractor.forward_actor(feats))
            masked_logits = logits.masked_fill(~mb, -1e9)
            loss = F.cross_entropy(masked_logits, yb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            tr_loss += loss.item() * len(yb)
            tr_ok += (masked_logits.argmax(dim=-1) == yb).sum().item()
            tr_n += len(yb)
        scheduler.step()

        policy.eval()
        va_loss, va_ok, va_n = 0.0, 0, 0
        with torch.inference_mode():
            for xb, mb, yb in va_loader:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                feats = policy.extract_features(xb)
                logits = policy.action_net(policy.mlp_extractor.forward_actor(feats))
                masked_logits = logits.masked_fill(~mb, -1e9)
                loss = F.cross_entropy(masked_logits, yb)
                va_loss += loss.item() * len(yb)
                va_ok += (masked_logits.argmax(dim=-1) == yb).sum().item()
                va_n += len(yb)

        va_acc = 100.0 * va_ok / max(va_n, 1)
        print(
            f"Epoch [{epoch:02d}/{args.bc_epochs:02d}] | "
            f"Train Loss: {tr_loss/tr_n:.4f} Acc: {100.0*tr_ok/tr_n:.2f}% | "
            f"Val Loss: {va_loss/va_n:.4f} Acc: {va_acc:.2f}%"
        )
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    policy.load_state_dict(best_state)
    bc_path = os.path.join(out_dir, "bc_v04_32g_init.zip")
    model.save(bc_path)
    print(f"[BC] Done! Best 4-Graph Val Acc = {best_acc:.2f}% | Saved -> {bc_path}")
    return bc_path


class MultiGraphValCallback(BaseCallback):
    def __init__(self, val_graphs, max_out_degree, save_path, eval_freq=20000, n_episodes=200, seed=1234):
        super().__init__()
        self.val_env = MultiGraphDipGNNomeEnv(val_graphs, max_out_degree=max_out_degree, seed=seed)
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.n_episodes = n_episodes
        self.seed = seed
        self.best_score = -1e18
        self._last_eval_step = 0

    def evaluate(self, label="Val"):
        rewards, exts, deads, mis_rates, sw_rates = [], [], [], [], []
        self.val_env.rng = np.random.default_rng(self.seed)
        for _ in range(self.n_episodes):
            obs, _ = self.val_env.reset()
            done = False
            ep_r = 0.0
            last_info = {}
            while not done:
                masks = self.val_env.action_masks()
                action, _ = self.model.predict(obs, action_masks=masks, deterministic=True)
                obs, r, term, trunc, info = self.val_env.step(action)
                ep_r += r
                last_info = info
                done = term or trunc
            rewards.append(ep_r)
            exts.append(last_info.get("total_bp", 0.0) / 1e6)
            deads.append(1.0 if last_info.get("dead_end", False) else 0.0)
            steps = max(last_info.get("branch_steps", 1), 1)
            mis_rates.append(last_info.get("mis_count", 0) / steps)
            sw_rates.append(last_info.get("switch_count", 0) / steps)

        m_r = float(np.mean(rewards))
        m_ext = float(np.mean(exts))
        m_dead = 100.0 * float(np.mean(deads))
        m_mis = 100.0 * float(np.mean(mis_rates))
        m_sw = 100.0 * float(np.mean(sw_rates))
        print(
            f"\n[{label} @ {self.num_timesteps:,} steps] "
            f"MeanReward={m_r:.3f} | MeanExt={m_ext:.2f} Mb | "
            f"DeadEnd={m_dead:.1f}% | Mis/Step={m_mis:.2f}% | Switch/Step={m_sw:.2f}%"
        )
        return m_r, m_ext, m_dead, m_mis, m_sw

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            m_r, _, _, _, _ = self.evaluate("Val")
            if m_r > self.best_score:
                self.best_score = m_r
                self.model.save(self.save_path)
                print(f"  >>> [New Best] Saved checkpoint (MeanReward={m_r:.3f}) -> {self.save_path}")
        return True


def make_env_fn(graphs, max_out_degree, seed):
    def _init():
        return MultiGraphDipGNNomeEnv(graphs, max_out_degree=max_out_degree, seed=seed)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dgl_dir", default="./dataset/dgl_graphs")
    parser.add_argument("--split_yml", default=os.path.join(REPO_ROOT, "configs/GMP_Simulation.yml"))
    parser.add_argument("--gnn_model", default=os.path.join(REPO_ROOT, "model_weights/GAM_edge4d_full32_best.pt"))
    parser.add_argument("--config_yml", default=os.path.join(REPO_ROOT, "configs/config.yml"))
    parser.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "model_weights"))
    parser.add_argument("--max_out_degree", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--bc_epochs", type=int, default=20)
    parser.add_argument("--bc_batch_size", type=int, default=512)
    parser.add_argument("--bc_lr", type=float, default=1e-3)
    parser.add_argument("--bc_per_graph_hap", type=int, default=6000)
    parser.add_argument("--skip_bc", action="store_true")
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--critic_warmup_steps", type=int, default=40960)
    parser.add_argument("--ppo_timesteps", type=int, default=245760)
    parser.add_argument("--ppo_lr", type=float, default=5e-5)
    parser.add_argument("--eval_freq", type=int, default=24576)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_dir = os.path.join(args.out_dir, "gnn_scores")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dgls, val_dgls = parse_split_config(args.split_yml, args.dgl_dir)
    print(f"[Dataset] Train graphs: {len(train_dgls)} | Val graphs: {len(val_dgls)} | Device: {device}")

    all_dgls = val_dgls + train_dgls
    all_caches = ensure_gnn_score_caches(all_dgls, args.gnn_model, args.config_yml, cache_dir)
    val_caches = all_caches[: len(val_dgls)]
    train_caches = all_caches[len(val_dgls) :]

    print(f"[CSR] Loading all {len(all_dgls)} graphs into compact NumPy CSR memory...")
    t0 = time.time()
    val_graphs = [CSRAssemblyGraph(p, c) for p, c in zip(val_dgls, val_caches)]
    train_graphs = [CSRAssemblyGraph(p, c) for p, c in zip(train_dgls, train_caches)]
    tot_n = sum(g.num_nodes for g in train_graphs + val_graphs)
    tot_e = sum(g.num_edges for g in train_graphs + val_graphs)
    print(f"[CSR] Loaded {len(all_dgls)} graphs ({tot_n:,} nodes, {tot_e:,} edges) in {time.time() - t0:.1f}s")

    with open(os.path.join(args.out_dir, "max_out_degree.txt"), "w") as f:
        f.write(str(args.max_out_degree))
    with open(os.path.join(args.out_dir, "feature_mode.txt"), "w") as f:
        f.write("v04_aligned\n")

    bc_path = os.path.join(args.out_dir, "bc_v04_32g_init.zip")
    if not (args.skip_bc and os.path.isfile(bc_path)):
        bc_path = run_bc_pretrain(train_graphs, val_graphs, args, args.out_dir, device)
    else:
        print(f"[BC] Skipping BC, loading existing checkpoint: {bc_path}")

    raw_vec_env = DummyVecEnv([
        make_env_fn(train_graphs, args.max_out_degree, args.seed + i * 101)
        for i in range(args.n_envs)
    ])
    vec_env = VecNormalize(raw_vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0)
    assert get_action_masks(vec_env).shape == (args.n_envs, args.max_out_degree)

    best_ppo_path = os.path.join(args.out_dir, "ppo_bippo_32g_agent.zip")
    eval_cb = MultiGraphValCallback(
        val_graphs, args.max_out_degree, best_ppo_path, eval_freq=args.eval_freq, n_episodes=200
    )

    print("\n" + "=" * 70)
    print(f"[Stage 2/3] Critic Warm-Up ({args.critic_warmup_steps:,} steps, Actor frozen)...")
    model = MaskablePPO.load(
        bc_path,
        env=vec_env,
        device=device,
        custom_objects={
            "policy_class": MaskableCandidateEdgePolicy,
            "learning_rate": 5e-4,
            "n_steps": 512,
            "batch_size": 256,
            "n_epochs": 6,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.15,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
        },
    )
    model.verbose = 1

    eval_cb.init_callback(model)
    bc_r, _, _, _, _ = eval_cb.evaluate("BC-Init")
    eval_cb.best_score = bc_r
    model.save(best_ppo_path)

    vf_params = []
    for name, param in model.policy.named_parameters():
        if any(k in name.lower() for k in ("value", "vf", "critic")):
            param.requires_grad = True
            vf_params.append(name)
        else:
            param.requires_grad = False
    print(f"[Warmup] Unfrozen Critic tensors ({len(vf_params)}): {vf_params[:6]}...")
    assert len(vf_params) > 0, "No Critic parameters matched ('value'/'vf')!"

    model.learn(total_timesteps=args.critic_warmup_steps, reset_num_timesteps=True)

    print("\n" + "=" * 70)
    print(f"[Stage 3/3] Full Joint Multi-Graph PPO ({args.ppo_timesteps:,} steps, lr={args.ppo_lr})...")
    for param in model.policy.parameters():
        param.requires_grad = True

    def linear_lr(progress_remaining):
        return args.ppo_lr * (0.2 + 0.8 * progress_remaining)

    model.lr_schedule = linear_lr
    model.ent_coef = 0.005
    model.target_kl = 0.015
    model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.ppo_lr, eps=1e-5)

    eval_cb._last_eval_step = 0
    model.learn(total_timesteps=args.ppo_timesteps, callback=eval_cb, reset_num_timesteps=True)

    final_r, _, _, _, _ = eval_cb.evaluate("Final")
    if final_r > eval_cb.best_score:
        eval_cb.best_score = final_r
        model.save(best_ppo_path)
        print(f"  >>> [Final Best] Saved checkpoint (MeanReward={final_r:.3f}) -> {best_ppo_path}")

    print(f"\n[Done] Best 32-Graph PPO model saved at: {best_ppo_path} (Best Val MeanReward={eval_cb.best_score:.3f})")


if __name__ == "__main__":
    main()
