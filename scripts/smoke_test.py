"""跨平台端到端冒烟测试：验证 libriichi 编译、1v3 自博弈、GRP、离线 AWR、在线 PPO、checkpoint 兼容及 MJAI Bot。"""

import argparse
import glob
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from torch import optim
from torch.distributions import Categorical
from torch.nn import functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MORTAL_DIR = os.path.join(REPO_ROOT, 'mortal')


def detect_device(requested: str) -> torch.device:
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def sync_device(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description='Mortal-Policy 端到端冒烟测试')
    parser.add_argument('--arch', default='hybrid_transformer', choices=['hybrid_transformer', 'resnet'], help='主干架构（默认 hybrid_transformer）')
    parser.add_argument('--device', default='auto', help='auto / cuda:0 / mps / cpu')
    parser.add_argument('--games', type=int, default=8, help='自博弈测试局数（4 的倍数，默认 8）')
    parser.add_argument('--blocks', type=int, default=2, help='轻量测试卷积块数（默认 2）')
    parser.add_argument('--tf-layers', type=int, default=2, help='轻量测试 Transformer 层数（默认 2）')
    parser.add_argument('--heads', type=int, default=4, help='轻量测试注意力头数（默认 4）')
    parser.add_argument('--channels', type=int, default=64, help='轻量测试通道数（默认 64）')
    parser.add_argument('--bench-target', action='store_true', help='额外测一次 256 维目标规格 batch=128 单步耗时与显存')
    args = parser.parse_args()

    device = detect_device(args.device)
    use_amp = device.type == 'cuda'

    work_dir = tempfile.mkdtemp(prefix='mortal_policy_smoke_')
    try:
        cfg_path = os.path.join(work_dir, 'config.toml')
        grp_file = os.path.join(work_dir, 'grp.pth')
        ckpt_file = os.path.join(work_dir, 'mortal.pth')
        log_dir = os.path.join(work_dir, 'logs')

        cfg_path_posix = cfg_path.replace('\\', '/')
        grp_file_posix = grp_file.replace('\\', '/')
        ckpt_file_posix = ckpt_file.replace('\\', '/')
        log_dir_posix = log_dir.replace('\\', '/')

        with open(cfg_path, 'w', encoding='utf-8') as f:
            f.write(f"""
[control]
version = 4
device = '{device}'
enable_amp = {str(use_amp).lower()}
enable_cudnn_benchmark = false
state_file = '{ckpt_file_posix}'

[resnet]
arch = '{args.arch}'
conv_channels = {args.channels}
num_blocks = {args.blocks}
num_tf_layers = {args.tf_layers}
num_heads = {args.heads}
dropout = 0.0

[baseline.test]
device = '{device}'
enable_amp = {str(use_amp).lower()}
enable_compile = false
state_file = ''

[test_play]
games = 4
log_dir = '{log_dir_posix}'

[grp]
state_file = '{grp_file_posix}'

[grp.network]
hidden_size = 64
num_layers = 2
""")

        os.environ['MORTAL_CFG'] = cfg_path
        sys.path.insert(0, MORTAL_DIR)

        import prelude  # noqa: F401
        from config import config
        from common import atomic_torch_save, make_shared_stats
        from dataloader import FileDatasetsIter
        from engine import MortalEngine
        from libriichi.arena import OneVsThree
        from libriichi.consts import ACTION_SPACE, GRP_SIZE, obs_shape, oracle_obs_shape
        from libriichi.dataset import Grp
        from libriichi.mjai import Bot
        from libriichi.stat import Stat
        from model import build_model, load_policy_state_compat, GRP
        from player import TestPlayer

        print(f'[1/6] Env OK | arch={args.arch} | device={device} | amp={use_amp} | v4 obs={obs_shape(4)} | actions={ACTION_SPACE}')

        # Verify TestPlayer gracefully skips missing baseline
        tp = TestPlayer()
        assert tp.baseline_engine is None, 'TestPlayer should disable itself when baseline path is empty'

        brain, policy = build_model(config)
        brain.eval()
        policy.eval()

        # 2. 1v3 self-play
        seed_count = max(1, args.games // 4)
        eng_chal = MortalEngine(brain, policy, is_oracle=False, version=4, device=device, enable_amp=use_amp, explore_rate=1.0, name='trainee')
        eng_cham = MortalEngine(brain, policy, is_oracle=False, version=4, device=device, enable_amp=use_amp, explore_rate=1.0, name='baseline')

        t0 = time.perf_counter()
        env = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
        rankings = np.array(env.py_vs_py(challenger=eng_chal, champion=eng_cham, seed_start=(10000, 0x1234), seed_count=seed_count))
        dt = time.perf_counter() - t0
        log_files = sorted(glob.glob(os.path.join(log_dir, '*.json.gz')))
        stat = Stat.from_dir(log_dir, 'trainee')
        assert len(log_files) == rankings.sum()
        print(f'[2/6] 1v3 Arena OK | games={rankings.sum()} in {dt:.2f}s | avg_rank={stat.avg_rank:.3f}')

        # 3. GRP training + atomic save
        grp = GRP(hidden_size=64, num_layers=2)
        grp_opt = optim.AdamW(grp.parameters(), lr=1e-3)
        grp_data = Grp.load_gz_log_files(log_files)
        seqs, labels_r = [], []
        for g in grp_data:
            feat = g.take_feature()
            rbp = g.take_rank_by_player()
            for i in range(feat.shape[0]):
                seqs.append(torch.as_tensor(feat[:i + 1], dtype=torch.float64))
                labels_r.append(rbp)
        bs_grp = min(64, len(seqs))
        logits = grp(seqs[:bs_grp])
        grp_labels = grp.get_label(torch.tensor(labels_r[:bs_grp], dtype=torch.int64))
        grp_loss = F.cross_entropy(logits, grp_labels)
        grp_opt.zero_grad()
        grp_loss.backward()
        grp_opt.step()
        atomic_torch_save({'model': grp.state_dict(), 'steps': 1}, grp_file)
        print(f'[3/6] GRP OK | samples={len(seqs)} | loss={grp_loss.item():.4f}')

        # 4. DataLoader (num_workers=0, local shared_stats) + 4-Rank Critic + Risk-Averse AWR + PPO + KL
        _, shared_stats = make_shared_stats(num_workers=0)
        ds = FileDatasetsIter(
            version=4,
            file_list=log_files,
            pts=[7.5, 5.0, 0.0, -20.0],
            shared_stats=shared_stats,
            file_batch_size=4,
            player_names=['trainee'],
            num_epochs=1,
        )
        samples = []
        for item in ds:
            samples.append(item)
            if len(samples) >= 64:
                break
        assert len(samples) > 0 and len(samples[0]) == 5
        obs = torch.as_tensor(np.stack([s[0] for s in samples]), dtype=torch.float32, device=device)
        actions = torch.as_tensor([s[1] for s in samples], dtype=torch.int64, device=device)
        masks = torch.as_tensor(np.stack([s[2] for s in samples]), dtype=torch.bool, device=device)
        advantage = torch.as_tensor([s[3] for s in samples], dtype=torch.float32, device=device)
        target_rank_prob = torch.as_tensor(np.stack([s[4] for s in samples]), dtype=torch.float32, device=device)
        assert masks[range(len(samples)), actions].all()
        assert torch.allclose(target_rank_prob.sum(-1), torch.ones(len(samples), device=device), atol=1e-4)

        brain_tr, pol_tr = build_model(config)
        brain_tr = brain_tr.to(device).train()
        pol_tr = pol_tr.to(device).train()
        opt = optim.AdamW(list(brain_tr.parameters()) + list(pol_tr.parameters()), lr=1e-4)
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        # Offline Risk-Averse AWR + 4-Rank Value Head + Unlikelihood
        with torch.autocast(device.type, enabled=use_amp):
            probs, rank_logits = pol_tr.forward_with_value(brain_tr(obs), masks)
            dist = Categorical(probs=probs)
            val_loss = -(target_rank_prob * F.log_softmax(rank_logits, dim=-1)).sum(-1).mean()
            exp_adv = torch.clamp(torch.exp(advantage / 1.0), max=4.0)
            awr_loss = -(exp_adv * dist.log_prob(actions)).mean() + 0.5 * val_loss
        scaler.scale(awr_loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        # Online Dual-Clip PPO + 4-Rank Value Head
        with torch.no_grad():
            with torch.autocast(device.type, enabled=use_amp):
                old_probs = pol_tr(brain_tr(obs), masks)
                old_log_prob = Categorical(probs=old_probs).log_prob(actions)
        with torch.autocast(device.type, enabled=use_amp):
            probs, rank_logits = pol_tr.forward_with_value(brain_tr(obs), masks)
            dist = Categorical(probs=probs)
            val_loss2 = -(target_rank_prob * F.log_softmax(rank_logits, dim=-1)).sum(-1).mean()
            ratio = (dist.log_prob(actions) - old_log_prob).exp()
            loss1 = ratio * advantage
            loss2 = torch.clamp(ratio, 0.8, 1.2) * advantage
            min_loss = torch.min(loss1, loss2)
            clip_loss = torch.where(advantage < 0, torch.max(min_loss, 3.0 * advantage), min_loss)
            entropy = dist.entropy()
            assert entropy.shape == clip_loss.shape, f'Shape mismatch: {entropy.shape} vs {clip_loss.shape}'
            kl = (probs * (probs.clamp(min=1e-8).log() - old_probs.clamp(min=1e-8).log())).masked_fill(~masks, 0.0).sum(-1).mean()
            ppo_loss = -(clip_loss + 1e-3 * entropy).mean() + 0.5 * val_loss2 + 0.008 * kl
        scaler.scale(ppo_loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sync_device(device)
        print(f'[4/6] Avoid-4th AWR + 4-Rank Critic + PPO OK | awr={awr_loss.item():.4f} | val={val_loss.item():.4f} | ppo={ppo_loss.item():.4f}')

        # 5. Checkpoint save & reload (verifying mortal.py / player.py / one_vs_three.py key compatibility)
        state = {
            'mortal': brain_tr.state_dict(),
            'policy_net': pol_tr.state_dict(),
            'steps': 1,
            'timestamp': time.time(),
            'best_perf': {'avg_rank': float(stat.avg_rank), 'avg_pt': float(stat.avg_pt([90, 45, 0, -135]))},
            'config': config,
        }
        atomic_torch_save(state, ckpt_file)
        loaded = torch.load(ckpt_file, weights_only=False, map_location='cpu')
        brain_eval, pol_eval = build_model(loaded['config'])
        brain_eval.eval()
        pol_eval.eval()
        brain_eval.load_state_dict(loaded['mortal'])
        load_policy_state_compat(pol_eval, loaded.get('policy_net', loaded.get('current_dqn')))
        print(f'[5/6] Checkpoint Save/Reload OK | keys={sorted(loaded.keys())}')

        # 6. MJAI Bot protocol react
        bot = Bot(MortalEngine(brain_eval, pol_eval, is_oracle=False, version=4, device=torch.device('cpu'), enable_amp=False, name='mortal'), 0)
        assert bot.react('{"type":"start_game","id":0,"names":["mortal","b1","b2","b3"]}') is None
        assert bot.react('{"type":"start_kyoku","bakaze":"E","dora_marker":"5m","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","7s","8s","9s","E","E","S","S"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}') is None
        resp = bot.react('{"type":"tsumo","actor":0,"pai":"W"}')
        assert resp is not None and '"type"' in resp
        print(f'[6/6] MJAI Bot OK | resp={resp[:100]}...')

        if args.bench_target:
            target_cfg = {
                'control': {'version': 4},
                'resnet': (
                    {'arch': 'hybrid_transformer', 'conv_channels': 256, 'num_blocks': 8, 'num_tf_layers': 4, 'num_heads': 8, 'dropout': 0.0}
                    if args.arch == 'hybrid_transformer'
                    else {'arch': 'resnet', 'conv_channels': 256, 'num_blocks': 16}
                ),
            }
            b_t, p_t = build_model(target_cfg)
            n_params = sum(p.numel() for p in b_t.parameters()) + sum(p.numel() for p in p_t.parameters())
            print(f'\n--- Benchmark {args.arch} target (params={n_params/1e6:.2f}M, batch=128) ---')
            b_t = b_t.to(device).train()
            p_t = p_t.to(device).train()
            o_t = optim.AdamW(list(b_t.parameters()) + list(p_t.parameters()), lr=3e-4)
            s_t = torch.amp.GradScaler(device.type, enabled=use_amp)
            obs_b = obs.repeat(2, 1, 1)[:128]
            act_b = actions.repeat(2)[:128]
            msk_b = masks.repeat(2, 1)[:128]
            adv_b = advantage.repeat(2)[:128]
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            for it in range(2):
                t0 = time.perf_counter()
                with torch.autocast(device.type, enabled=use_amp):
                    d = Categorical(probs=p_t(b_t(obs_b), msk_b))
                    loss_b = -(torch.clamp(torch.exp(adv_b), max=20.0) * d.log_prob(act_b)).mean()
                s_t.scale(loss_b).backward()
                s_t.step(o_t)
                s_t.update()
                o_t.zero_grad(set_to_none=True)
                sync_device(device)
                extra = f' | peak_vram={torch.cuda.max_memory_allocated(device)/1024**3:.2f}GB' if device.type == 'cuda' else ''
                print(f'  iter {it + 1}: {time.perf_counter() - t0:.3f}s | loss={loss_b.item():.4f}{extra}')

        print('\nALL SMOKE TESTS PASSED!')
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
