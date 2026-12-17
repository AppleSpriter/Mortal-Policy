def train():
    import prelude
    import logging
    import sys
    import os
    import gc
    import gzip
    import json
    import shutil
    import random
    import torch
    import math
    from os import path
    from glob import glob
    from datetime import datetime
    from itertools import chain
    from torch import optim, nn
    from torch.nn import functional as F
    from torch.amp import GradScaler
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader
    from torch.distributions import Categorical
    from torch.utils.tensorboard import SummaryWriter
    from common import (
        submit_param, parameter_count, drain, filtered_trimmed_lines, tqdm,
        make_shared_stats, atomic_torch_save, ensure_parent_dir,
        get_eval_pts, calc_stat_avg_pt,
    )
    from player import TestPlayer
    from dataloader import FileDatasetsIter, worker_init_fn
    from lr_scheduler import LinearWarmUpCosineAnnealingLR
    from model import build_model, load_policy_state_compat
    from libriichi.consts import obs_shape
    from config import config
    from copy import deepcopy
    
    version = config['control']['version']

    online = config['control']['online']
    batch_size = config['control']['batch_size']
    opt_step_every = config['control']['opt_step_every']
    save_every = config['control']['save_every']
    test_every = config['control']['test_every']
    submit_every = config['control']['submit_every']
    old_update_every= config['control']['old_update_every']
    test_games = config['test_play']['games']
    assert save_every % opt_step_every == 0
    assert test_every == 0 or test_every % save_every == 0

    device = torch.device(config['control']['device'])
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = config['control']['enable_cudnn_benchmark']
    enable_amp = config['control']['enable_amp'] and device.type == 'cuda'
    enable_compile = config['control']['enable_compile']

    pts = config['env']['pts']
    eval_pts = get_eval_pts(config)
    pts_tensor = torch.tensor(pts, dtype=torch.float32, device=device)
    file_batch_size = config['dataset']['file_batch_size']
    reserve_ratio = config['dataset']['reserve_ratio']
    num_workers = config['dataset']['num_workers']
    num_epochs = config['dataset']['num_epochs']
    enable_augmentation = config['dataset']['enable_augmentation']
    augmented_first = config['dataset']['augmented_first']
    eps = config['optim']['eps']
    betas = config['optim']['betas']
    weight_decay = config['optim']['weight_decay']
    max_grad_norm = config['optim']['max_grad_norm']

    policy_cfg = config['policy']
    entropy_weight = policy_cfg['entropy_weight']
    clip_ratio = policy_cfg['clip_ratio']
    dual_clip = policy_cfg['dual_clip']
    downside_mult = float(policy_cfg.get('downside_mult', 1.0))
    rank4_risk_penalty = float(policy_cfg.get('rank4_risk_penalty', 0.0))
    value_coef = float(policy_cfg.get('value_coef', 0.5))
    critic_mix = float(policy_cfg.get('critic_mix', 0.6))
    critic_warmup_steps = int(policy_cfg.get('critic_warmup_steps', 500))
    ref_kl_weight = float(policy_cfg.get('ref_kl_weight', 0.0))
    ref_state_file = policy_cfg.get('ref_state_file', '')

    mortal, policy_net = build_model(config)
    mortal = mortal.to(device)
    policy_net = policy_net.to(device)
    all_models = (mortal, policy_net)
    if enable_compile:
        for m in all_models:
            m.compile()

    Old_mortal = deepcopy(mortal).eval()
    Old_policy_net = deepcopy(policy_net).eval()
    
    logging.info(f"version: {version} | arch: {config['resnet'].get('arch', 'resnet')}")
    logging.info(f'obs shape: {obs_shape(version)}')
    logging.info(f'mortal params: {parameter_count(mortal):,}')
    logging.info(f'policy params: {parameter_count(policy_net):,}')

    decay_params = []
    no_decay_params = []
    for model in (mortal, policy_net):
        params_dict = {}
        to_decay = set()
        for mod_name, mod in model.named_modules():
            for name, param in mod.named_parameters(prefix=mod_name, recurse=False):
                params_dict[name] = param
                if isinstance(mod, (nn.Linear, nn.Conv1d)) and name.endswith('weight'):
                    to_decay.add(name)
        decay_params.extend(params_dict[name] for name in sorted(to_decay))
        no_decay_params.extend(params_dict[name] for name in sorted(params_dict.keys() - to_decay))
    param_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params},
    ]
    optimizer = optim.AdamW(param_groups, lr=1, weight_decay=0, betas=betas, eps=eps)
    scheduler = LinearWarmUpCosineAnnealingLR(optimizer, **config['optim']['scheduler'])
    scaler = GradScaler(device.type, enabled=enable_amp)
    test_player = TestPlayer() if test_every > 0 else None
    best_perf = {
        'avg_rank': 4.0,
        'avg_pt': float(min(eval_pts)),
        'rank_4_rate': 1.0,
    }

    steps = 0
    state_file = config['control']['state_file']
    best_state_file = config['control']['best_state_file']
    _manager, shared_stats = make_shared_stats(num_workers)
    if path.exists(state_file):
        state = torch.load(state_file, weights_only=False, map_location=device)
        timestamp = datetime.fromtimestamp(state['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
        logging.info(f'loaded: {timestamp}')
        mortal.load_state_dict(state['mortal'])
        Old_mortal.load_state_dict(state['mortal'])
        load_policy_state_compat(policy_net, state['policy_net'])
        load_policy_state_compat(Old_policy_net, state['policy_net'])
        if not online or state['config']['control']['online']:
            try:
                optimizer.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler'])
            except Exception as err:
                logging.warning(f'optimizer state changed, re-initializing optimizer: {err}')
            if 'shared_stats' in state and state['shared_stats'] is not None:
                shared_stats['count'].value = state['shared_stats']['count']
                shared_stats['mean'].value = state['shared_stats']['mean']
                shared_stats['M2'].value = float(state['shared_stats']['variance'] * state['shared_stats']['count']) 
        scaler.load_state_dict(state['scaler'])
        best_perf = state['best_perf']
        steps = state['steps']

    # 可选离线参考策略 KL 锚点（防止在线 PPO 漂移丢失高段避四防守纪律）
    ref_mortal, ref_policy_net = None, None
    if ref_kl_weight > 0.0 and ref_state_file and path.exists(ref_state_file):
        ref_state = torch.load(ref_state_file, weights_only=False, map_location='cpu')
        ref_mortal, ref_policy_net = build_model(ref_state['config'])
        ref_mortal.load_state_dict(ref_state['mortal'])
        load_policy_state_compat(ref_policy_net, ref_state.get('policy_net', ref_state.get('current_dqn')))
        ref_mortal = ref_mortal.to(device).eval().requires_grad_(False)
        ref_policy_net = ref_policy_net.to(device).eval().requires_grad_(False)
        logging.info(f'loaded reference KL anchor (weight={ref_kl_weight}) from {ref_state_file}')
       
    optimizer.zero_grad(set_to_none=True)

    if device.type == 'cuda':
        logging.info(f'device: {device} ({torch.cuda.get_device_name(device)})')
    else:
        logging.info(f'device: {device}')

    if online:
        submit_param(mortal, policy_net, is_idle=True)
        logging.info('param has been submitted')

    os.makedirs(config['control']['tensorboard_dir'], exist_ok=True)
    writer = SummaryWriter(config['control']['tensorboard_dir'])
    stats = {
        'important_ratio': 0,
        'entropy': 0,
        'value_loss': 0,
        'kl_loss': 0,
        'loss': 0,
        'stats': 0,
    }
    idx = 0

    def train_epoch():
        nonlocal steps
        nonlocal idx
        nonlocal stats
        nonlocal Old_mortal
        nonlocal Old_policy_net

        player_names = []
        if online:
            player_names = ['trainee']
            dirname = drain()
            file_list = list(map(lambda p: path.join(dirname, p), os.listdir(dirname)))
        else:
            player_names_set = set()
            for filename in config['dataset']['player_names_files']:
                if not filename or not path.exists(filename):
                    logging.warning(f'player_names_file not found ({filename!r}), skipping filter')
                    continue
                with open(filename, encoding='utf-8') as f:
                    player_names_set.update(filtered_trimmed_lines(f))
            player_names = list(player_names_set)
            logging.info(f'loaded {len(player_names):,} players')

            file_index = config['dataset']['file_index']
            if path.exists(file_index):
                index = torch.load(file_index, weights_only=False)
                file_list = index['file_list']
            else:
                logging.info('building file index...')
                file_list = []
                for pat in config['dataset']['globs']:
                    file_list.extend(glob(pat, recursive=True))
                if len(player_names_set) > 0:
                    filtered = []
                    for filename in tqdm(file_list, unit='file'):
                        with gzip.open(filename, 'rt', encoding='utf-8') as f:
                            start = json.loads(next(f))
                            if not set(start['names']).isdisjoint(player_names_set):
                                filtered.append(filename)
                    file_list = filtered
                file_list.sort(reverse=True)
                atomic_torch_save({'file_list': file_list}, file_index)
        logging.info(f'file list size: {len(file_list):,}')
        if len(file_list) == 0:
            raise ValueError('No dataset files found. Check dataset.globs or drain directory.')

        before_next_test_play = (test_every - steps % test_every) % test_every if test_every > 0 else -1
        logging.info(f'total steps: {steps:,} (~{before_next_test_play:,})')

        if num_workers > 1:
            random.shuffle(file_list)
        file_data = FileDatasetsIter(
            version = version,
            file_list = file_list,
            pts = pts,
            shared_stats=shared_stats,
            file_batch_size = file_batch_size,
            reserve_ratio = reserve_ratio,
            player_names = player_names,
            num_epochs = num_epochs,
            enable_augmentation = enable_augmentation,
            augmented_first = augmented_first,
        )
        data_loader = iter(DataLoader(
            dataset = file_data,
            batch_size = batch_size,
            drop_last = False,
            num_workers = num_workers,
            pin_memory = (device.type == 'cuda'),
            worker_init_fn = worker_init_fn if num_workers > 0 else None,
            persistent_workers = (num_workers > 0),
        ))

        remaining_obs = []
        remaining_actions = []
        remaining_masks = []
        remaining_advantage = []
        remaining_rank_prob = []
        remaining_bs = 0
        pb = tqdm(total=save_every, desc='TRAIN', initial=steps % save_every)

        def train_batch(obs, actions, masks, advantage, target_rank_prob):
            nonlocal steps
            nonlocal idx
            nonlocal pb
            nonlocal Old_mortal
            nonlocal Old_policy_net

            obs = obs.to(dtype=torch.float32, device=device)
            actions = actions.to(dtype=torch.int64, device=device)
            masks = masks.to(dtype=torch.bool, device=device)
            advantage = advantage.to(dtype=torch.float32, device=device)
            target_rank_prob = target_rank_prob.to(dtype=torch.float32, device=device)
            assert masks[range(batch_size), actions].all()

            with torch.no_grad():
                with torch.autocast(device.type, enabled=enable_amp):
                    old_dist = Categorical(probs=Old_policy_net(Old_mortal(obs), masks))
                    old_log_prob = old_dist.log_prob(actions)
                    ref_probs = None
                    if ref_mortal is not None and ref_policy_net is not None:
                        ref_probs = ref_policy_net(ref_mortal(obs), masks)

            with torch.autocast(device.type, enabled=enable_amp):
                probs, rank_logits = policy_net.forward_with_value(mortal(obs), masks)
                dist = Categorical(probs=probs)

                rank_log_probs = F.log_softmax(rank_logits, dim=-1)
                value_loss = -(target_rank_prob * rank_log_probs).sum(dim=-1).mean()

                eff_adv = advantage
                if critic_mix > 0.0:
                    with torch.no_grad():
                        pred_p = rank_logits.detach().softmax(dim=-1)
                        step_delta = (target_rank_prob - pred_p) @ pts_tensor
                        if downside_mult != 1.0:
                            step_delta = torch.where(step_delta < 0, step_delta * downside_mult, step_delta)
                        if rank4_risk_penalty > 0.0:
                            dp4 = torch.clamp(target_rank_prob[:, 3] - pred_p[:, 3], min=0.0)
                            step_delta = step_delta - rank4_risk_penalty * dp4
                        step_adv = (step_delta - step_delta.mean()) / step_delta.std().clamp(min=1e-5)
                        mix = critic_mix * min(1.0, (steps + 1) / max(1, critic_warmup_steps))
                        eff_adv = (1.0 - mix) * advantage + mix * step_adv

                new_log_prob = dist.log_prob(actions)
                ratio = (new_log_prob - old_log_prob).exp()
                loss1 = ratio * eff_adv
                loss2 = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * eff_adv
                min_loss = torch.min(loss1, loss2)

                clip_loss = torch.where(
                    eff_adv < 0,
                    torch.max(min_loss, dual_clip * eff_adv),
                    min_loss,
                )
                entropy = dist.entropy()
                entropy_loss = entropy * entropy_weight

                kl_loss = torch.zeros((), dtype=torch.float32, device=device)
                if ref_probs is not None and ref_kl_weight > 0.0:
                    safe_p = probs.clamp(min=1e-8)
                    safe_ref = ref_probs.clamp(min=1e-8)
                    kl_per_sample = (probs * (safe_p.log() - safe_ref.log())).masked_fill(~masks, 0.0).sum(dim=-1)
                    kl_loss = ref_kl_weight * kl_per_sample.mean()

                loss = -(clip_loss + entropy_loss).mean() + value_coef * value_loss + kl_loss
            scaler.scale(loss / opt_step_every).backward()

            with torch.inference_mode():
                stats['important_ratio'] += ratio.mean()
                stats['entropy'] += entropy.mean()
                stats['value_loss'] += value_loss
                stats['kl_loss'] += kl_loss
                stats['loss'] += loss

            steps += 1
            idx += 1
            if idx % opt_step_every == 0:
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    params = chain.from_iterable(g['params'] for g in optimizer.param_groups)
                    clip_grad_norm_(params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            pb.update(1)

            if online and steps % submit_every == 0:
                submit_param(mortal, policy_net, is_idle=False)
                logging.info('param has been submitted')

            if steps % save_every == 0:
                pb.close()

                writer.add_scalar('important_ratio/ratio', stats['important_ratio'] / save_every, steps)
                writer.add_scalar('entropy/entropy', stats['entropy'] / save_every, steps)
                writer.add_scalar('value_loss', stats['value_loss'] / save_every, steps)
                writer.add_scalar('kl_loss', stats['kl_loss'] / save_every, steps)
                writer.add_scalar('loss', stats['loss'] / save_every, steps)
                if not online:
                    pass
                writer.flush()

                for k in stats:
                    stats[k] = 0
                idx = 0

                before_next_test_play = (test_every - steps % test_every) % test_every if test_every > 0 else -1
                logging.info(f'total steps: {steps:,} (~{before_next_test_play:,})')
                stats_dict = save_shared_stats(shared_stats, steps, writer)
                state = {
                    'mortal': mortal.state_dict(),
                    'policy_net': policy_net.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'steps': steps,
                    'timestamp': datetime.now().timestamp(),
                    'best_perf': best_perf,
                    'config': config,
                    'shared_stats': stats_dict,
                }
                atomic_torch_save(state, state_file)

                if online and steps % submit_every != 0:
                    submit_param(mortal, policy_net, is_idle=False)
                    logging.info('param has been submitted')

                if steps % old_update_every == 0:
                    Old_mortal.load_state_dict(mortal.state_dict())
                    Old_policy_net.load_state_dict(policy_net.state_dict())

                if test_every > 0 and steps % test_every == 0 and test_player is not None and test_player.baseline_engine is not None:
                    stat = test_player.test_play(max(1, test_games // 4), mortal, policy_net, device)
                    mortal.train()
                    policy_net.train()

                    avg_pt = calc_stat_avg_pt(stat, eval_pts)
                    avg_rank = float(stat.avg_rank)
                    r4_rate = float(stat.rank_4_rate)
                    prev_r4 = best_perf.get('rank_4_rate', 1.0)
                    better = (avg_pt > best_perf['avg_pt']) or (
                        math.isclose(avg_pt, best_perf['avg_pt'], rel_tol=1e-6) and r4_rate <= prev_r4
                    )
                    if better:
                        past_best = best_perf.copy()
                        best_perf['avg_pt'] = avg_pt
                        best_perf['avg_rank'] = avg_rank
                        best_perf['rank_4_rate'] = r4_rate

                    logging.info(f'avg rank: {avg_rank:.6} | 4th rate: {r4_rate:.2%} | avoid-4th pt: {avg_pt:.6}')
                    writer.add_scalar('test_play/avg_ranking', stat.avg_rank, steps)
                    writer.add_scalar('test_play/avg_pt', avg_pt, steps)
                    writer.add_scalars('test_play/ranking', {
                        '1st': stat.rank_1_rate,
                        '2nd': stat.rank_2_rate,
                        '3rd': stat.rank_3_rate,
                        '4th': stat.rank_4_rate,
                    }, steps)
                    writer.add_scalars('test_play/behavior', {
                        'agari': stat.agari_rate,
                        'houjuu': stat.houjuu_rate,
                        'fuuro': stat.fuuro_rate,
                        'riichi': stat.riichi_rate,
                    }, steps)
                    writer.add_scalars('test_play/agari_point', {
                        'overall': stat.avg_point_per_agari,
                        'riichi': stat.avg_point_per_riichi_agari,
                        'fuuro': stat.avg_point_per_fuuro_agari,
                        'dama': stat.avg_point_per_dama_agari,
                    }, steps)
                    writer.add_scalar('test_play/houjuu_point', stat.avg_point_per_houjuu, steps)
                    writer.add_scalar('test_play/point_per_round', stat.avg_point_per_round, steps)
                    writer.add_scalars('test_play/key_step', {
                        'agari_jun': stat.avg_agari_jun,
                        'houjuu_jun': stat.avg_houjuu_jun,
                        'riichi_jun': stat.avg_riichi_jun,
                    }, steps)
                    writer.add_scalars('test_play/riichi', {
                        'agari_after_riichi': stat.agari_rate_after_riichi,
                        'houjuu_after_riichi': stat.houjuu_rate_after_riichi,
                        'chasing_riichi': stat.chasing_riichi_rate,
                        'riichi_chased': stat.riichi_chased_rate,
                    }, steps)
                    writer.add_scalar('test_play/riichi_point', stat.avg_riichi_point, steps)
                    writer.add_scalars('test_play/fuuro', {
                        'agari_after_fuuro': stat.agari_rate_after_fuuro,
                        'houjuu_after_fuuro': stat.houjuu_rate_after_fuuro,
                    }, steps)
                    writer.add_scalar('test_play/fuuro_num', stat.avg_fuuro_num, steps)
                    writer.add_scalar('test_play/fuuro_point', stat.avg_fuuro_point, steps)
                    writer.flush()

                    if better:
                        atomic_torch_save(state, state_file)
                        logging.info(
                            'a new record has been made, '
                            f'pt: {past_best["avg_pt"]:.4} -> {best_perf["avg_pt"]:.4}, '
                            f'rank: {past_best["avg_rank"]:.4} -> {best_perf["avg_rank"]:.4}, '
                            f'4th: {past_best.get("rank_4_rate", 1.0):.2%} -> {best_perf["rank_4_rate"]:.2%}, '
                            f'saving to {best_state_file}'
                        )
                        ensure_parent_dir(best_state_file)
                        shutil.copy(state_file, best_state_file)

                        # 归档进历史冠军对手池并可选晋升当前采样 baseline
                        btrain_cfg = config.get('baseline', {}).get('train', {})
                        pool_dir = btrain_cfg.get('pool_dir', '')
                        if pool_dir:
                            os.makedirs(pool_dir, exist_ok=True)
                            pool_ckpt = path.join(pool_dir, f'champ_step_{steps:08d}.pth')
                            shutil.copy(state_file, pool_ckpt)
                            max_pool = int(btrain_cfg.get('max_pool_size', 6))
                            pool_files = sorted(glob(path.join(pool_dir, 'champ_step_*.pth')))
                            for old_f in pool_files[:-max_pool]:
                                try:
                                    os.remove(old_f)
                                except OSError:
                                    pass
                        if btrain_cfg.get('auto_promote_baseline', False):
                            base_target = btrain_cfg.get('state_file', '')
                            if base_target:
                                ensure_parent_dir(base_target)
                                tmp_base = f'{base_target}.tmp'
                                shutil.copy(state_file, tmp_base)
                                os.replace(tmp_base, base_target)
                                logging.info(f'promoted new champion to active baseline -> {base_target}')
                    if online:
                        # BUG: This is a bug with unknown reason. When training
                        # in online mode, the process will get stuck here. This
                        # is the reason why `main` spawns a sub process to train
                        # in online mode instead of going for training directly.
                        sys.exit(0)
                pb = tqdm(total=save_every, desc='TRAIN')

        for obs, actions, masks, advantage, target_rank_prob in data_loader:
            bs = obs.shape[0]
            if bs != batch_size:
                remaining_obs.append(obs)
                remaining_actions.append(actions)
                remaining_masks.append(masks)
                remaining_advantage.append(advantage)
                remaining_rank_prob.append(target_rank_prob)
                remaining_bs += bs
                continue
            train_batch(obs, actions, masks, advantage, target_rank_prob)

        remaining_batches = remaining_bs // batch_size
        if remaining_batches > 0:
            obs = torch.cat(remaining_obs, dim=0)
            actions = torch.cat(remaining_actions, dim=0)
            masks = torch.cat(remaining_masks, dim=0)
            advantage = torch.cat(remaining_advantage, dim=0)
            target_rank_prob = torch.cat(remaining_rank_prob, dim=0)

            start = 0
            end = batch_size
            while end <= remaining_bs:
                train_batch(
                    obs[start:end],
                    actions[start:end],
                    masks[start:end],
                    advantage[start:end],
                    target_rank_prob[start:end],
                )
                start = end
                end += batch_size
        pb.close()
        del data_loader
        gc.collect()

        if online:
            submit_param(mortal, policy_net, is_idle=True)
            logging.info('param has been submitted')

    def save_shared_stats(shared_stats, steps, writer):
  
        count = shared_stats['count'].value
        mean = shared_stats['mean'].value
        m2 = shared_stats['M2'].value

        if count == 0:
            return {'count': 0, 'mean': 0, 'variance': 0}
        
        if count > 0:
       
            variance = m2 / count if count > 1 else 0
            std_dev = math.sqrt(variance)
            writer.add_scalar('stats/count', count, steps)
            writer.add_scalar('stats/mean', mean, steps)
            writer.add_scalar('stats/std_dev', std_dev, steps)
            return {
            'count': count,
            'mean': mean,
            'variance': variance,
            'std_dev': std_dev
            }
       
  

    while True:
        train_epoch()
        gc.collect()
        # torch.cuda.empty_cache()
        # torch.cuda.synchronize()
        if not online:
            # only run one epoch for offline for easier control
            break
    

def main():
    import os
    import sys
    import time
    from subprocess import Popen
    from config import config

    # do not set this env manually
    is_sub_proc_key = 'MORTAL_IS_SUB_PROC'
    online = config['control']['online']
    if not online or os.environ.get(is_sub_proc_key, '0') == '1':
        train()
        return

    cmd = (sys.executable, __file__)
    env = {
        is_sub_proc_key: '1',
        **os.environ.copy(),
    }
    while True:
        child = Popen(
            cmd,
            stdin = sys.stdin,
            stdout = sys.stdout,
            stderr = sys.stderr,
            env = env,
        )
        if (code := child.wait()) != 0:
            sys.exit(code)
        time.sleep(3)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
