import threading
import torch
import numpy as np


class _LocalValue:
    def __init__(self, value):
        self.value = value

class RewardCalculator:
    def __init__(
        self,
        grp=None,
        pts=None,
        uniform_init=False,
        shared_stats=None,
        downside_mult: float = 1.0,
        rank4_risk_penalty: float = 0.0,
    ):
        self.device = torch.device('cpu')
        self.grp = grp.to(self.device).eval() if grp is not None else None
        self.uniform_init = uniform_init
        self.downside_mult = float(downside_mult)
        self.rank4_risk_penalty = float(rank4_risk_penalty)

        pts = pts or [7.5, 5.0, 0.0, -20.0]
        self.pts = torch.tensor(pts, dtype=torch.float64, device=self.device)

        if shared_stats is None:
            self.shared_stats = {
                'count': _LocalValue(0),
                'mean': _LocalValue(0.0),
                'M2': _LocalValue(0.0),
                'lock': threading.Lock(),
            }
        else:
            self.shared_stats = shared_stats

    def calc_grp(self, grp_feature):
        seq = list(map(
            lambda idx: torch.as_tensor(grp_feature[:idx+1], device=self.device),
            range(len(grp_feature)),
        ))

        with torch.inference_mode():
            logits = self.grp(seq)
        matrix = self.grp.calc_matrix(logits)
        return matrix
    
    def calc_rank_prob(self, player_id, grp_feature, rank_by_player):
        matrix = self.calc_grp(grp_feature)

        final_ranking = torch.zeros((1, 4), device=self.device)
        final_ranking[0, rank_by_player[player_id]] = 1.
        rank_prob = torch.cat((matrix[:, player_id], final_ranking))
        if self.uniform_init:
            rank_prob[0, :] = 1 / 4
        return rank_prob
    
    def _standardize(self, reward_np: np.ndarray) -> np.ndarray:
        if len(reward_np) == 0:
            return reward_np

        batch_count = len(reward_np)
        batch_mean, batch_M2 = 0.0, 0.0
        for i, r in enumerate(reward_np):
            delta = r - batch_mean
            batch_mean += delta / (i + 1)
            delta2 = r - batch_mean
            batch_M2 += delta * delta2

        with self.shared_stats['lock']:
            global_count = self.shared_stats['count'].value
            global_mean = self.shared_stats['mean'].value
            global_M2 = self.shared_stats['M2'].value

            if global_count == 0:
                std = 1.0
            else:
                std = max(np.sqrt(global_M2 / global_count), 1e-8)

            total_count = global_count + batch_count
            if total_count > 0:
                delta_mean = batch_mean - global_mean
                combined_mean = (global_count * global_mean + batch_count * batch_mean) / total_count
                combined_M2 = global_M2 + batch_M2 + (delta_mean ** 2) * global_count * batch_count / total_count

                self.shared_stats['count'].value = total_count
                self.shared_stats['mean'].value = combined_mean
                self.shared_stats['M2'].value = combined_M2

        return ((reward_np - global_mean) / std).astype(np.float32)

    def calc_kyoku_targets(self, player_id, grp_feature, rank_by_player):
        """返回 (标准化局级避四优势 [K], 局末4顺位目标分布 [K, 4])。"""
        rank_prob = self.calc_rank_prob(player_id, grp_feature, rank_by_player)
        exp_pts = rank_prob @ self.pts
        reward = exp_pts[1:] - exp_pts[:-1]

        # 非对称下尾厌恶：掉分/顺位恶化惩罚放大
        if self.downside_mult != 1.0:
            reward = torch.where(reward < 0, reward * self.downside_mult, reward)

        # 显式四位概率上升惩罚：本小局令 P(4位) 升高时额外扣分
        if self.rank4_risk_penalty > 0.0:
            delta_p4 = rank_prob[1:, 3] - rank_prob[:-1, 3]
            reward = reward - self.rank4_risk_penalty * torch.clamp(delta_p4, min=0.0)

        reward_np = self._standardize(reward.cpu().numpy())
        post_rank_prob = rank_prob[1:].to(dtype=torch.float32).cpu().numpy()
        return reward_np, post_rank_prob

    def calc_delta_pt(self, player_id, grp_feature, rank_by_player):
        reward_np, _ = self.calc_kyoku_targets(player_id, grp_feature, rank_by_player)
        return reward_np
