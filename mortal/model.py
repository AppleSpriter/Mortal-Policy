import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from typing import *
from functools import partial
from itertools import permutations
from libriichi.consts import obs_shape, oracle_obs_shape, ACTION_SPACE, GRP_SIZE

def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=16, actv_builder=nn.ReLU, bias=True):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, channels // ratio, bias=bias),
            actv_builder(),
            nn.Linear(channels // ratio, channels, bias=bias),
        )
        if bias:
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.constant_(mod.bias, 0)

    def forward(self, x: Tensor):
        avg_out = self.shared_mlp(x.mean(-1))
        max_out = self.shared_mlp(x.amax(-1))
        weight = (avg_out + max_out).sigmoid()
        x = weight.unsqueeze(-1) * x
        return x

class ResBlock(nn.Module):
    def __init__(
        self,
        channels,
        *,
        norm_builder = nn.Identity,
        actv_builder = nn.ReLU,
        pre_actv = False,
    ):
        super().__init__()
        self.pre_actv = pre_actv

        if pre_actv:
            self.res_unit = nn.Sequential(
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            )
        else:
            self.res_unit = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
                actv_builder(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
                norm_builder(),
            )
            self.actv = actv_builder()
        self.ca = ChannelAttention(channels, actv_builder=actv_builder, bias=True)

    def forward(self, x):
        out = self.res_unit(x)
        out = self.ca(out)
        out = out + x
        if not self.pre_actv:
            out = self.actv(out)
        return out

class ResNet(nn.Module):
    def __init__(
        self,
        in_channels,
        conv_channels,
        num_blocks,
        *,
        norm_builder = nn.Identity,
        actv_builder = nn.ReLU,
        pre_actv = False,
    ):
        super().__init__()

        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResBlock(
                conv_channels,
                norm_builder = norm_builder,
                actv_builder = actv_builder,
                pre_actv = pre_actv,
            ))

        layers = [nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=1, bias=False)]
        if pre_actv:
            layers += [*blocks, norm_builder(), actv_builder()]
        else:
            layers += [norm_builder(), actv_builder(), *blocks]
        layers += [
            nn.Conv1d(conv_channels, 32, kernel_size=3, padding=1),
            actv_builder(),
            nn.Flatten(),
            nn.Linear(32 * 34, 1024),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class Brain(nn.Module):
    def __init__(self, *, conv_channels, num_blocks, is_oracle=False, version=1, Norm = "BN"):
        super().__init__()
        self.is_oracle = is_oracle
        self.version = version

        in_channels = obs_shape(version)[0]
        if is_oracle:
            in_channels += oracle_obs_shape(version)[0]

        norm_builder = partial(nn.BatchNorm1d, conv_channels, momentum=0.01)
        actv_builder = partial(nn.Mish, inplace=True)
        pre_actv = True

        match version:
            case 1:
                actv_builder = partial(nn.ReLU, inplace=True)
                pre_actv = False
                self.latent_net = nn.Sequential(
                    nn.Linear(1024, 512),
                    nn.ReLU(inplace=True),
                )
                self.mu_head = nn.Linear(512, 512)
                self.logsig_head = nn.Linear(512, 512)
            case 2:
                pass
            case 3 | 4:
                norm_builder = partial(nn.BatchNorm1d, conv_channels, momentum=0.01, eps=1e-3)
                if Norm == "GN":
                    norm_builder = partial(nn.GroupNorm, num_channels=conv_channels,num_groups=32, eps=1e-3)
            case _:
                raise ValueError(f'Unexpected version {self.version}')

        self.encoder = ResNet(
            in_channels = in_channels,
            conv_channels = conv_channels,
            num_blocks = num_blocks,
            norm_builder = norm_builder,
            actv_builder = actv_builder,
            pre_actv = pre_actv,
        )
        self.actv = actv_builder()

        # always use EMA or CMA when True
        self._freeze_bn = False

    def forward(self, obs: Tensor, invisible_obs: Optional[Tensor] = None) -> Union[Tuple[Tensor, Tensor], Tensor]:
        if self.is_oracle:
            assert invisible_obs is not None
            obs = torch.cat((obs, invisible_obs), dim=1)
        phi = self.encoder(obs)

        match self.version:
            case 1:
                latent_out = self.latent_net(phi)
                mu = self.mu_head(latent_out)
                logsig = self.logsig_head(latent_out)
                return mu, logsig
            case 2 | 3 | 4:
                return self.actv(phi)
            case _:
                raise ValueError(f'Unexpected version {self.version}')

    def train(self, mode=True):
        super().train(mode)
        if self._freeze_bn:
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.eval()
                    # I don't think this benefits
                    # module.requires_grad_(False)
        return self

    def reset_running_stats(self):
        for mod in self.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.reset_running_stats()

    def freeze_bn(self, value: bool):
        self._freeze_bn = value
        return self.train(self.training)

class CategoricalPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 256)
        self.fc2 = nn.Linear(256, ACTION_SPACE)
        self.value_fc1 = nn.Linear(1024, 256)
        self.value_fc2 = nn.Linear(256, 4)
        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2, gain=0.01)
        orthogonal_init(self.value_fc1)
        orthogonal_init(self.value_fc2, gain=0.1)

    def _policy_probs(self, phi: Tensor, mask: Tensor) -> Tensor:
        h = torch.tanh(self.fc1(phi))
        logits = self.fc2(h).float().masked_fill(~mask, -torch.inf)
        return torch.softmax(logits, dim=-1)

    def predict_rank_logits(self, phi: Tensor) -> Tensor:
        return self.value_fc2(F.silu(self.value_fc1(phi))).float()

    def forward_with_value(self, phi: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        return self._policy_probs(phi, mask), self.predict_rank_logits(phi)

    def forward(self, phi, mask):
        return self._policy_probs(phi, mask)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SuitConv1d(nn.Module):
    """数牌（万/筒/索各9张）共享 k=3 卷积核以保持花色等变并隔离花色边界；字牌（7张）走独立 k=1 变换。"""
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.suit_conv = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=bias)
        self.honor_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        b, c, _ = x.shape
        suits = x[:, :, :27].reshape(b, c, 3, 9).permute(0, 2, 1, 3).reshape(b * 3, c, 9)
        suits_out = self.suit_conv(suits)
        c_out = suits_out.shape[1]
        suits_out = suits_out.reshape(b, 3, c_out, 9).permute(0, 2, 1, 3).reshape(b, c_out, 27)
        honors_out = self.honor_conv(x[:, :, 27:])
        return torch.cat((suits_out, honors_out), dim=2)


class SuitResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = math.gcd(32, channels)
        self.norm1 = nn.GroupNorm(groups, channels, eps=1e-3)
        self.conv1 = SuitConv1d(channels, channels, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels, eps=1e-3)
        self.conv2 = SuitConv1d(channels, channels, bias=False)
        self.actv = nn.SiLU(inplace=True)
        self.ca = ChannelAttention(channels, actv_builder=nn.SiLU, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(self.actv(self.norm1(x)))
        out = self.conv2(self.actv(self.norm2(out)))
        out = self.ca(out)
        return x + out


class TileSemanticEmbedding(nn.Module):
    """结构化牌位语义位置编码：花色嵌入(万/筒/索/字) + 序数嵌入(1..9) + 34牌独立嵌入。"""
    def __init__(self, d_model: int):
        super().__init__()
        suit_ids = torch.tensor([0] * 9 + [1] * 9 + [2] * 9 + [3] * 7, dtype=torch.long)
        rank_ids = torch.tensor(list(range(1, 10)) * 3 + [0] * 7, dtype=torch.long)
        tile_ids = torch.arange(34, dtype=torch.long)
        self.register_buffer('suit_ids', suit_ids, persistent=False)
        self.register_buffer('rank_ids', rank_ids, persistent=False)
        self.register_buffer('tile_ids', tile_ids, persistent=False)

        self.suit_emb = nn.Embedding(4, d_model)
        self.rank_emb = nn.Embedding(10, d_model)
        self.tile_emb = nn.Embedding(34, d_model)
        for emb in (self.suit_emb, self.rank_emb, self.tile_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

    def forward(self) -> Tensor:
        pos = self.suit_emb(self.suit_ids) + self.rank_emb(self.rank_ids) + self.tile_emb(self.tile_ids)
        return pos.unsqueeze(0)  # (1, 34, D)


class TileTransformerBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Multi-Head Self-Attention + SwiGLU FFN（AMP FP16 & RL 梯度稳定）。"""
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f'conv_channels ({d_model}) must be divisible by num_heads ({num_heads})')
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        ffn_hidden = ((int(d_model * 8 / 3) + 31) // 32) * 32
        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * ffn_hidden, bias=False)
        self.w3 = nn.Linear(ffn_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q.transpose(1, 2))
        k = self.k_norm(k.transpose(1, 2))
        v = v.transpose(1, 2)

        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(b, l, d)))

        gate, up = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(gate) * up))
        return x


class HybridBrain(nn.Module):
    """分花色局部卷积残差 + 34-Token (加 1 个 [CLS] 全局 Token) Transformer 主干。"""
    def __init__(
        self,
        *,
        conv_channels: int = 256,
        num_blocks: int = 8,
        num_tf_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0,
        is_oracle: bool = False,
        version: int = 4,
    ):
        super().__init__()
        if version not in (2, 3, 4):
            raise ValueError(f'HybridBrain supports version 2/3/4, got {version}')
        self.is_oracle = is_oracle
        self.version = version
        self.d_model = conv_channels

        in_channels = obs_shape(version)[0]
        if is_oracle:
            in_channels += oracle_obs_shape(version)[0]

        self.stem = SuitConv1d(in_channels, conv_channels, bias=False)
        self.conv_blocks = nn.Sequential(*(SuitResBlock(conv_channels) for _ in range(num_blocks)))
        groups = math.gcd(32, conv_channels)
        self.post_conv_norm = nn.GroupNorm(groups, conv_channels, eps=1e-3)
        self.post_conv_actv = nn.SiLU(inplace=True)

        self.tile_pos = TileSemanticEmbedding(conv_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, conv_channels))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        self.tf_blocks = nn.ModuleList([
            TileTransformerBlock(conv_channels, num_heads=num_heads, dropout=dropout)
            for _ in range(num_tf_layers)
        ])
        self.final_norm = RMSNorm(conv_channels)

    def forward(self, obs: Tensor, invisible_obs: Optional[Tensor] = None) -> Tensor:
        if self.is_oracle:
            assert invisible_obs is not None
            obs = torch.cat((obs, invisible_obs), dim=1)
        x = self.stem(obs)
        x = self.conv_blocks(x)
        x = self.post_conv_actv(self.post_conv_norm(x))

        # (B, C, 34) -> (B, 34, C) + 结构化牌位编码，并在首位拼 [CLS] -> (B, 35, C)
        tokens = x.transpose(1, 2) + self.tile_pos().to(dtype=x.dtype)
        cls_tok = self.cls_token.to(dtype=x.dtype).expand(obs.shape[0], -1, -1)
        seq = torch.cat((cls_tok, tokens), dim=1)

        for blk in self.tf_blocks:
            seq = blk(seq)
        return self.final_norm(seq)


class TokenCategoricalPolicy(nn.Module):
    """牌位对齐解耦动作头：
    - 0..33 (34普通切牌 + kan_select): 由 34 个牌位 Token 直接投出
    - 34..36 (5mr/5pr/5sr 赤五切牌): 由 5m/5p/5s 三个牌位 Token (idx 4, 13, 22) 投出
    - 37..45 (立直/吃低中上/碰/杠/和/九种流局/Pass): 由 [CLS] 全局 Token 投出
    """
    AKA_INDICES = (4, 13, 22)

    def __init__(self, d_model: int = 256):
        super().__init__()
        half = max(64, d_model // 2)
        self.cls_to_tile = nn.Linear(d_model, d_model)
        self.tile_fc1 = nn.Linear(d_model, half)
        self.tile_fc2 = nn.Linear(half, 1)

        self.aka_fc1 = nn.Linear(d_model, half)
        self.aka_fc2 = nn.Linear(half, 1)

        self.global_fc1 = nn.Linear(d_model, d_model)
        self.global_fc2 = nn.Linear(d_model, ACTION_SPACE - 37)

        # 4顺位概率分布 Critic: 由全局 [CLS] 预测本小局结束后的 [P1, P2, P3, P4]
        self.value_fc1 = nn.Linear(d_model, d_model)
        self.value_fc2 = nn.Linear(d_model, 4)

        for layer in (self.cls_to_tile, self.tile_fc1, self.aka_fc1, self.global_fc1, self.value_fc1):
            orthogonal_init(layer, gain=1.0)
        for out_layer in (self.tile_fc2, self.aka_fc2, self.global_fc2):
            orthogonal_init(out_layer, gain=0.01)
        orthogonal_init(self.value_fc2, gain=0.1)

    def _policy_probs(self, phi: Tensor, mask: Tensor) -> Tensor:
        cls_tok = phi[:, 0, :]
        tile_toks = phi[:, 1:, :] + self.cls_to_tile(cls_tok).unsqueeze(1)

        tile_logits = self.tile_fc2(torch.tanh(self.tile_fc1(tile_toks))).squeeze(-1)  # (B, 34)
        aka_toks = tile_toks[:, self.AKA_INDICES, :]
        aka_logits = self.aka_fc2(torch.tanh(self.aka_fc1(aka_toks))).squeeze(-1)      # (B, 3)
        global_logits = self.global_fc2(torch.tanh(self.global_fc1(cls_tok)))          # (B, 9)

        logits = torch.cat((tile_logits, aka_logits, global_logits), dim=-1).float()
        logits = logits.masked_fill(~mask, -torch.inf)
        return torch.softmax(logits, dim=-1)

    def predict_rank_logits(self, phi: Tensor) -> Tensor:
        cls_tok = phi[:, 0, :]
        return self.value_fc2(F.silu(self.value_fc1(cls_tok))).float()

    def forward_with_value(self, phi: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        return self._policy_probs(phi, mask), self.predict_rank_logits(phi)

    def forward(self, phi: Tensor, mask: Tensor) -> Tensor:
        return self._policy_probs(phi, mask)


def load_policy_state_compat(policy_module: nn.Module, state_dict: Dict[str, Any]) -> None:
    """兼容加载旧版无 value_fc1/value_fc2 的 policy_net 权重，同时严格校验策略主干键名。"""
    missing, unexpected = policy_module.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in missing if not k.startswith('value_fc')]
    if bad_missing or unexpected:
        raise RuntimeError(f'Policy state_dict mismatch: missing={bad_missing}, unexpected={unexpected}')


def build_model(cfg: Dict[str, Any], is_oracle: bool = False) -> Tuple[nn.Module, nn.Module]:
    """根据 config['resnet'] 构建 (brain, policy_net)，兼容原版 'resnet' 与 'hybrid_transformer'。"""
    version = cfg['control'].get('version', 4)
    net_cfg = cfg['resnet']
    arch = net_cfg.get('arch', 'resnet').lower()
    conv_channels = net_cfg['conv_channels']
    num_blocks = net_cfg['num_blocks']

    if arch == 'resnet':
        norm = net_cfg.get('norm', net_cfg.get('Norm', 'GN'))
        brain = Brain(
            version=version,
            conv_channels=conv_channels,
            num_blocks=num_blocks,
            is_oracle=is_oracle,
            Norm=norm,
        )
        policy = CategoricalPolicy()
        return brain, policy

    if arch in ('hybrid_transformer', 'transformer', 'hybrid'):
        num_tf_layers = net_cfg.get('num_tf_layers', 4)
        num_heads = net_cfg.get('num_heads', 8)
        dropout = net_cfg.get('dropout', 0.0)
        brain = HybridBrain(
            version=version,
            conv_channels=conv_channels,
            num_blocks=num_blocks,
            num_tf_layers=num_tf_layers,
            num_heads=num_heads,
            dropout=dropout,
            is_oracle=is_oracle,
        )
        policy = TokenCategoricalPolicy(d_model=conv_channels)
        return brain, policy

    raise ValueError(f"Unsupported architecture {arch!r}; choose 'resnet' or 'hybrid_transformer'")

class DQN(nn.Module):
    def __init__(self, *, version=1):
        super().__init__()
        self.version = version
        match version:
            case 1:
                self.v_head = nn.Linear(512, 1)
                self.a_head = nn.Linear(512, ACTION_SPACE)
            case 2 | 3:
                hidden_size = 512 if version == 2 else 256
                self.v_head = nn.Sequential(
                    nn.Linear(1024, hidden_size),
                    nn.Mish(inplace=True),
                    nn.Linear(hidden_size, 1),
                )
                self.a_head = nn.Sequential(
                    nn.Linear(1024, hidden_size),
                    nn.Mish(inplace=True),
                    nn.Linear(hidden_size, ACTION_SPACE),
                )
            case 4:
                self.net = nn.Linear(1024, 1 + ACTION_SPACE)
                nn.init.constant_(self.net.bias, 0)

    def forward(self, phi, mask):
        if self.version == 4:
            v, a = self.net(phi).split((1, ACTION_SPACE), dim=-1)
        else:
            v = self.v_head(phi)
            a = self.a_head(phi)
        a_sum = a.masked_fill(~mask, 0.).sum(-1, keepdim=True)
        mask_sum = mask.sum(-1, keepdim=True)
        a_mean = a_sum / mask_sum
        q = (v + a - a_mean).masked_fill(~mask, -torch.inf)
        return q

class GRP(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.GRU(input_size=GRP_SIZE, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * num_layers, hidden_size * num_layers),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size * num_layers, 24),
        )
        for mod in self.modules():
            mod.to(torch.float64)

        # perms are the permutations of all possible rank-by-player result
        perms = torch.tensor(list(permutations(range(4))))
        perms_t = perms.transpose(0, 1)
        self.register_buffer('perms', perms)     # (24, 4)
        self.register_buffer('perms_t', perms_t) # (4, 24)

    # input: [grand_kyoku, honba, kyotaku, s[0], s[1], s[2], s[3]]
    # grand_kyoku: E1 = 0, S4 = 7, W4 = 11
    # s is 2.5 at E1
    # s[0] is score of player id 0
    def forward(self, inputs: List[Tensor]):
        lengths = torch.tensor([t.shape[0] for t in inputs], dtype=torch.int64)
        inputs = pad_sequence(inputs, batch_first=True)
        packed_inputs = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        return self.forward_packed(packed_inputs)

    def forward_packed(self, packed_inputs):
        _, state = self.rnn(packed_inputs)
        state = state.transpose(0, 1).flatten(1)
        logits = self.fc(state)
        return logits

    # (N, 24) -> (N, player, rank_prob)
    def calc_matrix(self, logits: Tensor):
        batch_size = logits.shape[0]
        probs = logits.softmax(-1)
        matrix = torch.zeros(batch_size, 4, 4, dtype=probs.dtype)
        for player in range(4):
            for rank in range(4):
                cond = self.perms_t[player] == rank
                matrix[:, player, rank] = probs[:, cond].sum(-1)
        return matrix

    # (N, 4) -> (N)
    def get_label(self, rank_by_player: Tensor):
        batch_size = rank_by_player.shape[0]
        perms = self.perms.expand(batch_size, -1, -1).transpose(0, 1)
        mappings = (perms == rank_by_player).all(-1).nonzero()

        labels = torch.zeros(batch_size, dtype=torch.int64, device=mappings.device)
        labels[mappings[:, 1]] = mappings[:, 0]
        return labels
