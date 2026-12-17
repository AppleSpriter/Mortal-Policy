import os
import threading
import torch
import socket
import struct
import time
from multiprocessing import Manager
from typing import *
from io import BytesIO
from functools import partial
from tqdm.auto import tqdm as orig_tqdm
from config import config

tqdm = partial(orig_tqdm, unit='batch', dynamic_ncols=True, ascii=True)

def parameter_count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def filtered_trimmed_lines(lines):
    return filter(lambda l: l, map(lambda l: l.strip(), lines))

def iter_grads(parameters, take=False):
    for p in parameters:
        if p.grad is not None:
            if take:
                # Set to zero instead of None to preserve the layout and make it
                # easier to assign back later
                yield p.grad.clone()
                p.grad.zero_()
            else:
                yield p.grad

def drain():
    remote = (config['online']['remote']['host'], config['online']['remote']['port'])
    while True:
        with socket.socket() as conn:
            conn.connect(remote)
            send_msg(conn, {'type': 'drain'})
            msg = recv_msg(conn)
        if msg['count'] == 0:
            time.sleep(5)
            continue
        return msg['drain_dir']

def submit_param(mortal, dqn, is_idle=False):
    remote = (config['online']['remote']['host'], config['online']['remote']['port'])
    with socket.socket() as conn:
        conn.connect(remote)
        send_msg(conn, {
            'type': 'submit_param',
            'mortal': mortal.state_dict(),
            'dqn': dqn.state_dict(),
            'is_idle': is_idle,
        })

def send_msg(conn: socket.socket, msg, packed=False):
    if packed:
        tx = msg
    else:
        buf = BytesIO()
        torch.save(msg, buf)
        tx = buf.getbuffer()
    conn.sendall(struct.pack('<Q', len(tx)))
    conn.sendall(tx)

def recv_msg(conn: socket.socket, map_location=torch.device('cpu')):
    rx = recv_binary(conn, 8)
    (size,) = struct.unpack('<Q', rx)
    rx = recv_binary(conn, size)
    return torch.load(BytesIO(rx), weights_only=False, map_location=map_location) # TODO: weights_only=True

def recv_binary(conn: socket.socket, size):
    assert size > 0
    ret = bytearray(size)
    buf = memoryview(ret)

    while len(buf) > 0:
        n = conn.recv_into(buf)
        if n == 0:
            raise UnexpectedEOF()
        buf = buf[n:]
    return bytes(ret)

class UnexpectedEOF(Exception):
    def __init__(self):
        super().__init__('unexpected EOF')


class _LocalValue:
    def __init__(self, value):
        self.value = value


def make_shared_stats(num_workers: int):
    if num_workers > 0:
        manager = Manager()
        shared_stats = {
            'count': manager.Value('i', 0),
            'mean': manager.Value('d', 0.0),
            'M2': manager.Value('d', 0.0),
            'lock': manager.Lock(),
        }
        return manager, shared_stats
    shared_stats = {
        'count': _LocalValue(0),
        'mean': _LocalValue(0.0),
        'M2': _LocalValue(0.0),
        'lock': threading.Lock(),
    }
    return None, shared_stats


def ensure_parent_dir(filepath: str):
    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        os.makedirs(parent, exist_ok=True)


def atomic_torch_save(obj, filepath: str):
    ensure_parent_dir(filepath)
    tmp_path = f'{filepath}.tmp'
    torch.save(obj, tmp_path)
    os.replace(tmp_path, filepath)


def get_eval_pts(cfg: Dict[str, Any]) -> List[float]:
    env_cfg = cfg.get('env', {})
    if 'eval_pts' in env_cfg:
        return [float(x) for x in env_cfg['eval_pts']]
    pts = [float(x) for x in env_cfg.get('pts', [90.0, 45.0, 0.0, -135.0])]
    scale = 10.0 if max(abs(x) for x in pts) <= 30.0 else 1.0
    return [x * scale for x in pts]


def calc_stat_avg_pt(stat, eval_pts: Sequence[float]) -> float:
    games = max(1, int(stat.game))
    counts = (stat.rank_1, stat.rank_2, stat.rank_3, stat.rank_4)
    return float(sum(c * w for c, w in zip(counts, eval_pts)) / games)
