"""下载天凤凤凰桌牌谱并直接转换为 Mortal / libriichi 可用的 MJAI (.json.gz) 格式。

特点：
1. 纯 Python 标准库（可选 tqdm 进度条），Windows / macOS / Linux 通用。
2. 支持从天凤近 7 日在线列表自动抓取，也支持从本地下载的历年索引（過去ログ .html.gz / .txt）或本地 XML 目录批量转换。
3. 自动按 log_id 哈希确定性划分 train/ 与 val/ 目录，直接对接 mortal/config.win_3060ti_16g.toml。
4. 支持断点续传、礼貌限速、以及通过 libriichi (Grp + GameplayLoader) 逐局校验，确保零坏档入库。

示例：
  # 快速测试：拉取并转换 30 场近 7 日四凤南喰赤牌谱
  python scripts/download_tenhou_mjai.py --out-dir mortal/work/dataset --limit 30

  # 正式拉取近 7 日全部四凤南喰赤牌谱（自动跳过已下载）
  python scripts/download_tenhou_mjai.py --out-dir mortal/work/dataset --limit 0

  # 从本地解压的天凤历年索引目录（含 scc*.html.gz 或 .txt）批量下载并转换
  python scripts/download_tenhou_mjai.py --index-dir D:/tenhou_2025 --out-dir mortal/work/dataset --limit 20000
"""

import argparse
import concurrent.futures
import glob
import gzip
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MORTAL_DIR = os.path.join(REPO_ROOT, 'mortal')

TENHOU_LIST_URL = 'https://tenhou.net/sc/raw/list.cgi'
TENHOU_DAT_BASE = 'https://tenhou.net/sc/raw/dat/'
TENHOU_LOG_BASE = 'https://tenhou.net/0/log/?'
USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
)

DRAW_RE = re.compile(r'^([TUVW])(\d+)$')
DISCARD_RE = re.compile(r'^([DEFG])(\d+)$')
LOG_ID_RE = re.compile(r'log=([0-9a-zA-Z_-]+)')
SCC_FILE_RE = re.compile(r'scc\d+\.html\.gz')

HONORS = ('E', 'S', 'W', 'N', 'P', 'F', 'C')
BAKAZES = ('E', 'S', 'W', 'N')


def tile_id_to_mjai(tid: int, has_aka: bool = True) -> str:
    if has_aka:
        if tid == 16:
            return '5mr'
        if tid == 52:
            return '5pr'
        if tid == 88:
            return '5sr'
    t = tid // 4
    if t < 9:
        return f'{t + 1}m'
    if t < 18:
        return f'{t - 8}p'
    if t < 27:
        return f'{t - 17}s'
    if t < 34:
        return HONORS[t - 27]
    raise ValueError(f'Invalid Tenhou tile id: {tid}')


def decode_tenhou_meld(who: int, m: int, has_aka: bool) -> Dict:
    from_rel = m & 0x3
    target = (who + from_rel) % 4

    if m & (1 << 2):  # Chi
        t = (m & 0xFC00) >> 10
        called_idx = t % 3
        t //= 3
        base = (t // 7) * 9 + (t % 7)
        r0 = (m >> 3) & 3
        r1 = (m >> 5) & 3
        r2 = (m >> 7) & 3
        tids = [(base + i) * 4 + r for i, r in enumerate((r0, r1, r2))]
        pai = tile_id_to_mjai(tids[called_idx], has_aka)
        consumed = [tile_id_to_mjai(tids[i], has_aka) for i in range(3) if i != called_idx]
        return {
            'type': 'chi',
            'actor': who,
            'target': target,
            'pai': pai,
            'consumed': consumed,
        }

    if m & (1 << 3):  # Pon
        unused = (m >> 5) & 3
        t = (m & 0xFE00) >> 9
        called_idx = t % 3
        tile_type = t // 3
        tids = [tile_type * 4 + i for i in range(4) if i != unused]
        pai = tile_id_to_mjai(tids[called_idx], has_aka)
        consumed = [tile_id_to_mjai(tids[i], has_aka) for i in range(3) if i != called_idx]
        return {
            'type': 'pon',
            'actor': who,
            'target': target,
            'pai': pai,
            'consumed': consumed,
        }

    if m & (1 << 4):  # Kakan
        unused = (m >> 5) & 3
        t = (m & 0xFE00) >> 9
        tile_type = t // 3
        added_tid = tile_type * 4 + unused
        pon_tids = [tile_type * 4 + i for i in range(4) if i != unused]
        return {
            'type': 'kakan',
            'actor': who,
            'pai': tile_id_to_mjai(added_tid, has_aka),
            'consumed': [tile_id_to_mjai(tid, has_aka) for tid in pon_tids],
        }

    if m & (1 << 5):  # Kita (sanma only)
        raise ValueError('Sanma kita meld is not supported')

    # Ankan / Daiminkan
    called_tid = (m & 0xFF00) >> 8
    tile_type = called_tid // 4
    all_tids = [tile_type * 4 + i for i in range(4)]
    if from_rel == 0:
        return {
            'type': 'ankan',
            'actor': who,
            'consumed': [tile_id_to_mjai(tid, has_aka) for tid in all_tids],
        }
    consumed = [tile_id_to_mjai(tid, has_aka) for tid in all_tids if tid != called_tid]
    return {
        'type': 'daiminkan',
        'actor': who,
        'target': target,
        'pai': tile_id_to_mjai(called_tid, has_aka),
        'consumed': consumed,
    }


def extract_elite_players_from_xml(xml_text: str, min_dan: int = 17, min_rate: float = 2100.0) -> List[str]:
    """从天凤 XML 的首条 <UN> 标签提取满足段位与 R 值门槛的高水平玩家名（16=七段, 17=八段, 18=九段, 19=十段, 20=天凤位）。"""
    root = ET.fromstring(xml_text)
    for elem in root:
        if elem.tag == 'UN' and 'dan' in elem.attrib:
            attr = elem.attrib
            names = [urllib.parse.unquote(attr.get(f'n{i}', '')) for i in range(4)]
            try:
                dans = [int(x) for x in attr.get('dan', '').split(',') if x]
                rates = [float(x) for x in attr.get('rate', '').split(',') if x]
            except ValueError:
                return []
            if len(dans) < 4 or len(rates) < 4:
                return []
            elites = []
            for i in range(4):
                if names[i] and names[i] != 'NoName' and dans[i] >= min_dan and rates[i] >= min_rate:
                    elites.append(names[i])
            return elites
    return []


def convert_tenhou_xml_to_mjai(
    xml_text: str,
    require_hanchan: bool = True,
    require_aka: bool = True,
    require_kuitan: bool = True,
) -> str:
    """将单局天凤 XML 字符串转换为 MJAI JSON Lines 字符串。"""
    root = ET.fromstring(xml_text)

    has_aka = True
    started = False
    in_kyoku = False
    kyoku_has_result = False
    has_owari = False
    last_draw_tid: List[Optional[int]] = [None, None, None, None]
    events: List[Dict] = []

    children = list(root)
    for idx, elem in enumerate(children):
        tag = elem.tag
        attr = elem.attrib

        if tag == 'GO':
            gtype = int(attr['type'])
            is_sanma = bool(gtype & 0x10)
            is_hanchan = bool(gtype & 0x08)
            no_kuitan = bool(gtype & 0x04)
            no_aka = bool(gtype & 0x02)
            if is_sanma:
                raise ValueError('Sanma (3-player) log skipped')
            if require_hanchan and not is_hanchan:
                raise ValueError('Tonpuu (east-only) log skipped')
            if require_kuitan and no_kuitan:
                raise ValueError('No-kuitan log skipped')
            if require_aka and no_aka:
                raise ValueError('No-aka log skipped')
            has_aka = not no_aka

        elif tag == 'UN':
            if not started:
                names = [urllib.parse.unquote(attr.get(f'n{i}', f'P{i}')) for i in range(4)]
                events.append({'type': 'start_game', 'names': names})
                started = True

        elif tag == 'INIT':
            if in_kyoku:
                events.append({'type': 'end_kyoku'})
            seed_parts = list(map(int, attr['seed'].split(',')))
            kyoku_idx, honba, kyotaku, _, _, dora_tid = seed_parts
            if kyoku_idx // 4 >= len(BAKAZES):
                raise ValueError(f'Unexpected bakaze index: {kyoku_idx}')
            scores = [int(x) * 100 for x in attr['ten'].split(',')]
            oya = int(attr['oya'])
            tehais = [
                [tile_id_to_mjai(int(t), has_aka) for t in attr[f'hai{i}'].split(',')]
                for i in range(4)
            ]
            events.append({
                'type': 'start_kyoku',
                'bakaze': BAKAZES[kyoku_idx // 4],
                'dora_marker': tile_id_to_mjai(dora_tid, has_aka),
                'kyoku': (kyoku_idx % 4) + 1,
                'honba': honba,
                'kyotaku': kyotaku,
                'oya': oya,
                'scores': scores,
                'tehais': tehais,
            })
            last_draw_tid = [None, None, None, None]
            in_kyoku = True
            kyoku_has_result = False

        elif tag == 'N':
            who = int(attr['who'])
            m = int(attr['m'])
            last_draw_tid[who] = None
            events.append(decode_tenhou_meld(who, m, has_aka))

        elif tag == 'REACH':
            who = int(attr['who'])
            step = attr['step']
            if step == '1':
                events.append({'type': 'reach', 'actor': who})
            elif step == '2':
                events.append({'type': 'reach_accepted', 'actor': who})

        elif tag == 'DORA':
            events.append({
                'type': 'dora',
                'dora_marker': tile_id_to_mjai(int(attr['hai']), has_aka),
            })

        elif tag == 'AGARI':
            who = int(attr['who'])
            from_who = int(attr['fromWho'])
            sc = list(map(int, attr['sc'].split(',')))
            deltas = [sc[2 * i + 1] * 100 for i in range(4)]
            ura_raw = attr.get('doraHaiUra', '')
            ura_markers = [tile_id_to_mjai(int(t), has_aka) for t in ura_raw.split(',') if t]
            events.append({
                'type': 'hora',
                'actor': who,
                'target': from_who,
                'deltas': deltas,
                'ura_markers': ura_markers,
            })
            kyoku_has_result = True
            if 'owari' in attr:
                has_owari = True
            # 处理一炮双响 / 三响：仅在最后一条连续 AGARI 之后再发 end_kyoku
            next_is_agari = (idx + 1 < len(children) and children[idx + 1].tag == 'AGARI')
            if not next_is_agari:
                events.append({'type': 'end_kyoku'})
                in_kyoku = False

        elif tag == 'RYUUKYOKU':
            if 'sc' in attr and attr['sc']:
                sc = list(map(int, attr['sc'].split(',')))
                deltas = [sc[2 * i + 1] * 100 for i in range(4)]
            else:
                deltas = [0, 0, 0, 0]
            events.append({'type': 'ryukyoku', 'deltas': deltas})
            events.append({'type': 'end_kyoku'})
            kyoku_has_result = True
            in_kyoku = False
            if 'owari' in attr:
                has_owari = True

        else:
            m_draw = DRAW_RE.match(tag)
            if m_draw:
                actor = 'TUVW'.index(m_draw.group(1))
                tid = int(m_draw.group(2))
                last_draw_tid[actor] = tid
                events.append({
                    'type': 'tsumo',
                    'actor': actor,
                    'pai': tile_id_to_mjai(tid, has_aka),
                })
                continue

            m_disc = DISCARD_RE.match(tag)
            if m_disc:
                actor = 'DEFG'.index(m_disc.group(1))
                tid = int(m_disc.group(2))
                tsumogiri = (last_draw_tid[actor] == tid)
                last_draw_tid[actor] = None
                events.append({
                    'type': 'dahai',
                    'actor': actor,
                    'pai': tile_id_to_mjai(tid, has_aka),
                    'tsumogiri': tsumogiri,
                })

    if not started or not kyoku_has_result or not has_owari:
        raise ValueError('Incomplete Tenhou game log (missing start or owari)')
    if in_kyoku:
        events.append({'type': 'end_kyoku'})
    events.append({'type': 'end_game'})
    return '\n'.join(json.dumps(ev, ensure_ascii=False, separators=(',', ':')) for ev in events) + '\n'


def http_get_bytes(url: str, timeout: int = 20, retries: int = 3) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f'Failed to fetch {url}: {last_err}')


def extract_log_ids_from_index_text(text: str, table_filter: str) -> List[str]:
    log_ids = []
    for line in text.splitlines():
        if table_filter and table_filter not in line:
            continue
        m = LOG_ID_RE.search(line)
        if m:
            log_ids.append(m.group(1))
    return log_ids


def collect_recent_log_ids(
    table_filter: str,
    max_index_files: int,
    target_needed: int,
    existing_ids: Optional[set] = None,
) -> List[str]:
    raw_list = http_get_bytes(TENHOU_LIST_URL).decode('utf-8', errors='replace')
    scc_files = sorted(set(SCC_FILE_RE.findall(raw_list)), reverse=True)
    if max_index_files > 0:
        scc_files = scc_files[:max_index_files]

    existing = existing_ids or set()
    seen = set()
    log_ids: List[str] = []
    new_count = 0
    for fname in scc_files:
        try:
            data = http_get_bytes(TENHOU_DAT_BASE + fname)
            text = gzip.decompress(data).decode('utf-8', errors='replace')
        except Exception as err:
            print(f'[WARN] 跳过索引 {fname}: {err}', file=sys.stderr)
            continue
        for lid in extract_log_ids_from_index_text(text, table_filter):
            if lid not in seen:
                seen.add(lid)
                log_ids.append(lid)
                if lid not in existing:
                    new_count += 1
        if target_needed > 0 and new_count >= target_needed * 2:
            break
    return log_ids


def collect_local_index_log_ids(index_dir: str, table_filter: str) -> List[str]:
    patterns = [
        os.path.join(index_dir, '**', '*.html.gz'),
        os.path.join(index_dir, '**', '*.txt'),
        os.path.join(index_dir, '**', '*.html'),
    ]
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))
    files = sorted(set(files), reverse=True)

    seen = set()
    log_ids: List[str] = []
    for fpath in files:
        try:
            if fpath.endswith('.gz'):
                with gzip.open(fpath, 'rt', encoding='utf-8', errors='replace') as f:
                    text = f.read()
            else:
                with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                    text = f.read()
        except Exception as err:
            print(f'[WARN] 读取本地索引失败 {fpath}: {err}', file=sys.stderr)
            continue
        for lid in extract_log_ids_from_index_text(text, table_filter):
            if lid not in seen:
                seen.add(lid)
                log_ids.append(lid)
    return log_ids


def choose_split(log_id: str, val_ratio: float) -> str:
    if val_ratio <= 0:
        return 'train'
    if val_ratio >= 1:
        return 'val'
    h = int(hashlib.md5(log_id.encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'val' if h < val_ratio else 'train'


def try_init_validator(enable_validate: bool):
    if not enable_validate:
        return None
    if MORTAL_DIR not in sys.path:
        sys.path.insert(0, MORTAL_DIR)
    try:
        from libriichi.dataset import GameplayLoader, Grp
        loader = GameplayLoader(version=4, oracle=False)
        return (Grp, loader)
    except Exception as err:
        print(f'[WARN] 未检测到已编译的 libriichi，跳过 libriichi 校验（{err}）', file=sys.stderr)
        return None


def validate_mjai_with_libriichi(mjai_text: str, validator) -> None:
    if validator is None:
        return
    Grp, loader = validator
    grp = Grp.load_log(mjai_text)
    if grp.take_feature().shape[0] == 0:
        raise ValueError('GRP produced empty feature sequence')
    games = loader.load_log(mjai_text)
    if len(games) != 4:
        raise ValueError(f'Expected 4 player perspectives, got {len(games)}')


def save_gz_atomic(text: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_path = dst_path + '.tmp'
    with gzip.open(tmp_path, 'wt', encoding='utf-8', compresslevel=6) as f:
        f.write(text)
    os.replace(tmp_path, dst_path)


def collect_existing_ids(out_dir: str) -> set:
    existing = set()
    for split in ('train', 'val'):
        split_dir = os.path.join(out_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for fpath in glob.glob(os.path.join(split_dir, '**', '*.json.gz'), recursive=True):
            name = os.path.basename(fpath)
            if name.endswith('.json.gz'):
                existing.add(name[:-8])
    return existing


def main():
    parser = argparse.ArgumentParser(description='下载天凤牌谱并转换为 Mortal-Policy 可用的 MJAI .json.gz')
    parser.add_argument('--out-dir', default=os.path.join(MORTAL_DIR, 'work', 'dataset'), help='输出根目录（自动建 train/ 与 val/）')
    parser.add_argument('--limit', type=int, default=50, help='最多新增下载/转换局数（0 表示不限，默认 50）')
    parser.add_argument('--table', default='四鳳南喰赤', help='索引行过滤关键词（默认 四鳳南喰赤）')
    parser.add_argument('--val-ratio', type=float, default=0.05, help='验证集比例（默认 0.05）')
    parser.add_argument('--workers', type=int, default=4, help='并发下载线程数（建议 2~6，默认 4）')
    parser.add_argument('--delay', type=float, default=0.15, help='每个请求间隔秒数（礼貌限速，默认 0.15s）')
    parser.add_argument('--max-index-files', type=int, default=0, help='近 7 日模式最多扫描多少个 scc 索引文件（0=全部）')
    parser.add_argument('--index-dir', default='', help='可选：从本地历年天凤索引目录读取 scc*.html.gz / *.txt')
    parser.add_argument('--xml-dir', default='', help='可选：直接转换本地已有的 .xml 牌谱目录（不走网络）')
    parser.add_argument('--keep-xml-dir', default='', help='可选：同时保留下载的原始 XML 到指定目录')
    parser.add_argument('--export-players', default='', help='可选：导出高段避四玩家名单文件路径（如 mortal/work/elite_players.txt）')
    parser.add_argument('--min-dan', type=int, default=17, help='导出高段玩家最低段位编码（16=七段, 17=八段, 18=九段, 19=十段, 20=天凤位；默认 17）')
    parser.add_argument('--min-rate', type=float, default=2100.0, help='导出高段玩家最低 R 值（默认 2100.0）')
    parser.add_argument('--no-validate', action='store_true', help='跳过 libriichi 严格校验')
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'val'), exist_ok=True)
    if args.keep_xml_dir:
        os.makedirs(args.keep_xml_dir, exist_ok=True)

    validator = try_init_validator(not args.no_validate)
    existing_ids = collect_existing_ids(args.out_dir)
    print(f'输出目录: {os.path.abspath(args.out_dir)} | 已有牌谱: {len(existing_ids)} | libriichi校验: {validator is not None}')

    # 准备任务列表
    if args.xml_dir:
        xml_files = sorted(glob.glob(os.path.join(args.xml_dir, '**', '*.xml'), recursive=True))
        tasks = []
        for xf in xml_files:
            lid = os.path.splitext(os.path.basename(xf))[0]
            if lid not in existing_ids:
                tasks.append((lid, xf))
        if args.limit > 0:
            tasks = tasks[:args.limit]
        print(f'本地 XML 待转换: {len(tasks)}')
    else:
        if args.index_dir:
            print(f'正在扫描本地索引目录: {args.index_dir} (过滤: {args.table})')
            all_ids = collect_local_index_log_ids(args.index_dir, args.table)
        else:
            print(f'正在获取天凤近 7 日凤凰桌索引 (过滤: {args.table})...')
            all_ids = collect_recent_log_ids(args.table, args.max_index_files, args.limit, existing_ids)
        pending_ids = [lid for lid in all_ids if lid not in existing_ids]
        if args.limit > 0:
            pending_ids = pending_ids[:args.limit]
        tasks = [(lid, None) for lid in pending_ids]
        print(f'索引匹配: {len(all_ids)} | 去重后本次计划处理: {len(tasks)}')

    if not tasks:
        print('没有需要新增处理的牌谱。')
        return

    ok_count = 0
    skip_count = 0
    err_count = 0
    split_counts = {'train': 0, 'val': 0}
    elite_players_set = set()
    if args.export_players and os.path.exists(args.export_players):
        with open(args.export_players, 'r', encoding='utf-8') as f:
            for line in f:
                if s := line.strip():
                    elite_players_set.add(s)
    lock = threading.Lock()

    def process_one(item: Tuple[str, Optional[str]]) -> Tuple[str, str, Optional[str], List[str]]:
        lid, local_xml = item
        try:
            if local_xml is not None:
                with open(local_xml, 'r', encoding='utf-8', errors='replace') as f:
                    xml_text = f.read()
            else:
                if args.delay > 0:
                    time.sleep(args.delay)
                raw = http_get_bytes(TENHOU_LOG_BASE + lid)
                if raw[:2] == b'\x1f\x8b':
                    raw = gzip.decompress(raw)
                xml_text = raw.decode('utf-8', errors='replace')
                if args.keep_xml_dir:
                    with open(os.path.join(args.keep_xml_dir, f'{lid}.xml'), 'w', encoding='utf-8') as f:
                        f.write(xml_text)

            mjai_text = convert_tenhou_xml_to_mjai(xml_text)
            validate_mjai_with_libriichi(mjai_text, validator)
            elites = extract_elite_players_from_xml(xml_text, args.min_dan, args.min_rate) if args.export_players else []

            split = choose_split(lid, args.val_ratio)
            # 按年月分目录存放（如 202612），避免单目录文件过多影响 Windows 文件系统性能
            ym = lid[:6] if len(lid) >= 6 and lid[:6].isdigit() else 'misc'
            dst = os.path.join(args.out_dir, split, ym, f'{lid}.json.gz')
            save_gz_atomic(mjai_text, dst)
            return ('ok', split, None, elites)
        except ValueError as err:
            return ('skip', lid, str(err), [])
        except Exception as err:
            return ('err', lid, str(err), [])

    pbar = tqdm(total=len(tasks), unit='game', ascii=True) if tqdm is not None else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            status, info, msg, elites = fut.result()
            with lock:
                if status == 'ok':
                    ok_count += 1
                    split_counts[info] += 1
                    if elites:
                        elite_players_set.update(elites)
                elif status == 'skip':
                    skip_count += 1
                else:
                    err_count += 1
                    if err_count <= 5:
                        print(f'\n[ERR] {info}: {msg}', file=sys.stderr)
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(ok=ok_count, skip=skip_count, err=err_count)
    if pbar is not None:
        pbar.close()

    if args.export_players and elite_players_set:
        os.makedirs(os.path.dirname(os.path.abspath(args.export_players)), exist_ok=True)
        tmp_p = args.export_players + '.tmp'
        with open(tmp_p, 'w', encoding='utf-8') as f:
            for name in sorted(elite_players_set):
                f.write(name + '\n')
        os.replace(tmp_p, args.export_players)
        print(f'已导出高段避四玩家名单: {len(elite_players_set)} 人 -> {args.export_players}')

    print(
        f'完成！成功: {ok_count} (train={split_counts["train"]}, val={split_counts["val"]}) '
        f'| 过滤跳过: {skip_count} | 失败: {err_count}'
    )


if __name__ == '__main__':
    main()
