# Date: 2026-11-03
# Author: Joe Hoye Dow

"""
Script: 生成 ESM-2 全长序列嵌入 (create_input_embeddings)
--------------
Description
-----------
读取脚本3合并后的二元复合物 (stage3_merged/*.h5) 与脚本2缓存的
UniProt 全长序列 (IDRInter_Uniprot_seq.json), 为每个复合物生成对齐的
prot1/prot2 片段嵌入.

实现 Plan 1: 「全长缓存 + 切片 + 滑窗兜底」
  1. 对每个唯一 UniProt 序列做一次「全长」前向, 缓存到 cache/{model}/{uid}.pt
  2. 长度 ≤ window_size 时单窗前向; > window_size 时滑窗:
     窗口 W, 两侧各保留 F 个 flank, 每个残基取「最居中」窗口的输出拼接
  3. 按 h5 中 prot{1,2}_uni_positions 精确切片 (合并位置可能非连续);
     旧 h5 缺少 positions 时退化为 boundary 连续切片并校验序列一致性

Args (CLI)
----------
见文件末尾 argparse; 常用:
  --input_dir     (必填) 脚本3具体变体下的 stage3_merged/,
                  如 data/processed/script_03/<script2_variant>/<script3_suffix>/stage3_merged
  --uniprot_seq_json  脚本2输出目录下 IDRInter_Uniprot_seq.json
  --output_dir    嵌入输出目录 (cache/ + fragments/ + run_meta.json)
  --model_name    HF 模型名, 默认 facebook/esm2_t33_650M_UR50D
  --repr_layer    取第几层 hidden state, ESM-2 t33 默认 33

Returns
-------
  {output_dir}/cache/{model_slug}/{uid}.pt     全长嵌入 float16 [L, D]
  {output_dir}/fragments/{entry_id}.pt         片段嵌入 (prot1_emb/prot2_emb)
  {output_dir}/run_meta.json                   参数指纹
  {output_dir}/stats.json                      统计

Notes
-----
- 1. ⚠️ ESM-2 的硬上限约 1022 残基 (1024 tokens 含 CLS/EOS). 滑窗之后
     任意长度都可嵌入; max_seq_len 仅作可选算力闸门 (0=不限, 默认), 不再受 1022 约束.
- 2. ⚠️ crop 不在此阶段做: 本阶段片段 ≤ max_len(200)/merged(100), 远小于
     ESM 上限与 crop_size(256); crop 属于训练时 dataloader 的职责
     (参考 SurPass 的 __getitem__ / AF3 的 max_num_tokens).
- 3. 缓存按 (model, repr_layer) 分目录; 若换模型/层, 自动使用新目录, 不混用.
"""

import argparse
import contextlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import *

import numpy as np

# ── 日志 ──────────────────────────────────────────────────
project_root = Path(__file__).resolve().parents[2]
log_dir = project_root / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            f"{log_dir}/create_input_embeddings_{datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}.log"
        ),
    ],
)
logger = logging.getLogger(__name__)


# ── 配置 ──────────────────────────────────────────────────
@dataclass
class EmbeddingConfig:
    """生成 ESM-2 嵌入的配置参数."""
    # 输入: 脚本3 某个参数变体下的 stage3_merged/ (必须显式指定, 无默认:
    # 脚本3 现在按 <script2_variant>/<script3_suffix> 分目录, 没有唯一默认路径)
    # 形如 data/processed/script_03/max200_min20_dp0.2_umax10000_pdbs500/max200_ct8_ib1_dg0_mask1/stage3_merged
    input_dir: Path
    # must point at a script-2 parameter variant dir, e.g. data/processed/script_02/max200_min20_dp0.2_umax10000_pdbs500/IDRInter_Uniprot_seq.json
    uniprot_seq_json: Path
    output_dir: Path = field(default_factory=lambda: Path("data/processed/embeddings"))

    # 模型
    model_name: str = "facebook/esm2_t33_650M_UR50D"
    repr_layer: int = 33                   # ESM-2 t33: hidden_states[33] 为最后一层
    half_precision: bool = True            # CUDA 下用 fp16 推理; CPU 自动退回 fp32
    device: str = "auto"                   # auto | cuda | cuda:0 | cpu

    # 滑窗 (仅当序列 > window_size 时启用)
    window_size: int = 1022                # ≤ 模型 max_position_embeddings - 2
    window_flank: int = 256                # 每侧丢弃的 flank; 核心跨度 = W - 2F
    window_batch_size: int = 4             # 同一序列的多窗口一起前向

    # 数据策略
    max_seq_len: int = 0                   # 0 = 不限; >0 时仅作 embedding 算力闸门 (跳过超长序列)
    materialize_fragments: bool = True     # 是否落盘每复合物的片段嵌入
    limit: int = 0                         # >0 时仅处理前 N 个复合物 (smoke test)
    force: bool = False                    # 忽略缓存/元数据, 全部重算


# ══════════════════════════════════════════════════════════════
# 纯函数工具
# ══════════════════════════════════════════════════════════════

def _model_slug(model_name: str) -> str:
    """把 HF 模型名压成目录名, e.g. facebook/esm2_t33_650M_UR50D -> esm2_t33_650M_UR50D."""
    return str(model_name).rstrip("/").split("/")[-1].replace(".", "_")


def _window_plan(length: int, window_size: int, flank: int) -> Tuple[List[int], np.ndarray]:
    """
    计算滑窗起点与每个残基的「归属窗口」.

    归属规则: 每个残基选 min(p-start, end-1-p) 最大的窗口, 即上下文最居中的那个;
    序列两端没有更外侧上下文, 因此由首/末窗口自然兜住.

    Args:
        length: 序列长度
        window_size: 窗口大小 W
        flank: 单侧丢弃的 flank F

    Returns:
        starts: 各窗口起点 (0-based)
        owner:  numpy int64 [L], owner[p] = 该残基采用的窗口起点
    """
    if length <= window_size:
        return [0], np.zeros(length, dtype=np.int64)

    flank = max(0, min(flank, window_size // 2 - 1))
    stride = max(1, window_size - 2 * flank)

    starts = list(range(0, length - window_size + 1, stride))
    if not starts or starts[-1] + window_size < length:
        starts.append(length - window_size)
    starts = sorted(set(starts))

    owner = np.full(length, -1, dtype=np.int64)
    best_score = np.full(length, -(1 << 30), dtype=np.int64)

    for s in starts:
        idx = np.arange(s, s + window_size)
        score = np.minimum(idx - s, s + window_size - 1 - idx)
        take = score > best_score[idx]
        best_score[idx[take]] = score[take]
        owner[idx[take]] = s

    return starts, owner


def _split_entry_id(entry_id: str) -> Tuple[Optional[str], Optional[str]]:
    """
    从 entry_id 还原两个 UniProt ID.

    格式: "uni1--uni2" 或 "uni1--uni2_N" (后缀为数字分组).
    ⚠️ 仅作为旧 h5 缺少 prot{1,2}_uniprot_id 时的兜底.
    """
    if "--" not in entry_id:
        return None, None
    a, b = entry_id.split("--", 1)
    if "_" in b:
        head, tail = b.rsplit("_", 1)
        if head and tail.isdigit():
            b = head
    return a or None, b or None


def _parse_boundary(boundary: str) -> Optional[Tuple[int, int]]:
    """解析 "start-end" 形式的边界字符串 (1-based, 闭区间)."""
    try:
        start, end = str(boundary).split("-")
        return int(start), int(end)
    except Exception:
        return None


def _read_h5_str(dataset) -> str:
    """读取 h5 中的标量/单元素字符串."""
    val = dataset[()]
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return val.decode("utf-8", errors="ignore")
    if isinstance(val, np.ndarray) and val.dtype.kind == "S":
        return b"".join(val.tolist()).decode("utf-8", errors="ignore")
    return str(val)


def _read_h5_char_seq(dataset) -> str:
    """读取以 list(seq) 形式保存的字符序列."""
    val = dataset[()]
    if isinstance(val, np.ndarray):
        parts = []
        for x in val.tolist():
            parts.append(x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x))
        return "".join(parts)
    return _read_h5_str(dataset)


def _fallback_positions(
    seq: str,
    boundary: str,
    full_seq: str,
) -> Optional[np.ndarray]:
    """
    旧 h5 无 positions 时, 用 boundary + 序列一致性反推连续位置.

    仅当片段确实为 UniProt 的连续切片时成立; 否则返回 None (由调用方跳过).
    """
    parsed = _parse_boundary(boundary)
    if parsed is None or not full_seq:
        return None
    start, end = parsed
    if start < 1 or end > len(full_seq) or end - start + 1 != len(seq):
        return None
    if full_seq[start - 1:end] != seq:
        return None
    return np.arange(start, end + 1, dtype=np.int64)


# ══════════════════════════════════════════════════════════════
# EntryMeta
# ══════════════════════════════════════════════════════════════

@dataclass
class EntryMeta:
    """一个合并复合物的切片元数据."""
    entry_id: str
    path: Path
    uid1: str
    uid2: str
    pos1: np.ndarray
    pos2: np.ndarray


# ══════════════════════════════════════════════════════════════
# EmbeddingGenerator
# ══════════════════════════════════════════════════════════════

class EmbeddingGenerator:
    """全长缓存 + 精确切片 + 滑窗兜底的 ESM-2 嵌入生成器."""

    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self.input_dir = Path(cfg.input_dir)
        self.output_dir = Path(cfg.output_dir)
        self.uniprot_seq_json = Path(cfg.uniprot_seq_json)

        self.model_slug = _model_slug(cfg.model_name)
        self.cache_dir = self.output_dir / "cache" / self.model_slug
        self.frag_dir = self.output_dir / "fragments"
        self.meta_path = self.output_dir / "run_meta.json"
        self.stats_path = self.output_dir / "stats.json"

        # 运行期状态
        self.seqs: Dict[str, str] = {}
        self.model = None
        self.tokenizer = None
        self.device = None
        self.hidden_size: Optional[int] = None
        self.stats: Dict[str, Any] = {
            "entries_total": 0,
            "entries_written": 0,
            "entries_skipped": 0,
            "cache_hit": 0,
            "cache_embedded": 0,
            "skip_reasons": {},
        }

    # ── 目录与元数据 ──────────────────────────────────────
    def _prepare_dirs(self) -> None:
        for d in [self.output_dir, self.cache_dir, self.frag_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _meta_payload(self) -> Dict[str, Any]:
        return {
            "model_name": self.cfg.model_name,
            "repr_layer": int(self.cfg.repr_layer),
            "window_size": int(self.cfg.window_size),
            "window_flank": int(self.cfg.window_flank),
            "half_precision": bool(self.cfg.half_precision),
            "max_seq_len": int(self.cfg.max_seq_len),
        }

    def _check_meta(self) -> None:
        """防止用不同模型/层/窗口参数复用同一输出目录."""
        if not self.meta_path.exists():
            return
        try:
            old = json.loads(self.meta_path.read_text())
        except Exception:
            return
        new = self._meta_payload()
        diff = {k: (old.get(k), new.get(k)) for k in new if old.get(k) != new.get(k)}
        if diff and not self.cfg.force:
            raise ValueError(
                f"run_meta 参数不一致, 拒绝写入同一目录: {diff}. "
                f"请换 output_dir, 或加 --force 覆盖."
            )
        if diff:
            logger.warning(f"⚠️ --force: 覆盖不一致的 run_meta: {diff}")

    def _write_meta(self) -> None:
        if self.meta_path.exists() and not self.cfg.force:
            return
        payload = self._meta_payload()
        payload["created_at"] = datetime.now().isoformat(timespec="seconds")
        self.meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    def _bump_skip(self, reason: str) -> None:
        self.stats["entries_skipped"] += 1
        self.stats["skip_reasons"][reason] = self.stats["skip_reasons"].get(reason, 0) + 1

    # ── 序列与条目收集 ────────────────────────────────────
    def _load_uniprot_seqs(self) -> None:
        if not self.uniprot_seq_json.exists():
            raise FileNotFoundError(
                f"找不到 UniProt 序列缓存: {self.uniprot_seq_json}. "
                f"请先运行脚本2 (会写 IDRInter_Uniprot_seq.json)."
            )
        with open(self.uniprot_seq_json, "r") as f:
            self.seqs = json.load(f)
        logger.info(f"✅ 载入 UniProt 全长序列: {len(self.seqs)} 条")

    def _collect_entries(self) -> List[EntryMeta]:
        """遍历 stage3_merged/*.h5, 读取 ID / 位置 / 序列."""
        import h5py

        if not self.input_dir.exists():
            raise FileNotFoundError(f"找不到输入目录: {self.input_dir}")

        paths = sorted(self.input_dir.glob("*.h5"))
        if self.cfg.limit > 0:
            paths = paths[: self.cfg.limit]
        self.stats["entries_total"] = len(paths)
        logger.info(f"🛫 扫描 {len(paths)} 个复合物 h5: {self.input_dir}")

        entries: List[EntryMeta] = []
        for path in paths:
            entry_id = path.stem
            try:
                with h5py.File(path, "r") as hf:
                    keys = set(hf.keys())

                    parsed_uid1, parsed_uid2 = _split_entry_id(entry_id)
                    uid1 = _read_h5_str(hf["prot1_uniprot_id"]) if "prot1_uniprot_id" in keys else parsed_uid1
                    uid2 = _read_h5_str(hf["prot2_uniprot_id"]) if "prot2_uniprot_id" in keys else parsed_uid2
                    if not uid1 or not uid2:
                        self._bump_skip("missing_uniprot_id")
                        continue

                    pos1 = (np.asarray(hf["prot1_uni_positions"][()], dtype=np.int64)
                            if "prot1_uni_positions" in keys else None)
                    pos2 = (np.asarray(hf["prot2_uni_positions"][()], dtype=np.int64)
                            if "prot2_uni_positions" in keys else None)

                    # ⚠️ 旧 h5 兜底: 用 boundary + 序列一致性反推连续位置
                    if pos1 is None or pos1.size == 0:
                        seq1 = _read_h5_char_seq(hf["prot1_seq"])
                        b1 = _read_h5_str(hf["prot1_uni_boundary"])
                        pos1 = _fallback_positions(seq1, b1, self.seqs.get(uid1, ""))
                    if pos2 is None or pos2.size == 0:
                        seq2 = _read_h5_char_seq(hf["prot2_seq"])
                        b2 = _read_h5_str(hf["prot2_uni_boundary"])
                        pos2 = _fallback_positions(seq2, b2, self.seqs.get(uid2, ""))

                    if pos1 is None or pos2 is None:
                        self._bump_skip("noncontiguous_without_positions")
                        continue

                    entries.append(EntryMeta(entry_id, path, uid1, uid2, pos1, pos2))

            except Exception as exc:
                logger.warning(f"⚠️ 读取失败, 跳过 {path.name}: {exc}")
                self._bump_skip("h5_read_error")

        logger.info(f"✅ 可处理复合物: {len(entries)} / {len(paths)}")
        return entries

    # ── 设备与模型 ────────────────────────────────────────
    def _resolve_device(self):
        import torch

        want = str(self.cfg.device).lower()
        if want == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.cfg.device)

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = self._resolve_device()
        logger.info(f"🤔 device={self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        self.tokenizer.padding_side = "right"

        self.model = AutoModel.from_pretrained(self.cfg.model_name, output_hidden_states=True)
        self.model.eval().to(self.device)

        self.hidden_size = int(self.model.config.hidden_size)
        n_layers = int(getattr(self.model.config, "num_hidden_layers", self.cfg.repr_layer))
        if not (0 <= int(self.cfg.repr_layer) <= n_layers):
            raise ValueError(f"repr_layer={self.cfg.repr_layer} 超出范围 [0, {n_layers}]")

        max_pos = int(getattr(self.model.config, "max_position_embeddings", 1026))
        hard_cap = max_pos - 2  # 去掉 CLS/EOS
        if self.cfg.window_size > hard_cap:
            logger.warning(
                f"⚠️ window_size={self.cfg.window_size} > 模型上限 {hard_cap}, 自动下调"
            )
            self.cfg.window_size = hard_cap

        logger.info(
            f"✅ 模型载入: {self.cfg.model_name} | layer={self.cfg.repr_layer} "
            f"| hidden={self.hidden_size} | window={self.cfg.window_size} "
            f"| flank={self.cfg.window_flank}"
        )

    def _autocast(self):
        import torch

        use_half = self.cfg.half_precision and self.device is not None and self.device.type == "cuda"
        if use_half:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    # ── 单序列全长嵌入 (滑窗) ─────────────────────────────
    def _embed_sequence(self, seq: str):
        import torch

        length = len(seq)
        starts, owner = _window_plan(length, self.cfg.window_size, self.cfg.window_flank)
        emb = torch.zeros((length, self.hidden_size), dtype=torch.float16)
        filled = np.zeros(length, dtype=bool)
        windows = [seq[s:s + self.cfg.window_size] for s in starts]

        # ESM 类 tokenizer 在序列两端加 CLS/EOS, 残基从 cls_offset 开始
        cls_offset = 1 if self.tokenizer.cls_token_id is not None else 0
        eos_offset = 1 if self.tokenizer.eos_token_id is not None else 0

        batch = max(1, int(self.cfg.window_batch_size))
        for b0 in range(0, len(windows), batch):
            chunk = windows[b0:b0 + batch]
            chunk_starts = starts[b0:b0 + batch]

            enc = self.tokenizer(chunk, return_tensors="pt", padding=True)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode(), self._autocast():
                out = self.model(**enc, output_hidden_states=True)

            hidden = out.hidden_states[int(self.cfg.repr_layer)]  # [B, T, D]
            attn = enc["attention_mask"]
            for i, (s, w) in enumerate(zip(chunk_starts, chunk)):
                n_real = int(attn[i].sum().item()) - cls_offset - eos_offset
                lw = min(len(w), n_real)
                if lw <= 0:
                    continue
                if lw != len(w):
                    logger.warning(
                        f"⚠️ tokenizer 非逐残基: window_len={len(w)} tokens={n_real}; 按较短者对齐"
                    )
                hi = hidden[i, cls_offset:cls_offset + lw]     # [lw, D]
                local = np.where(owner[s:s + lw] == s)[0]       # 该窗口负责的局部下标
                if local.size:
                    emb[s + local] = hi[local].to("cpu", dtype=torch.float16)
                    filled[s + local] = True

        if length and not filled.all():
            logger.warning(
                f"⚠️ {int((~filled).sum())}/{length} 个残基未被任何窗口填充, 请检查 tokenizer/窗口设置"
            )

        return emb

    # ── 缓存读写 ──────────────────────────────────────────
    def _cache_path(self, uid: str) -> Path:
        return self.cache_dir / f"{uid}.pt"

    def _cache_ok(self, uid: str) -> bool:
        import torch

        path = self._cache_path(uid)
        if not path.exists() or self.cfg.force:
            return False
        try:
            obj = torch.load(path, map_location="cpu")
        except Exception:
            return False
        return (
            obj.get("model_name") == self.cfg.model_name
            and int(obj.get("repr_layer", -1)) == int(self.cfg.repr_layer)
            and int(obj.get("seq_len", -1)) == len(self.seqs.get(uid, ""))
        )

    def _save_cache(self, uid: str, emb) -> Path:
        import torch

        path = self._cache_path(uid)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "emb": emb,
                "seq_len": int(emb.shape[0]),
                "hidden_size": int(emb.shape[1]),
                "model_name": self.cfg.model_name,
                "repr_layer": int(self.cfg.repr_layer),
            },
            tmp,
        )
        os.replace(tmp, path)
        return path

    def _embed_pending(self, uids: List[str]) -> None:
        # 只处理尚未缓存、存在且有长度的序列
        cap = self.cfg.max_seq_len
        pending = [
            u for u in uids
            if u in self.seqs and len(self.seqs[u]) > 0
            and (cap <= 0 or len(self.seqs[u]) <= cap)
        ]
        if not pending:
            logger.info("✅ 所有 UniProt 序列已缓存, 无需前向")
            return

        self._load_model()
        t0 = time.time()
        for i, uid in enumerate(pending, 1):
            seq = self.seqs[uid]
            n_windows = len(_window_plan(len(seq), self.cfg.window_size, self.cfg.window_flank)[0])
            try:
                emb = self._embed_sequence(seq)
                path = self._save_cache(uid, emb)
                self.stats["cache_embedded"] += 1
                logger.info(
                    f"💾 [{i}/{len(pending)}] {uid} L={len(seq)} "
                    f"windows={n_windows} → {path.name} ({time.time() - t0:.1f}s)"
                )
            except Exception as exc:
                logger.warning(f"⚠️ 嵌入失败 {uid} (L={len(seq)}): {exc}")

    # ── 片段切片与落盘 ────────────────────────────────────
    def _write_fragments(self, entries: List[EntryMeta]) -> None:
        import torch

        if not self.cfg.materialize_fragments:
            logger.info("🤔 materialize_fragments=False, 跳过片段落盘")
            return

        loaded: Dict[str, Any] = {}

        def _get(uid: str):
            if uid not in loaded:
                path = self._cache_path(uid)
                if not path.exists():
                    return None
                obj = torch.load(path, map_location="cpu")
                loaded[uid] = obj["emb"]
            return loaded[uid]

        for entry in entries:
            out_path = self.frag_dir / f"{entry.entry_id}.pt"
            if out_path.exists() and not self.cfg.force:
                self.stats["entries_written"] += 1
                continue

            e1, e2 = _get(entry.uid1), _get(entry.uid2)
            if e1 is None or e2 is None:
                self._bump_skip("missing_full_length_cache")
                continue
            if entry.pos1.max() > e1.shape[0] or entry.pos2.max() > e2.shape[0]:
                self._bump_skip("position_out_of_range")
                continue

            idx1 = torch.from_numpy(entry.pos1 - 1)
            idx2 = torch.from_numpy(entry.pos2 - 1)
            payload = {
                "prot1_emb": e1.index_select(0, idx1),
                "prot2_emb": e2.index_select(0, idx2),
                "prot1_uniprot_id": entry.uid1,
                "prot2_uniprot_id": entry.uid2,
                # ⚠️ 用 list 而非 np.ndarray, 保证 torch.load(weights_only=True) 可直接读取
                "prot1_uni_positions": entry.pos1.tolist(),
                "prot2_uni_positions": entry.pos2.tolist(),
                "model_name": self.cfg.model_name,
                "repr_layer": int(self.cfg.repr_layer),
            }
            tmp = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, out_path)
            self.stats["entries_written"] += 1

            # 控制内存: 简单 LRU, 保留最近若干条全长缓存
            if len(loaded) > 64:
                loaded.pop(next(iter(loaded)))

        logger.info(f"✅ 片段嵌入写出: {self.stats['entries_written']}")

    # ── 主流程 ────────────────────────────────────────────
    def run(self) -> None:
        t_start = time.time()
        logger.info("🛫 开始生成 ESM-2 嵌入 (全长缓存 + 切片 + 滑窗兜底)")

        self._prepare_dirs()
        self._check_meta()
        self._write_meta()
        self._load_uniprot_seqs()

        entries = self._collect_entries()
        needed = sorted({e.uid1 for e in entries} | {e.uid2 for e in entries})

        # 统计缓存命中
        self.stats["cache_hit"] = sum(1 for u in needed if u in self.seqs and self._cache_ok(u))
        self._embed_pending(needed)

        self._write_fragments(entries)

        self.stats["unique_uniprot"] = len(needed)
        self.stats["elapsed_sec"] = round(time.time() - t_start, 2)
        self.stats_path.write_text(json.dumps(self.stats, indent=2, ensure_ascii=False))

        logger.info(
            f"✅ 完成 | 复合物 {self.stats['entries_written']}/{self.stats['entries_total']} "
            f"| 唯一 UniProt {len(needed)} | 新嵌入 {self.stats['cache_embedded']} "
            f"| 缓存命中 {self.stats['cache_hit']} | {self.stats['elapsed_sec']}s"
        )
        logger.info(f"💾 stats → {self.stats_path}")


# ══════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════

def _parse_args() -> EmbeddingConfig:
    # input_dir / uniprot_seq_json are required on the CLI; pass placeholders only to read the other defaults
    defaults = EmbeddingConfig(input_dir=Path("."), uniprot_seq_json=Path("."))
    parser = argparse.ArgumentParser(
        description="生成 ESM-2 全长缓存并按合并复合物位置切片 (Plan 1)",
    )
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="必填: 脚本3 具体参数变体下的 stage3_merged/ 目录, "
                             "形如 data/processed/script_03/<script2_variant>/<script3_suffix>/stage3_merged")
    parser.add_argument("--uniprot_seq_json", type=Path, required=True,
                        help="脚本2参数变体目录下的 IDRInter_Uniprot_seq.json "
                             "(如 data/processed/script_02/max200_min20_dp0.2_umax10000_pdbs500/IDRInter_Uniprot_seq.json)")
    parser.add_argument("--output_dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--model_name", type=str, default=defaults.model_name)
    parser.add_argument("--repr_layer", type=int, default=defaults.repr_layer)
    parser.add_argument("--window_size", type=int, default=defaults.window_size)
    parser.add_argument("--window_flank", type=int, default=defaults.window_flank)
    parser.add_argument("--window_batch_size", type=int, default=defaults.window_batch_size)
    parser.add_argument("--max_seq_len", type=int, default=defaults.max_seq_len,
                        help="0 = 不限; >0 时跳过超长序列的 embedding (算力闸门)")
    parser.add_argument("--device", type=str, default=defaults.device,
                        help="auto | cuda | cuda:0 | cpu")
    parser.add_argument("--no_half", dest="half_precision", action="store_false",
                        help="禁用 fp16 推理")
    parser.add_argument("--no_materialize_fragments", dest="materialize_fragments",
                        action="store_false",
                        help="只缓存全长嵌入, 训练时再切片 (SurPass 风格)")
    parser.add_argument("--limit", type=int, default=defaults.limit,
                        help=">0 时仅处理前 N 个复合物 (smoke test)")
    parser.add_argument("--force", action="store_true", default=defaults.force)

    args = parser.parse_args()
    return EmbeddingConfig(
        input_dir=args.input_dir,
        uniprot_seq_json=args.uniprot_seq_json,
        output_dir=args.output_dir,
        model_name=args.model_name,
        repr_layer=args.repr_layer,
        half_precision=args.half_precision,
        device=args.device,
        window_size=args.window_size,
        window_flank=args.window_flank,
        window_batch_size=args.window_batch_size,
        max_seq_len=args.max_seq_len,
        materialize_fragments=args.materialize_fragments,
        limit=args.limit,
        force=args.force,
    )


if __name__ == "__main__":
    EmbeddingGenerator(_parse_args()).run()
