# -*- coding: utf-8 -*-
"""
model_engine.py — Bộ nạp sẵn 18 mô hình PyTorch (.pt) kèm KV-Cache và cơ chế chống lặp cụm từ.
Lưu ý: Chỉ đọc (read-only) các tệp trọng số từ 03_isoflop, giữ nguyên 100% điểm Loss / Perplexity gốc.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from translator import BilingualTranslator, clean_generated_continuation, detokenize_wikitext, normalize_to_wikitext


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    n_layer: int
    d_model: int
    n_head: int
    d_ff: int
    seq_len: int = 256
    dropout: float = 0.0


def build_rope_cache(head_dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos_4d = torch.cos(freqs).unsqueeze(0).unsqueeze(0).contiguous()
    sin_4d = torch.sin(freqs).unsqueeze(0).unsqueeze(0).contiguous()
    return cos_4d, sin_4d


def apply_rope_slice(
    x: torch.Tensor, cos_4d: torch.Tensor, sin_4d: torch.Tensor, start_pos: int
) -> torch.Tensor:
    t_len = x.size(2)
    c = cos_4d[:, :, start_pos : start_pos + t_len, :]
    s = sin_4d[:, :, start_pos : start_pos + t_len, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_len, width = x.shape
        start_pos = 0 if past_kv is None else past_kv[0].size(2)

        q, k, v = self.qkv(x).view(bsz, t_len, 3, self.n_head, self.head_dim).unbind(dim=2)
        q = apply_rope_slice(q.transpose(1, 2), rope_cos, rope_sin, start_pos)
        k = apply_rope_slice(k.transpose(1, 2), rope_cos, rope_sin, start_pos)
        v = v.transpose(1, 2)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        use_causal = (past_kv is None) and (t_len > 1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=use_causal
        )
        proj_out = self.proj(out.transpose(1, 2).contiguous().view(bsz, t_len, width))
        return proj_out, (k, v)


class TransformerBlock(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.ln1 = nn.LayerNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_head, spec.dropout)
        self.ln2 = nn.LayerNorm(spec.d_model)
        self.fc1 = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.fc2 = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out, next_kv = self.attn(self.ln1(x), rope_cos, rope_sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, next_kv


class ChinchillaDecoderLM(nn.Module):
    def __init__(self, vocab_size: int, spec: ModelSpec):
        super().__init__()
        self.vocab_size = vocab_size
        self.spec = spec
        self.tok_emb = nn.Embedding(vocab_size, spec.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(spec) for _ in range(spec.n_layer)])
        self.ln_f = nn.LayerNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos_fp32, sin_fp32 = build_rope_cache(spec.d_model // spec.n_head, spec.seq_len)
        self.register_buffer("rope_cos_fp32", cos_fp32, persistent=False)
        self.register_buffer("rope_sin_fp32", sin_fp32, persistent=False)

    def forward(
        self,
        idx: torch.Tensor,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ):
        x = self.tok_emb(idx)
        next_kvs = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            pkv = None if past_kvs is None else past_kvs[i]
            x, nkv = blk(x, self.rope_cos_fp32, self.rope_sin_fp32, past_kv=pkv)
            if use_cache:
                next_kvs.append(nkv)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if use_cache:
            return logits, next_kvs
        return logits


def humanize_token_piece(raw_piece: str) -> str:
    """Hiển thị token dễ đọc cho người dùng, thay ký hiệu nội bộ @-@ của WikiText bằng dấu gạch ngang."""
    if not raw_piece:
        return ""
    s = raw_piece.replace(" @-@", " -").replace("@-@", "-")
    s = s.replace(" @.@", ".").replace(" @,@", ",")
    if s == "\n":
        return "↵"
    return s


class IsoFlopCheckpointWorkbench:
    """Quản lý trọn bộ 18 mô hình .pt nạp sẵn trên bộ nhớ để suy luận thời gian thực."""

    def __init__(self, stage03_dir: Path, translator: BilingualTranslator, preload_all: bool = True):
        self.stage03_dir = stage03_dir.resolve()
        self.translator = translator
        self.results_dir = self.stage03_dir / "results"
        self.ckpt_dir = self.stage03_dir / "checkpoints"
        self.tok_dir = self.stage03_dir / "tokenizer"

        cpu_cnt = os.cpu_count() or 4
        torch.set_num_threads(max(2, min(8, cpu_cnt // 2 if cpu_cnt >= 8 else cpu_cnt)))

        summary_path = self.results_dir / "isoflop_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Không tìm thấy dữ liệu thực nghiệm: {summary_path}")

        self.summary_data: Dict = json.loads(summary_path.read_text(encoding="utf-8"))
        tok_path = self.tok_dir / "bpe_wikitext103_v8192.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Không tìm thấy bộ tách từ BPE: {tok_path}")

        self.tokenizer: Tokenizer = Tokenizer.from_file(str(tok_path))
        self.eos_id: int = int(self.tokenizer.token_to_id("<|eos|>"))
        self.pad_id: int = int(self.tokenizer.token_to_id("<|pad|>"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.star_winner_ids = {
            c["val_selected_winner"]["run_id"]
            for c in self.summary_data.get("isoflop_curve_analyses", [])
        }
        self.runs_by_id: Dict[str, Dict] = {
            r["run_id"]: r for r in self.summary_data.get("runs", [])
        }
        self._suppressed_gen_ids: List[int] = self._detect_structural_noise_tokens()
        self._model_cache: Dict[str, ChinchillaDecoderLM] = {}

        # Tách riêng câu gợi ý mở (cho Chế độ 1) và đoạn văn hoàn chỉnh (cho Chế độ 2 & 3)
        self.prefix_prompts = self._build_prefix_prompts()
        self.passage_prompts = self._build_complete_passages()

        if preload_all:
            self._preload_all_checkpoints()

    def _detect_structural_noise_tokens(self) -> List[int]:
        """Chặn các token tiêu đề '= = =' hoặc xuống dòng thừa của WikiText khi sinh nối tiếp ngắn."""
        bad_ids = {self.pad_id}
        vocab_sz = self.tokenizer.get_vocab_size()
        for tid in range(vocab_sz):
            piece = self.tokenizer.decode([tid])
            stripped = piece.strip()
            if "\n" in piece or (stripped and all(ch == "=" for ch in stripped)):
                bad_ids.add(tid)
        return sorted(bad_ids)

    def _preload_all_checkpoints(self) -> None:
        dummy = torch.tensor([[10, 20, 30]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            for run_id in self.runs_by_id:
                m = self._load_model(run_id)
                _ = m(dummy)

    def _build_prefix_prompts(self) -> List[Dict]:
        """Câu gợi ý bỏ lửng từ cuối chuyên dùng cho Chế độ 1 (Dự đoán token tiếp theo)."""
        return [
            {
                "id": "pref_ironclad",
                "label": "Tàu chiến bọc thép — Dự đoán sau '19th' (Held-out Test)",
                "vi": "Tàu bọc thép là một loại tàu chiến chạy bằng hơi nước được bảo vệ bởi các tấm giáp sắt hoặc thép dùng vào đầu thế kỷ 19",
                "en": "An ironclad is a steam-propelled warship protected by iron or steel armor plates used in the early part of the 19th",
            },
            {
                "id": "pref_hurricane",
                "label": "Bão nhiệt đới 1933 — Dự đoán sau 'the United' (Held-out Test)",
                "vi": "Cơn bão Treasure Coast năm 1933 là xoáy thuận nhiệt đới mạnh thứ hai đổ bộ vào Hoa Kỳ",
                "en": "The 1933 Treasure Coast hurricane was the second-most intense tropical cyclone to strike the United",
            },
            {
                "id": "pref_lobster",
                "label": "Sinh học tôm hùm châu Âu — Dự đoán sau 'species of' (Validation)",
                "vi": "Homarus gammarus, được biết đến với tên tôm hùm châu Âu hay tôm hùm thường, là một loài thuộc",
                "en": "Homarus gammarus, known as the European lobster or common lobster, is a species of",
            },
            {
                "id": "pref_royal_navy",
                "label": "Hải quân Hoàng gia Anh năm 1859 — Dự đoán sau 'Royal' (Held-out Test)",
                "vi": "Chiếc thiết giáp hạm bọc thép đầu tiên được Hải quân Pháp hạ thủy năm 1859, và đầu năm 1859 Hải quân Hoàng gia",
                "en": "The first ironclad battleship was launched by the French Navy in November 1859, and in early 1859 the Royal",
            },
        ]

    def _build_complete_passages(self) -> List[Dict]:
        """Đoạn văn hoàn chỉnh (2–3 câu trọn nghĩa) từ Held-out Test dùng cho Chế độ 2 và Chế độ 3."""
        return [
            {
                "id": "pass_ironclad",
                "split": "Held-out Test",
                "label": "Đoạn văn 1: Lịch sử tàu chiến bọc thép thế kỷ 19 (Held-out Test — 62 từ)",
                "vi": (
                    "Tàu bọc thép là loại tàu chiến chạy bằng hơi nước được bảo vệ bởi các tấm giáp sắt hoặc thép vào nửa sau thế kỷ 19. "
                    "Tàu bọc thép ra đời do các tàu chiến bằng gỗ rất dễ bị tổn thương trước đạn nổ hoặc đạn cháy. "
                    "Chiếc thiết giáp hạm bọc thép đầu tiên mang tên Gloire được Hải quân Pháp hạ thủy vào tháng 11 năm 1859."
                ),
                "en": (
                    "An ironclad is a steam-propelled warship protected by iron or steel armor plates used in the early part of the second half of the 19th century. "
                    "The ironclad was developed as a result of the vulnerability of wooden warships to explosive or incendiary shells. "
                    "The first ironclad battleship, Gloire, was launched by the French Navy in November 1859."
                ),
            },
            {
                "id": "pass_hurricane",
                "split": "Held-out Test",
                "label": "Đoạn văn 2: Cơn bão Treasure Coast năm 1933 (Held-out Test — 58 từ)",
                "vi": (
                    "Cơn bão Treasure Coast năm 1933 là xoáy thuận nhiệt đới mạnh thứ hai đổ bộ vào Hoa Kỳ trong mùa bão Đại Tây Dương năm 1933. "
                    "Hình thành ở phía đông bắc quần đảo Leeward vào ngày 31 tháng 8, cơn bão di chuyển nhanh theo hướng tây bắc và mạnh dần lên. "
                    "Nó đạt sức gió cực đại 140 dặm một giờ khi đi qua quần đảo Bahamas."
                ),
                "en": (
                    "The 1933 Treasure Coast hurricane was the second-most intense tropical cyclone to strike the United States during the active 1933 Atlantic hurricane season. "
                    "Forming northeast of the Leeward Islands on August 31, the tropical storm moved rapidly northwestward and steadily intensified to a hurricane. "
                    "It acquired peak winds of 140 miles per hour as it passed over portions of the Bahamas."
                ),
            },
            {
                "id": "pass_naktong",
                "split": "Held-out Test",
                "label": "Đoạn văn 3: Trận chiến sông Naktong năm 1950 (Held-out Test — 55 từ)",
                "vi": (
                    "Trận chiến vòng cung Naktong lần thứ hai là cuộc giao tranh giữa lực lượng Liên Hợp Quốc và Bắc Triều Tiên vào đầu Chiến tranh Triều Tiên tháng 9 năm 1950 dọc sông Naktong. "
                    "Trận đánh kết thúc với thắng lợi của Liên Hợp Quốc sau khi lực lượng lớn quân đội Hoa Kỳ và Hàn Quốc đẩy lùi cuộc tiến công mạnh mẽ."
                ),
                "en": (
                    "The Second Battle of Naktong Bulge was an engagement between United Nations and North Korean forces early in the Korean War in September 1950 along the Naktong River in South Korea. "
                    "The battle ended in a victory for the United Nations after large numbers of United States and Republic of Korea troops repelled a strong attack."
                ),
            },
            {
                "id": "pass_eliot",
                "split": "Held-out Test",
                "label": "Đoạn văn 4: Tác phẩm thơ Little Gidding của T. S. Eliot (Held-out Test — 54 từ)",
                "vi": (
                    "Little Gidding là bài thơ thứ tư và cuối cùng trong tập Bốn khúc tứ tấu của T. S. Eliot, một chuỗi bài thơ bàn về thời gian, góc nhìn, nhân loại và sự cứu rỗi. "
                    "Tác phẩm được xuất bản lần đầu vào tháng 9 năm 1942 sau hơn một năm trì hoãn do các cuộc không kích tại Anh trong Thế chiến thứ hai."
                ),
                "en": (
                    "Little Gidding is the fourth and final poem of T. S. Eliot's Four Quartets, a series of poems that discuss time, perspective, humanity, and salvation. "
                    "It was first published in September 1942 after being delayed for over a year because of the air-raids on Great Britain during World War II."
                ),
            },
        ]

    def _load_model(self, run_id: str) -> ChinchillaDecoderLM:
        if run_id in self._model_cache:
            return self._model_cache[run_id]
        if run_id not in self.runs_by_id:
            raise KeyError(f"Không tìm thấy mô hình '{run_id}'.")

        run_meta = self.runs_by_id[run_id]
        ckpt_path = self.stage03_dir / run_meta["checkpoint_relpath"]
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_spec = payload["spec"]
        spec = ModelSpec(
            tag=str(raw_spec["tag"]),
            n_layer=int(raw_spec["n_layer"]),
            d_model=int(raw_spec["d_model"]),
            n_head=int(raw_spec["n_head"]),
            d_ff=int(raw_spec["d_ff"]),
            seq_len=int(raw_spec.get("seq_len", 256)),
            dropout=0.0,
        )
        vocab_size = int(payload.get("vocab_size", 8192))
        model = ChinchillaDecoderLM(vocab_size=vocab_size, spec=spec)
        sd_fp32 = {k: v.to(dtype=torch.float32) for k, v in payload["state_dict_fp16"].items()}
        model.load_state_dict(sd_fp32, strict=True)
        model.to(self.device)
        model.eval()
        self._model_cache[run_id] = model
        return model

    def _encode_prompt(self, text: str, max_len: int) -> List[int]:
        wt_text = normalize_to_wikitext(text)
        ids = self.tokenizer.encode(wt_text).ids
        if len(ids) > max_len:
            ids = ids[-max_len:]
        return ids

    def _select_next_token_anti_repeat(
        self,
        raw_logits: torch.Tensor,
        history_ids: List[int],
        rep_penalty: float = 1.22,
    ) -> int:
        """
        Chọn token tiếp theo có kiểm soát chống lặp cụm 3-gram, chặn lặp từ sát cạnh
        và áp dụng hệ số phạt lặp từ nhẹ để không rơi vào vòng lặp vô nghĩa.
        """
        logits = raw_logits.clone()

        # 1. Ẩn các token cấu trúc '= = =' / newline của WikiText
        if self._suppressed_gen_ids:
            logits[self._suppressed_gen_ids] = -1e9

        # 2. Áp dụng phạt lặp từ (Repetition Penalty) trên cửa sổ 64 token gần nhất
        recent = set(history_ids[-64:])
        for tid in recent:
            val = logits[tid]
            logits[tid] = val / rep_penalty if val > 0 else val * rep_penalty

        # 3. Chặn lặp trực tiếp cùng 1 token vừa xuất hiện ngay trước đó
        if history_ids:
            logits[history_ids[-1]] = -1e9

        # 4. Chặn lặp nguyên văn cụm 3-gram (no_repeat_ngram_size = 3)
        if len(history_ids) >= 2:
            p2, p1 = history_ids[-2], history_ids[-1]
            banned_3gram: Set[int] = set()
            for idx in range(len(history_ids) - 2):
                if history_ids[idx] == p2 and history_ids[idx + 1] == p1:
                    banned_3gram.add(history_ids[idx + 2])
            for b_id in banned_3gram:
                logits[b_id] = -1e9

        return int(torch.argmax(logits).item())

    # -------------------------------------------------------------------------
    # CHẾ ĐỘ 1: DỰ ĐOÁN TOKEN TIẾP THEO (REAL-TIME, CHẤP NHẬN TỪ 1 TOKEN)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def predict_next_token_realtime(self, run_id: str, text: str, top_k: int = 5) -> Dict:
        t0 = time.perf_counter()
        model = self._load_model(run_id)
        run_meta = self.runs_by_id[run_id]

        clean_text = (text or "").strip()
        if not clean_text:
            return {
                "run_id": run_id,
                "model_tag": run_meta["model_tag"],
                "is_star": run_id in self.star_winner_ids,
                "token_count": 0,
                "inference_ms": 0.0,
                "top_tokens": [],
            }

        input_ids = self._encode_prompt(clean_text, model.spec.seq_len - 1)
        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        logits = model(idx)
        probs = F.softmax(logits[0, -1, :], dim=-1)
        top_p, top_i = torch.topk(probs, k=min(top_k, model.vocab_size))

        candidates = []
        for rank_idx, (p_val, t_id) in enumerate(zip(top_p, top_i), 1):
            raw_piece = self.tokenizer.decode([int(t_id.item())])
            disp = humanize_token_piece(raw_piece).strip() or humanize_token_piece(raw_piece)
            candidates.append(
                {
                    "rank": rank_idx,
                    "token_id": int(t_id.item()),
                    "raw_piece": raw_piece,
                    "display_piece": disp,
                    "prob_pct": round(float(p_val.item()) * 100.0, 2),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "run_id": run_id,
            "budget_id": run_meta["budget_id"],
            "model_tag": run_meta["model_tag"],
            "is_star": run_id in self.star_winner_ids,
            "N_total": run_meta["N_total"],
            "D_tokens": run_meta["D_tokens"],
            "token_count": len(input_ids),
            "inference_ms": elapsed_ms,
            "top_tokens": candidates,
        }

    # -------------------------------------------------------------------------
    # CHẾ ĐỘ 2: ĐẤU TRƯỜNG MÔ HÌNH (CHẠY ĐỦ 6 HOẶC 18 MÔ HÌNH, XẾP THEO LOSS)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def compare_models(
        self,
        group_key: str,
        text: str,
        gen_tokens: int = 16,
        translate_vi: bool = False,
    ) -> List[Dict]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Vui lòng nhập văn bản tiếng Anh hoặc tiếng Việt ở ô phía trên.")

        if group_key == "ALL":
            target_run_ids = list(self.runs_by_id.keys())
        elif group_key in ("C1", "C2", "C3"):
            target_run_ids = [
                r["run_id"] for r in self.summary_data["runs"] if r["budget_id"] == group_key
            ]
        else:
            raise ValueError(f"Nhóm ngân sách không hợp lệ: {group_key}")

        gen_steps = max(1, min(int(gen_tokens), 45))
        input_ids = self._encode_prompt(clean_text, 256 - gen_steps - 2)
        if len(input_ids) < 2:
            raise ValueError("Đoạn văn cần tối thiểu 2 token để tính Loss và Perplexity.")

        rows: List[Dict] = []
        idx_prompt = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        shift_targets = torch.tensor(input_ids[1:], dtype=torch.long, device=self.device)

        for run_id in target_run_ids:
            t0 = time.perf_counter()
            model = self._load_model(run_id)
            run_meta = self.runs_by_id[run_id]

            # 1. Tính Loss & Perplexity nguyên bản 100% trên đoạn văn đầu vào
            logits, past_kvs = model(idx_prompt, past_kvs=None, use_cache=True)
            shift_logits = logits[0, :-1, :]
            mean_loss = float(F.cross_entropy(shift_logits, shift_targets).item())
            ppl = float(math.exp(min(mean_loss, 20.0)))

            # 2. Sinh tiếp văn bản bằng KV-Cache kèm bộ lọc chống lặp cụm 3-gram
            history_ids = list(input_ids)
            gen_ids: List[int] = []
            next_id = self._select_next_token_anti_repeat(logits[0, -1, :], history_ids)

            for step_i in range(gen_steps):
                if next_id == self.eos_id or len(history_ids) >= model.spec.seq_len:
                    break
                gen_ids.append(next_id)
                history_ids.append(next_id)
                if step_i == gen_steps - 1:
                    break
                step_in = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                step_logits, past_kvs = model(step_in, past_kvs=past_kvs, use_cache=True)
                next_id = self._select_next_token_anti_repeat(step_logits[0, -1, :], history_ids)

            raw_cont = self.tokenizer.decode(gen_ids) if gen_ids else ""
            clean_cont_en = clean_generated_continuation(raw_cont)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            rows.append(
                {
                    "run_id": run_id,
                    "budget_id": run_meta["budget_id"],
                    "model_tag": run_meta["model_tag"],
                    "is_star": run_id in self.star_winner_ids,
                    "N_total": run_meta["N_total"],
                    "D_tokens": run_meta["D_tokens"],
                    "tokens_per_param": run_meta["tokens_per_param"],
                    "benchmark_test_ppl": run_meta["test_ppl"],
                    "live_loss_nats": round(mean_loss, 4),
                    "live_perplexity": round(ppl, 2),
                    "inference_ms": elapsed_ms,
                    "continuation_en": clean_cont_en,
                    "continuation_vi": "",
                }
            )

        rows.sort(key=lambda r: r["live_loss_nats"])
        for rank_i, row in enumerate(rows, 1):
            row["rank"] = rank_i

        if translate_vi:
            en_list = [r["continuation_en"] for r in rows]
            vi_list = self.translator.translate_batch_en_to_vi(en_list)
            for r, vi_txt in zip(rows, vi_list):
                r["continuation_vi"] = vi_txt

        return rows

    # -------------------------------------------------------------------------
    # CHẾ ĐỘ 3: ĐÁNH GIÁ VĂN BẢN CÓ SẴN (TEXT EVALUATOR — CHẤM TỪNG TOKEN)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_existing_text(self, run_id: str, text: str) -> Dict:
        t0 = time.perf_counter()
        model = self._load_model(run_id)
        run_meta = self.runs_by_id[run_id]

        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Vui lòng nhập hoặc dán một đoạn văn bản để chấm điểm.")

        input_ids = self._encode_prompt(clean_text, model.spec.seq_len)
        if len(input_ids) < 2:
            raise ValueError("Đoạn văn cần có ít nhất 2 token để mô hình chấm xác suất từng từ.")

        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        logits = model(idx)
        shift_logits = logits[0, :-1, :]
        shift_targets = torch.tensor(input_ids[1:], dtype=torch.long, device=self.device)

        losses = F.cross_entropy(shift_logits, shift_targets, reduction="none")
        probs = F.softmax(shift_logits, dim=-1)
        top3_p, top3_i = torch.topk(probs, k=3, dim=-1)

        mean_loss = float(losses.mean().item())
        ppl = float(math.exp(min(mean_loss, 20.0)))

        first_raw = self.tokenizer.decode([int(input_ids[0])])
        tokens_out = [
            {
                "pos": 0,
                "token_id": int(input_ids[0]),
                "piece": humanize_token_piece(first_raw),
                "loss_nats": None,
                "prob_pct": None,
                "rank": None,
                "expected_top3": [],
            }
        ]

        for i in range(len(input_ids) - 1):
            tid = int(input_ids[i + 1])
            loss_val = float(losses[i].item())
            prob_val = float(probs[i, tid].item())
            t_logit = shift_logits[i, tid]
            rank_val = int((shift_logits[i] > t_logit).sum().item()) + 1

            exp_top3 = [
                {
                    "piece": humanize_token_piece(self.tokenizer.decode([int(top3_i[i, k].item())])),
                    "prob_pct": round(float(top3_p[i, k].item()) * 100.0, 2),
                }
                for k in range(3)
            ]

            raw_tok = self.tokenizer.decode([tid])
            tokens_out.append(
                {
                    "pos": i + 1,
                    "token_id": tid,
                    "piece": humanize_token_piece(raw_tok),
                    "loss_nats": round(loss_val, 4),
                    "prob_pct": round(prob_val * 100.0, 2),
                    "rank": rank_val,
                    "expected_top3": exp_top3,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "run_id": run_id,
            "budget_id": run_meta["budget_id"],
            "model_tag": run_meta["model_tag"],
            "is_star": run_id in self.star_winner_ids,
            "N_total": run_meta["N_total"],
            "D_tokens": run_meta["D_tokens"],
            "tokens_per_param": run_meta["tokens_per_param"],
            "benchmark_test_ppl": run_meta["test_ppl"],
            "token_count": len(input_ids),
            "mean_loss_nats": round(mean_loss, 4),
            "perplexity": round(ppl, 2),
            "inference_ms": elapsed_ms,
            "tokens": tokens_out,
        }
