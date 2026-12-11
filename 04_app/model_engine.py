# -*- coding: utf-8 -*-
"""
model_engine.py — Bộ nạp và suy luận trực tiếp trên 18 tệp trọng số .pt của Giai đoạn 03.
Khớp 100% kiến trúc Pre-LayerNorm Decoder-only Transformer + RoPE + Weight Tying trong 03_isoflop_training.ipynb.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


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


def apply_rope_contiguous(x: torch.Tensor, cos_4d: torch.Tensor, sin_4d: torch.Tensor) -> torch.Tensor:
    t_len = x.size(2)
    c = cos_4d[:, :, :t_len, :]
    s = sin_4d[:, :, :t_len, :]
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

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        bsz, t_len, width = x.shape
        q, k, v = self.qkv(x).view(bsz, t_len, 3, self.n_head, self.head_dim).unbind(dim=2)
        q = apply_rope_contiguous(q.transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope_contiguous(k.transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        return self.proj(out.transpose(1, 2).contiguous().view(bsz, t_len, width))


class TransformerBlock(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.ln1 = nn.LayerNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_head, spec.dropout)
        self.ln2 = nn.LayerNorm(spec.d_model)
        self.fc1 = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.fc2 = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos, rope_sin)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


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

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos_fp32, self.rope_sin_fp32)
        x = self.ln_f(x)
        return self.lm_head(x)


class IsoFlopCheckpointWorkbench:
    """Quản lý dữ liệu thực nghiệm 03_isoflop và bộ đệm nạp mô hình .pt theo yêu cầu."""

    def __init__(self, stage03_dir: Path):
        self.stage03_dir = stage03_dir.resolve()
        self.results_dir = self.stage03_dir / "results"
        self.ckpt_dir = self.stage03_dir / "checkpoints"
        self.tok_dir = self.stage03_dir / "tokenizer"

        summary_path = self.results_dir / "isoflop_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu thực nghiệm: {summary_path}")

        self.summary_data: Dict = json.loads(summary_path.read_text(encoding="utf-8"))
        tok_path = self.tok_dir / "bpe_wikitext103_v8192.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Không tìm thấy bộ tách từ BPE: {tok_path}")

        self.tokenizer: Tokenizer = Tokenizer.from_file(str(tok_path))
        self.eos_id: int = int(self.tokenizer.token_to_id("<|eos|>"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.runs_by_id: Dict[str, Dict] = {
            r["run_id"]: r for r in self.summary_data.get("runs", [])
        }
        self._model_cache: Dict[str, ChinchillaDecoderLM] = {}
        self.sample_prompts = self._build_curated_prompts()

    def _build_curated_prompts(self) -> List[Dict]:
        prompts = [
            {
                "id": "test_ironclad",
                "split": "Held-out Test",
                "label": "Tàu chiến bọc thép thế kỷ 19 — Dự đoán từ sau '19th' (Held-out Test)",
                "text": "An ironclad is a steam @-@ propelled warship protected by iron or steel armor plates used in the early part of the 19th",
            },
            {
                "id": "test_hurricane",
                "split": "Held-out Test",
                "label": "Bão nhiệt đới Đại Tây Dương 1933 — Dự đoán từ sau 'United' (Held-out Test)",
                "text": "The 1933 Treasure Coast hurricane was the second @-@ most intense tropical cyclone to strike the United",
            },
            {
                "id": "test_naktong",
                "split": "Held-out Test",
                "label": "Chiến sự sông Naktong 1950 — Câu hoàn chỉnh (Held-out Test)",
                "text": "The battle ended in a victory for the United Nations after large numbers of United States and Republic of Korea troops repelled a strong North Korean attack .",
            },
            {
                "id": "test_eliot",
                "split": "Held-out Test",
                "label": "Thơ T. S. Eliot trong Thế chiến II — Câu hoàn chỉnh (Held-out Test)",
                "text": "Little Gidding is the fourth and final poem of T. S. Eliot 's Four Quartets , a series of poems that discuss time , perspective , humanity , and salvation .",
            },
            {
                "id": "val_lobster",
                "split": "Validation",
                "label": "Sinh học tôm hùm châu Âu — Dự đoán từ sau 'species of' (Validation)",
                "text": "Homarus gammarus , known as the European lobster or common lobster , is a species of",
            },
        ]
        return prompts

    def _load_model(self, run_id: str) -> ChinchillaDecoderLM:
        if run_id in self._model_cache:
            return self._model_cache[run_id]

        if run_id not in self.runs_by_id:
            raise KeyError(f"Mã cấu hình '{run_id}' không tồn tại trong 18 lượt huấn luyện.")

        run_meta = self.runs_by_id[run_id]
        ckpt_path = self.stage03_dir / run_meta["checkpoint_relpath"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Thiếu tệp trọng số checkpoint: {ckpt_path}")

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

        sd_fp32 = {
            k: v.to(dtype=torch.float32) for k, v in payload["state_dict_fp16"].items()
        }
        model.load_state_dict(sd_fp32, strict=True)
        model.to(self.device)
        model.eval()

        self._model_cache[run_id] = model
        return model

    def _format_token_piece(self, token_id: int) -> str:
        piece = self.tokenizer.decode([int(token_id)])
        return piece

    @torch.no_grad()
    def evaluate_run_on_text(
        self,
        run_id: str,
        text: str,
        gen_tokens: int = 20,
        decode_mode: str = "greedy",
    ) -> Dict:
        t0 = time.perf_counter()
        model = self._load_model(run_id)
        run_meta = self.runs_by_id[run_id]

        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Vui lòng nhập một câu tiếng Anh để đánh giá.")

        enc = self.tokenizer.encode(clean_text)
        max_prompt_len = max(16, model.spec.seq_len - max(0, gen_tokens) - 2)
        input_ids = enc.ids[:max_prompt_len]
        if len(input_ids) < 2:
            raise ValueError("Câu nhập cần có tối thiểu 2 BPE token để tính Cross-Entropy Loss tự hồi quy.")

        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        logits = model(idx)  # (1, T, V)

        shift_logits = logits[0, :-1, :]  # (T-1, V)
        shift_targets = torch.tensor(input_ids[1:], dtype=torch.long, device=self.device)
        per_tok_losses = F.cross_entropy(shift_logits, shift_targets, reduction="none")
        mean_loss = float(per_tok_losses.mean().item())
        ppl = float(math.exp(min(mean_loss, 20.0)))

        probs_all = F.softmax(shift_logits, dim=-1)
        top1_probs, top1_ids = torch.max(probs_all, dim=-1)

        token_diagnostics = [
            {
                "pos": 0,
                "token_id": int(input_ids[0]),
                "piece": self._format_token_piece(input_ids[0]),
                "loss_nats": None,
                "prob_pct": None,
                "rank": None,
                "top1_piece": None,
            }
        ]

        for pos_idx in range(len(input_ids) - 1):
            target_id = int(input_ids[pos_idx + 1])
            loss_val = float(per_tok_losses[pos_idx].item())
            prob_val = float(probs_all[pos_idx, target_id].item())
            target_logit = shift_logits[pos_idx, target_id]
            rank_val = int((shift_logits[pos_idx] > target_logit).sum().item()) + 1
            pred1_id = int(top1_ids[pos_idx].item())
            token_diagnostics.append(
                {
                    "pos": pos_idx + 1,
                    "token_id": target_id,
                    "piece": self._format_token_piece(target_id),
                    "loss_nats": round(loss_val, 4),
                    "prob_pct": round(prob_val * 100.0, 2),
                    "rank": rank_val,
                    "top1_piece": self._format_token_piece(pred1_id),
                    "top1_prob_pct": round(float(top1_probs[pos_idx].item()) * 100.0, 2),
                }
            )

        # Top-5 dự đoán token tiếp theo ngay sau cuối câu nhập
        last_probs = F.softmax(logits[0, -1, :], dim=-1)
        top5_p, top5_i = torch.topk(last_probs, k=5)
        top5_next = [
            {
                "rank": r_i + 1,
                "token_id": int(tid.item()),
                "piece": self._format_token_piece(int(tid.item())),
                "prob_pct": round(float(tp.item()) * 100.0, 2),
            }
            for r_i, (tp, tid) in enumerate(zip(top5_p, top5_i))
        ]

        # Sinh nối tiếp ngắn (15-30 token) để minh họa khả năng tạo cụm từ tiếp nối
        gen_count = max(0, min(int(gen_tokens), 32))
        generated_ids: List[int] = []
        if gen_count > 0:
            cur_ids = list(input_ids)
            gen_rng = torch.Generator(device=self.device)
            gen_rng.manual_seed(42)

            for _ in range(gen_count):
                if len(cur_ids) >= model.spec.seq_len:
                    break
                step_tensor = torch.tensor([cur_ids], dtype=torch.long, device=self.device)
                step_logits = model(step_tensor)[0, -1, :]
                if decode_mode == "topk":
                    scaled = step_logits / 0.8
                    vals, inds = torch.topk(scaled, k=20)
                    p_dist = F.softmax(vals, dim=-1)
                    pick = int(torch.multinomial(p_dist, num_samples=1, generator=gen_rng).item())
                    next_id = int(inds[pick].item())
                else:
                    next_id = int(torch.argmax(step_logits).item())

                if next_id == self.eos_id:
                    break
                generated_ids.append(next_id)
                cur_ids.append(next_id)

        continuation_text = self.tokenizer.decode(generated_ids).strip() if generated_ids else ""
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "run_id": run_id,
            "budget_id": run_meta["budget_id"],
            "model_tag": run_meta["model_tag"],
            "N_total": run_meta["N_total"],
            "D_tokens": run_meta["D_tokens"],
            "tokens_per_param": run_meta["tokens_per_param"],
            "benchmark_val_loss": run_meta["val_loss"],
            "benchmark_test_ppl": run_meta["test_ppl"],
            "input_token_count": len(input_ids),
            "live_loss_nats": round(mean_loss, 4),
            "live_perplexity": round(ppl, 2),
            "top5_next_tokens": top5_next,
            "token_diagnostics": token_diagnostics,
            "continuation_tokens": len(generated_ids),
            "continuation_text": continuation_text,
            "inference_ms": elapsed_ms,
        }
