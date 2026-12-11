# -*- coding: utf-8 -*-
"""
translator.py — Bộ dịch song ngữ Việt <-> Anh tốc độ cao kèm chuẩn hóa văn bản WikiText-103.
Tối ưu phiên kết nối riêng cho từng luồng (thread-local Session) và bộ nhớ đệm lưu đĩa.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import requests
import urllib3.util.connection as urllib3_cn

# Ưu tiên IPv4 để tránh độ trễ ~1 giây khi phân giải IPv6 trên mạng Windows phổ thông
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def detokenize_wikitext(text: str) -> str:
    """Chuyển chuỗi đầu ra dạng WikiText-103 (có @-@, khoảng trắng trước dấu câu) về tiếng Anh chuẩn."""
    if not text:
        return ""
    s = str(text).strip()
    s = re.sub(r"(?:=\s*){2,}([^=\n]+?)(?:\s*=){2,}", r" — \1: ", s)
    s = re.sub(r"(?:=\s*){2,}", " ", s)
    s = s.replace("\n", " ")
    s = s.replace(" @-@ ", "-").replace("@-@", "-")
    s = s.replace(" @.@ ", ".").replace(" @,@ ", ",")
    s = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+n't\b", "n't", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+([,.;:!?)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"\$\s+(?=\d)", "$", s)
    s = re.sub(r"\bkm\s*/\s*h\b", "km/h", s, flags=re.IGNORECASE)
    s = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def clean_generated_continuation(raw_text: str) -> str:
    """
    Làm sạch chuỗi văn bản sinh tiếp trước khi hiển thị và dịch sang Tiếng Việt:
    bỏ dấu chấm/phẩy/gạch rời rạc đứng trơ trọi ở ngay đầu hoặc cuối đoạn cắt.
    """
    s = detokenize_wikitext(raw_text)
    # Bỏ dấu câu lẻ loi ở ngay đầu câu sinh tiếp (ví dụ '. The storm...' -> 'The storm...')
    s = re.sub(r"^[\s.,;:!?\-—–/)\]]+", "", s)
    # Bỏ dấu gạch nối hoặc ngoặc mở bị cắt cụt ở sát cuối câu
    s = re.sub(r"[\s,\-—–/(\[\"]+$", "", s)
    return s.strip()


def normalize_to_wikitext(text: str) -> str:
    """
    Chuyển câu tiếng Anh thông thường sang quy ước khoảng trắng của WikiText-103
    để khớp phân phối token huấn luyện của bộ tách từ BPE 8,192.
    """
    if not text:
        return ""
    s = str(text).strip()
    if "@-@" in s:
        return s
    s = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", s)
    s = re.sub(r"(?<=\w)'(s|re|ve|ll|d|m)\b", r" '\1", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\w)n't\b", " n't", s, flags=re.IGNORECASE)
    s = re.sub(r"([,;!?()])", r" \1 ", s)
    s = re.sub(r"(?<=[a-z0-9]{2})\.(?=\s|$)", " .", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


class BilingualTranslator:
    """Dịch chính xác Việt <-> Anh với bộ nhớ đệm và xử lý đa luồng song song."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._offline_until: float = 0.0
        self._cache: Dict[str, str] = self._load_initial_cache()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                    )
                }
            )
            self._tls.session = sess
        return sess

    def _load_initial_cache(self) -> Dict[str, str]:
        seeded = {
            "en->vi::An ironclad is a steam-propelled warship protected by iron or steel armor plates used in the early part of the 19th": (
                "Tàu bọc thép là một loại tàu chiến chạy bằng hơi nước được bảo vệ bởi các tấm giáp sắt hoặc thép dùng vào đầu thế kỷ 19"
            ),
            "en->vi::The 1933 Treasure Coast hurricane was the second-most intense tropical cyclone to strike the United": (
                "Cơn bão Treasure Coast năm 1933 là xoáy thuận nhiệt đới mạnh thứ hai đổ bộ vào Hoa"
            ),
            "en->vi::The battle ended in a victory for the United Nations after large numbers of United States and Republic of Korea troops repelled a strong North Korean attack.": (
                "Trận chiến kết thúc với thắng lợi thuộc về Liên Hợp Quốc sau khi lực lượng lớn quân đội Hoa Kỳ và Hàn Quốc đẩy lùi cuộc tấn công mạnh của Triều Tiên."
            ),
            "en->vi::Little Gidding is the fourth and final poem of T. S. Eliot's Four Quartets, a series of poems that discuss time, perspective, humanity, and salvation.": (
                "Little Gidding là bài thơ thứ tư và cuối cùng trong chùm Bốn khúc tứ tấu của T. S. Eliot, bàn về thời gian, góc nhìn, nhân loại và sự cứu rỗi."
            ),
            "en->vi::Homarus gammarus, known as the European lobster or common lobster, is a species of": (
                "Homarus gammarus, được biết đến với tên tôm hùm châu Âu hay tôm hùm thường, là một loài thuộc"
            ),
        }
        if self.cache_path.exists():
            try:
                disk_data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(disk_data, dict):
                    seeded.update(disk_data)
            except Exception:
                pass
        return seeded

    def _save_cache(self) -> None:
        try:
            self.cache_path.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _call_google_gtx(self, text: str, src: str, tgt: str) -> str:
        resp = self._get_session().get(
            "https://translate.googleapis.com/translate_a/single",
            params={
                "client": "gtx",
                "sl": src,
                "tl": tgt,
                "dt": "t",
                "q": text,
            },
            timeout=1.8,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and payload and isinstance(payload[0], list):
            parts = [seg[0] for seg in payload[0] if isinstance(seg, list) and seg and seg[0]]
            out = "".join(parts).strip()
            if out:
                return out
        raise RuntimeError("Phản hồi dịch trống từ máy chủ chính.")

    def _call_google_mirror(self, text: str, src: str, tgt: str) -> str:
        resp = self._get_session().get(
            "https://clients5.google.com/translate_a/t",
            params={
                "client": "dict-chrome-ex",
                "sl": src,
                "tl": tgt,
                "q": text,
            },
            timeout=1.8,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, str):
                return first.strip()
            if isinstance(first, list) and first and isinstance(first[0], str):
                return first[0].strip()
        raise RuntimeError("Phản hồi dịch trống từ máy chủ dự phòng.")

    def translate(self, text: str, src: str = "vi", tgt: str = "en") -> Dict[str, object]:
        raw = (text or "").strip()
        if not raw:
            return {"ok": True, "translated": "", "cached": True}

        clean_query = detokenize_wikitext(raw) if src == "en" else raw
        cache_key = f"{src}->{tgt}::{clean_query}"

        with self._lock:
            if cache_key in self._cache:
                return {"ok": True, "translated": self._cache[cache_key], "cached": True}

        if time.monotonic() < self._offline_until:
            return {"ok": False, "translated": "", "cached": False, "error": "Tạm ngắt kết nối dịch vụ dịch."}

        translated = ""
        err_msg = ""
        for fn in (self._call_google_gtx, self._call_google_mirror):
            try:
                translated = fn(clean_query, src, tgt)
                if translated:
                    break
            except Exception as exc:
                err_msg = str(exc)

        if translated:
            # Dọn dấu chấm/gạch thừa đầu dòng dịch nếu có
            translated = re.sub(r"^[\s.,;:—–\-]+", "", translated).strip() or translated
            self._offline_until = 0.0
            with self._lock:
                self._cache[cache_key] = translated
                self._save_cache()
            return {"ok": True, "translated": translated, "cached": False}

        self._offline_until = time.monotonic() + 10.0
        return {
            "ok": False,
            "translated": "",
            "cached": False,
            "error": err_msg or "Không có kết nối mạng tới dịch vụ dịch thuật.",
        }

    def translate_batch_en_to_vi(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        futures = [self._pool.submit(self.translate, t, "en", "vi") for t in texts]
        return [str(fut.result().get("translated") or "") for fut in futures]
