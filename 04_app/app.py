# -*- coding: utf-8 -*-
"""
app.py — Máy chủ trình chiếu kết quả thực nghiệm IsoFLOP và 3 chế độ suy luận thực tế.
"""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path
from threading import Timer

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from model_engine import IsoFlopCheckpointWorkbench
from translator import BilingualTranslator

APP_DIR = Path(__file__).resolve().parent
STAGE03_DIR = (APP_DIR.parent / "03_isoflop").resolve()
PLOTS_DIR = STAGE03_DIR / "plots"
CACHE_PATH = APP_DIR / "translation_cache.json"

ALLOWED_PLOTS = {
    "01_dataset_and_architecture_overview.png",
    "02_training_dynamics_all_curves.png",
    "03_isoflop_profiles_and_scaling_laws.png",
    "04_newcomer_intuitive_summary_and_test_check.png",
}

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)

translator = BilingualTranslator(CACHE_PATH)
workbench = IsoFlopCheckpointWorkbench(STAGE03_DIR, translator=translator, preload_all=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/plots/<path:filename>")
def serve_original_plot(filename: str):
    if filename not in ALLOWED_PLOTS:
        abort(404)
    target = PLOTS_DIR / filename
    if not target.exists():
        abort(404)
    return send_from_directory(str(PLOTS_DIR), filename, mimetype="image/png")


@app.route("/api/bootstrap")
def api_bootstrap():
    return jsonify(
        {
            "status": "ok",
            "device": str(workbench.device),
            "star_winner_ids": sorted(list(workbench.star_winner_ids)),
            "prefix_prompts": workbench.prefix_prompts,
            "passage_prompts": workbench.passage_prompts,
            "summary": workbench.summary_data,
        }
    )


@app.route("/api/translate", methods=["POST"])
def api_translate():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "")
    src = str(payload.get("src") or "vi")
    tgt = str(payload.get("tgt") or "en")
    res = translator.translate(text=text, src=src, tgt=tgt)
    return jsonify({"status": "ok" if res.get("ok") else "offline", **res})


@app.route("/api/translate-batch", methods=["POST"])
def api_translate_batch():
    payload = request.get_json(silent=True) or {}
    texts = payload.get("texts") or []
    if not isinstance(texts, list) or len(texts) > 25:
        return jsonify({"status": "error", "message": "Danh sách dịch không hợp lệ."}), 400
    clean_items = [str(x or "").strip() for x in texts]
    translated = translator.translate_batch_en_to_vi(clean_items)
    return jsonify({"status": "ok", "translations": translated})


@app.route("/api/next-token", methods=["POST"])
def api_next_token():
    payload = request.get_json(silent=True) or {}
    run_id = str(payload.get("run_id") or "iso_C3_M08_2.90M")
    text = str(payload.get("text") or "")
    top_k = int(payload.get("top_k", 5))
    try:
        result = workbench.predict_next_token_realtime(run_id=run_id, text=text, top_k=top_k)
        return jsonify({"status": "ok", "result": result})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/compare-models", methods=["POST"])
def api_compare_models():
    payload = request.get_json(silent=True) or {}
    group_key = str(payload.get("group") or "C3")
    text = str(payload.get("text") or "")
    gen_tokens = int(payload.get("gen_tokens", 16))
    translate_vi = bool(payload.get("translate_vi", False))
    try:
        rows = workbench.compare_models(
            group_key=group_key,
            text=text,
            gen_tokens=gen_tokens,
            translate_vi=translate_vi,
        )
        return jsonify({"status": "ok", "results": rows})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/evaluate-text", methods=["POST"])
def api_evaluate_text():
    payload = request.get_json(silent=True) or {}
    run_id = str(payload.get("run_id") or "iso_C3_M08_2.90M")
    text = str(payload.get("text") or "")
    try:
        result = workbench.evaluate_existing_text(run_id=run_id, text=text)
        return jsonify({"status": "ok", "result": result})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    url = f"http://127.0.0.1:{port}"
    print("=" * 72)
    print("THỰC NGHIỆM ISOFLOP — GIAO DIỆN TRÌNH CHIẾU KẾT QUẢ (04_app)")
    print(f"• Đã nạp sẵn 18 mô hình lên : {workbench.device}")
    print(f"• Địa chỉ trình duyệt       : {url}")
    print("=" * 72)

    if "--no-browser" not in sys.argv:
        Timer(0.6, lambda: webbrowser.open(url)).start()

    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
