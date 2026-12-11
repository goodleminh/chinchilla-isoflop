# -*- coding: utf-8 -*-
"""
app.py — Ứng dụng trình chiếu kết quả thực nghiệm IsoFLOP (Hoffmann et al., 2022).
Hiển thị trực tiếp số liệu, ảnh tĩnh gốc từ 03_isoflop/plots và suy luận trên 18 tệp .pt.
"""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path
from threading import Timer

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from model_engine import IsoFlopCheckpointWorkbench

APP_DIR = Path(__file__).resolve().parent
STAGE03_DIR = (APP_DIR.parent / "03_isoflop").resolve()
PLOTS_DIR = STAGE03_DIR / "plots"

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

workbench = IsoFlopCheckpointWorkbench(STAGE03_DIR)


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
            "sample_prompts": workbench.sample_prompts,
            "summary": workbench.summary_data,
        }
    )


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    payload = request.get_json(silent=True) or {}
    run_ids = payload.get("run_ids") or []
    text = payload.get("text") or ""
    gen_tokens = int(payload.get("gen_tokens", 16))
    decode_mode = str(payload.get("decode_mode", "greedy"))

    if not isinstance(run_ids, list) or len(run_ids) == 0:
        return jsonify({"status": "error", "message": "Chưa chọn mô hình cần đánh giá."}), 400
    if len(run_ids) > 6:
        return jsonify({"status": "error", "message": "Tối đa đánh giá 6 mô hình cùng lúc."}), 400

    try:
        comparisons = [
            workbench.evaluate_run_on_text(
                run_id=str(rid),
                text=str(text),
                gen_tokens=gen_tokens,
                decode_mode=decode_mode,
            )
            for rid in run_ids
        ]
        return jsonify({"status": "ok", "results": comparisons})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    url = f"http://127.0.0.1:{port}"
    print("=" * 72)
    print("THỰC NGHIỆM ISOFLOP — GIAO DIỆN TRÌNH CHIẾU KẾT QUẢ (04_app)")
    print(f"• Thư mục dữ liệu gốc : {STAGE03_DIR}")
    print(f"• Thiết bị PyTorch    : {workbench.device}")
    print(f"• Địa chỉ trình duyệt : {url}")
    print("=" * 72)

    if "--no-browser" not in sys.argv:
        Timer(0.8, lambda: webbrowser.open(url)).start()

    app.run(host="127.0.0.1", port=port, debug=False)
