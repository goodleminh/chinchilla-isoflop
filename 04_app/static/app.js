/* ==========================================================================
   app.js — Bộ điều khiển 4 trang kết quả & 3 chế độ suy luận song ngữ Việt - Anh
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    summary: null,
    starIds: new Set(),
    prefixPrompts: [],
    passagePrompts: [],
    runsGroup: "C3",
    infMode: "mode-next",
    arenaLoaded: false,
    evalLoaded: false,
    ntHistory: [],
    ntSeqToken: 0,
    ntViSeq: 0,
    maViSeq: 0,
    maArenaSeq: 0,
    teViSeq: 0,
    teCurrentData: null,
  };

  function fmtInt(n) {
    return Math.round(Number(n)).toLocaleString("en-US");
  }

  function fmtM(n, d = 2) {
    return (Number(n) / 1e6).toFixed(d) + "M";
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function debounce(fn, waitMs) {
    let timer = null;
    return function (...args) {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), waitMs);
    };
  }

  function modelDisplayLabel(r, includeBudget) {
    const star = state.starIds.has(r.run_id) ? " ★" : "";
    const prefix = includeBudget ? `${r.budget_id} • ` : "";
    return `${prefix}${r.model_tag}${star}`;
  }

  async function translateText(text, src, tgt) {
    const clean = (text || "").trim();
    if (!clean) return "";
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, src: src, tgt: tgt }),
      });
      const data = await res.json();
      return data.translated || "";
    } catch (_) {
      return "";
    }
  }

  async function translateBatchEnToVi(texts) {
    if (!texts || texts.length === 0) return [];
    try {
      const res = await fetch("/api/translate-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texts: texts }),
      });
      const data = await res.json();
      return data.translations || [];
    } catch (_) {
      return texts.map(() => "");
    }
  }

  /* ------------------------------------------------------------------------
     KHỞI TẠO ỨNG DỤNG
     ------------------------------------------------------------------------ */
  async function init() {
    bindTopNavigation();

    const res = await fetch("/api/bootstrap");
    const data = await res.json();
    state.summary = data.summary;
    state.starIds = new Set(data.star_winner_ids || []);
    state.prefixPrompts = data.prefix_prompts || [];
    state.passagePrompts = data.passage_prompts || [];

    renderOverviewTable();
    renderRunsTable("C3");
    setupInferenceModes();
  }

  function bindTopNavigation() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-page").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const tabId = btn.getAttribute("data-tab");
        document.getElementById(tabId).classList.add("active");

        if (tabId === "tab-inference") {
          triggerActiveInferenceMode();
        }
      });
    });

    // Trang 2: Chọn biểu đồ PNG gốc
    document.querySelectorAll("#figure-selector .filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#figure-selector .filter-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const figFile = btn.getAttribute("data-fig");
        const caption = btn.getAttribute("data-caption");
        const url = "/plots/" + figFile;

        document.getElementById("active-figure-img").src = url;
        document.getElementById("figure-anchor").href = url;
        document.getElementById("active-figure-caption").textContent = caption;
      });
    });

    // Trang 3: Chọn nhóm bảng số liệu
    document.querySelectorAll("#runs-group-selector .filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#runs-group-selector .filter-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const group = btn.getAttribute("data-group");
        state.runsGroup = group;
        renderRunsTable(group);
      });
    });

    // Trang 4: Chuyển giữa 3 chế độ suy luận
    document.querySelectorAll("#inference-mode-selector .filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#inference-mode-selector .filter-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".inf-subpage").forEach((s) => s.classList.remove("active"));
        btn.classList.add("active");
        const modeId = btn.getAttribute("data-imode");
        state.infMode = modeId;
        document.getElementById(modeId).classList.add("active");
        triggerActiveInferenceMode();
      });
    });
  }

  function triggerActiveInferenceMode() {
    if (state.infMode === "mode-next") {
      runNextTokenRealtime();
    } else if (state.infMode === "mode-arena" && !state.arenaLoaded) {
      runModelArena();
    } else if (state.infMode === "mode-eval" && !state.evalLoaded) {
      runTextEvaluator();
    }
  }

  /* ------------------------------------------------------------------------
     TRANG 1: TỔNG QUAN 3 MẶT CẮT ISOFLOP
     ------------------------------------------------------------------------ */
  function renderOverviewTable() {
    const curves = state.summary.isoflop_curve_analyses;
    const tbody = document.getElementById("overview-summary-tbody");
    tbody.innerHTML = curves
      .map((c) => {
        const w = c.val_selected_winner;
        const p = c.parabola_valley_val;
        return `
          <tr>
            <td><strong>${escapeHtml(c.budget_label)} FLOPs</strong></td>
            <td>
              <div class="model-main-line">${escapeHtml(w.model_tag)}<span class="star-mark">★</span></div>
              <div class="model-sub-line">N = ${fmtM(w.N_total)} • D = ${fmtM(w.D_tokens)}</div>
            </td>
            <td class="num"><strong>${w.val_loss.toFixed(4)}</strong></td>
            <td class="num"><strong>${w.heldout_test_ppl.toFixed(2)}</strong></td>
            <td class="num">${fmtM(p.N_opt)} (${fmtInt(p.N_opt)})</td>
            <td class="num">${fmtM(p.D_opt)}</td>
            <td class="num"><strong>${p.D_over_N_opt.toFixed(2)}</strong></td>
          </tr>
        `;
      })
      .join("");
  }

  /* ------------------------------------------------------------------------
     TRANG 3: BẢNG SỐ LIỆU 18 CẤU HÌNH & KIỂM CHỨNG SEED 123
     ------------------------------------------------------------------------ */
  function renderRunsTable(group) {
    const heading = document.getElementById("runs-table-heading");
    const thead = document.getElementById("runs-thead");
    const tbody = document.getElementById("runs-tbody");

    if (group === "SEED") {
      heading.textContent = "Kiểm tra độ lặp lại giữa hai hạt giống ngẫu nhiên tại vùng đáy C1 = 1.60 × 10¹⁴";
      thead.innerHTML = `
        <tr>
          <th>Mô hình</th>
          <th class="num">Validation Loss (Seed 42)</th>
          <th class="num">Validation Loss (Seed 123)</th>
          <th class="num">Độ lệch |Δ| (nats)</th>
        </tr>
      `;
      tbody.innerHTML = state.summary.seed_stability_check_C1_valley
        .map((s) => {
          const isStar = s.model_tag === "M05_1.01M";
          return `
            <tr class="${isStar ? "optimal-row" : ""}">
              <td>
                <div class="model-main-line">${escapeHtml(s.model_tag)}${isStar ? '<span class="star-mark">★</span>' : ""}</div>
                <div class="model-sub-line">N = ${fmtM(s.N_total)} • D = ${fmtM(s.D_tokens)}</div>
              </td>
              <td class="num">${s.val_loss_seed42.toFixed(4)}</td>
              <td class="num">${s.val_loss_seed123.toFixed(4)}</td>
              <td class="num"><strong>${s.abs_diff_val_loss.toFixed(4)}</strong></td>
            </tr>
          `;
        })
        .join("");
      return;
    }

    const titles = {
      C3: "Kết quả 6 mô hình tại ngân sách C3 = 8.00 × 10¹⁴ FLOPs (xếp theo Validation Loss tốt nhất)",
      C2: "Kết quả 6 mô hình tại ngân sách C2 = 3.60 × 10¹⁴ FLOPs (xếp theo Validation Loss tốt nhất)",
      C1: "Kết quả 6 mô hình tại ngân sách C1 = 1.60 × 10¹⁴ FLOPs (xếp theo Validation Loss tốt nhất)",
      ALL: "Toàn bộ 18 cấu hình huấn luyện chính (xếp theo Validation Loss tốt nhất)",
    };
    heading.textContent = titles[group] || titles.C3;

    const rows = state.summary.runs
      .filter((r) => group === "ALL" || r.budget_id === group)
      .slice()
      .sort((a, b) => a.val_loss - b.val_loss);

    thead.innerHTML = `
      <tr>
        <th class="col-rank">Hạng</th>
        <th>Mô hình</th>
        <th class="num">Tỷ lệ D / N</th>
        <th class="num">Validation Loss</th>
        <th class="num">Held-out Test Loss</th>
        <th class="num">Held-out Test PPL</th>
      </tr>
    `;

    tbody.innerHTML = rows
      .map((r, idx) => {
        const isStar = state.starIds.has(r.run_id);
        const label = group === "ALL" ? `${r.budget_id} • ${r.model_tag}` : r.model_tag;
        return `
          <tr class="${isStar ? "optimal-row" : ""}">
            <td><strong>#${idx + 1}</strong></td>
            <td>
              <div class="model-main-line">${escapeHtml(label)}${isStar ? '<span class="star-mark">★</span>' : ""}</div>
              <div class="model-sub-line">N = ${fmtM(r.N_total)} • D = ${fmtM(r.D_tokens, 1)}</div>
            </td>
            <td class="num">${r.tokens_per_param.toFixed(2)}</td>
            <td class="num"><strong>${r.val_loss.toFixed(4)}</strong></td>
            <td class="num">${r.test_loss.toFixed(4)}</td>
            <td class="num"><strong>${r.test_ppl.toFixed(2)}</strong></td>
          </tr>
        `;
      })
      .join("");
  }

  /* ------------------------------------------------------------------------
     THIẾT LẬP CHUNG CHO TRANG 4 (3 CHẾ ĐỘ SUY LUẬN)
     ------------------------------------------------------------------------ */
  function setupInferenceModes() {
    const runs = state.summary.runs.slice().reverse(); // Ưu tiên nhóm C3 lên đầu danh sách chọn
    const modelOptionsHtml = state.summary.runs
      .slice()
      .sort((a, b) => {
        const order = { C3: 0, C2: 1, C1: 2 };
        if (order[a.budget_id] !== order[b.budget_id]) return order[a.budget_id] - order[b.budget_id];
        return a.val_loss - b.val_loss;
      })
      .map((r) => {
        const star = state.starIds.has(r.run_id) ? " ★ (Tối ưu)" : "";
        return `<option value="${r.run_id}">${r.budget_id} • ${r.model_tag}${star} — N=${fmtM(r.N_total)}, D=${fmtM(r.D_tokens, 1)}</option>`;
      })
      .join("");

    const prefixOptionsHtml = state.prefixPrompts
      .map((p, i) => `<option value="${i}">${escapeHtml(p.label)}</option>`)
      .join("");

    const passageOptionsHtml = state.passagePrompts
      .map((p, i) => `<option value="${i}">${escapeHtml(p.label)}</option>`)
      .join("");

    // Điền dropdown mô hình cho Chế độ 1 & Chế độ 3
    ["nt-model-select", "te-model-select"].forEach((selId) => {
      const el = document.getElementById(selId);
      el.innerHTML = modelOptionsHtml;
      el.value = "iso_C3_M08_2.90M";
    });

    // Chế độ 1 dùng câu gợi ý bỏ lửng từ cuối; Chế độ 2 & 3 dùng đoạn văn hoàn chỉnh nhiều câu
    document.getElementById("nt-sample-select").innerHTML = prefixOptionsHtml;
    document.getElementById("ma-sample-select").innerHTML = passageOptionsHtml;
    document.getElementById("te-sample-select").innerHTML = passageOptionsHtml;

    if (state.prefixPrompts.length > 0) {
      const pf0 = state.prefixPrompts[0];
      document.getElementById("nt-vi-input").value = pf0.vi;
      document.getElementById("nt-en-input").value = pf0.en;
      document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${pf0.vi}`;
    }

    if (state.passagePrompts.length > 0) {
      const ps0 = state.passagePrompts[0];
      document.getElementById("ma-vi-input").value = ps0.vi;
      document.getElementById("ma-en-input").value = ps0.en;

      document.getElementById("te-vi-input").value = ps0.vi;
      document.getElementById("te-en-input").value = ps0.en;
    }

    setupMode1NextToken();
    setupMode2ModelArena();
    setupMode3TextEvaluator();
  }

  /* ------------------------------------------------------------------------
     CHẾ ĐỘ 4.1: DỰ ĐOÁN TOKEN TIẾP THEO (REAL-TIME + DỊCH SONG NGỮ)
     ------------------------------------------------------------------------ */
  function appendTokenToSentence(currentText, rawPiece) {
    const base = (currentText || "").trimEnd();
    if (!base) return rawPiece.trim();
    if (rawPiece === " @-@") return base + "-";
    if (/^\s+[,.;:!?)}\]']/.test(rawPiece) || /^\s+n't/i.test(rawPiece)) {
      return base + rawPiece.trimStart();
    }
    if (rawPiece.startsWith(" ")) {
      return base + " " + rawPiece.trimStart();
    }
    return base + rawPiece;
  }

  function setupMode1NextToken() {
    const modelSel = document.getElementById("nt-model-select");
    const sampleSel = document.getElementById("nt-sample-select");
    const viInput = document.getElementById("nt-vi-input");
    const enInput = document.getElementById("nt-en-input");
    const undoBtn = document.getElementById("nt-undo-btn");
    const clearBtn = document.getElementById("nt-clear-btn");
    const statusEl = document.getElementById("nt-trans-status");

    modelSel.addEventListener("change", () => runNextTokenRealtime());

    sampleSel.addEventListener("change", () => {
      const p = state.prefixPrompts[Number(sampleSel.value)];
      if (!p) return;
      state.ntHistory = [];
      undoBtn.disabled = true;
      viInput.value = p.vi;
      enInput.value = p.en;
      document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${p.vi}`;
      runNextTokenRealtime();
    });

    // Tự động dịch Việt -> Anh khi gõ vào ô Tiếng Việt
    const onViTyped = debounce(async () => {
      const mySeq = ++state.ntViSeq;
      const viTxt = viInput.value.trim();
      if (!viTxt) return;
      statusEl.textContent = "Đang dịch sang Tiếng Anh...";
      const enTranslated = await translateText(viTxt, "vi", "en");
      if (mySeq !== state.ntViSeq) return;
      if (enTranslated) {
        state.ntHistory = [];
        undoBtn.disabled = true;
        enInput.value = enTranslated;
        document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${viTxt}`;
        statusEl.textContent = "Đã dịch sang Tiếng Anh";
        runNextTokenRealtime();
      } else {
        statusEl.textContent = "Không kết nối được dịch vụ dịch";
      }
    }, 220);
    viInput.addEventListener("input", onViTyped);

    // Gõ trực tiếp vào ô Tiếng Anh -> Dự đoán real-time ngay + dịch ngược nghĩa Tiếng Việt
    const onEnRealtime = debounce(() => {
      runNextTokenRealtime();
    }, 70);

    const onEnTranslateBack = debounce(async () => {
      const enTxt = enInput.value.trim();
      if (!enTxt) {
        document.getElementById("nt-current-vi-line").textContent = "Nghĩa Tiếng Việt hiện tại: —";
        return;
      }
      const viMeaning = await translateText(enTxt, "en", "vi");
      if (viMeaning) {
        document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${viMeaning}`;
      }
    }, 320);

    enInput.addEventListener("input", () => {
      onEnRealtime();
      onEnTranslateBack();
    });

    undoBtn.addEventListener("click", async () => {
      if (state.ntHistory.length === 0) return;
      enInput.value = state.ntHistory.pop();
      undoBtn.disabled = state.ntHistory.length === 0;
      runNextTokenRealtime();
      const viMeaning = await translateText(enInput.value, "en", "vi");
      if (viMeaning) {
        document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${viMeaning}`;
      }
    });

    clearBtn.addEventListener("click", () => {
      state.ntHistory = [];
      undoBtn.disabled = true;
      viInput.value = "";
      enInput.value = "";
      statusEl.textContent = "";
      document.getElementById("nt-current-vi-line").textContent = "Nghĩa Tiếng Việt hiện tại: —";
      runNextTokenRealtime();
      enInput.focus();
    });
  }

  async function runNextTokenRealtime() {
    const seqId = ++state.ntSeqToken;
    const runId = document.getElementById("nt-model-select").value;
    const text = document.getElementById("nt-en-input").value;
    const listEl = document.getElementById("nt-top5-list");
    const latEl = document.getElementById("nt-latency-readout");

    if (!text.trim()) {
      latEl.textContent = "Phản hồi: 0 ms";
      listEl.innerHTML = `<div class="nt-empty">Nhập ít nhất 1 từ vào ô Tiếng Việt hoặc Tiếng Anh ở trên để xem dự đoán thời gian thực.</div>`;
      return;
    }

    try {
      const res = await fetch("/api/next-token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, text: text, top_k: 5 }),
      });
      const payload = await res.json();
      if (seqId !== state.ntSeqToken || payload.status !== "ok") return;

      const info = payload.result;
      latEl.textContent = `Đã đọc ${info.token_count} token • Phản hồi: ${info.inference_ms} ms`;

      listEl.innerHTML = info.top_tokens
        .map((cand, idx) => {
          const shown = cand.display_piece.trim() || cand.raw_piece;
          return `
            <button type="button" class="nt-row-btn" data-raw="${escapeHtml(cand.raw_piece)}">
              <span class="nt-rank">#${cand.rank}</span>
              <span class="nt-tok-box">
                <span class="nt-tok-en">${escapeHtml(shown)}</span>
                <span class="nt-tok-vi" id="nt-gloss-${idx}"></span>
              </span>
              <span class="nt-bar-bg">
                <span class="nt-bar-fill" style="width:${Math.min(100, cand.prob_pct)}%"></span>
              </span>
              <span class="nt-prob">${cand.prob_pct.toFixed(2)}%</span>
            </button>
          `;
        })
        .join("");

      listEl.querySelectorAll(".nt-row-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const enInput = document.getElementById("nt-en-input");
          const undoBtn = document.getElementById("nt-undo-btn");
          state.ntHistory.push(enInput.value);
          undoBtn.disabled = false;

          const rawPiece = btn.getAttribute("data-raw");
          enInput.value = appendTokenToSentence(enInput.value, rawPiece);
          runNextTokenRealtime();

          const viMeaning = await translateText(enInput.value, "en", "vi");
          if (viMeaning) {
            document.getElementById("nt-current-vi-line").textContent = `Nghĩa Tiếng Việt hiện tại: ${viMeaning}`;
          }
        });
      });

      // Dịch nghĩa Tiếng Việt cho các từ vựng trong Top-5 ở nền (không chặn tốc độ real-time)
      const wordsToGloss = info.top_tokens.map((c) => {
        const cleanWord = c.display_piece.trim();
        return /^[A-Za-z]{2,}$/.test(cleanWord) ? cleanWord : "";
      });
      if (wordsToGloss.some(Boolean)) {
        const glosses = await translateBatchEnToVi(wordsToGloss);
        if (seqId !== state.ntSeqToken) return;
        glosses.forEach((g, idx) => {
          const el = document.getElementById(`nt-gloss-${idx}`);
          if (el && g && wordsToGloss[idx]) {
            el.textContent = `(${g.toLowerCase()})`;
          }
        });
      }
    } catch (_) {
      // Bỏ qua lỗi mạng tạm thời khi gõ nhanh
    }
  }

  /* ------------------------------------------------------------------------
     CHẾ ĐỘ 4.2: MODEL ARENA — ĐẤU TRƯỜNG MÔ HÌNH (6 HOẶC 18 MÔ HÌNH, XẾP THEO LOSS)
     ------------------------------------------------------------------------ */
  function setupMode2ModelArena() {
    const groupSel = document.getElementById("ma-group-select");
    const sampleSel = document.getElementById("ma-sample-select");
    const genSel = document.getElementById("ma-gen-len");
    const viInput = document.getElementById("ma-vi-input");
    const enInput = document.getElementById("ma-en-input");
    const statusEl = document.getElementById("ma-trans-status");

    sampleSel.addEventListener("change", () => {
      const p = state.passagePrompts[Number(sampleSel.value)];
      if (!p) return;
      viInput.value = p.vi;
      enInput.value = p.en;
      runModelArena();
    });

    groupSel.addEventListener("change", runModelArena);
    genSel.addEventListener("change", runModelArena);

    const onViTyped = debounce(async () => {
      const mySeq = ++state.maViSeq;
      const viTxt = viInput.value.trim();
      if (!viTxt) return;
      statusEl.textContent = "Đang dịch sang Tiếng Anh...";
      const enTxt = await translateText(viTxt, "vi", "en");
      if (mySeq !== state.maViSeq) return;
      if (enTxt) {
        enInput.value = enTxt;
        statusEl.textContent = "Đã dịch tự động sang Tiếng Anh";
      } else {
        statusEl.textContent = "Không kết nối được dịch vụ dịch";
      }
    }, 220);
    viInput.addEventListener("input", onViTyped);

    document.getElementById("ma-run-btn").addEventListener("click", runModelArena);
  }

  async function runModelArena() {
    const arenaSeq = ++state.maArenaSeq;
    const btn = document.getElementById("ma-run-btn");
    const errBox = document.getElementById("ma-error-box");
    const group = document.getElementById("ma-group-select").value;
    const genTokens = Number(document.getElementById("ma-gen-len").value);
    const text = document.getElementById("ma-en-input").value;
    const totalTimeEl = document.getElementById("ma-total-time");

    errBox.classList.add("hidden");
    btn.disabled = true;

    try {
      const tStart = performance.now();
      const res = await fetch("/api/compare-models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          group: group,
          text: text,
          gen_tokens: genTokens,
          translate_vi: false,
        }),
      });
      const payload = await res.json();
      if (!res.ok || payload.status !== "ok") {
        throw new Error(payload.message || "Không thể thực hiện đối chiếu mô hình.");
      }
      if (arenaSeq !== state.maArenaSeq) return;

      const elapsedWall = Math.round(performance.now() - tStart);
      state.arenaLoaded = true;
      totalTimeEl.textContent = `Đã chạy ${payload.results.length} mô hình • Phản hồi PyTorch: ${elapsedWall} ms`;
      renderModelArenaRows(payload.results, group === "ALL");

      // Dịch song song toàn bộ chuỗi sinh tiếp sang Tiếng Việt ngay sau khi bảng hiển thị
      const enTexts = payload.results.map((r) => r.continuation_en || "");
      const viTexts = await translateBatchEnToVi(enTexts);
      if (arenaSeq !== state.maArenaSeq) return;
      viTexts.forEach((viStr, idx) => {
        const slot = document.getElementById(`ma-vi-slot-${idx}`);
        if (slot && viStr) {
          slot.textContent = `Dịch Tiếng Việt: ${viStr}`;
          slot.classList.remove("hidden");
        }
      });
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  }

  function renderModelArenaRows(rows, showBudgetPrefix) {
    const tbody = document.getElementById("ma-results-tbody");
    tbody.innerHTML = rows
      .map((r, idx) => {
        const starHtml = r.is_star ? '<span class="star-mark">★</span>' : "";
        const titlePrefix = showBudgetPrefix ? `${r.budget_id} • ` : "";
        const hasVi = Boolean(r.continuation_vi);
        const viLine = `<div id="ma-vi-slot-${idx}" class="cont-vi-line ${hasVi ? "" : "hidden"}">${hasVi ? "Dịch Tiếng Việt: " + escapeHtml(r.continuation_vi) : ""}</div>`;

        return `
          <tr class="${r.rank === 1 ? "optimal-row" : ""}">
            <td><strong>#${r.rank}</strong></td>
            <td>
              <div class="model-main-line">${escapeHtml(titlePrefix + r.model_tag)}${starHtml}</div>
              <div class="model-sub-line">N = ${fmtM(r.N_total)} • D = ${fmtM(r.D_tokens, 1)} • Test PPL chuẩn: ${r.benchmark_test_ppl.toFixed(1)}</div>
            </td>
            <td class="num"><strong>${r.live_loss_nats.toFixed(4)}</strong></td>
            <td class="num"><strong>${r.live_perplexity.toFixed(2)}</strong></td>
            <td class="num">${r.inference_ms.toFixed(1)} ms</td>
            <td>
              <div class="cont-en-line">${escapeHtml(r.continuation_en || "—")}</div>
              ${viLine}
            </td>
          </tr>
        `;
      })
      .join("");
  }

  /* ------------------------------------------------------------------------
     CHẾ ĐỘ 4.3: TEXT EVALUATOR — ĐÁNH GIÁ VĂN BẢN CÓ SẴN
     ------------------------------------------------------------------------ */
  function setupMode3TextEvaluator() {
    const modelSel = document.getElementById("te-model-select");
    const sampleSel = document.getElementById("te-sample-select");
    const viInput = document.getElementById("te-vi-input");
    const enInput = document.getElementById("te-en-input");
    const statusEl = document.getElementById("te-trans-status");

    modelSel.addEventListener("change", runTextEvaluator);

    sampleSel.addEventListener("change", () => {
      const p = state.passagePrompts[Number(sampleSel.value)];
      if (!p) return;
      viInput.value = p.vi;
      enInput.value = p.en;
      runTextEvaluator();
    });

    const onViTyped = debounce(async () => {
      const mySeq = ++state.teViSeq;
      const viTxt = viInput.value.trim();
      if (!viTxt) return;
      statusEl.textContent = "Đang dịch sang Tiếng Anh...";
      const enTxt = await translateText(viTxt, "vi", "en");
      if (mySeq !== state.teViSeq) return;
      if (enTxt) {
        enInput.value = enTxt;
        statusEl.textContent = "Đã dịch tự động sang Tiếng Anh";
      } else {
        statusEl.textContent = "Không kết nối được dịch vụ dịch";
      }
    }, 220);
    viInput.addEventListener("input", onViTyped);

    document.getElementById("te-run-btn").addEventListener("click", runTextEvaluator);
  }

  async function runTextEvaluator() {
    const btn = document.getElementById("te-run-btn");
    const errBox = document.getElementById("te-error-box");
    const runId = document.getElementById("te-model-select").value;
    const text = document.getElementById("te-en-input").value;

    errBox.classList.add("hidden");
    btn.disabled = true;

    try {
      const res = await fetch("/api/evaluate-text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, text: text }),
      });
      const payload = await res.json();
      if (!res.ok || payload.status !== "ok") {
        throw new Error(payload.message || "Không thể chấm điểm đoạn văn.");
      }

      state.evalLoaded = true;
      state.teCurrentData = payload.result;
      renderTextEvaluatorResult(payload.result);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  }

  function lossColorInline(loss) {
    if (loss < 2.8) return "background-color:#EFEAE2; color:#18120E;";
    if (loss <= 5.6) return "background-color:#DFC7AF; color:#18120E;";
    return "background-color:#6E2C20; color:#FFFFFF;";
  }

  function renderTextEvaluatorResult(data) {
    const star = data.is_star ? " ★" : "";
    document.getElementById("te-summary-metrics").innerHTML = `
      <div class="te-stat-item">
        <div class="te-stat-k">Mô hình đang chấm</div>
        <div class="te-stat-v">${escapeHtml(data.budget_id + " • " + data.model_tag + star)}</div>
      </div>
      <div class="te-stat-item">
        <div class="te-stat-k">Loss trung bình đoạn văn</div>
        <div class="te-stat-v">${data.mean_loss_nats.toFixed(4)} nats</div>
      </div>
      <div class="te-stat-item">
        <div class="te-stat-k">Perplexity đoạn văn</div>
        <div class="te-stat-v">${data.perplexity.toFixed(2)}</div>
      </div>
      <div class="te-stat-item">
        <div class="te-stat-k">Số token &amp; Thời gian</div>
        <div class="te-stat-v">${data.token_count} tok (${data.inference_ms} ms)</div>
      </div>
    `;

    const flowEl = document.getElementById("te-tokens-box");
    flowEl.innerHTML = data.tokens
      .map((tok, idx) => {
        if (tok.loss_nats === null) {
          return `<span class="te-tok-btn tok-first" title="Token đầu tiên làm ngữ cảnh mở đầu">${escapeHtml(tok.piece)}</span>`;
        }
        return `<button type="button" class="te-tok-btn" style="${lossColorInline(tok.loss_nats)}" data-tidx="${idx}">${escapeHtml(tok.piece)}</button>`;
      })
      .join("");

    const buttons = flowEl.querySelectorAll("button.te-tok-btn");
    buttons.forEach((b) => {
      b.addEventListener("click", () => {
        buttons.forEach((x) => x.classList.remove("selected-tok"));
        b.classList.add("selected-tok");
        const idx = Number(b.getAttribute("data-tidx"));
        showInspectedToken(data.tokens[idx]);
      });
    });

    // Tự động chọn sẵn token thứ 2 (chỉ số 1) để người xem thấy ngay cách hoạt động
    if (buttons.length > 0) {
      buttons[0].classList.add("selected-tok");
      showInspectedToken(data.tokens[1]);
    }
  }

  async function showInspectedToken(tok) {
    if (!tok) return;
    const box = document.getElementById("te-token-detail");
    const cleanWord = tok.piece.trim();
    const top3Str = tok.expected_top3
      .map((x) => `"${x.piece.trim() || x.piece}" (${x.prob_pct.toFixed(2)}%)`)
      .join("  •  ");

    box.innerHTML = `
      <div class="inspector-grid">
        <div>
          <div class="insp-label">Token thực tế tại vị trí #${tok.pos}</div>
          <div class="insp-val">"${escapeHtml(cleanWord || tok.piece)}" <span id="te-word-vi"></span></div>
        </div>
        <div>
          <div class="insp-label">Xác suất mô hình đã gán</div>
          <div class="insp-val">${tok.prob_pct.toFixed(2)}%</div>
        </div>
        <div>
          <div class="insp-label">Điểm Loss (-ln P)</div>
          <div class="insp-val">${tok.loss_nats.toFixed(4)} nats</div>
        </div>
        <div>
          <div class="insp-label">Thứ hạng trong 8,192 token</div>
          <div class="insp-val">Hạng #${fmtInt(tok.rank)} / 8,192</div>
        </div>
      </div>
      <div class="insp-top3-line">
        Top-3 dự đoán của mô hình tại vị trí này: ${escapeHtml(top3Str)}
      </div>
    `;

    if (/^[A-Za-z]{2,}$/.test(cleanWord)) {
      const viWord = await translateText(cleanWord, "en", "vi");
      const span = document.getElementById("te-word-vi");
      if (span && viWord) {
        span.textContent = `(${viWord.toLowerCase()})`;
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
