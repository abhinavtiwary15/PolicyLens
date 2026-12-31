(function () {
  "use strict";

  let allPolicies = [];

  const form = document.getElementById("query-form");
  const resetBtn = document.getElementById("reset-btn");
  const questionInput = document.getElementById("question-input");
  const resultArea = document.getElementById("result-area");
  const stateBadge = document.getElementById("state-badge");
  const latencyMeta = document.getElementById("latency-meta");
  const supportedBox = document.getElementById("supported-box");
  const declineBox = document.getElementById("decline-box");
  const highlightedAnswer = document.getElementById("highlighted-answer");
  const numbersList = document.getElementById("numbers-list");
  const policySearch = document.getElementById("policy-search");
  const policyList = document.getElementById("policy-list");
  const evalSummary = document.getElementById("eval-summary");

  function renderHighlightedAnswer(fullText, supportingSentence) {
    highlightedAnswer.innerHTML = "";
    if (!supportingSentence || !fullText.includes(supportingSentence)) {
      highlightedAnswer.textContent = fullText;
      return;
    }
    const idx = fullText.indexOf(supportingSentence);
    const before = fullText.slice(0, idx);
    const after = fullText.slice(idx + supportingSentence.length);
    if (before) highlightedAnswer.append(document.createTextNode(before));
    const mark = document.createElement("mark");
    mark.textContent = supportingSentence;
    highlightedAnswer.append(mark);
    if (after) highlightedAnswer.append(document.createTextNode(after));
  }

  async function runQuery(question) {
    const resp = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await resp.json();
    if (!resp.ok || !data || !data.v3) {
      resultArea.hidden = false;
      stateBadge.textContent = "ERROR";
      stateBadge.className = "badge badge-decline";
      supportedBox.hidden = true;
      declineBox.hidden = false;
      document.getElementById("decline-reason").textContent =
        (data && data.error) || "Unable to evaluate query.";
      return;
    }

    const v3 = data.v3;
    const v2 = data.v2;
    const v1 = data.v1;

    resultArea.hidden = false;
    stateBadge.textContent = v3.state;
    stateBadge.className = `badge ${v3.answered ? "badge-ok" : "badge-decline"}`;
    latencyMeta.textContent = `Retrieval: ${v3.retrieval_latency_ms} ms · E2E: ${v3.e2e_latency_ms} ms`;

    if (v3.answered && v3.citation) {
      supportedBox.hidden = false;
      declineBox.hidden = true;
      renderHighlightedAnswer(v3.answer_text, v3.citation.supporting_sentence);
      document.getElementById("citation-id").textContent = v3.citation.clause_id;
      document.getElementById("citation-title").textContent = v3.citation.policy_title;
      document.getElementById("citation-version").textContent = v3.citation.version;
      document.getElementById("citation-date").textContent = v3.citation.effective_date;
      document.getElementById("citation-status").textContent = v3.citation.status;
      document.getElementById("citation-valid").textContent =
        v3.citation_validation && v3.citation_validation.semantic_sufficient
          ? "Structural + Semantic Verified"
          : "Verification Warning";

      numbersList.innerHTML = "";
      for (const n of v3.preserved_numbers) {
        const li = document.createElement("li");
        li.textContent = `${n.raw} → ${n.normalized_value} (${n.unit})`;
        numbersList.append(li);
      }
    } else {
      supportedBox.hidden = true;
      declineBox.hidden = false;
      document.getElementById("decline-reason").textContent = v3.decline_reason || "Insufficient evidence.";
      const clarEl = document.getElementById("clarification-prompt");
      if (v3.clarification_prompt) {
        clarEl.hidden = false;
        clarEl.textContent = `Clarification: ${v3.clarification_prompt}`;
      } else {
        clarEl.hidden = true;
      }
    }

    if (v1 && v1.available !== false && typeof v1.answered === "boolean") {
      document.getElementById("v1-answered").textContent = String(v1.answered);
      document.getElementById("v1-state").textContent = v1.uncertainty_state || "unknown";
      document.getElementById("v1-clause").textContent = v1.predicted_clause_id || "None";
    } else {
      document.getElementById("v1-answered").textContent = "Unavailable";
      document.getElementById("v1-state").textContent = (v1 && v1.error) || "Not loaded";
      document.getElementById("v1-clause").textContent = "—";
    }

    if (v2 && v2.available !== false && typeof v2.answered === "boolean") {
      document.getElementById("v2-answered").textContent = String(v2.answered);
      document.getElementById("v2-state").textContent = v2.state || "unknown";
      document.getElementById("v2-clause").textContent = v2.citation ? v2.citation.clause_id : "None";
    } else {
      document.getElementById("v2-answered").textContent = "Unavailable";
      document.getElementById("v2-state").textContent = (v2 && v2.error) || "Not loaded";
      document.getElementById("v2-clause").textContent = "—";
    }

    document.getElementById("v3-answered").textContent = String(v3.answered);
    document.getElementById("v3-state").textContent = v3.state;
    document.getElementById("v3-clause").textContent = v3.citation ? v3.citation.clause_id : "None";
  }

  function renderPolicies(filterText) {
    const q = (filterText || "").toLowerCase();
    policyList.innerHTML = "";
    const filtered = allPolicies.filter(
      (c) =>
        c.clause_id.toLowerCase().includes(q) ||
        c.policy_title.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q) ||
        c.text.toLowerCase().includes(q)
    );
    for (const c of filtered) {
      const li = document.createElement("li");
      li.innerHTML = `<strong>${c.clause_id}</strong> (${c.version}, ${c.status}) · <em>${c.category}</em><br/>${c.policy_title}`;
      policyList.append(li);
    }
  }

  async function init() {
    try {
      const [polResp, evalResp] = await Promise.all([
        fetch("/api/policies"),
        fetch("/api/evaluation"),
      ]);
      allPolicies = await polResp.json();
      renderPolicies("");

      const evalData = await evalResp.json();
      if (evalData && evalData.experiments && evalData.experiments.ALL_48 && evalData.experiments.ALL_48.independent_final) {
        const rows = Object.values(evalData.experiments.ALL_48.independent_final);
        let html = `<p class="meta">ALL_48 · independent_final (120 queries)</p><div class="table-wrap"><table class="eval-table"><thead><tr><th>System</th><th>Strict Acc</th><th>Citation</th><th>Decline</th></tr></thead><tbody>`;
        for (const m of rows) {
          html += `<tr><td>${m.system_name}</td><td>${m.strict_accuracy_count}/${m.total} (${m.strict_accuracy_pct}%)</td><td>${m.citation_valid_pct}%</td><td>${m.appropriate_decline_rate_pct}%</td></tr>`;
        }
        html += `</tbody></table></div>`;
        evalSummary.innerHTML = html;
      } else {
        evalSummary.textContent = "Evaluation results not generated yet. Run: python -m evaluation.run_strict_eval";
      }
    } catch (err) {
      evalSummary.textContent = "Unable to load local evaluation results.";
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runQuery(questionInput.value);
  });

  resetBtn.addEventListener("click", () => {
    questionInput.value = "";
    resultArea.hidden = true;
  });

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-q") || "";
      questionInput.value = q;
      runQuery(q);
    });
  });

  policySearch.addEventListener("input", () => renderPolicies(policySearch.value));

  init();
})();
