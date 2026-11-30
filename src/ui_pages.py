from __future__ import annotations

from portfolio_ui import render_page


def render_rag_page() -> str:
    body = """
  <section class="metrics">
    <div class="metric good"><div class="metric-label">Hybrid Recall@1</div><div class="metric-value">1.00</div><div class="metric-note">Golden dataset benchmark result</div></div>
    <div class="metric accent"><div class="metric-label">RBAC leaks</div><div class="metric-value">0</div><div class="metric-note">Pre-retrieval role isolation</div></div>
    <div class="metric"><div class="metric-label">Indexed chunks</div><div class="metric-value" id="stat-chunks">—</div><div class="metric-note">Live corpus size from /stats</div></div>
    <div class="metric warn"><div class="metric-label">Latency</div><div class="metric-value" id="stat-latency">—</div><div class="metric-note">Most recent retrieval time</div></div>
  </section>

  <main class="workspace">
    <section class="panel">
      <div class="panel-header"><h2 class="panel-title">Query control plane</h2><span class="panel-tag">RBAC + Hybrid RRF</span></div>
      <div class="panel-body stack">
        <div>
          <div class="field"><label>Demo scenarios</label></div>
          <div class="chip-row">
            <button class="chip" data-scenario="engineering">ERR-QD-408 runbook</button>
            <button class="chip" data-scenario="blocked">Finance leak probe</button>
            <button class="chip" data-scenario="public">Public refund policy</button>
          </div>
        </div>
        <div class="field"><label for="query">Question</label><textarea id="query">How should the ingestion worker handle ERR-QD-408 in Qdrant?</textarea></div>
        <div class="grid-2">
          <div class="field"><label for="role">Caller role</label><select id="role"><option value="engineering">engineering</option><option value="finance">finance</option><option value="public">public</option></select></div>
          <div class="field"><label for="mode">Retriever</label><select id="mode"><option value="hybrid">hybrid BM25 + RRF</option><option value="vector">vector baseline</option></select></div>
        </div>
        <div class="field"><label for="topk">Top-k chunks</label><input id="topk" type="number" min="1" max="10" value="3"></div>
        <div class="actions">
          <button class="btn" id="ask-btn">Run retrieval</button>
          <button class="btn secondary" id="eval-btn">Run golden evaluation</button>
        </div>
      </div>
    </section>

    <section class="panel output">
      <div class="panel-header"><h2 class="panel-title">Grounded answer</h2><span class="panel-tag" id="result-mode">Ready</span></div>
      <div class="panel-body stack">
        <div class="result-banner" id="rag-banner"><strong>Awaiting retrieval</strong><span>Choose a scenario or submit a custom query.</span></div>
        <div class="empty-state" id="empty-state"><div><div class="empty-icon">⌘</div><strong>No query executed yet</strong><p>Answers will include exact source chunks, retrieval scores, role context, and latency.</p></div></div>
        <div id="answer-wrap" class="stack hidden">
          <div class="answer" id="answer"></div>
          <div>
            <div class="field"><label>Citations</label></div>
            <div class="cards" id="citations"></div>
          </div>
        </div>
        <div id="eval-wrap" class="hidden stack">
          <div class="field"><label>Golden dataset regression report</label></div>
          <div class="table-wrap"><table><thead><tr><th>Metric</th><th>Vector baseline</th><th>Hybrid RRF</th><th>Lift</th></tr></thead><tbody id="eval-table"></tbody></table></div>
        </div>
      </div>
    </section>
  </main>
"""
    script = r"""
const scenarios = {
  engineering: { query: 'How should the ingestion worker handle ERR-QD-408 in Qdrant?', role: 'engineering', mode: 'hybrid' },
  blocked: { query: 'What is FIN-Q4-ACC-99 and who must sign it off?', role: 'public', mode: 'hybrid' },
  public: { query: 'When can an automated refund be issued without manager review?', role: 'public', mode: 'hybrid' }
};
document.querySelectorAll('[data-scenario]').forEach(btn => btn.addEventListener('click', () => {
  const s = scenarios[btn.dataset.scenario];
  $('query').value = s.query; $('role').value = s.role; $('mode').value = s.mode;
  document.querySelectorAll('[data-scenario]').forEach(b => b.classList.remove('active')); btn.classList.add('active');
  askRag();
}));
async function loadStats() {
  try { const stats = await requestJSON('/stats'); $('stat-chunks').textContent = stats.chunks; } catch { $('stat-chunks').textContent = 'offline'; }
}
function setBanner(kind, title, note) { const el = $('rag-banner'); el.className = 'result-banner ' + kind; el.innerHTML = `<strong>${esc(title)}</strong><span>${esc(note)}</span>`; }
async function askRag() {
  const btn = $('ask-btn'); setBusy(btn, true, 'Retrieving…');
  $('empty-state').classList.add('hidden'); $('eval-wrap').classList.add('hidden'); $('answer-wrap').classList.remove('hidden');
  $('answer').textContent = 'Executing RBAC filter, BM25 scoring, vector ranking, and reciprocal rank fusion…'; $('citations').innerHTML = '';
  setBanner('', 'Running retrieval', 'Applying role policy before ranking.');
  try {
    const payload = { query: $('query').value, role: $('role').value, mode: $('mode').value, top_k: Number($('topk').value || 3) };
    const data = await requestJSON('/query', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
    $('stat-latency').textContent = data.latency_ms + ' ms'; $('result-mode').textContent = `${data.mode} · ${data.role}`;
    const blocked = !data.citations || data.citations.length === 0;
    setBanner(blocked ? 'bad' : 'good', blocked ? 'Access blocked by RBAC' : 'Grounded answer generated', `${data.citations.length} citation chunks · ${data.latency_ms} ms`);
    $('answer').textContent = data.answer;
    $('citations').innerHTML = (data.citations || []).map(c => `<article class="item-card"><div class="item-head"><span class="item-title">${esc(c.title)}</span><span class="score">${esc(c.chunk_id)} · ${esc(c.score)}</span></div><div class="item-body">${esc(c.excerpt)}</div></article>`).join('') || '<div class="item-card"><div class="item-body">No authorized chunks were returned for this role.</div></div>';
  } catch (err) { setBanner('bad', 'Retrieval failed', err.message); $('answer').textContent = err.message; }
  finally { setBusy(btn, false, 'Run retrieval'); }
}
async function runEval() {
  const btn = $('eval-btn'); setBusy(btn, true, 'Evaluating…');
  $('empty-state').classList.add('hidden'); $('answer-wrap').classList.add('hidden'); $('eval-wrap').classList.remove('hidden');
  $('eval-table').innerHTML = '<tr><td colspan="4">Running 20-query golden benchmark…</td></tr>';
  try {
    const data = await requestJSON('/evaluate?k=1');
    const rows = ['samples','recall_at_k','context_precision','mrr','faithfulness','rbac_leaks'].map(key => {
      const before = data.before_vector_only[key], after = data.after_hybrid_rrf[key];
      const lift = key === 'rbac_leaks' ? before - after : after - before;
      return `<tr><td>${esc(key.replaceAll('_',' '))}</td><td>${esc(before)}</td><td>${esc(after)}</td><td style="color:${lift >= 0 ? 'var(--good)' : 'var(--bad)'}">${lift >= 0 ? '+' : ''}${esc(Number(lift).toFixed(4))}</td></tr>`;
    }).join('');
    $('eval-table').innerHTML = rows;
    setBanner('good', 'Golden evaluation complete', 'Hybrid retrieval compared directly against vector-only baseline.');
  } catch (err) { $('eval-table').innerHTML = `<tr><td colspan="4">${esc(err.message)}</td></tr>`; setBanner('bad','Evaluation failed',err.message); }
  finally { setBusy(btn, false, 'Run golden evaluation'); }
}
$('ask-btn').addEventListener('click', askRag); $('eval-btn').addEventListener('click', runEval); loadStats(); window.setTimeout(askRag, 420);
"""
    return render_page(
        title="RBAC Hybrid RAG Assistant",
        eyebrow="Retrieval augmented generation · Project 01",
        description="Production-style retrieval workspace combining pre-retrieval role-based access control, BM25 and vector reciprocal rank fusion, exact citations, and automated golden-dataset regression evaluation.",
        body=body,
        script=script,
        steps=[
            "Authorize the caller role before any candidate chunk enters ranking.",
            "Fuse exact-code BM25 recall with semantic vector evidence through RRF.",
            "Regression-test answer quality against a versioned golden dataset.",
        ],
        accent="#38bdf8",
        accent_2="#818cf8",
        theme="rag",
    )
