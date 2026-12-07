/* Few-shot prediction (2026-12-07): the DCLab GLiNER table model on a table a person uploads. The routes are
   /api/fewshot/*: upload → the columns; start → a job (one at a time on the server); the run's record holds the scores.
   Nothing here decides: the server checks the question and chooses the rows. */
DC.view('fewshot', {
  init(el) {
    const { $, esc, toast } = DC;
    const S = this.S = { run: null, status: null, stop: null };
    const self = this;
    const upload = async file => {
      if (!file) return;
      const t0 = Date.now();
      DC.ui.note('ui.upload_started', { view: 'fewshot', file_kind: (file.name.split('.').pop() || 'file').toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 12) || 'file', bytes: file.size });
      DC.states.loading($('#fs-table', el), { text: `Reading ${file.name}…` });
      try {
        const run = await DC.client.fewshotUpload({ query: { filename: file.name }, body: file, headers: { 'Content-Type': 'application/octet-stream' } });
        DC.ui.note('ui.upload_finished', { view: 'fewshot', status: 'ok', seconds: (Date.now() - t0) / 1000 });
        self.show(el, run);
        self.list(el);
      } catch (err) {
        DC.ui.note('ui.upload_finished', { view: 'fewshot', status: 'failed', seconds: (Date.now() - t0) / 1000 });
        DC.states.failed($('#fs-table', el), err, { lead: `${file.name} was not read: ` });
      }
    };
    $('#fs-file', el).addEventListener('change', e => { const f = e.target.files && e.target.files[0]; e.target.value = ''; upload(f); });
    const drop = $('#fs-drop', el);
    drop.addEventListener('click', e => { if (!e.target.closest('label, input, button, a')) $('#fs-file', el).click(); });
    drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); upload(e.dataTransfer.files[0]); });
    $('#fs-target', el).addEventListener('change', () => self.question(el));
    $('#fs-yes', el).addEventListener('change', () => self.question(el));
    $('#fs-run', el).addEventListener('click', async () => {
      if (!S.run) return;
      const box = $('#fs-refused', el);
      box.innerHTML = '';
      const body = { target: $('#fs-target', el).value, k: Number($('#fs-k', el).value), seed: 0 };
      if (!$('#fs-yes-box', el).hidden && $('#fs-yes', el).value) body.yes_value = $('#fs-yes', el).value;
      $('#fs-run', el).disabled = true;
      try {
        const run = await DC.client.fewshotStart(S.run.run_id, { body });
        self.show(el, run);
        self.follow(el);
      } catch (err) {
        box.innerHTML = `<div class="callout warn small" role="alert">${esc(err.message)}</div>`;
      } finally { $('#fs-run', el).disabled = false; }
    });
    $('#fs-stop', el).addEventListener('click', async () => {
      if (!S.run || !S.run.job) return;
      try { await DC.client.stopJob(S.run.job); toast('Stopping…'); } catch (err) { toast(err.message, { ok: false }); }
    });
    $('#fs-runs', el).addEventListener('click', async e => {
      const open = e.target.closest('[data-fs-open]'), del = e.target.closest('[data-fs-del]');
      try {
        if (open) { self.show(el, await DC.client.fewshotRun(open.dataset.fsOpen)); if (S.run.status === 'running') self.follow(el); el.scrollIntoView({ block: 'start' }); }
        if (del) { await DC.client.fewshotDelete(del.dataset.fsDel); if (S.run && S.run.run_id === del.dataset.fsDel) self.show(el, null); self.list(el); }
      } catch (err) { toast(err.message, { ok: false }); }
    });
  },
  async enter(el) {
    const { $, esc } = DC;
    const S = this.S;
    S.status = await DC.client.fewshotStatus();
    $('#fs-status', el).innerHTML = S.status.available
      ? `<div class="callout info small"><div>Model: <strong>${esc(S.status.model)}</strong>. ${esc(S.status.measured)} One table is a noisy test: the scores rank rows; they are not exact chances.</div></div>`
      : `<div class="callout warn small" role="alert"><div>Few-shot prediction is not available on this server. ${esc(S.status.why || '')} You can still upload a table and see its columns.</div></div>`;
    $('#fs-k', el).innerHTML = (S.status.k_choices || [10, 20, 50, 100, 200]).map(k => `<option value="${k}"${k === 50 ? ' selected' : ''}>${k} rows</option>`).join('');
    $('#fs-run', el).disabled = !S.status.available;
    await this.list(el);
    if (S.run && S.run.status === 'running') this.follow(el);
  },
  /* the run on the page: its table, its question and its result */
  show(el, run) {
    const { $, esc, int } = DC;
    const S = this.S;
    S.run = run;
    $('#fs-ask', el).hidden = !run;
    $('#fs-result', el).hidden = !run || run.status === 'ready';
    if (!run) { $('#fs-table', el).innerHTML = ''; return; }
    const m = run.meta || {}, cols = m.columns || [];
    $('#fs-table', el).innerHTML = `<p class="small"><strong>${esc(m.filename || 'table')}</strong> · ${int(run.rows)} rows · ${int(run.columns)} columns${m.sampled ? ` (a random sample of the file's ${int(m.rows_in_file)} rows)` : ''}${run.columns - 1 > (S.status || {}).max_columns ? ` · the model reads the first ${(S.status || {}).max_columns} columns` : ''}</p>`
      + `<div class="table-wrap"><table class="data"><thead><tr><th>Column</th><th>Kind</th><th>Different values</th><th>Empty</th><th>Values</th></tr></thead><tbody>${cols.map(c =>
        `<tr><td class="cell-main">${esc(c.name)}</td><td>${esc(c.type)}</td><td class="num">${int(c.distinct)}</td><td class="num">${int(c.missing)}</td><td class="muted small">${esc(c.values ? Object.keys(c.values).slice(0, 6).join(', ') + (Object.keys(c.values).length > 6 ? ', …' : '') : c.range ? `${c.range[0]} to ${c.range[1]}` : 'many')}</td></tr>`).join('')}</tbody></table></div>`;
    const f = run.framing || {};
    $('#fs-target', el).innerHTML = cols.map(c => `<option value="${esc(c.name)}"${c.name === (f.column || m.suggested) ? ' selected' : ''}>${esc(c.name)}</option>`).join('');
    this.question(el, f.yes_value);
    if (run.k) $('#fs-k', el).value = String(run.k);
    this.result(el);
  },
  /* what the chosen column becomes: said before the run, checked by the server at the start */
  question(el, yes) {
    const { $, esc } = DC;
    const run = this.S.run;
    if (!run) return;
    const c = ((run.meta || {}).columns || []).find(x => x.name === $('#fs-target', el).value) || {};
    const values = c.values ? Object.keys(c.values) : [];
    const many = c.distinct > 2;
    const pick = many && values.length > 0;
    $('#fs-yes-box', el).hidden = !pick;
    if (pick) {
      const keep = yes || $('#fs-yes', el).value;
      $('#fs-yes', el).innerHTML = (c.type === 'number' ? '<option value="">Above the middle value</option>' : '') + values.map(v => `<option value="${esc(v)}"${v === keep ? ' selected' : ''}>${esc(v)}</option>`).join('');
    }
    const chosen = pick ? $('#fs-yes', el).value : '';
    $('#fs-how', el).textContent = c.distinct === 2 ? `"${c.name}" has two values, so they are the two answers.`
      : chosen ? `The question becomes: is "${c.name}" ${chosen}?`
      : c.type === 'number' && many ? `"${c.name}" is a number, so the question becomes: is it above its middle value?`
      : c.distinct < 2 ? `"${c.name}" has one value: there is nothing to predict.`
      : `"${c.name}" has ${c.distinct} different values: too many to pick one here. Choose another column.`;
    if (c.missing) $('#fs-how', el).textContent += ` ${c.missing} rows have no value: the model predicts those.`;
    else if (c.distinct >= 2) $('#fs-how', el).textContent += ' Every row has a value, so this is a test: the model learns from a few rows and is scored on others, beside a random forest.';
  },
  result(el) {
    const { $, esc, int } = DC;
    const run = this.S.run;
    if (!run || run.status === 'ready') return;
    const label = { running: ['Running', 'info'], done: ['Done', 'ok'], failed: ['Failed', 'bad'], stopped: ['Stopped', 'warn'] }[run.status] || [run.status, 'outline'];
    const st = $('#fs-state', el);
    st.textContent = label[0]; st.className = 'pill ' + label[1];
    $('#fs-stop', el).hidden = run.status !== 'running';
    const csv = $('#fs-csv', el);
    csv.hidden = run.status !== 'done';
    if (run.status === 'done') { csv.href = '/api' + DC.client.path.fewshotPredictions(run.run_id); csv.setAttribute('download', ''); }
    const f = run.framing || {}, out = $('#fs-out', el);
    const ask = f.task ? `<p class="small">Question: <strong>${esc(f.task)}?</strong> The score is for the answer <strong>${esc(f.positive)}</strong>. Learned from ${int(run.k)} rows.</p>` : '';
    if (run.status === 'running') { out.innerHTML = ask + `<div class="empty" role="status">${esc(this.S.phase ? 'Now: ' + this.S.phase + '…' : 'Waiting to start…')}</div>`; return; }
    if (run.status !== 'done') { out.innerHTML = ask + `<div class="callout ${run.status === 'failed' ? 'bad' : 'warn'} small" role="alert">${esc(run.error || 'The run did not finish.')}</div>`; return; }
    const s = run.scores || {}, sec = run.seconds || {};
    const stat = (l, v) => `<div class="stat"><div class="l">${esc(l)}</div><div class="v num">${esc(v)}</div></div>`;
    const fmt = v => v == null ? '—' : Number(v).toFixed(3);
    const scored = s.model_roc_auc != null, forest = s.forest_roc_auc != null;
    const tiles = scored
      ? stat('The model, ROC-AUC', fmt(s.model_roc_auc)) + (forest ? stat('Random forest, same rows', fmt(s.forest_roc_auc)) : '') + stat('Rows scored', int(run.check_rows)) + stat('Rows predicted (no answer)', int(run.unknown_rows))
      : stat('Rows predicted (no answer)', int(run.unknown_rows)) + stat('Rows scored', int(run.check_rows));
    const verdict = !scored ? '' : `<p class="small">${!forest ? 'The random forest could not be fitted on this table, so there is no yardstick beside the model.' : s.model_roc_auc > s.forest_roc_auc + 0.01 ? 'On these rows the model ranked better than the random forest.' : s.model_roc_auc < s.forest_roc_auc - 0.01 ? 'On these rows the random forest ranked better than the model.' : 'On these rows the two are about equal.'} ROC-AUC: 1.0 means every "${esc(f.positive)}" row is ranked above the others; 0.5 is guessing. One table and one choice of rows is a noisy test.</p>`;
    const rows = run.predictions || [];
    out.innerHTML = ask + `<div class="dash-stats">${tiles}</div>` + verdict
      + `<p class="small muted">${int(sec.total || 0)} s in all on ${esc(run.device || 'this machine')} (learning ${int(sec.learn || 0)} s). Model: ${esc(run.model)}.</p>`
      + `<div class="table-wrap"><table class="data"><thead><tr><th>Row</th><th>Kind of row</th><th>Known answer</th><th class="r">Score for "${esc(f.positive)}"</th>${forest ? '<th class="r">Random forest</th>' : ''}</tr></thead><tbody>${rows.map(r =>
        `<tr><td class="num">${int(r.row + 1)}</td><td>${r.role === 'check' ? 'had an answer' : 'no answer'}</td><td>${esc(r.answer == null ? '—' : r.answer)}</td><td class="r num">${Number(r.p).toFixed(3)}</td>${forest ? `<td class="r num">${r.forest_p == null ? '—' : Number(r.forest_p).toFixed(3)}</td>` : ''}</tr>`).join('')}</tbody></table></div>`
      + `<p class="small muted">The ${rows.length} ${run.unknown_rows ? 'rows without an answer' : 'rows'} with the highest score. The download holds every row with the table's own columns.</p>`;
  },
  /* while it runs: the job's phase, then the run's record */
  follow(el) {
    const S = this.S, self = this;
    if (S.stop) S.stop();
    S.stop = DC.poll(async () => {
      if (DC.state.view !== 'fewshot' || !S.run) return true;
      const id = S.run.run_id;
      if (S.run.job) { try { const job = await DC.client.readJob(S.run.job, { quiet: true }); S.phase = ((job || {}).progress || {}).phase || null; } catch (e) { /* the job's row is not needed to show the run */ } }
      const run = await DC.client.fewshotRun(id, { quiet: true });
      if (!S.run || S.run.run_id !== id) return true;
      S.run = run;
      self.result(el);
      if (run.status === 'running') return false;
      S.phase = null;
      self.list(el);
      return true;
    }, 2500);
  },
  async list(el) {
    const { $, esc, int } = DC;
    const box = $('#fs-runs', el);
    let runs;
    try { runs = await DC.client.fewshotRuns(); } catch (err) { DC.states.failed(box, err, { retry: () => this.list(el) }); return; }
    $('#fs-count', el).textContent = String(runs.length);
    if (!runs.length) { DC.states.empty(box, 'No run yet. Upload a table above to start.'); return; }
    const fmt = v => v == null ? '—' : Number(v).toFixed(3);
    box.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr><th>Table</th><th>Question</th><th class="r">Rows learned</th><th>State</th><th class="r">Model</th><th class="r">Forest</th><th class="r"></th></tr></thead><tbody>${runs.map(r =>
      `<tr><td><div class="cell-main">${esc(r.filename || r.run_id)}</div><div class="cell-sub">${int(r.rows)} rows</div></td><td>${esc(r.task ? r.task + '?' : '—')}</td><td class="r num">${r.k ? int(r.k) : '—'}</td><td>${esc(r.status)}</td>`
      + `<td class="r num">${fmt((r.scores || {}).model_roc_auc)}</td><td class="r num">${fmt((r.scores || {}).forest_roc_auc)}</td>`
      + `<td class="r"><button type="button" class="btn sm" data-fs-open="${esc(r.run_id)}">Open</button> <button type="button" class="btn sm" data-fs-del="${esc(r.run_id)}"${r.status === 'running' ? ' disabled' : ''}>Delete</button></td></tr>`).join('')}</tbody></table></div>`;
  },
});
