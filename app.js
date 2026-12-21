const featureCount = 60;
const featureGroups = document.getElementById('feature-groups');
const singleError = document.getElementById('single-error');
const batchError = document.getElementById('batch-error');
const singleResult = document.getElementById('single-result');
const batchResult = document.getElementById('batch-result');
const entryCount = document.getElementById('entry-count');
const sampleButton = document.getElementById('sample-button');

loadRobustnessSummary();

for (let start = 0; start < featureCount; start += 20) {
  const group = document.createElement('div');
  group.className = 'feature-group';
  group.innerHTML = `<h3>Measurements ${start + 1}–${start + 20}</h3><div class="feature-grid"></div>`;
  const grid = group.querySelector('.feature-grid');
  for (let i = start; i < start + 20; i += 1) {
    const field = document.createElement('div');
    field.className = 'field';
    field.innerHTML = `<label for="feature-${i}">Reading ${i + 1}</label><input id="feature-${i}" type="number" min="0" max="1" step="0.0001" placeholder="0.0000" inputmode="decimal" aria-label="Sonar reading ${i + 1}" />`;
    grid.appendChild(field);
  }
  featureGroups.appendChild(group);
}

function getInputs() { return [...document.querySelectorAll('#scan-form input[type="number"]')]; }
function readFormValues() { return getInputs().map((input) => input.value.trim() === '' ? NaN : Number(input.value)); }
function updateEntryCount() {
  const entered = getInputs().filter((input) => input.value.trim() !== '').length;
  entryCount.textContent = `${entered} of ${featureCount} measurements entered`;
  entryCount.classList.toggle('complete', entered === featureCount);
}
getInputs().forEach((input) => input.addEventListener('input', updateEntryCount));

sampleButton.addEventListener('click', async () => {
  hideError(singleError);
  sampleButton.disabled = true;
  sampleButton.textContent = 'Loading example…';
  try {
    const response = await fetch('/public/sample_scan.csv');
    if (!response.ok) throw new Error('The example scan could not be loaded.');
    const rows = parseCsv(await response.text());
    fillInputs(rows[0]);
    renderNotice('Example scan loaded. Press “Analyze this scan” to see the workflow.', 'success');
  } catch (error) {
    showError(singleError, error.message);
  } finally {
    sampleButton.disabled = false;
    sampleButton.textContent = 'Use example scan';
  }
});

document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((item) => item.classList.remove('active'));
  document.querySelectorAll('.panel').forEach((panel) => panel.classList.remove('active-panel'));
  tab.classList.add('active');
  document.getElementById(`${tab.dataset.tab}-panel`).classList.add('active-panel');
}));

document.getElementById('clear-button').addEventListener('click', () => {
  getInputs().forEach((input) => { input.value = ''; });
  updateEntryCount();
  singleResult.classList.add('hidden');
  hideError(singleError);
  removeNotice();
});

document.getElementById('scan-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  hideError(singleError);
  removeNotice();
  const button = event.target.querySelector('button[type="submit"]');
  const values = readFormValues();
  if (!validateRows([values], singleError)) return;
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span> Checking signal…';
  try {
    const payload = await callModel({ features: values });
    renderSingleResult(payload.results[0]);
  } catch (error) {
    showError(singleError, error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze this scan <span>→</span>';
  }
});

document.getElementById('csv-file').addEventListener('change', (event) => { if (event.target.files[0]) analyzeCsv(event.target.files[0]); });
const uploadZone = document.getElementById('upload-zone');
['dragenter', 'dragover'].forEach((name) => uploadZone.addEventListener(name, (event) => { event.preventDefault(); uploadZone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((name) => uploadZone.addEventListener(name, (event) => { event.preventDefault(); uploadZone.classList.remove('dragover'); }));
uploadZone.addEventListener('drop', (event) => { if (event.dataTransfer.files[0]) analyzeCsv(event.dataTransfer.files[0]); });

async function analyzeCsv(file) {
  hideError(batchError);
  batchResult.classList.add('hidden');
  try {
    const rows = parseCsv(await file.text());
    if (!rows.length) throw new Error('The CSV does not contain any scan rows.');
    if (!validateRows(rows, batchError)) return;
    const payload = await callModel({ rows });
    renderBatchResult(payload.results);
  } catch (error) { showError(batchError, error.message); }
}

async function callModel(body) {
  const response = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  let payload;
  try { payload = await response.json(); } catch (_) { throw new Error('The analysis service returned an invalid response.'); }
  if (!response.ok) throw new Error(payload.error || 'The analysis service could not process this request.');
  return payload;
}

function validateRows(rows, errorElement) {
  if (!rows.length || rows.length > 250) { showError(errorElement, 'Please upload between 1 and 250 scans at a time.'); return false; }
  if (rows.some((row) => row.length !== featureCount)) { showError(errorElement, `Each scan must contain exactly ${featureCount} measurements.`); return false; }
  if (rows.some((row) => row.some((value) => !Number.isFinite(Number(value)) || Number(value) < 0 || Number(value) > 1))) { showError(errorElement, 'Every measurement must be a number between 0 and 1.'); return false; }
  return true;
}

function fillInputs(values) {
  getInputs().forEach((input, index) => { input.value = Number(values[index]).toFixed(4); });
  updateEntryCount();
}

function renderSingleResult(result) {
  const isMine = result.prediction === 'Mine';
  const explanation = isMine ? 'This scan is closer to the mine patterns learned by the model.' : 'This scan is closer to the rock patterns learned by the model.';
  const guidance = isMine ? 'Review the original sonar trace and follow your normal safety process.' : 'The model found a rock-like pattern, but keep your normal review process.';
  singleResult.innerHTML = `<div class="result-card ${isMine ? 'mine' : 'rock'}"><div class="result-kicker">Your scan result</div><div class="result-name">${result.prediction}</div><div class="result-copy">${explanation}</div><div class="result-guidance">${guidance}</div></div><div class="result-grid"><div class="metric-box"><div class="metric-value">${formatPercent(result.confidence)}</div><div class="metric-caption">Confidence in this label</div></div><div class="metric-box"><div class="metric-value">${formatPercent(result.mine_probability)}</div><div class="metric-caption">Estimated mine probability</div></div></div><div class="probability-line"><div class="probability-fill ${isMine ? 'mine-fill' : ''}" style="width:${result.mine_probability * 100}%"></div></div><div class="probability-label"><span>0% mine likelihood</span><span>100%</span></div><p class="result-footnote">Confidence is a model estimate, not a guaranteed physical probability.</p>`;
  singleResult.classList.remove('hidden');
  singleResult.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function renderBatchResult(results) {
  const mines = results.filter((result) => result.prediction === 'Mine').length;
  const rocks = results.length - mines;
  const tableRows = results.map((result, index) => `<tr><td>${index + 1}</td><td class="${result.prediction === 'Mine' ? 'mine-text' : 'rock-text'}">${result.prediction}</td><td>${formatPercent(result.confidence)}</td><td>${formatPercent(result.mine_probability)}</td></tr>`).join('');
  const csv = ['scan_number,prediction,confidence,mine_probability', ...results.map((result, index) => `${index + 1},${result.prediction},${result.confidence},${result.mine_probability}`)].join('\n');
  batchResult.innerHTML = `<div class="batch-summary"><div class="summary-box"><span>Total scans</span><strong>${results.length}</strong></div><div class="summary-box"><span>Predicted mines</span><strong>${mines}</strong></div><div class="summary-box"><span>Predicted rocks</span><strong>${rocks}</strong></div></div><div class="table-wrap"><table><thead><tr><th>Scan</th><th>Prediction</th><th>Confidence</th><th>Mine probability</th></tr></thead><tbody>${tableRows}</tbody></table></div><a class="download-button" href="data:text/csv;charset=utf-8,${encodeURIComponent(csv)}" download="sonar_analysis_results.csv">Download results</a>`;
  batchResult.classList.remove('hidden');
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (!lines.length) return [];
  const rows = lines.map((line) => line.split(',').map((value) => value.trim()));
  const first = rows[0].map((value) => value.toLowerCase());
  if (first.some((value) => value.startsWith('feature_')) || first.every((value) => Number.isNaN(Number(value)))) rows.shift();
  return rows.map((row) => row.length === 61 && ['r', 'm'].includes(String(row[60]).toLowerCase()) ? row.slice(0, 60) : row);
}

async function loadRobustnessSummary() {
  const target = document.getElementById('robustness-summary');
  try {
    const response = await fetch('/model/synthetic_validation_summary.json');
    if (!response.ok) throw new Error('Unavailable');
    const rows = await response.json();
    target.innerHTML = rows.map((row) => `<div class="robustness-row"><span>${formatCondition(row.condition)}</span><strong>${formatPercent(row.accuracy_mean)}</strong><em>${formatPercent(row.roc_auc_mean)} ROC-AUC</em></div>`).join('');
  } catch (_) { target.innerHTML = '<span class="loading-copy">Robustness checks are temporarily unavailable.</span>'; }
}

function formatCondition(value) { return value.replaceAll('_', ' ').replace('sigma', 'noise σ').replace(/\b\w/g, (letter) => letter.toUpperCase()); }
function formatPercent(value) { return `${(Number(value) * 100).toFixed(1)}%`; }
function showError(element, message) { element.textContent = message; element.classList.add('show'); }
function hideError(element) { element.textContent = ''; element.classList.remove('show'); }
function renderNotice(message, type) { removeNotice(); const notice = document.createElement('div'); notice.id = 'temporary-notice'; notice.className = `temporary-notice ${type}`; notice.textContent = message; document.getElementById('scan-form').before(notice); }
function removeNotice() { document.getElementById('temporary-notice')?.remove(); }
