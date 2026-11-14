"""Self-contained HTML template for the file uploader UI.

No external dependencies (no CDN, no npm). Inline CSS/JS with
Deep Stream styling matching the CLI theme.
"""

from ..theme import PALETTE


_UPLOAD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CASCADE - File Upload</title>
<style>
  :root {
    --bg: __BG__; --surface: __SURFACE__; --edge: __EDGE__;
    --bright: __BRIGHT__; --text-dim: __TEXT_DIM__; --faint: __FAINT__;
    --accent: __ACCENT__; --ok: __OK__; --err: __ERR__;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Courier New', monospace;
    background: var(--bg);
    color: var(--bright);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 2rem;
  }
  h1 {
    color: var(--accent);
    font-size: 2rem;
    margin-bottom: 0.5rem;
  }
  .subtitle {
    color: var(--text-dim);
    margin-bottom: 2rem;
    font-size: 0.9rem;
  }
  .drop-zone {
    width: 100%;
    max-width: 600px;
    min-height: 200px;
    border: 2px dashed var(--text-dim);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 2rem;
    transition: border-color 0.2s, background 0.2s;
    cursor: pointer;
  }
  .drop-zone.drag-over {
    border-color: var(--accent);
    background: var(--surface);
  }
  .drop-zone p { color: var(--faint); margin-top: 0.5rem; }
  .drop-zone .icon { font-size: 3rem; color: var(--text-dim); }
  input[type="file"] { display: none; }
  .file-list {
    width: 100%;
    max-width: 600px;
    margin-top: 1.5rem;
  }
  .file-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.6rem 1rem;
    background: var(--surface);
    border: 1px solid var(--edge);
    border-radius: 6px;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
  }
  .file-item .name { color: var(--accent); }
  .file-item .status { font-size: 0.8rem; }
  .file-item .status.ok { color: var(--ok); }
  .file-item .status.err { color: var(--err); }
  .file-item .status.pending { color: var(--faint); }
  .context-info {
    width: 100%;
    max-width: 600px;
    margin-top: 2rem;
    padding: 1rem;
    border: 1px solid var(--edge);
    border-radius: 8px;
    font-size: 0.8rem;
    color: var(--faint);
  }
  .context-info h3 { color: var(--accent); margin-bottom: 0.5rem; }
</style>
</head>
<body>
  <h1>CASCADE</h1>
  <p class="subtitle">Drag and drop files to add to conversation context</p>

  <div class="drop-zone" id="dropZone">
    <div class="icon">+</div>
    <p>Drop files here or click to browse</p>
  </div>
  <input type="file" id="fileInput" multiple>

  <div class="file-list" id="fileList"></div>
  <div class="context-info" id="contextInfo">
    <h3>Context</h3>
    <p>Loading...</p>
  </div>

<script>
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileList = document.getElementById('fileList');

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  handleFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => handleFiles(fileInput.files));

function handleFiles(files) {
  for (const file of files) {
    uploadFile(file);
  }
}

function addFileItem(name, status, cls) {
  const div = document.createElement('div');
  div.className = 'file-item';
  div.innerHTML = `<span class="name">${name}</span><span class="status ${cls}">${status}</span>`;
  fileList.prepend(div);
  return div;
}

async function uploadFile(file) {
  const item = addFileItem(file.name, 'uploading...', 'pending');
  const formData = new FormData();
  formData.append('file', file);
  try {
    const resp = await fetch('/upload', { method: 'POST', body: formData });
    const data = await resp.json();
    if (data.ok) {
      item.querySelector('.status').textContent = 'added';
      item.querySelector('.status').className = 'status ok';
    } else {
      item.querySelector('.status').textContent = data.error || 'error';
      item.querySelector('.status').className = 'status err';
    }
  } catch (err) {
    item.querySelector('.status').textContent = 'failed';
    item.querySelector('.status').className = 'status err';
  }
  refreshContext();
}

async function refreshContext() {
  try {
    const resp = await fetch('/context');
    const data = await resp.json();
    const info = document.getElementById('contextInfo');
    info.innerHTML = `<h3>Context (${data.source_count} sources, ~${data.token_estimate} tokens)</h3>`;
    for (const s of data.sources) {
      const p = document.createElement('p');
      p.textContent = `[${s.type}] ${s.label} (${s.size} chars)`;
      info.appendChild(p);
    }
  } catch (err) {
    // ignore
  }
}

refreshContext();
</script>
</body>
</html>
"""

UPLOAD_HTML = (
    _UPLOAD_HTML
    .replace("__BG__", PALETTE.bg)
    .replace("__SURFACE__", PALETTE.surface)
    .replace("__EDGE__", PALETTE.edge)
    .replace("__BRIGHT__", PALETTE.bright)
    .replace("__TEXT_DIM__", PALETTE.text_dim)
    .replace("__FAINT__", PALETTE.faint)
    .replace("__ACCENT__", PALETTE.accent)
    .replace("__OK__", PALETTE.ok)
    .replace("__ERR__", PALETTE.err)
)
