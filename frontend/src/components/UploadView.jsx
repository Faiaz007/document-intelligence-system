import { useState } from 'react';
import { deleteDocument, uploadDocument } from '../api.js';

export default function UploadView({ documents, refreshDocuments }) {
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  async function handleUpload(file) {
    setBusy(true);
    setError('');
    setStatus(`Processing ${file.name} (extract -> clean -> chunk -> embed)...`);
    try {
      const doc = await uploadDocument(file);
      setStatus(`Indexed "${doc.filename}" — ${doc.num_chunks} chunks across ${doc.pages} pages.`);
      await refreshDocuments();
    } catch (e) {
      setError(e.message);
      setStatus('');
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(id) {
    await deleteDocument(id);
    await refreshDocuments();
  }

  return (
    <div className="upload">
      <label className={`dropzone ${busy ? 'busy' : ''}`}>
        <input
          type="file"
          accept=".pdf,.txt"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleUpload(file);
            e.target.value = '';
          }}
        />
        <div>
          <strong>{busy ? 'Processing...' : 'Click to upload a PDF or TXT'}</strong>
          <span>Text is extracted, chunked, embedded and indexed automatically.</span>
        </div>
      </label>

      {status && <p className="ok">{status}</p>}
      {error && <p className="err">{error}</p>}

      <h2>Indexed documents</h2>
      {documents.length === 0 && <p className="muted">No documents uploaded yet.</p>}
      <ul className="doc-list">
        {documents.map((d) => (
          <li key={d.id}>
            <span className="doc-name">{d.filename}</span>
            <span className="doc-meta">
              {d.pages} pages · {d.num_chunks} chunks
            </span>
            <button className="danger" onClick={() => handleDelete(d.id)}>
              Delete
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}