const API = import.meta.env.VITE_API_URL || '';

async function jsonOrThrow(res) {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function listDocuments() {
  const res = await fetch(`${API}/api/documents`);
  return jsonOrThrow(res);
}

export async function uploadDocument(file) {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API}/api/documents`, { method: 'POST', body: form });
  return jsonOrThrow(res);
}

export async function deleteDocument(id) {
  const res = await fetch(`${API}/api/documents/${id}`, { method: 'DELETE' });
  return jsonOrThrow(res);
}

export async function createSession() {
  const res = await fetch(`${API}/api/sessions`, { method: 'POST' });
  const data = await jsonOrThrow(res);
  return data.session_id;
}

export async function getMessages(sessionId) {
  const res = await fetch(`${API}/api/sessions/${sessionId}/messages`);
  if (res.status === 404) return [];
  return jsonOrThrow(res);
}

export async function askQuestion(payload) {
  const res = await fetch(`${API}/api/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return jsonOrThrow(res);
}

/**
 * POST a question and stream the SSE reply.
 * Calls onSources(list), onToken(text), onDone({latency_ms}).
 * Returns the fully assembled answer.
 */
export async function streamAsk(payload, { onSources, onToken, onDone }) {
  const res = await fetch(`${API}/api/query/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) throw new Error(await res.text());

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let answer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split('\n\n');
    buffer = events.pop(); // keep the possibly-incomplete last event

    for (const raw of events) {
      let event = 'message';
      let data = '';
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      if (!data) continue;
      const obj = JSON.parse(data);
      if (event === 'sources') onSources(obj);
      else if (event === 'token') {
        answer += obj.text;
        onToken(obj.text);
      } else if (event === 'done') onDone(obj);
    }
  }
  return answer;
}