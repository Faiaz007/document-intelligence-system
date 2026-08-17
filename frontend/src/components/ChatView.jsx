import { useEffect, useRef, useState } from 'react';
import { createSession, getMessages, streamAsk } from '../api.js';

const SEARCH_MODES = [
  { value: 'hybrid', label: 'Hybrid (semantic + keyword)' },
  { value: 'semantic', label: 'Semantic' },
  { value: 'keyword', label: 'Keyword (BM25)' },
];

export default function ChatView({ sessionId, setSessionId }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [mode, setMode] = useState('hybrid');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [streamingText, setStreamingText] = useState('');
  const [streamingSources, setStreamingSources] = useState([]);
  const endRef = useRef(null);

  // Load history from the server when a session is restored (page refresh).
  useEffect(() => {
    let cancelled = false;
    async function load() {
      if (!sessionId) return;
      try {
        const msgs = await getMessages(sessionId);
        if (!cancelled) setMessages(msgs);
      } catch (e) {
        console.error(e);
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamingText, streamingSources]);

  function newSession() {
    setSessionId('');
    setMessages([]);
    setStreamingText('');
    setStreamingSources([]);
    setError('');
  }

  async function handleSubmit(e) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;

    setInput('');
    setError('');
    setMessages((m) => [...m, { role: 'user', content: question, sources: [] }]);

    // Auto-create a session on the first message of a new chat.
    let sid = sessionId;
    if (!sid) {
      sid = await createSession();
      setSessionId(sid);
    }

    setBusy(true);
    setStreamingText('');
    setStreamingSources([]);

    let sources = [];
    try {
      const answer = await streamAsk(
        { question, session_id: sid, search_mode: mode, top_k: 4 },
        {
          onSources: (s) => {
            sources = s;
            setStreamingSources(s);
          },
          onToken: (t) => setStreamingText((prev) => prev + t),
          onDone: () => {},
        },
      );
      setMessages((m) => [...m, { role: 'assistant', content: answer, sources }]);
      setStreamingText('');
      setStreamingSources([]);
    } catch (err) {
      setError(err.message);
      setMessages((m) => m.slice(0, -1)); // drop the unanswerable question
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="chat">
      <div className="toolbar">
        <select value={mode} onChange={(e) => setMode(e.target.value)}>
          {SEARCH_MODES.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
        <button onClick={newSession}>New session</button>
        {sessionId && <span className="muted">session {sessionId.slice(0, 6)}</span>}
      </div>

      <div className="thread">
        {messages.length === 0 && (
          <p className="muted">Upload a document first, then ask questions about it.</p>
        )}
        {messages.map((m, i) => (
          <Message key={i} message={m} />
        ))}

        {busy && streamingText === '' && streamingSources.length === 0 && (
          <div className="bubble assistant">
            <span className="typing">Thinking…</span>
          </div>
        )}

        {streamingText !== '' && (
          <div className="bubble assistant">
            {streamingText}
            <Sources sources={streamingSources} />
          </div>
        )}

        <div ref={endRef} />
      </div>

      {error && <p className="err">{error}</p>}

      <form className="composer" onSubmit={handleSubmit}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about your document…"
          disabled={busy}
        />
        <button type="submit" disabled={busy || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}

function Message({ message }) {
  const cls = message.role === 'user' ? 'user' : 'assistant';
  return (
    <div className={`bubble ${cls}`}>
      {message.content}
      {message.sources?.length > 0 && <Sources sources={message.sources} />}
    </div>
  );
}

function Sources({ sources }) {
  if (!sources || sources.length === 0) return null;
  return (
    <div className="sources">
      <details>
        <summary>
          Sources ({sources.length})
        </summary>
        {sources.map((s, i) => (
          <div className="source" key={i}>
            <div className="source-head">
              <span className="pill">{s.source_file}</span>
              <span className="pill">page {s.page}</span>
              <span className="pill">{s.method}</span>
              <span className="score">{s.score.toFixed(3)}</span>
            </div>
            <p className="source-text">{s.text}</p>
          </div>
        ))}
      </details>
    </div>
  );
}