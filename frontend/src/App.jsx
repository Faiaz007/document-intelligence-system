import { useCallback, useEffect, useState } from 'react';
import './App.css';
import ChatView from './components/ChatView.jsx';
import UploadView from './components/UploadView.jsx';
import { listDocuments } from './api.js';

const SESSION_KEY = 'docintel_session';

export default function App() {
  const [view, setView] = useState('chat');
  const [documents, setDocuments] = useState([]);
  const [sessionId, setSessionId] = useState(() => localStorage.getItem(SESSION_KEY) || '');

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
  }, [refreshDocuments]);

  useEffect(() => {
    if (sessionId) localStorage.setItem(SESSION_KEY, sessionId);
    else localStorage.removeItem(SESSION_KEY);
  }, [sessionId]);

  return (
    <div className="app">
      <header>
        <div className="brand">
          <h1>Document Intelligence</h1>
          <p>Upload a document, then ask questions with cited sources.</p>
        </div>
        <nav>
          <button className={view === 'chat' ? 'active' : ''} onClick={() => setView('chat')}>
            Ask
          </button>
          <button className={view === 'upload' ? 'active' : ''} onClick={() => setView('upload')}>
            Documents
          </button>
        </nav>
      </header>
      <main>
        {view === 'chat' ? (
          <ChatView sessionId={sessionId} setSessionId={setSessionId} />
        ) : (
          <UploadView documents={documents} refreshDocuments={refreshDocuments} />
        )}
      </main>
    </div>
  );
}