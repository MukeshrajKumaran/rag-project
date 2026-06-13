import { useState, useRef, useEffect } from "react";

const API_BASE = "http://localhost:8000";

export default function ChatWindow({ isReady }) {
  const [messages, setMessages] = useState([
    { role: "assistant", text: "Upload a PDF and ask anything about it.", sources: [] }
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [expandedSources, setExpandedSources] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async () => {
    const question = input.trim();
    if (!question || loading || !isReady) return;

    const newMessages = [...messages, { role: "user", text: question }];
    setMessages(newMessages);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          // Send full conversation history so backend has context for follow-ups.
          // We exclude the very first assistant greeting (index 0).
          history: newMessages.slice(1).map(m => ({ role: m.role, text: m.text }))
        }),
      });

      if (!res.ok) throw new Error("Query failed");
      const data = await res.json();

      setMessages(prev => [...prev, { role: "assistant", text: data.answer, sources: data.sources }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: "assistant", text: `Error: ${err.message}`, sources: [] }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat">
      <div className="messages">
        {messages.map((msg, i) => (
          <div key={i} className={`message ${msg.role}`}>
            <div className="bubble">{msg.text}</div>

            {msg.sources?.length > 0 && (
              <div className="sources">
                <button className="sources-btn" onClick={() => setExpandedSources(expandedSources === i ? null : i)}>
                  {expandedSources === i ? "Hide" : "Show"} {msg.sources.length} sources
                </button>
                {expandedSources === i && (
                  <div className="sources-list">
                    {msg.sources.map((src, j) => (
                      <div key={j} className="source">
                        <div className="source-meta">
                          {src.source} · Page {src.page} · {Math.round(src.relevance_score * 100)}% match
                        </div>
                        <div className="source-text">{src.text}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="message assistant">
            <div className="bubble loading">
              <span /><span /><span />
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="input-area">
        {!isReady && <div className="hint">Upload a PDF to start</div>}
        <div className="input-row">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); } }}
            placeholder={isReady ? "Ask a question..." : "Upload a PDF first"}
            disabled={!isReady || loading}
            rows={1}
          />
          <button onClick={sendMessage} disabled={!isReady || loading || !input.trim()}>Send</button>
        </div>
      </div>

      <style>{`
        .chat { display: flex; flex-direction: column; height: 100%; overflow: hidden; }

        .messages { flex: 1; overflow-y: auto; padding: 24px 20px; display: flex; flex-direction: column; gap: 16px; }

        .message { display: flex; flex-direction: column; max-width: 75%; }
        .message.user { align-self: flex-end; align-items: flex-end; }
        .message.assistant { align-self: flex-start; align-items: flex-start; }

        .bubble {
          padding: 10px 14px;
          border-radius: 10px;
          font-size: 14px;
          line-height: 1.6;
          white-space: pre-wrap;
        }
        .message.user .bubble { background: #2a2a2a; color: #e2e2e2; }
        .message.assistant .bubble { background: #1c1c1c; color: #d4d4d4; }

        .loading { display: flex; gap: 5px; align-items: center; }
        .loading span {
          width: 6px; height: 6px; background: #555; border-radius: 50%;
          animation: bounce 1s infinite;
        }
        .loading span:nth-child(2) { animation-delay: 0.15s; }
        .loading span:nth-child(3) { animation-delay: 0.3s; }
        @keyframes bounce { 0%,80%,100% { transform: translateY(0); } 40% { transform: translateY(-5px); } }

        .sources { margin-top: 6px; }
        .sources-btn {
          background: none; border: 1px solid #2a2a2a; color: #666;
          padding: 3px 8px; border-radius: 4px; cursor: pointer; font-size: 12px;
        }
        .sources-btn:hover { color: #999; border-color: #444; }

        .sources-list { margin-top: 8px; display: flex; flex-direction: column; gap: 8px; }
        .source { background: #181818; border: 1px solid #222; border-radius: 6px; padding: 10px; }
        .source-meta { font-size: 11px; color: #555; margin-bottom: 6px; }
        .source-text { font-size: 12px; color: #888; line-height: 1.5; }

        .input-area { padding: 14px 20px; border-top: 1px solid #1e1e1e; background: #111; }
        .hint { font-size: 12px; color: #444; margin-bottom: 8px; }
        .input-row { display: flex; gap: 8px; align-items: flex-end; }

        textarea {
          flex: 1; background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 8px;
          padding: 10px 12px; color: #e2e2e2; font-size: 14px; resize: none;
          font-family: inherit; line-height: 1.5; max-height: 120px;
        }
        textarea:focus { outline: none; border-color: #444; }
        textarea:disabled { opacity: 0.4; }

        button {
          background: #222; color: #ccc; border: 1px solid #333;
          border-radius: 8px; padding: 10px 16px; cursor: pointer;
          font-size: 13px; transition: background 0.15s;
          white-space: nowrap;
        }
        button:hover:not(:disabled) { background: #2a2a2a; color: #fff; }
        button:disabled { opacity: 0.3; cursor: not-allowed; }
      `}</style>
    </div>
  );
}
