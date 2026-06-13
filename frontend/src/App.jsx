import { useState } from "react";
import PDFUploader from "./components/PDFUploader";
import ChatWindow from "./components/ChatWindow";

export default function App() {
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [isReady, setIsReady] = useState(false);

  const handleUploadSuccess = (filename, chunks) => {
    setUploadedFiles((prev) => [...prev, { filename, chunks }]);
    setIsReady(true);
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-title">RAG Chat</div>

        <PDFUploader onUploadSuccess={handleUploadSuccess} />

        {uploadedFiles.length > 0 && (
          <div className="file-list">
            <div className="section-label">Indexed documents</div>
            {uploadedFiles.map((f, i) => (
              <div key={i} className="file-item">
                <div className="file-name">{f.filename}</div>
                <div className="file-meta">{f.chunks} chunks</div>
              </div>
            ))}
          </div>
        )}
      </aside>

      <main className="main">
        <ChatWindow isReady={isReady} />
      </main>

      <style>{`
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: system-ui, -apple-system, sans-serif; background: #111; color: #e2e2e2; font-size: 14px; }

        .app { display: grid; grid-template-columns: 260px 1fr; height: 100vh; }

        .sidebar {
          background: #161616;
          border-right: 1px solid #222;
          padding: 20px 16px;
          display: flex;
          flex-direction: column;
          gap: 20px;
          overflow-y: auto;
        }

        .sidebar-title { font-size: 15px; font-weight: 600; color: #fff; }

        .section-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #555; margin-bottom: 8px; }

        .file-list { display: flex; flex-direction: column; gap: 4px; }

        .file-item { padding: 8px 10px; background: #1c1c1c; border-radius: 6px; }
        .file-name { color: #ccc; font-size: 13px; word-break: break-all; }
        .file-meta { color: #555; font-size: 11px; margin-top: 2px; }

        .main { display: flex; flex-direction: column; overflow: hidden; }
      `}</style>
    </div>
  );
}
