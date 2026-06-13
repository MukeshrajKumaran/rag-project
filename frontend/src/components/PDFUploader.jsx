import { useState, useRef } from "react";

const API_BASE = "http://localhost:8000";

export default function PDFUploader({ onUploadSuccess }) {
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

  const uploadFile = async (file) => {
    if (!file || !file.name.endsWith(".pdf")) {
      setError("Only PDF files are supported.");
      return;
    }
    setUploading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }
      const data = await res.json();
      onUploadSuccess(data.filename, data.chunks_stored);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div>
      <div
        className={`dropzone ${dragOver ? "active" : ""}`}
        onClick={() => !uploading && fileInputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); uploadFile(e.dataTransfer.files[0]); }}
      >
        {uploading ? (
          <><div className="spinner" /><span>Processing...</span></>
        ) : (
          <span>Upload PDF</span>
        )}
        <input type="file" accept=".pdf" ref={fileInputRef} style={{ display: "none" }}
          onChange={(e) => uploadFile(e.target.files[0])} />
      </div>
      {error && <div className="upload-error">{error}</div>}

      <style>{`
        .dropzone {
          border: 1px dashed #333;
          border-radius: 6px;
          padding: 16px;
          text-align: center;
          cursor: pointer;
          color: #777;
          font-size: 13px;
          transition: border-color 0.15s, color 0.15s;
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 8px;
          min-height: 56px;
        }
        .dropzone:hover, .dropzone.active { border-color: #555; color: #ccc; }
        .upload-error { color: #e05252; font-size: 12px; margin-top: 6px; }
        .spinner {
          width: 14px; height: 14px;
          border: 2px solid #333;
          border-top-color: #aaa;
          border-radius: 50%;
          animation: spin 0.7s linear infinite;
          flex-shrink: 0;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
