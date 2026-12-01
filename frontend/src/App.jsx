import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  ChevronRight,
  Clock3,
  FileText,
  Files,
  History,
  House,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  MessageSquare,
  Plus,
  Search,
  Send,
  ShieldCheck,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import {
  checkBackend,
  createSession,
  deleteDocument,
  deleteSession,
  getDocumentChunks,
  getDocuments,
  getSession,
  getSessions,
  sendChatMessage,
  uploadDocument,
} from "./api";
import LandingPage from "./LandingPage";
import Logo from "./Logo";
import ThemeToggle from "./ThemeToggle";

const ACTIVE_SESSION_KEY = "cognexa.activeSessionId";
const THEME_KEY = "cognexa.theme";

const NAVIGATION = [
  { name: "Home", icon: House },
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "My Documents", icon: Files },
  { name: "AI Assistant", icon: MessageSquare },
  { name: "Chat History", icon: History },
];

function getPageFromLocation() {
  return new URLSearchParams(window.location.search).get("view") === "workspace"
    ? "Dashboard"
    : "Landing";
}

function formatFileSize(bytes) {
  if (!bytes) return "0 KB";
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(2)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatDate(value) {
  if (!value) return "Unknown";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

function App() {
  const [activePage, setActivePage] = useState(getPageFromLocation);
  const [theme, setTheme] = useState(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light"
  );
  const [documents, setDocuments] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [selectedChunks, setSelectedChunks] = useState([]);
  const [activeSession, setActiveSession] = useState(null);
  const [messages, setMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [search, setSearch] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [chatLoading, setChatLoading] = useState(false);
  const [loadingData, setLoadingData] = useState(true);
  const [health, setHealth] = useState({ status: "checking", services: {} });
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const fileInput = useRef(null);
  const chatEnd = useRef(null);

  const loadData = async () => {
    const [documentResult, sessionResult] = await Promise.allSettled([
      getDocuments(),
      getSessions(),
    ]);
    const errors = [];
    if (documentResult.status === "fulfilled") {
      setDocuments(documentResult.value.documents || []);
    } else {
      errors.push(documentResult.reason.response?.data?.detail || "Could not load documents.");
    }
    if (sessionResult.status === "fulfilled") {
      setSessions(sessionResult.value || []);
    } else {
      errors.push(sessionResult.reason.response?.data?.detail || "Could not load chat sessions.");
    }
    setError(errors.join(" "));
    setLoadingData(false);
    return {
      sessions: sessionResult.status === "fulfilled" ? sessionResult.value || [] : null,
    };
  };

  useEffect(() => {
    checkBackend()
      .then(setHealth)
      .catch(() => setHealth({ status: "unavailable", services: {} }));
    const restoreWorkspace = async () => {
      const workspace = await loadData();
      const savedSessionId = localStorage.getItem(ACTIVE_SESSION_KEY);
      if (!savedSessionId || !workspace.sessions) {
        return;
      }
      if (!workspace.sessions.some((session) => session.id === savedSessionId)) {
        localStorage.removeItem(ACTIVE_SESSION_KEY);
        return;
      }
      try {
        const session = await getSession(savedSessionId);
        setActiveSession(session);
        setMessages(session.messages || []);
      } catch (err) {
        localStorage.removeItem(ACTIVE_SESSION_KEY);
        setError(err.response?.data?.detail || "Could not restore the previous chat.");
      }
    };
    restoreWorkspace();
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
  }, [theme]);

  useEffect(() => {
    const handleHistoryNavigation = () => {
      setActivePage(getPageFromLocation());
      setSidebarOpen(false);
    };
    window.addEventListener("popstate", handleHistoryNavigation);
    return () => window.removeEventListener("popstate", handleHistoryNavigation);
  }, []);

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, chatLoading]);

  const handleUpload = async (file) => {
    if (!file) return;
    setError("");
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Please upload a PDF file.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setError("File size must be less than 15 MB.");
      return;
    }

    setUploading(true);
    setUploadProgress(0);
    try {
      await uploadDocument(file, (event) => {
        if (event.total) setUploadProgress(Math.round((event.loaded * 100) / event.total));
      });
      await loadData();
      setUploadProgress(100);
      setActivePage("My Documents");
    } catch (err) {
      setError(err.response?.data?.detail || "Upload failed. Check the backend and try again.");
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  };

  const handleDeleteDocument = async (documentId) => {
    if (!window.confirm("Delete this document and its indexed content?")) return;
    try {
      await deleteDocument(documentId);
      await loadData();
      setSelectedDocument(null);
    } catch (err) {
      setError(err.response?.data?.detail || "Could not delete the document.");
    }
  };

  const openDocument = async (document) => {
    setSelectedDocument(document);
    setSelectedChunks([]);
    try {
      const result = await getDocumentChunks(document.id);
      setSelectedChunks(result.chunks || []);
    } catch (err) {
      setError(err.response?.data?.detail || "Could not load document chunks.");
    }
  };

  const openSession = async (sessionId) => {
    try {
      const session = await getSession(sessionId);
      setActiveSession(session);
      setMessages(session.messages || []);
      setError("");
    } catch (err) {
      setError(err.response?.data?.detail || "Could not open chat session.");
    }
  };

  const handleCreateSession = async (documentId = null) => {
    try {
      const session = await createSession({
        title: "New Chat",
        documentId,
      });
      setSessions((previous) => [session, ...previous]);
      setActiveSession(session);
      setMessages([]);
      localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
      setActivePage("AI Assistant");
    } catch (err) {
      setError(err.response?.data?.detail || "Could not create chat session.");
    }
  };

  const handleDeleteSession = async (sessionId) => {
    if (!window.confirm("Delete this chat session?")) return;
    try {
      await deleteSession(sessionId);
      setSessions((previous) => previous.filter((session) => session.id !== sessionId));
      if (activeSession?.id === sessionId) {
        setActiveSession(null);
        setMessages([]);
        localStorage.removeItem(ACTIVE_SESSION_KEY);
      }
    } catch (err) {
      setError(err.response?.data?.detail || "Could not delete chat session.");
    }
  };

  const handleSend = async () => {
    const question = chatInput.trim();
    if (!question) return;
    let session = activeSession;
    if (!session) {
      try {
        session = await createSession({ title: "New Chat", documentId: null });
        setSessions((previous) => [session, ...previous]);
        localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
      } catch (err) {
        setError(err.response?.data?.detail || "Could not create chat session.");
        return;
      }
    }

    setActiveSession(session);
    localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
    setChatInput("");
    setChatLoading(true);
    setMessages((previous) => [
      ...previous,
      { role: "user", content: question, created_at: new Date().toISOString() },
    ]);
    try {
      const result = await sendChatMessage(session.id, question);
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: result.answer,
          sources: result.sources,
          citation_validation: result.citation_validation,
          created_at: new Date().toISOString(),
        },
      ]);
      const updatedSession = await getSession(session.id);
      setActiveSession(updatedSession);
      await loadData();
    } catch (err) {
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: err.response?.data?.detail || "The chat request failed.",
          error: true,
          created_at: new Date().toISOString(),
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const filteredDocuments = documents.filter((document) =>
    document.filename.toLowerCase().includes(search.toLowerCase())
  );
  const totalPages = documents.reduce((total, document) => total + (document.page_count || 0), 0);
  const totalChunks = documents.reduce((total, document) => total + (document.chunk_count || 0), 0);
  const storageUsed = documents.reduce((total, document) => total + (document.file_size || 0), 0);
  const navigateTo = (view, page = "Dashboard") => {
    const url = new URL(window.location.href);
    if (view === "workspace") {
      url.searchParams.set("view", "workspace");
    } else {
      url.searchParams.delete("view");
    }
    url.hash = "";
    window.history.pushState({ view }, "", url);
    setActivePage(view === "workspace" ? page : "Landing");
    setSidebarOpen(false);
  };
  const enterWorkspace = () => {
    navigateTo("workspace");
  };
  const toggleTheme = () => {
    const nextTheme = theme === "dark" ? "light" : "dark";
    setTheme(nextTheme);
    try {
      localStorage.setItem(THEME_KEY, nextTheme);
    } catch {
      setError("Theme changed, but this browser could not save the preference.");
    }
  };

  const renderDashboard = () => (
    <>
      <PageHeading
        eyebrow="YOUR PERSONAL KNOWLEDGE SPACE"
        title="Welcome to Cognexa."
        description="Your documents, conversations, and evidence in one workspace."
      />
      {error && <ErrorBanner message={error} />}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-5 mb-8">
        <StatCard title="Total Documents" value={documents.length} icon={Files} color="purple" subtitle="Indexed in your library" />
        <StatCard title="Total Pages" value={totalPages} icon={FileText} color="blue" subtitle="PDF pages extracted" />
        <StatCard title="Indexed Passages" value={totalChunks} icon={Search} color="purple" subtitle="Stored document chunks" />
        <StatCard title="Storage Used" value={formatFileSize(storageUsed)} icon={ShieldCheck} color="green" subtitle="Uploaded PDF files" />
        <StatCard title="Chat Sessions" value={sessions.length} icon={MessageSquare} color="orange" subtitle="Conversation history" />
      </div>
      <div className="mb-6 bg-white border border-gray-100 rounded-2xl p-5 shadow-sm">
        <div className="flex items-center justify-between gap-4 mb-4">
          <div><h2 className="font-semibold">System health</h2><p className="text-sm text-gray-500 mt-1">Current status reported by the backend.</p></div>
          <span className={`text-xs font-semibold px-3 py-1.5 rounded-full ${health.status === "healthy" ? "bg-green-50 text-green-600" : "bg-red-50 text-red-600"}`}>{health.status === "checking" ? "Checking" : health.status}</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {["postgresql", "qdrant", "ollama"].map((service) => (
            <div className="flex items-center justify-between rounded-xl bg-gray-50 px-4 py-3" key={service}>
              <span className="text-sm capitalize">{service === "postgresql" ? "PostgreSQL" : service === "qdrant" ? "Qdrant" : "Ollama"}</span>
              <span className={`text-xs ${health.services?.[service] === "connected" ? "text-green-600" : "text-gray-500"}`}>{health.services?.[service] || (health.status === "checking" ? "checking" : "unavailable")}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="dashboard-feature-grid">
        <section className="ask-evidence-panel">
          <div className="ask-evidence-copy">
            <div className="ask-evidence-brand"><Logo compact /></div>
            <p className="ask-evidence-eyebrow">YOUR DOCUMENT-GROUNDED ASSISTANT</p>
            <h2>Ask with evidence.</h2>
            <p className="ask-evidence-description">Explore your documents with hybrid retrieval, then review the passages behind every answer.</p>
            <div className="ask-evidence-stats">
              <span><strong>{documents.length}</strong> documents</span>
              <span><strong>{totalChunks}</strong> indexed passages</span>
            </div>
            <button type="button" onClick={() => setActivePage("AI Assistant")} className="ask-evidence-button">
              Open AI Assistant <ArrowUpRight size={17} />
            </button>
          </div>
          <div className="knowledge-visual" aria-hidden="true">
            <div className="knowledge-visual-orbit orbit-outer" />
            <div className="knowledge-visual-orbit orbit-inner" />
            <div className="knowledge-document document-one"><FileText size={18} /><span>PDF</span></div>
            <div className="knowledge-document document-two"><FileText size={17} /><span>PDF</span></div>
            <div className="knowledge-search-node"><Search size={20} /></div>
            <div className="knowledge-source-node source-node-one" />
            <div className="knowledge-source-node source-node-two" />
            <div className="knowledge-source-node source-node-three" />
            <div className="knowledge-result-label"><span />{documents.length ? "LIBRARY READY" : "UPLOAD TO BEGIN"}</div>
          </div>
        </section>
        <section className="upload-secondary-panel">
          <SectionHeading title="Upload PDF" description="Add a source to your library." icon={UploadCloud} />
          <DropZone
            compact
            uploading={uploading}
            progress={uploadProgress}
            onBrowse={() => fileInput.current?.click()}
            onDrop={(event) => {
              event.preventDefault();
              handleUpload(event.dataTransfer.files[0]);
            }}
          />
        </section>
      </div>
      <div className="mt-8 bg-white rounded-2xl border border-gray-100 p-6 shadow-sm">
        <SectionHeading title="Recent documents" description="Latest indexed PDFs" action="View all" onAction={() => setActivePage("My Documents")} />
        {loadingData ? <LoadingState /> : documents.length === 0 ? <EmptyState title="No documents yet" description="Upload your first PDF to get started." /> :
          <DocumentList documents={documents.slice(0, 5)} onSelect={openDocument} onDelete={handleDeleteDocument} />}
      </div>
    </>
  );

  const renderDocuments = () => (
    <>
      <PageHeading title="My Documents" description="Manage and explore your knowledge library." action="Upload Document" onAction={() => fileInput.current?.click()} actionDisabled={uploading} />
      {error && <ErrorBanner message={error} />}
      <div className="bg-white border border-gray-100 rounded-2xl p-5 shadow-sm">
        <div className="relative mb-6">
          <Search className="absolute left-4 top-3.5 text-gray-400" size={19} />
          <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search your documents..." className="w-full border border-gray-200 rounded-xl pl-12 pr-4 py-3 outline-none focus:border-purple-400" />
        </div>
        {uploading && <div className="text-purple-600 text-sm mb-4"><div className="flex items-center gap-2"><LoaderCircle size={16} className="animate-spin" /> Processing document... {uploadProgress}%</div><div className="h-1.5 bg-purple-100 rounded mt-2"><div className="h-full bg-purple-600 rounded" style={{ width: `${uploadProgress}%` }} /></div></div>}
        {loadingData ? <LoadingState /> : filteredDocuments.length === 0 ? <EmptyState title="No matching documents" description="Upload a PDF or try another search." /> :
          <DocumentList documents={filteredDocuments} onSelect={openDocument} onDelete={handleDeleteDocument} />}
      </div>
    </>
  );

  const renderAssistant = () => (
    <div className="h-[calc(100vh-128px)] min-h-[580px] grid grid-cols-1 lg:grid-cols-[280px_minmax(0,1fr)] gap-5">
      <aside className="bg-white border border-gray-100 rounded-2xl p-4 shadow-sm overflow-hidden flex flex-col">
        <button onClick={() => handleCreateSession()} className="w-full bg-purple-600 hover:bg-purple-700 text-white px-4 py-3 rounded-xl flex items-center justify-center gap-2 text-sm font-semibold">
          <Plus size={18} /> New chat
        </button>
        <div className="mt-5 flex-1 overflow-y-auto">
          <p className="text-xs text-gray-400 font-semibold px-2 mb-3">RECENT CHATS</p>
          {sessions.map((session) => (
            <div key={session.id} className={`chat-session-row group rounded-xl mb-1 flex items-center ${activeSession?.id === session.id ? "bg-purple-50" : "hover:bg-gray-50"}`}>
              <button onClick={() => openSession(session.id)} className="chat-session-open flex-1 text-left px-3 py-3 min-w-0">
                <p className="text-sm font-medium truncate">{session.title || "New Chat"}</p>
                <p className="text-xs text-gray-400 mt-1">{formatDate(session.updated_at)}</p>
              </button>
              <button onClick={() => handleDeleteSession(session.id)} className="p-2 mr-1 text-gray-300 opacity-0 group-hover:opacity-100 hover:text-red-500" title="Delete chat" aria-label={`Delete ${session.title || "chat"}`}><Trash2 size={15} /></button>
            </div>
          ))}
        </div>
      </aside>
      <section className="bg-white border border-gray-100 rounded-2xl shadow-sm flex flex-col min-h-0">
        {error && <div className="px-5 pt-4"><ErrorBanner message={error} /></div>}
        <div className="px-5 py-4 border-b border-gray-100 flex items-center justify-between">
          <div>
            <h2 className="font-semibold">{activeSession?.title || "New conversation"}</h2>
            <p className="text-xs text-gray-400 mt-1">{activeSession?.document_id ? "Searching selected document" : "Searching all uploaded documents"}</p>
          </div>
          {documents.length > 0 && (
            <select value={activeSession?.document_id || ""} onChange={(event) => handleCreateSession(event.target.value || null)} className="max-w-52 border border-gray-200 rounded-lg px-3 py-2 text-xs outline-none">
              <option value="">All documents</option>
              {documents.map((document) => <option key={document.id} value={document.id}>{document.filename}</option>)}
            </select>
          )}
        </div>
        <div className="flex-1 overflow-y-auto p-5 md:p-7">
          {messages.length === 0 ? (
            <div className="h-full flex items-center justify-center text-center">
              <div className="max-w-md">
                <div className="assistant-empty-logo"><Logo compact /></div>
                <h1 className="text-2xl font-bold">What would you like to know?</h1>
                <p className="text-gray-500 mt-3 text-sm leading-6">Ask a grounded question. Cognexa will cite the document evidence supporting its answer.</p>
                {documents.length === 0 && <button onClick={() => setActivePage("My Documents")} className="mt-5 text-purple-600 text-sm font-semibold">Upload a document first</button>}
              </div>
            </div>
          ) : (
            <div className="space-y-6">
              {messages.map((message, index) => <ChatMessage key={`${message.created_at || index}-${index}`} message={message} />)}
              {chatLoading && <div className="flex items-center gap-2 text-sm text-gray-500"><LoaderCircle size={16} className="animate-spin" /> Retrieving evidence and generating answer...</div>}
              <div ref={chatEnd} />
            </div>
          )}
        </div>
        <div className="p-4 border-t border-gray-100">
          <div className="flex items-end gap-3 border border-gray-200 rounded-2xl p-2 focus-within:border-purple-400">
            <textarea value={chatInput} onChange={(event) => setChatInput(event.target.value)} onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); handleSend(); }
            }} rows={1} placeholder={documents.length ? "Ask about your documents..." : "Upload a document to begin..."} className="flex-1 resize-none px-3 py-2 outline-none max-h-32 text-sm" />
            <button onClick={handleSend} disabled={chatLoading || !chatInput.trim()} className="w-10 h-10 shrink-0 bg-purple-600 hover:bg-purple-700 disabled:opacity-50 text-white rounded-xl flex items-center justify-center"><Send size={17} /></button>
          </div>
        </div>
      </section>
    </div>
  );

  const renderChatHistory = () => (
    <>
      <PageHeading
        title="Chat History"
        description="Reopen or remove your persistent conversations."
        action="New chat"
        onAction={() => handleCreateSession()}
      />
      {error && <ErrorBanner message={error} />}
      <div className="bg-white border border-gray-100 rounded-2xl p-5 shadow-sm">
        {loadingData ? <LoadingState /> : sessions.length === 0 ? (
          <EmptyState title="No conversations yet" description="Create a chat to start asking questions about your documents." />
        ) : (
          <div className="chat-history-list divide-y divide-gray-100">
            {sessions.map((session) => (
              <div key={session.id} className="chat-history-row flex items-center justify-between gap-4 py-4">
                <button
                  type="button"
                  className="min-w-0 flex-1 text-left"
                  onClick={async () => { await openSession(session.id); setActivePage("AI Assistant"); }}
                >
                  <span className="font-semibold text-sm">{session.title || "New Chat"}</span>
                  <span className="mt-1 flex items-center gap-1.5 text-xs text-gray-400"><Clock3 size={13} />{formatDate(session.updated_at)}</span>
                </button>
                <button onClick={() => handleDeleteSession(session.id)} className="p-2 text-gray-400 hover:text-red-500 hover:bg-red-50 rounded-lg" title="Delete chat" aria-label={`Delete ${session.title || "chat"}`}>
                  <Trash2 size={17} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );

  if (activePage === "Landing") {
    return (
      <LandingPage
        documents={documents}
        health={health}
        theme={theme}
        onToggleTheme={toggleTheme}
        onEnterWorkspace={enterWorkspace}
      />
    );
  }

  return (
    <div className="app-shell min-h-screen flex">
      {sidebarOpen && <button type="button" aria-label="Close workspace navigation" onClick={() => setSidebarOpen(false)} className="fixed inset-0 bg-black/30 z-40 lg:hidden" />}
      <aside className={`fixed lg:sticky top-0 left-0 z-50 w-64 h-screen bg-white border-r border-gray-100 flex flex-col transition-transform ${sidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"}`}>
        <div className="p-6 flex items-center justify-between">
          <Logo subtitle onClick={() => navigateTo("landing")} />
          <button className="lg:hidden" aria-label="Close workspace navigation" onClick={() => setSidebarOpen(false)}><X /></button>
        </div>
        <div className="px-4 mt-5">
          <p className="text-xs text-gray-400 font-semibold tracking-widest px-3 mb-4">WORKSPACE</p>
          {NAVIGATION.map((item) => {
            const Icon = item.icon;
            return <button key={item.name} aria-current={activePage === item.name ? "page" : undefined} onClick={() => item.name === "Home" ? navigateTo("landing") : (setActivePage(item.name), setSidebarOpen(false))} className={`workspace-nav-item w-full flex items-center gap-3 px-4 py-3 rounded-xl mb-2 text-sm font-medium transition ${activePage === item.name ? "bg-purple-50 text-purple-700" : "text-gray-500 hover:bg-gray-50"}`}><Icon size={19} />{item.name}</button>;
          })}
        </div>
        <div className="mt-auto p-5"><div className="bg-purple-50 rounded-2xl p-4"><Logo compact className="sidebar-card-logo" /><h3 className="font-semibold text-sm mt-3">Keep learning.</h3><p className="text-xs text-gray-500 mt-2 leading-5">Your knowledge base is ready to explore.</p></div></div>
      </aside>
      <main className="flex-1 min-w-0">
        <header className="h-20 bg-white border-b border-gray-100 flex items-center justify-between px-5 md:px-8 sticky top-0 z-30">
          <div className="flex items-center gap-4"><button className="lg:hidden" aria-label="Open workspace navigation" aria-expanded={sidebarOpen} onClick={() => setSidebarOpen(true)}><Menu /></button><div><p className="text-sm font-semibold">{activePage}</p><p className="text-xs text-gray-400">Cognexa AI Workspace</p></div></div>
          <div className="flex items-center gap-3"><div className="hidden sm:flex items-center gap-2 text-xs text-gray-500"><span className={`w-2 h-2 rounded-full ${health.status === "healthy" ? "bg-green-500" : "bg-red-400"}`} />{health.status === "checking" ? "Checking services" : health.status === "healthy" ? "Services connected" : "Service unavailable"}</div><ThemeToggle compact theme={theme} onToggle={toggleTheme} /><Logo className="workspace-header-logo" /></div>
        </header>
        <div className="p-5 md:p-8 max-w-[1500px] mx-auto">
          {activePage === "Dashboard" && renderDashboard()}
          {activePage === "My Documents" && renderDocuments()}
          {activePage === "AI Assistant" && renderAssistant()}
          {activePage === "Chat History" && renderChatHistory()}
        </div>
      </main>
      {selectedDocument && <DocumentModal document={selectedDocument} chunks={selectedChunks} onClose={() => setSelectedDocument(null)} />}
      <input ref={fileInput} type="file" accept=".pdf,application/pdf" className="hidden" onChange={(event) => handleUpload(event.target.files[0])} />
    </div>
  );
}

function PageHeading({ eyebrow, title, description, action, onAction, actionDisabled }) {
  return <div className="mb-8 flex flex-col sm:flex-row sm:items-end justify-between gap-4"><div>{eyebrow && <div className="flex items-center gap-2 text-sm text-purple-600 mb-3"><ShieldCheck size={16} />{eyebrow}</div>}<h1 className="text-3xl font-bold text-gray-900">{title}</h1><p className="text-gray-500 mt-2">{description}</p></div>{action && <button onClick={onAction} disabled={actionDisabled} className="bg-purple-600 text-white rounded-xl px-5 py-3 flex items-center justify-center gap-2 disabled:opacity-60"><Plus size={18} />{action}</button>}</div>;
}

function SectionHeading({ title, description, icon: Icon, action, onAction }) {
  return <div className="section-heading flex justify-between items-center mb-6"><div><h2 className="font-bold text-lg">{title}</h2><p className="text-gray-400 text-sm mt-1">{description}</p></div>{action ? <button onClick={onAction} className="text-purple-600 text-sm font-semibold flex items-center gap-1">{action}<ChevronRight size={16} /></button> : Icon ? <div className="bg-purple-50 p-3 rounded-xl"><Icon className="text-purple-600" /></div> : null}</div>;
}

function StatCard({ title, value, icon: Icon, color, subtitle }) {
  const colors = { purple: "bg-purple-100 text-purple-600", blue: "bg-blue-100 text-blue-600", green: "bg-green-100 text-green-600", orange: "bg-orange-100 text-orange-600" };
  return <div className="bg-white p-5 rounded-2xl border border-gray-100 shadow-sm"><div className={`p-3 rounded-xl w-fit ${colors[color]}`}><Icon size={21} /></div><h3 className="text-2xl font-bold mt-5">{value}</h3><p className="font-medium text-sm mt-1">{title}</p><p className="text-xs text-gray-400 mt-2">{subtitle}</p></div>;
}

function DropZone({ uploading, progress, onBrowse, onDrop, compact = false }) {
  return <div onDragOver={(event) => event.preventDefault()} onDrop={onDrop} className={`document-dropzone ${compact ? "document-dropzone-compact" : ""}`}>
    <div className="dropzone-icon"><UploadCloud size={compact ? 22 : 26} className="text-purple-600" /></div>
    <h3 className="font-semibold text-gray-800">Drag and drop your PDF here</h3>
    <p className="text-gray-400 text-sm mt-2">PDF format · Maximum 15 MB</p>
    <button onClick={onBrowse} disabled={uploading} className="mt-5 bg-purple-600 hover:bg-purple-700 text-white px-6 py-3 rounded-xl font-medium text-sm disabled:opacity-60">{uploading ? `Processing ${progress}%` : "Browse Files"}</button>
  </div>;
}

function EmptyState({ title, description }) {
  return <div className="text-center py-12"><div className="empty-state-mark"><Logo compact /></div><h3 className="font-semibold text-gray-700">{title}</h3><p className="text-sm text-gray-400 mt-2">{description}</p></div>;
}

function LoadingState() {
  return <div className="loading-state" role="status" aria-label="Loading Cognexa workspace"><Logo compact /><LoaderCircle className="animate-spin text-purple-600" /></div>;
}

function ErrorBanner({ message }) {
  return <div className="mb-4 flex items-start gap-2 text-red-700 text-sm bg-red-50 border border-red-100 p-3 rounded-lg"><AlertCircle size={17} className="shrink-0 mt-0.5" />{message}</div>;
}

function DocumentList({ documents, onSelect, onDelete }) {
  return <div className="document-list divide-y divide-gray-100">{documents.map((document) => <div key={document.id} className="document-row py-4 flex items-center justify-between gap-3"><button onClick={() => onSelect(document)} className="flex items-center gap-4 min-w-0 text-left"><div className="bg-red-50 p-3 rounded-xl"><FileText className="text-red-500" size={22} /></div><div className="min-w-0"><h3 className="font-semibold text-sm truncate">{document.filename}</h3><p className="text-xs text-gray-400 mt-1">{document.page_count} pages · {formatFileSize(document.file_size)} · {formatDate(document.uploaded_at)}</p></div></button><div className="flex items-center gap-3 shrink-0"><span className={`hidden sm:flex text-xs items-center gap-1 ${document.status === "processed" ? "text-green-600" : "text-amber-600"}`}><CheckCircle2 size={14} />{document.status || "processed"}</span><button onClick={() => onDelete(document.id)} className="p-2 text-gray-400 hover:text-red-500 hover:bg-red-50 rounded-lg" title="Delete document" aria-label={`Delete ${document.filename}`}><Trash2 size={17} /></button></div></div>)}</div>;
}

function ChatMessage({ message }) {
  const isUser = message.role === "user";
  const sources = message.sources || [];
  return <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}><div className={`max-w-[88%] ${isUser ? "bg-purple-600 text-white rounded-2xl rounded-tr-md px-4 py-3" : "text-gray-800"}`}><p className="whitespace-pre-wrap text-sm leading-7">{message.content}</p>{message.error && <div className="text-red-600 text-sm mt-1">Request failed</div>}{!isUser && sources.length > 0 && <div className="mt-5 grid gap-3">{sources.map((source) => {
    const citedAndVerified = message.citation_validation?.valid_citation_ids?.includes(source.source_id);
    return <div key={source.source_id} className="border border-gray-200 rounded-xl p-4 bg-gray-50/70"><div className="flex items-center justify-between gap-3"><span className="text-xs font-bold text-purple-700">{source.source_id}</span><span className={`text-xs flex items-center gap-1 ${citedAndVerified ? "text-green-600" : "text-gray-500"}`}><ShieldCheck size={13} />{citedAndVerified ? "Citation verified" : "Retrieved evidence"}</span></div><p className="text-sm font-semibold mt-2">{source.filename}</p><p className="text-xs text-gray-400 mt-1">Page {source.page || "unknown"} · Chunk {source.chunk_index}</p><p className="text-xs text-gray-600 mt-3 leading-5">{source.content}</p></div>;
  })}</div>}{!isUser && message.citation_validation?.is_valid === false && <div className="mt-3 text-xs text-amber-700 bg-amber-50 p-3 rounded-lg">Some citation details could not be verified. Review the evidence above before relying on the answer.</div>}</div></div>;
}

function DocumentModal({ document, chunks, onClose }) {
  return <div className="fixed inset-0 bg-black/50 z-[60] flex items-center justify-center p-4"><div className="bg-white rounded-2xl w-full max-w-3xl max-h-[85vh] flex flex-col"><div className="p-5 border-b flex items-center justify-between"><div><h2 className="font-bold">{document.filename}</h2><p className="text-xs text-gray-400 mt-1">{document.page_count} pages · {formatFileSize(document.file_size)}</p></div><button onClick={onClose} className="p-2 hover:bg-gray-100 rounded-lg"><X /></button></div><div className="p-6 overflow-y-auto">{chunks.length === 0 ? <LoadingState /> : <div className="space-y-4">{chunks.map((chunk) => <div key={chunk.id} className="border border-gray-100 rounded-xl p-4"><p className="text-xs text-purple-600 font-semibold mb-2">Page {chunk.page_number} · Chunk {chunk.chunk_index}</p><p className="text-sm leading-7 text-gray-700 whitespace-pre-wrap">{chunk.content}</p></div>)}</div>}</div></div></div>;
}

export default App;
