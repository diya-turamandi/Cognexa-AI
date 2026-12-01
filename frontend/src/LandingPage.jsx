import { useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
  Check,
  FileSearch,
  FileText,
  Layers3,
  Menu,
  MessagesSquare,
  Search,
  ShieldCheck,
  X,
} from "lucide-react";
import Logo from "./Logo";
import ThemeToggle from "./ThemeToggle";

const FEATURES = [
  {
    icon: FileSearch,
    title: "Document intelligence",
    description: "Turn dense PDFs into searchable, page-aware passages while keeping the original source close.",
  },
  {
    icon: Search,
    title: "Hybrid retrieval",
    description: "Bring semantic vectors and BM25 keyword search together to find relevant material.",
  },
  {
    icon: BadgeCheck,
    title: "Answers with evidence",
    description: "Review source IDs, document names, page numbers, and citation checks beside every answer.",
  },
  {
    icon: Layers3,
    title: "Intelligent reranking",
    description: "A cross-encoder reranks retrieved candidates so stronger evidence reaches the context.",
  },
  {
    icon: MessagesSquare,
    title: "Context-aware conversations",
    description: "Keep document-scoped sessions and persistent chat history in your workspace.",
  },
];

const WORKFLOW = [
  ["01", "Upload documents", "Add PDF files to your private knowledge library."],
  ["02", "Extract and index", "Text is chunked, embedded, stored, and made searchable."],
  ["03", "Retrieve evidence", "Hybrid search and reranking select relevant passages."],
  ["04", "Ask and verify", "Get a concise response with source citations to inspect."],
];

const TECHNOLOGIES = [
  "React",
  "FastAPI",
  "Python",
  "PostgreSQL",
  "Qdrant",
  "Sentence Transformers",
  "BM25",
  "Cross-Encoder",
  "Ollama",
  "RAGAS",
];
function LandingPage({ documents, health, theme, onToggleTheme, onEnterWorkspace }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const serviceOnline = health.status === "healthy";

  useEffect(() => {
    const page = document.querySelector(".landing-page");
    const elements = page?.querySelectorAll(".landing-reveal");
    if (!elements?.length) return undefined;

    if (
      window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
      !("IntersectionObserver" in window)
    ) {
      elements.forEach((element) => element.classList.add("is-visible"));
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -36px 0px" }
    );

    elements.forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  const goToFeatures = (event) => {
    event.preventDefault();
    setMenuOpen(false);
    document.getElementById("features")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="landing-page">
      <div className="landing-atmosphere" aria-hidden="true">
        <span className="ambient-orb ambient-orb-violet" />
        <span className="ambient-orb ambient-orb-indigo" />
        <span className="ambient-orb ambient-orb-cyan" />
        <svg className="knowledge-network" viewBox="0 0 900 600" fill="none">
          <path className="network-link" d="M92 186 248 118 380 205 532 120 718 202 818 126M102 405l168-88 156 112 139-95 166 81 93-106M248 118l22 199m110-112 46 224m106-309 33 202m153-122-27 203" />
          <path className="network-link network-link-dashed" d="m92 186 10 219m626-203 100 104M380 205l46 224m139-319 172 92" />
          <circle className="network-node" cx="92" cy="186" r="5" />
          <circle className="network-node network-node-delay-1" cx="248" cy="118" r="6" />
          <circle className="network-node network-node-delay-2" cx="380" cy="205" r="5" />
          <circle className="network-node network-node-delay-3" cx="532" cy="120" r="7" />
          <circle className="network-node network-node-delay-1" cx="718" cy="202" r="5" />
          <circle className="network-node network-node-delay-2" cx="818" cy="126" r="4" />
          <circle className="network-node network-node-delay-3" cx="102" cy="405" r="4" />
          <circle className="network-node network-node-delay-1" cx="270" cy="317" r="7" />
          <circle className="network-node network-node-delay-2" cx="426" cy="429" r="5" />
          <circle className="network-node network-node-delay-3" cx="565" cy="334" r="6" />
          <circle className="network-node network-node-delay-1" cx="731" cy="415" r="5" />
          <circle className="network-node network-node-delay-2" cx="824" cy="309" r="6" />
        </svg>
        <span className="ambient-particle particle-one" />
        <span className="ambient-particle particle-two" />
        <span className="ambient-particle particle-three" />
        <span className="ambient-particle particle-four" />
        <span className="ambient-particle particle-five" />
        <span className="ambient-particle particle-six" />
      </div>
      <header className="landing-nav-wrap">
        <nav className="landing-nav" aria-label="Main navigation">
          <Logo href="#top" subtitle />
          <div className={`landing-links ${menuOpen ? "landing-links-open" : ""}`}>
            <a href="#features" onClick={goToFeatures}>Features</a>
            <a href="#workflow" onClick={() => setMenuOpen(false)}>How it works</a>
            <a href="#technology" onClick={() => setMenuOpen(false)}>Technology</a>
            <div className="landing-mobile-actions">
              <ThemeToggle theme={theme} onToggle={onToggleTheme} />
              <button className="button button-primary" onClick={() => { setMenuOpen(false); onEnterWorkspace(); }}>
                Open workspace <ArrowUpRight size={16} />
              </button>
            </div>
          </div>
          <div className="landing-nav-actions">
            <ThemeToggle compact theme={theme} onToggle={onToggleTheme} />
            <button className="button button-primary landing-open-button" onClick={onEnterWorkspace}>
              Open Workspace <ArrowUpRight size={16} />
            </button>
          </div>
          <button
            type="button"
            className="landing-menu-button"
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? <X size={21} /> : <Menu size={21} />}
          </button>
        </nav>
      </header>

      <main id="top">
        <section className="landing-hero">
          <div className="landing-hero-copy">
            <div className="eyebrow landing-hero-eyebrow"><span className={`status-dot ${serviceOnline ? "status-online" : ""}`} /> YOUR PRIVATE KNOWLEDGE WORKSPACE</div>
            <h1>Transform personal documents into <span className="hero-gradient">searchable knowledge.</span></h1>
            <p className="landing-lede landing-hero-lede">
              Transform documents into searchable knowledge. Ask questions, discover relevant information, and get AI-generated answers backed by source citations.
            </p>
            <div className="landing-cta-row landing-hero-cta">
              <button className="button button-primary button-large" onClick={onEnterWorkspace}>
                Get Started <ArrowRight size={18} />
              </button>
              <a className="button button-secondary button-large" href="#features" onClick={goToFeatures}>
                Explore Features <ArrowDown size={17} />
              </a>
            </div>
            <div className="landing-proof landing-hero-proof">
              <span><Check size={15} /> Local Ollama models</span>
              <span><Check size={15} /> Evidence-linked answers</span>
              <span><Check size={15} /> Your own document index</span>
            </div>
          </div>

          <div className="landing-preview-shell" aria-label="Live workspace preview">
            <div className="preview-glow" />
            <div className="workspace-preview">
              <div className="preview-topbar">
                <div className="preview-window-dots"><i /><i /><i /></div>
                <span>COGNEXA WORKSPACE</span>
                <span className={`preview-live ${serviceOnline ? "preview-live-online" : ""}`}><span />{health.status === "checking" ? "Checking" : serviceOnline ? "Connected" : "Unavailable"}</span>
              </div>
              <div className="preview-body">
                <aside className="preview-library">
                  <div className="preview-library-head"><span>Library</span><span>{documents.length}</span></div>
                  {documents.length ? documents.slice(0, 3).map((doc) => (
                    <div className="preview-document" key={doc.id}>
                      <FileText size={15} />
                      <span title={doc.filename}>{doc.filename}</span>
                    </div>
                  )) : <p className="preview-empty">Your PDFs will appear here after upload.</p>}
                  {documents.length > 3 && <p className="preview-more">+ {documents.length - 3} more documents</p>}
                </aside>
                <div className="preview-assistant">
                  <div className="preview-assistant-icon"><Logo compact /></div>
                  <span className="preview-kicker">DOCUMENT-GROUNDED ASSISTANT</span>
                  <h2>Start with your sources.</h2>
                  <p>Ask a question to retrieve passages from your documents and build a cited answer.</p>
                  <button onClick={onEnterWorkspace}>Open your workspace <ArrowRight size={15} /></button>
                  <div className="preview-source-note"><ShieldCheck size={14} /> Citations link back to retrieved evidence</div>
                </div>
              </div>
              <div className="preview-foot"><span><span className="preview-foot-dot" /> {health.services?.postgresql === "connected" ? "PostgreSQL ready" : "Database status pending"}</span><span>Private by design</span></div>
            </div>
            <div className="preview-floating-note"><span className="floating-icon"><ShieldCheck size={16} /></span><span><b>Grounded responses</b><small>Evidence alongside answers</small></span></div>
          </div>
        </section>

        <section className="landing-metrics landing-reveal" aria-label="Live workspace data">
          <div><strong>{documents.length}</strong><span>documents in your workspace</span></div>
          <div><strong>{documents.reduce((sum, doc) => sum + (doc.chunk_count || 0), 0)}</strong><span>indexed passages</span></div>
          <div><strong>{health.status === "healthy" ? "Ready" : health.status === "checking" ? "Checking" : "Offline"}</strong><span>connected services</span></div>
          <div className="metric-note">Live values from your local Cognexa backend</div>
        </section>

        <section className="landing-section" id="features">
          <div className="section-intro landing-reveal">
            <span className="section-eyebrow">BUILT FOR DOCUMENT WORK</span>
            <h2>Find the signal in your files.</h2>
            <p>From upload to answer, Cognexa keeps the retrieval path visible and the evidence close at hand.</p>
          </div>
          <div className="feature-grid">
            {FEATURES.map(({ icon: Icon, title, description }, index) => (
              <article className="feature-card landing-reveal" key={title} style={{ "--reveal-delay": `${index * 80}ms` }}>
                <span className="feature-index">0{index + 1}</span>
                <span className="feature-icon"><Icon size={21} /></span>
                <h3>{title}</h3>
                <p>{description}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="workflow-section landing-reveal" id="workflow">
          <div className="section-intro section-intro-centered">
            <span className="section-eyebrow">HOW IT WORKS</span>
            <h2>A clear path from PDF to insight.</h2>
            <p>Every answer starts with retrieved document evidence.</p>
          </div>
          <div className="workflow-grid">
            {WORKFLOW.map(([number, title, description]) => (
              <article className="workflow-step landing-reveal" key={number} style={{ "--reveal-delay": `${Number(number) * 55}ms` }}>
                <span className="workflow-number">{number}</span>
                <span className="workflow-line" />
                <h3>{title}</h3>
                <p>{description}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="technology-section landing-reveal" id="technology">
          <div className="technology-copy">
            <span className="section-eyebrow">UNDER THE HOOD</span>
            <h2>Local models. Serious retrieval.</h2>
            <p>Built on the project’s existing retrieval, reranking, storage, and evaluation stack.</p>
          </div>
          <div className="technology-list">
            {TECHNOLOGIES.map((technology) => <span key={technology}>{technology}</span>)}
          </div>
        </section>

        <section className="closing-cta landing-reveal">
          <div><span className="section-eyebrow">YOUR KNOWLEDGE, CONNECTED</span><h2>Ready to explore your documents?</h2></div>
          <button className="button button-primary button-large" onClick={onEnterWorkspace}>Open Cognexa <ArrowRight size={18} /></button>
        </section>
      </main>

      <footer className="landing-footer">
        <Logo href="#top" subtitle />
        <p>Private document intelligence, built for your work.</p>
        <div><a href="#features" onClick={goToFeatures}>Features</a><a href="#workflow">How it works</a><a href="https://github.com/diya-turamandi/Cognexa-AI" target="_blank" rel="noreferrer">GitHub <ArrowUpRight size={13} /></a></div>
        <small>© 2026 From Diya · Cognexa AI</small>
      </footer>
    </div>
  );
}

export default LandingPage;
