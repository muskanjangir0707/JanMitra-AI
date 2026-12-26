import { useState } from "react";
import axios from "axios";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const languages = [
  { code: "auto", name: "Auto Detect", native: "Auto Detect" },
  { code: "en", name: "English", native: "English" },
  { code: "hi", name: "Hindi", native: "हिंदी" },
  { code: "ta", name: "Tamil", native: "தமிழ்" },
  { code: "te", name: "Telugu", native: "తెలుగు" },
  { code: "kn", name: "Kannada", native: "ಕನ್ನಡ" },
];

const schemes = [
  {
    id: "pm-kisan",
    title: "PM-KISAN",
    subtitle: "Farmer Income Support",
    icon: "🌾",
  },
  {
    id: "pm-jay",
    title: "PM-JAY",
    subtitle: "Health Insurance",
    icon: "🏥",
  },
  {
    id: "pm-ujjwala",
    title: "PM Ujjwala Yojana",
    subtitle: "LPG Connections",
    icon: "🔥",
  },
  {
    id: "pmay-g",
    title: "PMAY-G",
    subtitle: "Rural Housing",
    icon: "🏠",
  },
];

function App() {
  const [messages, setMessages] = useState([
    {
      type: "bot",
      text: "Namaste! 🙏 I am JanMitra AI. I can help you understand government welfare schemes.",
      time: getTime(),
    },
    {
      type: "bot",
      text: "Ask me about PM-KISAN, PM-JAY, PM Ujjwala Yojana or PMAY-G.",
      time: getTime(),
    },
  ]);

  const [input, setInput] = useState("");
  const [language, setLanguage] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [sources, setSources] = useState([]);
  const [activeScheme, setActiveScheme] = useState(null);

  function getTime() {
    return new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  const sendMessage = async (question = input) => {
    const trimmedQuestion = question.trim();

    if (!trimmedQuestion || loading) {
      return;
    }

    setMessages((prev) => [
      ...prev,
      {
        type: "user",
        text: trimmedQuestion,
        time: getTime(),
      },
    ]);

    setInput("");
    setLoading(true);
    setSources([]);

    try {
      const response = await axios.get(`${API_URL}/test`, {
        params: {
          query: trimmedQuestion,
          language: language,
        },
      });

      const data = response.data;

      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          text:
            data.response ||
            "Sorry, I could not find a suitable answer.",
          time: getTime(),
          language: data.language,
        },
      ]);

      if (data.sources) {
        setSources(data.sources);
      }
    } catch (error) {
      console.error("Backend connection error:", error);

      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          text:
            "Sorry, I couldn't connect to JanMitra AI right now. Please make sure the FastAPI backend is running.",
          time: getTime(),
          error: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    sendMessage();
  };

  const handleSchemeClick = (scheme) => {
    setActiveScheme(scheme.id);
    sendMessage(`What is ${scheme.title}?`);
  };

  const handleLanguageChange = (event) => {
    setLanguage(event.target.value);
  };

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-logo">🇮🇳</div>

          <div>
            <h1>JanMitra AI</h1>
            <p>Citizen Assistance</p>
          </div>
        </div>

        <div className="sidebar-menu">

          <button className="menu-item active">
            <span>💬</span>
            <span>Chat Assistant</span>
          </button>

          <button className="menu-item">
            <span>📋</span>
            <span>Government Schemes</span>
          </button>

          <button className="menu-item">
            <span>🎙️</span>
            <span>Voice Assistant</span>
          </button>

          <button className="menu-item">
            <span>ℹ️</span>
            <span>About JanMitra</span>
          </button>

        </div>

        <div className="sidebar-bottom">

          <div className="supported-box">
            <div className="supported-title">
              🌐 Supported Languages
            </div>

            <div className="language-list">
              {languages.map((lang) => (
                <span key={lang.code}>
                  {lang.native}
                </span>
              ))}
            </div>
          </div>

          <div className="status-box">
            <span className="status-dot"></span>
            <span>AI Assistant Online</span>
          </div>

        </div>

      </aside>

      {/* MAIN AREA */}
      <main className="main">

        {/* HEADER */}
        <header className="topbar">

          <div className="mobile-brand">
            🇮🇳 <strong>JanMitra AI</strong>
          </div>

          <div className="header-right">

            <label className="language-selector">

              <span>🌐 Response Language</span>

              <select
                value={language}
                onChange={handleLanguageChange}
              >
                {languages.map((lang) => (
                  <option
                    key={lang.code}
                    value={lang.code}
                  >
                    {lang.native}
                  </option>
                ))}
              </select>

            </label>

          </div>

        </header>

        {/* CHAT AREA */}
        <section className="chat-section">

          <div className="welcome">

            <div className="bot-avatar large">
              🤖
            </div>

            <h2>How can I help you today?</h2>

            <p>
              Ask JanMitra AI about Indian government welfare
              schemes in your preferred language.
            </p>

          </div>

          <div className="messages">

            {messages.map((message, index) => (

              <div
                className={`message-row ${message.type}`}
                key={index}
              >

                {message.type === "bot" && (
                  <div className="bot-avatar">
                    🤖
                  </div>
                )}

                <div className="message-content">

                  <div
                    className={`message-bubble ${
                      message.error ? "error-message" : ""
                    }`}
                  >
                    {message.text}
                  </div>

                  <div className="message-time">
                    {message.time}
                  </div>

                </div>

              </div>

            ))}

            {loading && (

              <div className="message-row bot">

                <div className="bot-avatar">
                  🤖
                </div>

                <div className="message-content">

                  <div className="message-bubble typing">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>

                </div>

              </div>

            )}

          </div>

          {/* SOURCES */}
          {sources.length > 0 && (

            <div className="sources">

              <div className="sources-title">
                📚 Sources
              </div>

              {sources.map((source, index) => (

                <div
                  className="source-item"
                  key={index}
                >
                  {typeof source === "string"
                    ? source
                    : JSON.stringify(source)}
                </div>

              ))}

            </div>

          )}

        </section>

        {/* SCHEMES */}
        <section className="schemes-section">

          <div className="section-heading">

            <div>
              <h3>Popular Government Schemes</h3>

              <p>
                Select a scheme to ask JanMitra AI
              </p>
            </div>

          </div>

          <div className="scheme-grid">

            {schemes.map((scheme) => (

              <button
                className={`scheme-card ${
                  activeScheme === scheme.id ? "selected" : ""
                }`}
                key={scheme.id}
                onClick={() => handleSchemeClick(scheme)}
              >

                <div className="scheme-icon">
                  {scheme.icon}
                </div>

                <div className="scheme-info">
                  <strong>{scheme.title}</strong>
                  <span>{scheme.subtitle}</span>
                </div>

                <span className="arrow">
                  →
                </span>

              </button>

            ))}

          </div>

        </section>

        {/* INPUT */}
        <section className="input-section">

          <form
            className="chat-input-container"
            onSubmit={handleSubmit}
          >

            <button
              type="button"
              className="voice-button"
              title="Voice assistant"
              onClick={() =>
                alert(
                  "Voice assistant will be connected in the next step."
                )
              }
            >
              🎙️
            </button>

            <input
              type="text"
              value={input}
              onChange={(event) =>
                setInput(event.target.value)
              }
              placeholder="Ask about a government scheme..."
              disabled={loading}
            />

            <button
              type="submit"
              className="send-button"
              disabled={loading || !input.trim()}
            >
              ➤
            </button>

          </form>

          <p className="privacy-note">
            JanMitra AI provides information based on official
            government scheme documents.
          </p>

        </section>

      </main>

    </div>
  );
}

export default App;