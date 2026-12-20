/**
 * Health Assistant - CovidCare
 * Frontend Application Logic (Vanilla JavaScript + Fetch API + SSE Streaming)
 *
 * Connects cleanly to the Flask backend endpoints:
 * - GET  /api/health
 * - GET  /api/info
 * - GET  /api/sessions
 * - GET  /api/sessions/<session_id>
 * - POST /api/new-chat
 * - POST /api/clear-memory
 * - POST /api/chat/stream (Server-Sent Events)
 */

(() => {
  "use strict";

  // ------------------------------------------------------------------
  // Initial config embedded by Flask (contains NO secrets)
  // ------------------------------------------------------------------
  const configEl = document.getElementById("appConfig");
  const INITIAL_CONFIG = configEl ? JSON.parse(configEl.textContent) : {};

  const MODE_META = {
    adult: {
      label: "Adult",
      chip: "Adult Mode",
      hint: "Detailed explanations with medical terms clarified.",
      heroNote:
        "Currently answering in <strong>Adult Mode</strong> — detailed explanations with medical terms clarified.",
    },
    elderly: {
      label: "Elderly",
      chip: "Elderly Mode",
      hint: "Calm, short sentences with clear warning signs and doctor guidance.",
      heroNote:
        "Currently answering in <strong>Elderly Mode</strong> — simple, calm sentences with clear warning signs.",
    },
    child: {
      label: "Child",
      chip: "Child Mode",
      hint: "Very simple, friendly English with gentle examples.",
      heroNote:
        "Currently answering in <strong>Child Mode</strong> — friendly, very simple English with helpful examples.",
    },
  };

  // Application state stored in memory + lightweight UI preferences in localStorage
  const state = {
    sessionId: localStorage.getItem("covidcare_active_session") || null,
    userType: localStorage.getItem("covidcare_user_type") || "adult",
    memoryEnabled: localStorage.getItem("covidcare_memory_enabled") !== "false",
    isStreaming: false,
    abortController: null,
    sessions: [],
    lastUserMessage: "",
    apiConfigured: Boolean(INITIAL_CONFIG.apiConfigured),
    shouldAutoScroll: true,
  };

  if (!MODE_META[state.userType]) {
    state.userType = "adult";
  }

  // ------------------------------------------------------------------
  // DOM References
  // ------------------------------------------------------------------
  const el = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    openSidebarBtn: document.getElementById("openSidebarBtn"),
    closeSidebarBtn: document.getElementById("closeSidebarBtn"),
    brandHome: document.getElementById("brandHome"),
    newChatBtn: document.getElementById("newChatBtn"),
    topbarNewChatBtn: document.getElementById("topbarNewChatBtn"),
    modeBtns: Array.from(document.querySelectorAll(".mode-btn")),
    modeHint: document.getElementById("modeHint"),
    heroModeNote: document.getElementById("heroModeNote"),
    activeModeChip: document.getElementById("activeModeChip"),
    memoryToggle: document.getElementById("memoryToggle"),
    memoryBadge: document.getElementById("memoryBadge"),
    memoryDesc: document.getElementById("memoryDesc"),
    activeMemoryChip: document.getElementById("activeMemoryChip"),
    historyList: document.getElementById("historyList"),
    historyCount: document.getElementById("historyCount"),
    historyEmpty: document.getElementById("historyEmpty"),
    clearChatBtn: document.getElementById("clearChatBtn"),
    aboutBtn: document.getElementById("aboutBtn"),
    chatTitle: document.getElementById("chatTitle"),
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    setupBanner: document.getElementById("setupBanner"),
    dismissSetupBanner: document.getElementById("dismissSetupBanner"),
    chatViewport: document.getElementById("chatViewport"),
    dashboardView: document.getElementById("dashboardView"),
    messagesContainer: document.getElementById("messagesContainer"),
    scrollBottomBtn: document.getElementById("scrollBottomBtn"),
    chatForm: document.getElementById("chatForm"),
    messageInput: document.getElementById("messageInput"),
    sendBtn: document.getElementById("sendBtn"),
    stopBtn: document.getElementById("stopBtn"),
    charCounter: document.getElementById("charCounter"),
    aboutModal: document.getElementById("aboutModal"),
    closeAboutBtn: document.getElementById("closeAboutBtn"),
    aboutOkBtn: document.getElementById("aboutOkBtn"),
    aboutVersion: document.getElementById("aboutVersion"),
    aboutDescription: document.getElementById("aboutDescription"),
    aboutModel: document.getElementById("aboutModel"),
    aboutTechTags: document.getElementById("aboutTechTags"),
    aboutDisclaimer: document.getElementById("aboutDisclaimer"),
    clearModal: document.getElementById("clearModal"),
    closeClearBtn: document.getElementById("closeClearBtn"),
    cancelClearBtn: document.getElementById("cancelClearBtn"),
    confirmClearBtn: document.getElementById("confirmClearBtn"),
    toastContainer: document.getElementById("toastContainer"),
  };

  // ------------------------------------------------------------------
  // Utility Helpers
  // ------------------------------------------------------------------

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /**
   * Lightweight, XSS-safe Markdown renderer tailored for healthcare answers.
   * Escapes all raw HTML first, then converts headings, lists, bold, italic,
   * inline code, and blockquotes.
   */
  function renderMarkdown(rawText) {
    const escaped = escapeHtml(rawText || "");
    const lines = escaped.split(/\r?\n/);
    const html = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
    };

    const formatInline = (line) =>
      line
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/__([^_]+)__/g, "<strong>$1</strong>")
        .replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");

    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i].trim();

      if (!line) {
        closeLists();
        continue;
      }

      // Headings (### Title)
      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        closeLists();
        const level = Math.min(4, Math.max(2, headingMatch[1].length));
        html.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      // Blockquote (> text)
      const quoteMatch = line.match(/^&gt;\s?(.*)$/);
      if (quoteMatch) {
        closeLists();
        html.push(`<blockquote>${formatInline(quoteMatch[1])}</blockquote>`);
        continue;
      }

      // Unordered list (- item or * item)
      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) {
          html.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          html.push("<ul>");
          inUl = true;
        }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      // Ordered list (1. item)
      const olMatch = line.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        if (inUl) {
          html.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          html.push("<ol>");
          inOl = true;
        }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      // Normal paragraph
      closeLists();
      html.push(`<p>${formatInline(line)}</p>`);
    }

    closeLists();
    return html.join("");
  }

  function formatTime(isoString) {
    if (!isoString) return "";
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function showToast(message, type = "default") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    el.toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateY(6px)";
      toast.style.transition = "opacity 0.2s ease, transform 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, 2800);
  }

  function scrollToBottom(force = false) {
    if (force || state.shouldAutoScroll) {
      el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
      el.scrollBottomBtn.classList.add("hidden");
    }
  }

  function autoResizeTextarea() {
    el.messageInput.style.height = "auto";
    const nextHeight = Math.min(el.messageInput.scrollHeight, 160);
    el.messageInput.style.height = `${nextHeight}px`;
  }

  function updateComposerState() {
    const length = el.messageInput.value.length;
    el.charCounter.textContent = `${length} / 2000`;
    const hasText = el.messageInput.value.trim().length > 0;
    el.sendBtn.disabled = state.isStreaming || !hasText;
    el.stopBtn.classList.toggle("hidden", !state.isStreaming);
    el.sendBtn.classList.toggle("hidden", state.isStreaming);
  }

  // ------------------------------------------------------------------
  // Sidebar Drawer (Mobile)
  // ------------------------------------------------------------------

  function openSidebar() {
    el.sidebar.classList.add("open");
    el.sidebarBackdrop.classList.add("open");
  }

  function closeSidebar() {
    el.sidebar.classList.remove("open");
    el.sidebarBackdrop.classList.remove("open");
  }

  // ------------------------------------------------------------------
  // Mode & Memory UI Sync
  // ------------------------------------------------------------------

  function applyModeUI(mode) {
    const valid = MODE_META[mode] ? mode : "adult";
    state.userType = valid;
    localStorage.setItem("covidcare_user_type", valid);

    el.modeBtns.forEach((btn) => {
      const isActive = btn.dataset.mode === valid;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-checked", isActive ? "true" : "false");
    });

    const meta = MODE_META[valid];
    el.modeHint.textContent = meta.hint;
    el.activeModeChip.textContent = meta.chip;
    el.heroModeNote.innerHTML = meta.heroNote;
  }

  function applyMemoryUI(enabled) {
    state.memoryEnabled = Boolean(enabled);
    localStorage.setItem("covidcare_memory_enabled", state.memoryEnabled ? "true" : "false");

    el.memoryToggle.checked = state.memoryEnabled;
    el.memoryBadge.textContent = state.memoryEnabled ? "ON" : "OFF";
    el.memoryBadge.classList.toggle("on", state.memoryEnabled);
    el.memoryBadge.classList.toggle("off", !state.memoryEnabled);
    el.memoryDesc.textContent = state.memoryEnabled
      ? "Remembers earlier messages in this chat."
      : "Single-turn mode (no prior chat context sent).";

    el.activeMemoryChip.textContent = state.memoryEnabled ? "Memory ON" : "Memory OFF";
    el.activeMemoryChip.classList.toggle("on", state.memoryEnabled);
    el.activeMemoryChip.classList.toggle("off", !state.memoryEnabled);
  }

  function showDashboard() {
    el.dashboardView.classList.remove("hidden");
    el.messagesContainer.classList.add("hidden");
    el.messagesContainer.innerHTML = "";
    el.chatTitle.textContent = "New Conversation";
    el.scrollBottomBtn.classList.add("hidden");
  }

  function showMessagesView() {
    el.dashboardView.classList.add("hidden");
    el.messagesContainer.classList.remove("hidden");
  }

  // ------------------------------------------------------------------
  // Rendering Messages & Safety Alerts
  // ------------------------------------------------------------------

  function createSafetyAlertElement(alert) {
    if (!alert || !alert.message) return null;
    const div = document.createElement("div");
    const level = alert.is_emergency ? "emergency" : "info";
    div.className = `safety-alert ${level}`;

    const iconSvg = alert.is_emergency
      ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`
      : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`;

    div.innerHTML = `${iconSvg}<div><strong>${escapeHtml(alert.title || "Safety Notice")}</strong>${escapeHtml(alert.message)}</div>`;
    return div;
  }

  function appendUserMessage(text, timestamp) {
    showMessagesView();
    const row = document.createElement("div");
    row.className = "message-row user";

    const wrap = document.createElement("div");
    wrap.className = "message-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;

    wrap.appendChild(bubble);

    if (timestamp) {
      const meta = document.createElement("div");
      meta.className = "message-meta-bar";
      meta.textContent = formatTime(timestamp);
      wrap.appendChild(meta);
    }

    row.appendChild(wrap);
    el.messagesContainer.appendChild(row);
    scrollToBottom(true);
    return row;
  }

  function createAssistantMessageSlot(modeLabel) {
    showMessagesView();
    const row = document.createElement("div");
    row.className = "message-row assistant";

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.innerHTML = `<img src="/static/images/covidcare-logo.svg" alt="CovidCare" />`;

    const wrap = document.createElement("div");
    wrap.className = "message-content-wrap";

    const alertContainer = document.createElement("div");
    const bubble = document.createElement("div");
    bubble.className = "message-bubble ai-markdown";
    bubble.innerHTML = `<div class="typing-dots" aria-label="Generating response"><span></span><span></span><span></span></div>`;

    const safetyNoteContainer = document.createElement("div");
    const metaBar = document.createElement("div");
    metaBar.className = "message-meta-bar hidden";

    wrap.appendChild(alertContainer);
    wrap.appendChild(bubble);
    wrap.appendChild(safetyNoteContainer);
    wrap.appendChild(metaBar);

    row.appendChild(avatar);
    row.appendChild(wrap);
    el.messagesContainer.appendChild(row);
    scrollToBottom(true);

    return {
      row,
      wrap,
      alertContainer,
      bubble,
      safetyNoteContainer,
      metaBar,
      modeLabel: modeLabel || state.userType,
    };
  }

  function finalizeAssistantSlot(slot, fullText, options = {}) {
    const { timestamp = new Date().toISOString(), safetyAlert = null, safetyNote = null } = options;

    slot.alertContainer.innerHTML = "";
    const alertEl = createSafetyAlertElement(safetyAlert);
    if (alertEl) {
      slot.alertContainer.appendChild(alertEl);
    }

    slot.bubble.innerHTML = renderMarkdown(fullText);

    slot.safetyNoteContainer.innerHTML = "";
    if (safetyNote) {
      const noteEl = document.createElement("div");
      noteEl.className = "safety-note-box";
      noteEl.textContent = safetyNote;
      slot.safetyNoteContainer.appendChild(noteEl);
    }

    // Build copy button + metadata
    slot.metaBar.innerHTML = "";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
      </svg>
      <span>Copy</span>
    `;
    copyBtn.addEventListener("click", () => copyResponseText(fullText, copyBtn));

    const modeTag = document.createElement("span");
    modeTag.className = "msg-mode-tag";
    modeTag.textContent = `${MODE_META[slot.modeLabel]?.label || "Adult"} mode`;

    const timeSpan = document.createElement("span");
    timeSpan.textContent = formatTime(timestamp);

    slot.metaBar.appendChild(copyBtn);
    slot.metaBar.appendChild(modeTag);
    if (timeSpan.textContent) slot.metaBar.appendChild(timeSpan);
    slot.metaBar.classList.remove("hidden");
  }

  function showErrorInSlot(slot, errorMessage, retryText) {
    slot.bubble.className = "";
    slot.bubble.innerHTML = "";

    const card = document.createElement("div");
    card.className = "error-card";

    const msg = document.createElement("div");
    msg.textContent = errorMessage;
    card.appendChild(msg);

    if (retryText) {
      const actions = document.createElement("div");
      actions.className = "error-card-actions";
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "retry-btn";
      retryBtn.textContent = "Try Again";
      retryBtn.addEventListener("click", () => {
        slot.row.remove();
        sendMessage(retryText, { skipAppendUser: true });
      });
      actions.appendChild(retryBtn);
      card.appendChild(actions);
    }

    slot.bubble.appendChild(card);
    slot.metaBar.classList.add("hidden");
    scrollToBottom(true);
  }

  async function copyResponseText(text, button) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        // Fallback for HTTP localhost in older browsers
        const temp = document.createElement("textarea");
        temp.value = text;
        temp.style.position = "fixed";
        temp.style.opacity = "0";
        document.body.appendChild(temp);
        temp.focus();
        temp.select();
        document.execCommand("copy");
        temp.remove();
      }

      button.classList.add("copied");
      const label = button.querySelector("span");
      if (label) label.textContent = "Copied!";
      showToast("Response copied to clipboard", "success");

      setTimeout(() => {
        button.classList.remove("copied");
        if (label) label.textContent = "Copy";
      }, 1800);
    } catch {
      showToast("Could not copy text. Please select and copy manually.", "error");
    }
  }

  // ------------------------------------------------------------------
  // Backend API Calls
  // ------------------------------------------------------------------

  async function checkBackendHealth() {
    try {
      const res = await fetch("/api/health", { credentials: "same-origin" });
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      const configured = Boolean(data?.groq?.configured);
      state.apiConfigured = configured;

      el.statusDot.className = `status-dot ${configured ? "ready" : "warning"}`;
      el.statusText.textContent = configured ? "AI Ready" : "API Key Needed";
      el.setupBanner.classList.toggle("hidden", configured);
    } catch {
      el.statusDot.className = "status-dot error";
      el.statusText.textContent = "Backend Offline";
      showToast("Could not connect to CovidCare backend.", "error");
    }
  }

  async function loadSessions() {
    try {
      const res = await fetch("/api/sessions", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      state.sessions = Array.isArray(data.sessions) ? data.sessions : [];
      renderHistoryList();
    } catch {
      // Keep UI calm if sidebar refresh fails temporarily
    }
  }

  function renderHistoryList() {
    el.historyCount.textContent = String(state.sessions.length);

    // Clear old buttons while preserving the empty placeholder logic
    el.historyList.innerHTML = "";

    if (state.sessions.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "Your conversations will appear here once you ask a question.";
      el.historyList.appendChild(empty);
      return;
    }

    state.sessions.forEach((sess) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `history-item ${sess.session_id === state.sessionId ? "active" : ""}`;
      btn.innerHTML = `
        <svg class="history-item-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
        </svg>
        <span class="history-item-body">
          <span class="history-item-title">${escapeHtml(sess.title || "Conversation")}</span>
          <span class="history-item-meta">${escapeHtml(sess.user_type || "adult")} · ${sess.message_count || 0} msgs</span>
        </span>
      `;
      btn.addEventListener("click", () => {
        closeSidebar();
        openSession(sess.session_id);
      });
      el.historyList.appendChild(btn);
    });
  }

  async function openSession(sessionId) {
    if (state.isStreaming) {
      stopStreaming();
    }

    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
        credentials: "same-origin",
      });
      if (!res.ok) {
        if (res.status === 404) {
          localStorage.removeItem("covidcare_active_session");
          state.sessionId = null;
          showDashboard();
          loadSessions();
        } else {
          showToast("Unable to open that conversation.", "error");
        }
        return;
      }

      const data = await res.json();
      state.sessionId = data.session_id;
      localStorage.setItem("covidcare_active_session", state.sessionId);

      if (data.user_type && MODE_META[data.user_type]) {
        applyModeUI(data.user_type);
      }

      el.chatTitle.textContent = data.title || "Conversation";
      el.messagesContainer.innerHTML = "";

      if (Array.isArray(data.messages) && data.messages.length > 0) {
        showMessagesView();
        data.messages.forEach((msg) => {
          if (msg.role === "user") {
            appendUserMessage(msg.content, msg.timestamp);
          } else {
            const slot = createAssistantMessageSlot(msg.user_type || data.user_type);
            finalizeAssistantSlot(slot, msg.content, {
              timestamp: msg.timestamp,
              safetyAlert: msg.safety_alert || null,
              safetyNote: msg.safety_note || null,
            });
          }
        });
        scrollToBottom(true);
      } else {
        showDashboard();
      }

      renderHistoryList();
    } catch {
      showToast("Failed to load conversation history.", "error");
    }
  }

  async function startNewChat(silent = false) {
    if (state.isStreaming) {
      stopStreaming();
    }

    try {
      const res = await fetch("/api/new-chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ user_type: state.userType }),
      });
      if (!res.ok) throw new Error("Failed to start new chat");
      const data = await res.json();
      state.sessionId = data.session_id;
      localStorage.setItem("covidcare_active_session", state.sessionId);
    } catch {
      // Fall back to generating a fresh session on next message
      state.sessionId = null;
      localStorage.removeItem("covidcare_active_session");
    }

    showDashboard();
    renderHistoryList();
    closeSidebar();
    el.messageInput.focus();
    if (!silent) {
      showToast("Started a new conversation", "success");
    }
  }

  async function clearCurrentChat() {
    if (state.isStreaming) {
      stopStreaming();
    }

    if (state.sessionId) {
      try {
        const res = await fetch("/api/clear-memory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify({
            session_id: state.sessionId,
            delete_session: true,
          }),
        });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          showToast(errData.error || "Could not clear chat memory.", "error");
          return;
        }
      } catch {
        showToast("Backend connection error while clearing chat.", "error");
        return;
      }
    }

    state.sessionId = null;
    localStorage.removeItem("covidcare_active_session");
    showDashboard();
    await loadSessions();
    closeClearModal();
    closeSidebar();
    showToast("Chat history and memory cleared", "success");
  }

  async function openAboutModal() {
    el.aboutModal.classList.remove("hidden");
    try {
      const res = await fetch("/api/info", { credentials: "same-origin" });
      if (!res.ok) return;
      const info = await res.json();
      el.aboutVersion.textContent = `${info.name || "CovidCare"} · v${info.version || "1.0.0"}`;
      el.aboutDescription.textContent = info.description || el.aboutDescription.textContent;
      el.aboutModel.textContent = info.model || el.aboutModel.textContent;
      el.aboutDisclaimer.textContent = info.disclaimer || el.aboutDisclaimer.textContent;

      if (Array.isArray(info.tech_stack)) {
        el.aboutTechTags.innerHTML = info.tech_stack
          .map((item) => `<span>${escapeHtml(item)}</span>`)
          .join("");
      }
    } catch {
      // Static fallback content already rendered in modal
    }
  }

  function closeAboutModal() {
    el.aboutModal.classList.add("hidden");
  }

  function openClearModal() {
    el.clearModal.classList.remove("hidden");
  }

  function closeClearModal() {
    el.clearModal.classList.add("hidden");
  }

  // ------------------------------------------------------------------
  // Streaming Chat via Server-Sent Events (Fetch ReadableStream)
  // ------------------------------------------------------------------

  function stopStreaming() {
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
    state.isStreaming = false;
    updateComposerState();
  }

  async function sendMessage(rawText, options = {}) {
    const message = (rawText || "").trim();
    if (!message || state.isStreaming) return;

    state.lastUserMessage = message;
    state.shouldAutoScroll = true;

    if (!options.skipAppendUser) {
      appendUserMessage(message, new Date().toISOString());
      el.messageInput.value = "";
      autoResizeTextarea();
    }

    const slot = createAssistantMessageSlot(state.userType);
    const controller = new AbortController();
    state.abortController = controller;
    state.isStreaming = true;
    updateComposerState();

    let accumulated = "";
    let safetyAlert = null;
    let safetyNote = null;
    let finalTimestamp = new Date().toISOString();
    let streamError = null;
    let abortedByUser = false;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        credentials: "same-origin",
        signal: controller.signal,
        body: JSON.stringify({
          message,
          user_type: state.userType,
          session_id: state.sessionId,
          memory_enabled: state.memoryEnabled,
        }),
      });

      // Handle pre-stream HTTP errors (validation, missing API key, 403, etc.)
      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        const errMsg =
          errPayload.error ||
          "Unable to reach the AI assistant right now. Please try again.";
        showErrorInSlot(slot, errMsg, message);
        return;
      }

      if (!response.body) {
        showErrorInSlot(slot, "Streaming is not supported in this browser.", message);
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // SSE events are separated by blank lines (\n\n)
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          if (!frame.trim()) continue;

          let eventName = "message";
          const dataLines = [];

          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }

          if (dataLines.length === 0) continue;

          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          if (eventName === "meta") {
            if (payload.session_id) {
              state.sessionId = payload.session_id;
              localStorage.setItem("covidcare_active_session", state.sessionId);
            }
            if (payload.safety_alert) {
              safetyAlert = payload.safety_alert;
              const alertEl = createSafetyAlertElement(safetyAlert);
              if (alertEl) {
                slot.alertContainer.innerHTML = "";
                slot.alertContainer.appendChild(alertEl);
              }
            }
          } else if (eventName === "token") {
            const chunk = payload.text || "";
            if (chunk) {
              accumulated += chunk;
              slot.bubble.innerHTML =
                renderMarkdown(accumulated) + `<span class="streaming-cursor" aria-hidden="true"></span>`;
              scrollToBottom();
            }
          } else if (eventName === "done") {
            if (payload.full_response) {
              accumulated = payload.full_response;
            }
            safetyNote = payload.safety_note || null;
            finalTimestamp = payload.timestamp || finalTimestamp;
            if (payload.title) {
              el.chatTitle.textContent = payload.title;
            }
            if (payload.session_id) {
              state.sessionId = payload.session_id;
              localStorage.setItem("covidcare_active_session", state.sessionId);
            }
          } else if (eventName === "error") {
            streamError = payload.error || "Response stream was interrupted.";
          }
        }
      }

      if (streamError && !accumulated) {
        showErrorInSlot(slot, streamError, message);
      } else if (streamError && accumulated) {
        finalizeAssistantSlot(slot, accumulated, {
          timestamp: finalTimestamp,
          safetyAlert,
          safetyNote: streamError,
        });
      } else if (accumulated) {
        finalizeAssistantSlot(slot, accumulated, {
          timestamp: finalTimestamp,
          safetyAlert,
          safetyNote,
        });
        await loadSessions();
      } else {
        showErrorInSlot(
          slot,
          "No response was received from the AI service. Please try again.",
          message
        );
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        abortedByUser = true;
        if (accumulated) {
          finalizeAssistantSlot(slot, accumulated, {
            timestamp: new Date().toISOString(),
            safetyAlert,
            safetyNote: "Response generation was stopped.",
          });
        } else {
          slot.row.remove();
        }
      } else {
        showErrorInSlot(
          slot,
          "Could not connect to the CovidCare backend. Make sure `python app.py` is running and try again.",
          message
        );
      }
    } finally {
      state.isStreaming = false;
      state.abortController = null;
      updateComposerState();
      if (!abortedByUser) {
        el.messageInput.focus();
      }
      scrollToBottom();
    }
  }

  // ------------------------------------------------------------------
  // Event Listeners
  // ------------------------------------------------------------------

  function bindEvents() {
    // Mobile sidebar controls
    el.openSidebarBtn.addEventListener("click", openSidebar);
    el.closeSidebarBtn.addEventListener("click", closeSidebar);
    el.sidebarBackdrop.addEventListener("click", closeSidebar);

    // Brand click returns to new chat dashboard
    el.brandHome.addEventListener("click", () => startNewChat(true));
    el.brandHome.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        startNewChat(true);
      }
    });

    // New Chat buttons
    el.newChatBtn.addEventListener("click", () => startNewChat(false));
    el.topbarNewChatBtn.addEventListener("click", () => startNewChat(false));

    // Mode selection (Adult / Elderly / Child)
    el.modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.mode;
        applyModeUI(nextMode);
        showToast(`Switched to ${MODE_META[nextMode].label} mode`);
      });
    });

    // Memory ON/OFF switch
    el.memoryToggle.addEventListener("change", () => {
      applyMemoryUI(el.memoryToggle.checked);
      showToast(
        state.memoryEnabled
          ? "Memory ON — follow-up context enabled"
          : "Memory OFF — each question sent standalone"
      );
    });

    // Feature cards on dashboard
    document.querySelectorAll(".feature-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = card.dataset.prompt;
        if (prompt) sendMessage(prompt);
      });
    });

    // Suggested question chips (auto-send on click)
    document.querySelectorAll(".suggestion-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const question = chip.dataset.question;
        if (question) sendMessage(question);
      });
    });

    // Dismiss setup banner
    el.dismissSetupBanner.addEventListener("click", () => {
      el.setupBanner.classList.add("hidden");
    });

    // Chat form submission
    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage(el.messageInput.value);
    });

    // Textarea input handling + Enter to send
    el.messageInput.addEventListener("input", () => {
      autoResizeTextarea();
      updateComposerState();
    });

    el.messageInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!state.isStreaming && el.messageInput.value.trim()) {
          sendMessage(el.messageInput.value);
        }
      }
    });

    // Stop streaming button
    el.stopBtn.addEventListener("click", () => {
      stopStreaming();
      showToast("Generation stopped");
    });

    // Smart auto-scroll detection
    el.chatViewport.addEventListener("scroll", () => {
      const distFromBottom =
        el.chatViewport.scrollHeight - el.chatViewport.scrollTop - el.chatViewport.clientHeight;
      state.shouldAutoScroll = distFromBottom < 90;
      const showBtn = !state.shouldAutoScroll && !el.messagesContainer.classList.contains("hidden");
      el.scrollBottomBtn.classList.toggle("hidden", !showBtn);
    });

    el.scrollBottomBtn.addEventListener("click", () => {
      state.shouldAutoScroll = true;
      scrollToBottom(true);
    });

    // Clear Chat modal
    el.clearChatBtn.addEventListener("click", openClearModal);
    el.closeClearBtn.addEventListener("click", closeClearModal);
    el.cancelClearBtn.addEventListener("click", closeClearModal);
    el.confirmClearBtn.addEventListener("click", clearCurrentChat);
    el.clearModal.addEventListener("click", (e) => {
      if (e.target === el.clearModal) closeClearModal();
    });

    // About modal
    el.aboutBtn.addEventListener("click", openAboutModal);
    el.closeAboutBtn.addEventListener("click", closeAboutModal);
    el.aboutOkBtn.addEventListener("click", closeAboutModal);
    el.aboutModal.addEventListener("click", (e) => {
      if (e.target === el.aboutModal) closeAboutModal();
    });

    // Close modals with Escape key
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeAboutModal();
        closeClearModal();
        closeSidebar();
      }
    });
  }

  // ------------------------------------------------------------------
  // Initialize App
  // ------------------------------------------------------------------

  async function init() {
    applyModeUI(state.userType);
    applyMemoryUI(state.memoryEnabled);
    updateComposerState();
    bindEvents();

    await checkBackendHealth();
    await loadSessions();

    // Restore last active conversation if it still exists in this browser session
    if (
      state.sessionId &&
      state.sessions.some((s) => s.session_id === state.sessionId)
    ) {
      await openSession(state.sessionId);
    } else {
      showDashboard();
    }
  }

  init();
})();
