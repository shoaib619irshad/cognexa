(() => {
  const STORAGE_KEY = 'cognexa_auth';

  const state = {
    auth: null, // { access_token, refresh_token, user }
    authMode: 'login',
    activeView: 'chat',
    conversations: [],
    activeConversationId: null,
    documents: [],
    tickets: [],
    pollTimer: null,
    mediaRecorder: null,
    audioChunks: [],
    recordingStream: null,
    audioPlayer: null,
    playingMessageId: null,
    currentAudioUrl: null,
    viewerBlobUrl: null,
    viewerFilename: '',
  };

  // --- Helpers ---
  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }

  function renderSimpleMarkdown(raw) {
    let html = escapeHtml(raw);
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong class="font-semibold text-white">$1</strong>');
    html = html.replace(/`([^`]+)`/g, '<code class="px-1 py-0.5 rounded bg-slate-800 text-indigo-300 text-xs">$1</code>');
    html = html.replace(
      /^(\d+)\.\s+(.+)$/gm,
      '<div class="flex gap-2 mt-1.5"><span class="text-indigo-400 font-medium shrink-0">$1.</span><span>$2</span></div>'
    );
    html = html.replace(
      /^- (.+)$/gm,
      '<div class="flex gap-2 mt-1"><span class="text-indigo-400 shrink-0">•</span><span>$1</span></div>'
    );
    html = html.replace(/\n(?=<div)/g, '');
    html = html.replace(/(<\/div>)\n/g, '$1');
    html = html.replace(/\n/g, '<br>');
    return html;
  }

  function formatDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
  }

  function showToast(message, type = 'info') {
    const colors = {
      info: 'bg-slate-800 border-slate-700 text-slate-100',
      success: 'bg-emerald-950/90 border-emerald-700 text-emerald-100',
      error: 'bg-rose-950/90 border-rose-700 text-rose-100',
    };
    const el = document.createElement('div');
    el.className = `px-4 py-2.5 rounded-xl border text-xs shadow-xl transition-opacity ${colors[type] || colors.info}`;
    el.textContent = message;
    $('toast-container').appendChild(el);
    setTimeout(() => {
      el.classList.add('opacity-0');
      setTimeout(() => el.remove(), 300);
    }, 4000);
  }

  function statusBadge(status) {
    const map = {
      ready: 'bg-emerald-950 text-emerald-300 border-emerald-800',
      executed: 'bg-emerald-950 text-emerald-300 border-emerald-800',
      open: 'bg-sky-950 text-sky-300 border-sky-800',
      in_progress: 'bg-amber-950 text-amber-300 border-amber-800',
      pending: 'bg-amber-950 text-amber-300 border-amber-800',
      processing: 'bg-indigo-950 text-indigo-300 border-indigo-800',
      failed: 'bg-rose-950 text-rose-300 border-rose-800',
      rejected: 'bg-rose-950 text-rose-300 border-rose-800',
      resolved: 'bg-emerald-950 text-emerald-300 border-emerald-800',
      closed: 'bg-slate-800 text-slate-300 border-slate-700',
    };
    const cls = map[status] || 'bg-slate-800 text-slate-300 border-slate-700';
    return `<span class="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${cls}">${escapeHtml(status)}</span>`;
  }

  // --- Auth Persistence & API Wrapper ---
  function saveAuth(auth) {
    state.auth = auth;
    if (auth) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(auth));
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  }

  function loadAuth() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) state.auth = JSON.parse(raw);
    } catch {
      state.auth = null;
    }
  }

  async function refreshSession() {
    if (!state.auth?.refresh_token) return false;
    const res = await fetch('/auth/refresh', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: state.auth.refresh_token }),
    });
    if (!res.ok) return false;
    const data = await res.json();
    saveAuth({
      access_token: data.access_token,
      refresh_token: data.refresh_token,
      user: data.user,
    });
    return true;
  }

  async function apiFetch(path, options = {}, retried = false) {
    const headers = new Headers(options.headers || {});
    if (state.auth?.access_token) {
      headers.set('Authorization', `Bearer ${state.auth.access_token}`);
    }
    const res = await fetch(path, { ...options, headers });

    if (res.status === 401 && !retried && state.auth?.refresh_token && !path.startsWith('/auth/')) {
      const refreshed = await refreshSession();
      if (refreshed) {
        return apiFetch(path, options, true);
      }
      logout();
    }
    return res;
  }

  async function extractError(res, fallback) {
    try {
      const data = await res.json();
      return data.detail || fallback;
    } catch {
      return fallback;
    }
  }

  function isAdmin() {
    return state.auth?.user?.role === 'admin';
  }

  // --- View Switching ---
  function showAuthView() {
    stopPolling();
    $('app-view').classList.add('hidden');
    $('auth-view').classList.remove('hidden');
  }

  function showAppView() {
    $('auth-view').classList.add('hidden');
    $('app-view').classList.remove('hidden');
    $('user-email').textContent = state.auth.user.email;
    $('user-role-badge').textContent = state.auth.user.role;
    $('nav-status-btn').classList.toggle('hidden', !isAdmin());
    $('upload-card').classList.toggle('hidden', !isAdmin());
    $('employee-docs-note').classList.toggle('hidden', isAdmin());
    $('tickets-subtitle').textContent = isAdmin()
      ? 'Viewing all support tickets in your workspace (admin view).'
      : 'Viewing your own support tickets created through Cognexa.';
    switchView('chat');
    loadConversations();
  }

  function switchView(name) {
    if (name === 'status' && !isAdmin()) name = 'chat';
    state.activeView = name;
    ['chat', 'documents', 'tickets', 'status'].forEach((v) => {
      $(`panel-${v}`).classList.toggle('hidden', v !== name);
    });
    document.querySelectorAll('.nav-btn').forEach((btn) => {
      const active = btn.dataset.nav === name;
      const isHidden = btn.dataset.nav === 'status' && !isAdmin();
      btn.className = active
        ? 'nav-btn w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium bg-slate-800 text-white transition'
        : 'nav-btn w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium text-slate-400 hover:text-white hover:bg-slate-800/60 transition';
      btn.classList.toggle('hidden', isHidden);
    });
    if (name === 'documents' || name === 'status') loadDocuments();
    if (name === 'tickets') loadTickets();
  }

  function logout() {
    stopPolling();
    stopRecordingCleanup();
    stopAudioPlayback();
    closeDocumentViewer();
    saveAuth(null);
    state.conversations = [];
    state.activeConversationId = null;
    $('messages-container').innerHTML = '';
    showAuthView();
  }

  // --- Auth Form ---
  function setAuthMode(mode) {
    state.authMode = mode;
    const isLogin = mode === 'login';
    $('tab-login').className = isLogin
      ? 'flex-1 py-2 text-sm font-medium rounded-lg bg-indigo-600 text-white transition'
      : 'flex-1 py-2 text-sm font-medium rounded-lg text-slate-400 hover:text-slate-200 transition';
    $('tab-register').className = !isLogin
      ? 'flex-1 py-2 text-sm font-medium rounded-lg bg-indigo-600 text-white transition'
      : 'flex-1 py-2 text-sm font-medium rounded-lg text-slate-400 hover:text-slate-200 transition';
    $('auth-submit').textContent = isLogin ? 'Sign in' : 'Create account';
    $('auth-hint').classList.toggle('hidden', isLogin);
    $('auth-error').classList.add('hidden');
  }

  async function handleAuthSubmit(event) {
    event.preventDefault();
    const email = $('auth-email').value.trim();
    const password = $('auth-password').value;
    const errEl = $('auth-error');
    const btn = $('auth-submit');
    errEl.classList.add('hidden');
    btn.disabled = true;

    try {
      if (state.authMode === 'register') {
        const regRes = await fetch('/auth/register', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email, password }),
        });
        if (!regRes.ok) {
          throw new Error(await extractError(regRes, 'Registration failed.'));
        }
        showToast('Account created! Signing you in…', 'success');
      }

      const loginRes = await fetch('/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      });
      if (!loginRes.ok) {
        throw new Error(await extractError(loginRes, 'Invalid email or password.'));
      }
      const data = await loginRes.json();
      saveAuth({
        access_token: data.access_token,
        refresh_token: data.refresh_token,
        user: data.user,
      });
      $('auth-password').value = '';
      showAppView();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove('hidden');
    } finally {
      btn.disabled = false;
    }
  }

  // --- Conversations & Chat ---
  async function loadConversations() {
    const res = await apiFetch('/conversations');
    if (!res.ok) return;
    const data = await res.json();
    state.conversations = data.items || [];
    renderConversationList();
    if (!state.activeConversationId && state.conversations.length > 0) {
      await selectConversation(state.conversations[0].id);
    }
  }

  function renderConversationList() {
    const list = $('conversation-list');
    if (state.conversations.length === 0) {
      list.innerHTML = '<div class="px-2 py-4 text-xs text-slate-500">No conversations yet.</div>';
      return;
    }
    list.innerHTML = state.conversations.map((conv) => {
      const active = conv.id === state.activeConversationId;
      return `
        <div class="group flex items-center gap-1 px-2.5 py-2 rounded-lg cursor-pointer transition ${active ? 'bg-slate-800 text-white' : 'text-slate-400 hover:bg-slate-800/50 hover:text-slate-200'}" data-conv-id="${escapeHtml(conv.id)}">
          <span class="flex-1 text-xs font-medium truncate">${escapeHtml(conv.title)}</span>
          <button type="button" data-delete-conv="${escapeHtml(conv.id)}" title="Delete conversation"
            class="opacity-0 group-hover:opacity-100 text-[11px] text-slate-500 hover:text-rose-400 px-1 transition">✕</button>
        </div>
      `;
    }).join('');
  }

  async function createConversation() {
    const res = await apiFetch('/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!res.ok) {
      showToast(await extractError(res, 'Could not create conversation.'), 'error');
      return null;
    }
    const conv = await res.json();
    state.conversations.unshift(conv);
    state.activeConversationId = conv.id;
    renderConversationList();
    $('chat-title').textContent = conv.title;
    $('chat-intent-badge').classList.add('hidden');
    resetChatEmptyState();
    switchView('chat');
    return conv;
  }

  function resetChatEmptyState() {
    $('messages-container').innerHTML = `
      <div id="chat-empty-state" class="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto">
        <div class="w-12 h-12 rounded-2xl bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-2xl mb-4">✨</div>
        <h3 class="text-lg font-semibold mb-1">Start a new thread</h3>
        <p class="text-sm text-slate-400 mb-5">Ask about uploaded policies, check a ticket by ID, or create a support ticket.</p>
        <div class="grid gap-2 w-full text-left">
          <button type="button" data-prompt="What is our equipment replacement policy?" class="prompt-chip text-xs px-3.5 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 transition">“What is our equipment replacement policy?”</button>
          <button type="button" data-prompt="Create a support ticket titled 'Damaged work laptop' with description 'My laptop screen cracked and will not turn on.'" class="prompt-chip text-xs px-3.5 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 transition">“Create a support ticket for my damaged laptop”</button>
        </div>
      </div>`;
  }

  async function selectConversation(convId) {
    stopAudioPlayback();
    state.activeConversationId = convId;
    renderConversationList();
    const conv = state.conversations.find((c) => c.id === convId);
    $('chat-title').textContent = conv ? conv.title : 'Conversation';
    $('chat-intent-badge').classList.add('hidden');
    switchView('chat');

    const [msgRes, actRes] = await Promise.all([
      apiFetch(`/conversations/${convId}/messages`),
      apiFetch(`/conversations/${convId}/actions`),
    ]);
    if (!msgRes.ok) {
      showToast('Failed to load conversation messages.', 'error');
      return;
    }
    const msgData = await msgRes.json();
    const actions = actRes.ok ? await actRes.json() : [];

    const container = $('messages-container');
    if ((msgData.items || []).length === 0) {
      resetChatEmptyState();
      return;
    }

    container.innerHTML = '';
    for (const msg of msgData.items) {
      appendMessageBubble(msg);
    }
    for (const action of actions) {
      if (action.approval_status === 'pending') {
        appendActionCard(action);
      }
    }
    scrollChatBottom();
  }

  async function deleteConversation(convId) {
    const res = await apiFetch(`/conversations/${convId}`, { method: 'DELETE' });
    if (!res.ok) {
      showToast(await extractError(res, 'Could not delete conversation.'), 'error');
      return;
    }
    state.conversations = state.conversations.filter((c) => c.id !== convId);
    if (state.activeConversationId === convId) {
      state.activeConversationId = null;
      $('chat-title').textContent = 'Select or start a conversation';
      resetChatEmptyState();
    }
    renderConversationList();
  }

  function scrollChatBottom() {
    const container = $('messages-container');
    container.scrollTop = container.scrollHeight;
  }

  function appendMessageBubble(msg, { stream = false } = {}) {
    const empty = $('chat-empty-state');
    if (empty) empty.remove();

    const isUser = msg.role === 'user';
    const wrapper = document.createElement('div');
    wrapper.className = `max-w-4xl mx-auto flex ${isUser ? 'justify-end' : 'justify-start'}`;

    // Sources stay tracked server-side for auditing, hidden in chat bubbles for a cleaner UI.
    const citationsHtml = '';

    const listenControlsHtml = !isUser
      ? `<div class="msg-audio-controls mt-2.5 flex items-center gap-2 ${stream ? 'hidden' : ''}" data-audio-group="${escapeHtml(msg.id)}">
          <button type="button" data-listen-id="${escapeHtml(msg.id)}"
            class="px-2.5 py-1 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-700/80 text-[11px] font-medium text-slate-300 hover:text-indigo-300 flex items-center gap-1.5 transition">
            <span>🔊</span><span>Listen</span>
          </button>
          <div data-playing-indicator="${escapeHtml(msg.id)}" class="hidden items-center gap-2">
            <span class="inline-flex items-end gap-[2px] h-3" aria-hidden="true">
              <span class="eq-bar"></span>
              <span class="eq-bar"></span>
              <span class="eq-bar"></span>
            </span>
            <button type="button" data-stop-audio="true"
              class="px-2.5 py-1 rounded-lg bg-rose-950/70 hover:bg-rose-900 border border-rose-800 text-[11px] font-medium text-rose-200 flex items-center gap-1 transition">
              <span>■</span><span>Stop</span>
            </button>
          </div>
        </div>`
      : '';

    if (isUser) {
      wrapper.innerHTML = `<div class="max-w-2xl bg-indigo-600 text-white px-4 py-3 rounded-2xl rounded-br-md text-sm leading-relaxed shadow">${escapeHtml(msg.content).replace(/\n/g, '<br>')}</div>`;
      $('messages-container').appendChild(wrapper);
      return Promise.resolve();
    }

    wrapper.innerHTML = `<div class="max-w-2xl bg-slate-900 border border-slate-800 text-slate-200 px-4 py-3.5 rounded-2xl rounded-bl-md text-sm leading-relaxed shadow">
        <div class="msg-body">${stream ? '' : renderSimpleMarkdown(msg.content)}</div>
        ${citationsHtml}
        ${listenControlsHtml}
      </div>`;
    $('messages-container').appendChild(wrapper);

    if (!stream) return Promise.resolve();

    const prefersReduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const bodyEl = wrapper.querySelector('.msg-body');
    const extrasEl = wrapper.querySelector('.msg-extras');
    const audioEl = wrapper.querySelector('.msg-audio-controls');

    if (prefersReduced || msg.content.length < 10) {
      bodyEl.innerHTML = renderSimpleMarkdown(msg.content);
      if (extrasEl) extrasEl.classList.remove('hidden');
      if (audioEl) audioEl.classList.remove('hidden');
      scrollChatBottom();
      return Promise.resolve();
    }

    const tokens = msg.content.match(/\S+\s*|\n/g) || [msg.content];
    const step = tokens.length > 180 ? 3 : tokens.length > 90 ? 2 : 1;
    let index = 0;
    let accumulated = '';

    return new Promise((resolve) => {
      function tick() {
        const nextEnd = Math.min(index + step, tokens.length);
        for (let i = index; i < nextEnd; i++) accumulated += tokens[i];
        index = nextEnd;
        bodyEl.innerHTML = renderSimpleMarkdown(accumulated);
        scrollChatBottom();

        if (index < tokens.length) {
          setTimeout(tick, 18);
        } else {
          if (extrasEl) extrasEl.classList.remove('hidden');
          if (audioEl) audioEl.classList.remove('hidden');
          scrollChatBottom();
          resolve();
        }
      }
      tick();
    });
  }

  function appendThinkingBubble() {
    const empty = $('chat-empty-state');
    if (empty) empty.remove();
    const wrapper = document.createElement('div');
    wrapper.id = 'thinking-bubble';
    wrapper.className = 'max-w-4xl mx-auto flex justify-start';
    wrapper.innerHTML = `
      <div class="bg-slate-900 border border-slate-800 px-4 py-3.5 rounded-2xl rounded-bl-md flex items-center gap-1.5 shadow">
        <span class="think-dot"></span>
        <span class="think-dot"></span>
        <span class="think-dot"></span>
      </div>`;
    $('messages-container').appendChild(wrapper);
    scrollChatBottom();
    return wrapper;
  }

  function appendActionCard(action) {
    const existing = document.getElementById(`action-card-${action.id}`);
    if (existing) existing.remove();

    const args = action.validated_args || {};
    const isPending = action.approval_status === 'pending';

    const card = document.createElement('div');
    card.id = `action-card-${action.id}`;
    card.className = 'max-w-4xl mx-auto flex justify-start';
    card.dataset.origTitle = args.title || '';
    card.dataset.origDescription = args.description || '';

    const argsHtml = isPending
      ? `<div class="bg-slate-950/80 border border-slate-800 rounded-xl p-3 text-xs space-y-2.5">
          <div>
            <label for="action-title-${escapeHtml(action.id)}" class="block text-[11px] text-slate-400 mb-1">Title</label>
            <input id="action-title-${escapeHtml(action.id)}" type="text" maxlength="200" value="${escapeHtml(args.title || '')}"
              class="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent" />
          </div>
          <div>
            <label for="action-desc-${escapeHtml(action.id)}" class="block text-[11px] text-slate-400 mb-1">Description</label>
            <textarea id="action-desc-${escapeHtml(action.id)}" rows="3" maxlength="2000"
              class="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100 resize-y focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent">${escapeHtml(args.description || '')}</textarea>
          </div>
        </div>`
      : `<div class="bg-slate-950/80 border border-slate-800 rounded-xl p-3 text-xs space-y-1.5">
          <div><span class="text-slate-400">Title:</span> <span class="text-slate-100 font-medium">${escapeHtml(args.title || '')}</span></div>
          <div><span class="text-slate-400">Description:</span> <span class="text-slate-200">${escapeHtml(args.description || '')}</span></div>
        </div>`;

    card.innerHTML = `
      <div class="w-full max-w-xl bg-amber-950/25 border border-amber-700/60 rounded-2xl p-4 space-y-3">
        <div class="flex items-center justify-between gap-2">
          <div class="text-xs font-semibold uppercase tracking-wider text-amber-300">Confirmation Required · ${escapeHtml(action.tool_name)}</div>
          ${statusBadge(action.approval_status)}
        </div>
        ${argsHtml}
        ${isPending ? `
          <div class="flex items-center gap-2">
            <button type="button" data-confirm-action="${escapeHtml(action.id)}" data-decision="approve"
              class="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-medium text-white transition">Approve &amp; Create Ticket</button>
            <button type="button" data-confirm-action="${escapeHtml(action.id)}" data-decision="reject"
              class="px-4 py-2 rounded-lg bg-slate-800 hover:bg-rose-900 border border-slate-700 text-xs font-medium text-slate-200 transition">Cancel</button>
          </div>` : ''}
      </div>`;
    $('messages-container').appendChild(card);
  }

  async function confirmAction(actionId, decision, btn) {
    if (!state.activeConversationId) return;
    btn.disabled = true;

    // Persist any inline edits to the pending action before approving.
    if (decision === 'approve') {
      const card = document.getElementById(`action-card-${actionId}`);
      const titleInput = document.getElementById(`action-title-${actionId}`);
      const descInput = document.getElementById(`action-desc-${actionId}`);
      if (card && titleInput && descInput) {
        const nextTitle = titleInput.value.trim();
        const nextDesc = descInput.value.trim();
        if (nextTitle.length < 3 || nextDesc.length < 5) {
          showToast('Title needs 3+ chars and description needs 5+ chars.', 'error');
          btn.disabled = false;
          return;
        }
        if (
          nextTitle !== card.dataset.origTitle ||
          nextDesc !== card.dataset.origDescription
        ) {
          const patchRes = await apiFetch(
            `/conversations/${state.activeConversationId}/actions/${actionId}`,
            {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ title: nextTitle, description: nextDesc }),
            }
          );
          if (!patchRes.ok) {
            showToast(await extractError(patchRes, 'Could not save ticket edits.'), 'error');
            btn.disabled = false;
            return;
          }
          card.dataset.origTitle = nextTitle;
          card.dataset.origDescription = nextDesc;
        }
      }
    }

    const res = await apiFetch(
      `/conversations/${state.activeConversationId}/actions/${actionId}/confirm`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision }),
      }
    );
    if (!res.ok) {
      showToast(await extractError(res, 'Could not process confirmation.'), 'error');
      btn.disabled = false;
      return;
    }
    const data = await res.json();
    appendActionCard(data.action);
    appendMessageBubble(data.assistant_message);
    scrollChatBottom();
    if (decision === 'approve') {
      showToast('Support ticket created!', 'success');
    } else {
      showToast('Ticket request cancelled.', 'info');
    }
  }

  async function sendChatMessage(content) {
    const trimmed = content.trim();
    if (!trimmed) return;

    if (!state.activeConversationId) {
      const conv = await createConversation();
      if (!conv) return;
    }

    const sendBtn = $('send-btn');
    sendBtn.disabled = true;
    sendBtn.textContent = '…';
    $('chat-input').value = '';

    // Optimistically show the user message and a thinking indicator immediately.
    const optimisticUser = document.createElement('div');
    optimisticUser.className = 'max-w-4xl mx-auto flex justify-end';
    const empty = $('chat-empty-state');
    if (empty) empty.remove();
    optimisticUser.innerHTML = `<div class="max-w-2xl bg-indigo-600 text-white px-4 py-3 rounded-2xl rounded-br-md text-sm leading-relaxed shadow">${escapeHtml(trimmed).replace(/\n/g, '<br>')}</div>`;
    $('messages-container').appendChild(optimisticUser);
    const thinkingEl = appendThinkingBubble();

    try {
      const res = await apiFetch(`/conversations/${state.activeConversationId}/messages`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: trimmed }),
      });
      thinkingEl.remove();

      if (!res.ok) {
        showToast(await extractError(res, 'Failed to send message.'), 'error');
        return;
      }
      const data = await res.json();
      $('chat-title').textContent = data.conversation.title;

      const idx = state.conversations.findIndex((c) => c.id === data.conversation.id);
      if (idx >= 0) {
        state.conversations.splice(idx, 1);
      }
      state.conversations.unshift(data.conversation);
      renderConversationList();

      if (data.intent) {
        const badge = $('chat-intent-badge');
        badge.textContent = `route: ${data.intent}`;
        badge.classList.remove('hidden');
      }

      await appendMessageBubble(data.assistant_message, { stream: true });
      if (data.pending_action) {
        appendActionCard(data.pending_action);
      }
      scrollChatBottom();
    } catch {
      thinkingEl.remove();
      showToast('Network error while sending message.', 'error');
    } finally {
      sendBtn.disabled = false;
      sendBtn.textContent = 'Send';
    }
  }

  // --- Voice Recording (STT) & Playback (TTS) ---
  function stopRecordingCleanup() {
    if (state.recordingStream) {
      state.recordingStream.getTracks().forEach((t) => t.stop());
      state.recordingStream = null;
    }
    state.mediaRecorder = null;
    state.audioChunks = [];
    $('voice-status').classList.add('hidden');
    $('mic-icon').textContent = '🎙️';
    $('mic-label').textContent = 'Voice';
    $('mic-btn').classList.remove('bg-rose-600', 'border-rose-500');
  }

  async function toggleRecording() {
    if (state.mediaRecorder && state.mediaRecorder.state === 'recording') {
      state.mediaRecorder.stop();
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      showToast('Voice recording is not supported in this browser.', 'error');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.recordingStream = stream;
      state.audioChunks = [];

      const mimeType = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '';
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder = recorder;

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
      };
      recorder.onstop = async () => {
        const blob = new Blob(state.audioChunks, { type: recorder.mimeType || 'audio/webm' });
        const ext = (recorder.mimeType || '').includes('ogg') ? '.ogg' : '.webm';
        stopRecordingCleanup();
        await transcribeBlob(blob, `recording${ext}`);
      };

      recorder.start();
      $('voice-status').classList.remove('hidden');
      $('voice-status-text').textContent = 'Recording… click Stop when done.';
      $('mic-icon').textContent = '⏹️';
      $('mic-label').textContent = 'Stop';
      $('mic-btn').classList.add('bg-rose-600', 'border-rose-500');
    } catch {
      stopRecordingCleanup();
      showToast('Microphone permission denied or unavailable.', 'error');
    }
  }

  async function transcribeBlob(blob, filename) {
    if (!blob.size) return;
    $('voice-status').classList.remove('hidden');
    $('voice-status-text').textContent = 'Transcribing audio…';
    $('mic-btn').disabled = true;

    try {
      const formData = new FormData();
      formData.append('file', blob, filename);
      const res = await apiFetch('/speech/transcribe', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        showToast(await extractError(res, 'Transcription failed. You can still type.'), 'error');
        return;
      }
      const data = await res.json();
      if (!data.transcript) {
        showToast('No speech detected in the recording.', 'info');
        return;
      }
      const input = $('chat-input');
      input.value = input.value ? `${input.value.trim()} ${data.transcript}` : data.transcript;
      input.focus();
      showToast('Transcript ready — review/edit and click Send.', 'success');
    } finally {
      $('voice-status').classList.add('hidden');
      $('mic-btn').disabled = false;
    }
  }

  function setMessageAudioUI(messageId, mode) {
    // mode: 'idle' | 'loading' | 'playing'
    const listenBtn = document.querySelector(`[data-listen-id="${messageId}"]`);
    const indicator = document.querySelector(`[data-playing-indicator="${messageId}"]`);
    if (listenBtn) {
      if (mode === 'loading') {
        listenBtn.disabled = true;
        listenBtn.innerHTML = '<span>⏳</span><span>Loading…</span>';
        listenBtn.classList.remove('hidden');
      } else if (mode === 'playing') {
        listenBtn.disabled = false;
        listenBtn.classList.add('hidden');
      } else {
        listenBtn.disabled = false;
        listenBtn.innerHTML = '<span>🔊</span><span>Listen</span>';
        listenBtn.classList.remove('hidden');
      }
    }
    if (indicator) {
      indicator.classList.toggle('hidden', mode !== 'playing');
      indicator.classList.toggle('inline-flex', mode === 'playing');
    }
  }

  function stopAudioPlayback() {
    if (state.audioPlayer) {
      state.audioPlayer.pause();
      state.audioPlayer.currentTime = 0;
      state.audioPlayer = null;
    }
    if (state.currentAudioUrl) {
      URL.revokeObjectURL(state.currentAudioUrl);
      state.currentAudioUrl = null;
    }
    if (state.playingMessageId) {
      setMessageAudioUI(state.playingMessageId, 'idle');
      state.playingMessageId = null;
    }
  }

  async function synthesizeMessage(messageId) {
    // Stop any currently playing reply first so only one Stop button is ever visible.
    if (state.playingMessageId === messageId) {
      stopAudioPlayback();
      return;
    }
    stopAudioPlayback();
    setMessageAudioUI(messageId, 'loading');

    try {
      const res = await apiFetch('/speech/synthesize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message_id: messageId }),
      });
      if (!res.ok) {
        setMessageAudioUI(messageId, 'idle');
        showToast(await extractError(res, 'Speech synthesis failed. Text remains available.'), 'error');
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      state.currentAudioUrl = url;
      state.audioPlayer = audio;
      state.playingMessageId = messageId;

      audio.addEventListener('ended', () => {
        if (state.playingMessageId === messageId) stopAudioPlayback();
      });
      audio.addEventListener('error', () => {
        if (state.playingMessageId === messageId) {
          stopAudioPlayback();
          showToast('Audio playback failed.', 'error');
        }
      });

      setMessageAudioUI(messageId, 'playing');
      await audio.play();
    } catch {
      stopAudioPlayback();
      showToast('Speech playback could not start.', 'error');
    }
  }

  // --- Documents & Status ---
  function stopPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function loadDocuments() {
    stopPolling();
    const res = await apiFetch('/documents');
    if (!res.ok) {
      showToast('Could not load documents.', 'error');
      return;
    }
    const data = await res.json();
    state.documents = data.items || [];
    renderDocuments();
    renderStatusView();

    const needsPoll = state.documents.some(
      (d) => d.status === 'pending' || d.status === 'processing'
    );
    if (needsPoll && (state.activeView === 'documents' || state.activeView === 'status')) {
      state.pollTimer = setTimeout(loadDocuments, 3000);
    }
  }

  function renderDocuments() {
    const thead = $('documents-thead');
    const tbody = $('documents-tbody');
    const admin = isAdmin();

    thead.innerHTML = admin
      ? `<tr>
          <th class="px-4 py-3">Document</th>
          <th class="px-4 py-3">Status</th>
          <th class="px-4 py-3">Chunks</th>
          <th class="px-4 py-3">Updated</th>
          <th class="px-4 py-3 text-right">Actions</th>
        </tr>`
      : `<tr>
          <th class="px-4 py-3">Document</th>
          <th class="px-4 py-3">Updated</th>
          <th class="px-4 py-3 text-right">Actions</th>
        </tr>`;

    const colSpan = admin ? 5 : 3;
    if (state.documents.length === 0) {
      tbody.innerHTML = `<tr><td colspan="${colSpan}" class="px-4 py-8 text-center text-xs text-slate-500">No documents available yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = state.documents.map((doc) => {
      const viewBtn = `<button type="button" data-view-doc="${escapeHtml(doc.id)}" data-view-name="${escapeHtml(doc.filename)}" class="px-2.5 py-1 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/40 text-indigo-300 border border-indigo-700/60 text-xs transition">View</button>`;
      if (!admin) {
        return `
          <tr class="hover:bg-slate-800/30 transition">
            <td class="px-4 py-3 font-medium text-slate-100">
              <button type="button" data-view-doc="${escapeHtml(doc.id)}" data-view-name="${escapeHtml(doc.filename)}" class="hover:text-indigo-300 text-left transition">${escapeHtml(doc.filename)}</button>
            </td>
            <td class="px-4 py-3 text-xs text-slate-400">${escapeHtml(formatDate(doc.updated_at))}</td>
            <td class="px-4 py-3 text-right">${viewBtn}</td>
          </tr>`;
      }

      const retryBtn = doc.status === 'failed'
        ? `<button type="button" data-retry-doc="${escapeHtml(doc.id)}" class="px-2.5 py-1 rounded-lg bg-amber-600/20 hover:bg-amber-600/40 text-amber-300 border border-amber-700/60 text-xs transition">Retry</button>`
        : '';
      const deleteBtn = `<button type="button" data-delete-doc="${escapeHtml(doc.id)}" class="px-2.5 py-1 rounded-lg bg-rose-600/15 hover:bg-rose-600/35 text-rose-300 border border-rose-800/60 text-xs transition">Delete</button>`;

      return `
        <tr class="hover:bg-slate-800/30 transition">
          <td class="px-4 py-3 font-medium text-slate-100">
            <button type="button" data-view-doc="${escapeHtml(doc.id)}" data-view-name="${escapeHtml(doc.filename)}" class="hover:text-indigo-300 text-left transition">${escapeHtml(doc.filename)}</button>
          </td>
          <td class="px-4 py-3">${statusBadge(doc.status)}</td>
          <td class="px-4 py-3 text-slate-300">${doc.chunk_count}</td>
          <td class="px-4 py-3 text-xs text-slate-400">${escapeHtml(formatDate(doc.updated_at))}</td>
          <td class="px-4 py-3 text-right">
            <div class="inline-flex items-center justify-end gap-2">
              ${viewBtn}
              ${retryBtn}
              ${deleteBtn}
            </div>
          </td>
        </tr>`;
    }).join('');
  }

  function closeDocumentViewer() {
    if (state.viewerBlobUrl) {
      URL.revokeObjectURL(state.viewerBlobUrl);
      state.viewerBlobUrl = null;
    }
    state.viewerFilename = '';
    const modal = $('doc-viewer-modal');
    if (modal) modal.classList.add('hidden');
    const body = $('viewer-body');
    if (body) body.innerHTML = '';
  }

  async function openDocumentViewer(docId, filename) {
    const modal = $('doc-viewer-modal');
    const body = $('viewer-body');
    $('viewer-title').textContent = filename;
    $('viewer-subtitle').textContent = 'Loading document…';
    body.innerHTML = '<div class="h-full flex items-center justify-center text-sm text-slate-400">Loading…</div>';
    modal.classList.remove('hidden');

    const res = await apiFetch(`/documents/${docId}/content`);
    if (!res.ok) {
      $('viewer-subtitle').textContent = 'Unable to load document';
      body.innerHTML = `<div class="p-6 text-sm text-rose-300">${escapeHtml(await extractError(res, 'Could not load document content.'))}</div>`;
      return;
    }

    const blob = await res.blob();
    if (state.viewerBlobUrl) URL.revokeObjectURL(state.viewerBlobUrl);
    state.viewerBlobUrl = URL.createObjectURL(blob);
    state.viewerFilename = filename;

    const isPdf = filename.toLowerCase().endsWith('.pdf') || blob.type.includes('pdf');
    $('viewer-subtitle').textContent = isPdf ? 'PDF Preview · Read-only' : 'Plain Text Preview · Read-only';

    if (isPdf) {
      const iframe = document.createElement('iframe');
      iframe.src = state.viewerBlobUrl;
      iframe.title = filename;
      iframe.className = 'w-full h-full border-0 bg-white';
      body.innerHTML = '';
      body.appendChild(iframe);
    } else {
      const text = await blob.text();
      const pre = document.createElement('pre');
      pre.className = 'p-6 text-sm text-slate-200 whitespace-pre-wrap break-words font-mono leading-relaxed';
      pre.textContent = text;
      body.innerHTML = '';
      body.appendChild(pre);
    }
  }

  function renderStatusView() {
    const counts = { total: state.documents.length, ready: 0, active: 0, failed: 0 };
    for (const d of state.documents) {
      if (d.status === 'ready') counts.ready++;
      else if (d.status === 'failed') counts.failed++;
      else counts.active++;
    }
    $('status-cards').innerHTML = [
      ['Total Documents', counts.total, 'text-white'],
      ['Indexed & Ready', counts.ready, 'text-emerald-400'],
      ['Pending / Processing', counts.active, 'text-amber-400'],
      ['Failed Jobs', counts.failed, 'text-rose-400'],
    ].map(([label, val, color]) => `
      <div class="bg-slate-900 border border-slate-800 rounded-2xl p-4">
        <div class="text-xs text-slate-400 mb-1">${label}</div>
        <div class="text-2xl font-semibold ${color}">${val}</div>
      </div>`).join('');

    const tbody = $('status-tbody');
    if (state.documents.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="px-4 py-8 text-center text-xs text-slate-500">No ingestion jobs yet.</td></tr>';
      return;
    }
    tbody.innerHTML = state.documents.map((doc) => {
      const job = doc.latest_job || {};
      const errText = job.error_code
        ? `<span class="text-rose-300">${escapeHtml(job.error_code)}: ${escapeHtml(job.error_message || '')}</span>`
        : '<span class="text-slate-500">—</span>';
      return `
        <tr class="hover:bg-slate-800/30 transition">
          <td class="px-4 py-3 font-medium text-slate-100">${escapeHtml(doc.filename)}</td>
          <td class="px-4 py-3">${statusBadge(job.status || doc.status)}</td>
          <td class="px-4 py-3 text-slate-300">${job.attempt_count ?? 0}</td>
          <td class="px-4 py-3 text-xs max-w-xs">${errText}</td>
          <td class="px-4 py-3 text-xs text-slate-400">${escapeHtml(formatDate(job.completed_at))}</td>
        </tr>`;
    }).join('');
  }

  async function handleUpload(event) {
    event.preventDefault();
    const input = $('doc-file-input');
    if (!input.files?.length) return;

    const btn = $('upload-btn');
    btn.disabled = true;
    const formData = new FormData();
    formData.append('file', input.files[0]);

    try {
      const res = await apiFetch('/documents', { method: 'POST', body: formData });
      if (!res.ok) {
        showToast(await extractError(res, 'Upload failed.'), 'error');
        return;
      }
      input.value = '';
      showToast('Document uploaded! Indexing in background…', 'success');
      await loadDocuments();
    } finally {
      btn.disabled = false;
    }
  }

  // --- Tickets ---
  async function loadTickets() {
    const res = await apiFetch('/tickets');
    if (!res.ok) {
      showToast('Could not load tickets.', 'error');
      return;
    }
    const data = await res.json();
    state.tickets = data.items || [];
    const grid = $('tickets-grid');
    if (state.tickets.length === 0) {
      grid.innerHTML = '<div class="md:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-8 text-center text-sm text-slate-400">No support tickets yet. Ask Cognexa in Chat to create one!</div>';
      return;
    }
    const admin = isAdmin();
    const statuses = ['open', 'in_progress', 'resolved', 'closed'];
    grid.innerHTML = state.tickets.map((t) => {
      const statusControl = admin
        ? `<select data-ticket-status="${escapeHtml(t.id)}" data-prev-status="${escapeHtml(t.status)}"
            class="px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-700 text-[11px] font-medium text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500">
            ${statuses.map((s) => `<option value="${s}" ${s === t.status ? 'selected' : ''}>${s.replace('_', ' ')}</option>`).join('')}
          </select>`
        : statusBadge(t.status);
      return `
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-3">
          <div class="flex items-start justify-between gap-3">
            <h3 class="text-sm font-semibold text-white">${escapeHtml(t.title)}</h3>
            ${statusControl}
          </div>
          <p class="text-xs text-slate-300 leading-relaxed">${escapeHtml(t.description)}</p>
          <div class="pt-2 border-t border-slate-800 flex items-center justify-between gap-2 text-[11px] text-slate-400">
            <span class="truncate font-mono">${escapeHtml(t.id)}</span>
            <button type="button" data-copy-ticket="${escapeHtml(t.id)}" class="shrink-0 text-indigo-400 hover:text-indigo-300">Copy ID</button>
          </div>
          <div class="flex items-center justify-between text-[11px] text-slate-500">
            <span>Created: ${escapeHtml(formatDate(t.created_at))}</span>
            <span id="ticket-badge-${escapeHtml(t.id)}">${admin ? statusBadge(t.status) : ''}</span>
          </div>
        </div>`;
    }).join('');
  }

  // --- Event Wiring ---
  function bindEvents() {
    $('tab-login').addEventListener('click', () => setAuthMode('login'));
    $('tab-register').addEventListener('click', () => setAuthMode('register'));
    $('auth-form').addEventListener('submit', handleAuthSubmit);
    $('logout-btn').addEventListener('click', logout);
    $('new-chat-btn').addEventListener('click', createConversation);
    $('mic-btn').addEventListener('click', toggleRecording);
    $('upload-form').addEventListener('submit', handleUpload);
    $('refresh-docs-btn').addEventListener('click', loadDocuments);
    $('refresh-status-btn').addEventListener('click', loadDocuments);
    $('refresh-tickets-btn').addEventListener('click', loadTickets);
    $('viewer-close-btn').addEventListener('click', closeDocumentViewer);
    $('doc-viewer-modal').addEventListener('click', (e) => {
      if (e.target === $('doc-viewer-modal')) closeDocumentViewer();
    });
    $('viewer-download-btn').addEventListener('click', () => {
      if (!state.viewerBlobUrl) return;
      const a = document.createElement('a');
      a.href = state.viewerBlobUrl;
      a.download = state.viewerFilename || 'document';
      a.click();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !$('doc-viewer-modal').classList.contains('hidden')) {
        closeDocumentViewer();
      }
    });

    document.querySelectorAll('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchView(btn.dataset.nav));
    });

    $('chat-form').addEventListener('submit', (e) => {
      e.preventDefault();
      sendChatMessage($('chat-input').value);
    });
    $('chat-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage($('chat-input').value);
      }
    });

    $('conversation-list').addEventListener('click', (e) => {
      const delBtn = e.target.closest('[data-delete-conv]');
      if (delBtn) {
        e.stopPropagation();
        deleteConversation(delBtn.dataset.deleteConv);
        return;
      }
      const item = e.target.closest('[data-conv-id]');
      if (item) selectConversation(item.dataset.convId);
    });

    $('messages-container').addEventListener('click', (e) => {
      const chip = e.target.closest('.prompt-chip');
      if (chip) {
        $('chat-input').value = chip.dataset.prompt;
        $('chat-input').focus();
        return;
      }
      const stopBtn = e.target.closest('[data-stop-audio]');
      if (stopBtn) {
        stopAudioPlayback();
        return;
      }
      const listenBtn = e.target.closest('[data-listen-id]');
      if (listenBtn) {
        synthesizeMessage(listenBtn.dataset.listenId);
        return;
      }
      const confirmBtn = e.target.closest('[data-confirm-action]');
      if (confirmBtn) {
        confirmAction(confirmBtn.dataset.confirmAction, confirmBtn.dataset.decision, confirmBtn);
      }
    });

    $('documents-tbody').addEventListener('click', async (e) => {
      const viewBtn = e.target.closest('[data-view-doc]');
      if (viewBtn) {
        openDocumentViewer(viewBtn.dataset.viewDoc, viewBtn.dataset.viewName);
        return;
      }
      const retryBtn = e.target.closest('[data-retry-doc]');
      if (retryBtn) {
        const res = await apiFetch(`/documents/${retryBtn.dataset.retryDoc}/retry`, { method: 'POST' });
        if (res.ok) {
          showToast('Retry queued!', 'success');
          loadDocuments();
        } else {
          showToast(await extractError(res, 'Retry failed.'), 'error');
        }
        return;
      }
      const delBtn = e.target.closest('[data-delete-doc]');
      if (delBtn) {
        if (!window.confirm('Delete this document and its Pinecone vectors?')) return;
        const res = await apiFetch(`/documents/${delBtn.dataset.deleteDoc}`, { method: 'DELETE' });
        if (res.ok) {
          showToast('Document deleted.', 'success');
          loadDocuments();
        } else {
          showToast(await extractError(res, 'Delete failed.'), 'error');
        }
      }
    });

    $('tickets-grid').addEventListener('click', async (e) => {
      const copyBtn = e.target.closest('[data-copy-ticket]');
      if (!copyBtn) return;
      try {
        await navigator.clipboard.writeText(copyBtn.dataset.copyTicket);
        showToast('Ticket ID copied!', 'success');
      } catch {
        showToast('Could not copy ID.', 'error');
      }
    });

    $('tickets-grid').addEventListener('change', async (e) => {
      const sel = e.target.closest('[data-ticket-status]');
      if (!sel) return;
      const ticketId = sel.dataset.ticketStatus;
      const prevStatus = sel.dataset.prevStatus;
      const nextStatus = sel.value;
      sel.disabled = true;

      try {
        const res = await apiFetch(`/tickets/${ticketId}/status`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ status: nextStatus }),
        });
        if (!res.ok) {
          sel.value = prevStatus;
          showToast(await extractError(res, 'Could not update ticket status.'), 'error');
          return;
        }
        const updated = await res.json();
        sel.dataset.prevStatus = updated.status;
        const badgeWrap = document.getElementById(`ticket-badge-${ticketId}`);
        if (badgeWrap) badgeWrap.innerHTML = statusBadge(updated.status);
        showToast(`Ticket status updated to ${updated.status.replace('_', ' ')}.`, 'success');
      } catch {
        sel.value = prevStatus;
        showToast('Network error updating ticket status.', 'error');
      } finally {
        sel.disabled = false;
      }
    });
  }

  // --- Boot ---
  async function init() {
    bindEvents();
    loadAuth();
    if (!state.auth?.access_token) {
      showAuthView();
      return;
    }
    const meRes = await apiFetch('/auth/me');
    if (meRes.ok) {
      state.auth.user = await meRes.json();
      saveAuth(state.auth);
      showAppView();
    } else {
      logout();
    }
  }

  init();
})();
