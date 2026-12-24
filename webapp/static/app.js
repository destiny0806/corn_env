(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "care_rag_sessions_v2";
  const SETTINGS_KEY = "care_rag_web_settings_v2";
  const ROLE_META = {
    user: {
      label: "游客",
      avatar: "游",
      graphHint: "游客 · 只展示一跳关系",
    },
    admin: {
      label: "管理员",
      avatar: "管",
      graphHint: "管理员 · 只读查看与完整图谱查询",
    },
    superadmin: {
      label: "超级管理员",
      avatar: "超",
      graphHint: "超级管理员 · 可进行图谱查询和数据维护",
    },
  };
  const WEATHER_REFRESH_MS = 15 * 60 * 1000;
  const FIRST_TURN_MIN_DISPLAY_MS = 1000;
  const CACHED_ANSWER_MIN_DISPLAY_MS = 0;
  const GRAPH_LIMITS = Object.freeze({
    oneHop: 72,
    twoHop: 96,
  });
  const COUNT_FORMATTER = new Intl.NumberFormat("zh-CN");
  const AGENT_PHASES = [
    ["理解问题", "解析意图、关键条件与子问题"],
    ["知识图谱检索", "查找结构化实体关系与适用事实"],
    ["证据片段召回", "从证据文本与关键点中查找候选内容"],
    ["天气服务", "按需获取天气与预报"],
    ["核对证据条件", "检查证据覆盖、适用条件与是否需要补充检索"],
    ["组织回答", "根据核对后的证据生成回答"],
  ];
  const sourceDocViewer = {
    docId: 0,
    pdfUrl: "",
    page: 1,
    pageCount: 0,
    requestSeq: 0,
  };

  const state = {
    meta: null,
    health: null,
    weather: null,
    defaultWeather: null,
    weatherLocation: "",
    weatherLoadedAt: 0,
    weatherSessionId: null,
    docTitles: new Map(),
    docAuthors: new Map(),
    sessions: [],
    activeId: null,
    settings: { replayPlan: true, usePlanner: true, useSynth: true },
    running: false,
    livePanelActive: false,
    lastPanel: "audit",
    panelResult: null,
    panelMessageIndex: null,
    panelRound: null,
    auditFilter: "all",
    role: "user",
    authenticated: false,
    username: "",
    displayName: "",
    loginSubmitting: false,
    appInitialized: false,
    kb: {
      loaded: false,
      loading: false,
      summary: null,
      documents: [],
      assetMatches: [],
      assetMatchCounts: {},
      assetMatchTotal: 0,
      total: 0,
      page: 1,
      pageSize: 15,
      pages: 1,
      query: "",
      sort: "doc_id",
      selectedId: null,
      detail: null,
      detailTab: "sections",
      detailLoading: false,
      deleteTarget: null,
      deleteRunning: false,
      error: "",
      requestSeq: 0,
      detailSeq: 0,
      publication: null,
      releases: [],
      releaseHistory: [],
      releasesLoaded: false,
      releasesLoading: false,
      releaseAction: "",
      releaseFocus: null,
      detailJob: null,
      assetDocId: null,
      assetChunks: [],
      assetKeypoints: [],
      assetEvidence: [],
      assetFacts: [],
      assetChunksTotal: 0,
      assetKeypointsTotal: 0,
      assetEvidenceTotal: 0,
      assetFactsTotal: 0,
      assetQuery: { chunks: "", keypoints: "", evidence: "", facts: "" },
      assetPage: { chunks: 1, keypoints: 1, evidence: 1, facts: 1 },
      assetPages: { chunks: 1, keypoints: 1, evidence: 1, facts: 1 },
      assetDraftOnly: { evidence: false, facts: false },
      assetPageSize: 20,
      assetLoading: false,
      riskGroups: [],
      riskReviewTarget: null,
      riskReviewRunning: false,
      editor: {
        kind: "",
        mode: "create",
        target: null,
        running: false,
      },
      importSummary: null,
      importJobs: [],
      importTotal: 0,
      importStatus: "",
      importJobsLoaded: false,
      importJobsLoading: false,
      importJobAction: "",
      importExpandedId: null,
      importTimer: 0,
      importAudit: [],
      importAuditLoaded: false,
      importAuditLoading: false,
      revisionTarget: null,
      factReview: {
        releaseId: "",
        loaded: false,
        loading: false,
        summary: null,
        items: [],
        total: 0,
        page: 1,
        pages: 1,
        pageSize: 20,
        status: "pending",
        type: "",
        risk: "",
        query: "",
        selectedId: "",
        detail: null,
        selected: new Set(),
        editing: false,
        action: "",
      },
      normalizationReview: {
        releaseId: "",
        loaded: false,
        loading: false,
        summary: null,
        items: [],
        total: 0,
        page: 1,
        pages: 1,
        pageSize: 30,
        status: "",
        category: "",
        query: "",
        selectedId: "",
        detail: null,
        action: "",
      },
    },
    graph: {
      loaded: false,
      loading: false,
      summary: null,
      query: "",
      results: [],
      selected: null,
      payload: null,
      error: "",
      overview: false,
      depth: 1,
      requestSeq: 0,
      searchSeq: 0,
      detailSeq: 0,
      layout: null,
      drag: null,
      suppressClickUntil: 0,
    },
  };

  function uid() {
    return `s_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
  }

  function esc(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function cleanEvidenceText(value) {
    return String(value ?? "")
      .replace(/\r\n?/g, "\n")
      .replace(/([\u4e00-\u9fff])\s+(?=[\u4e00-\u9fffA-Za-z0-9])/g, "$1")
      .replace(/([A-Za-z0-9%])\s+(?=[\u4e00-\u9fff])/g, "$1")
      .replace(/([，。；：！？、,.;:!?])\s+(?=[\u4e00-\u9fff])/g, "$1")
      .replace(/\s+([，。；：！？、,.;:!?）】》”’])/g, "$1")
      .replace(/([（【《“‘])\s+/g, "$1")
      .replace(/\s*([~～])\s*/g, "$1")
      .replace(/(\d)\s+(?=(?:mm|cm|m|kg|g|mL|L|hm2|hm²|d|h|%|℃|°C)\b)/gi, "$1")
      .replace(/\b([A-Z]{2,})\s+(?=\d)/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
  }

  function fmt(value, digits = 1) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits);
  }

  function fmtCount(value) {
    const number = Number(value);
    return Number.isFinite(number) ? COUNT_FORMATTER.format(number) : "—";
  }

  function fmtBytes(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || number < 0) return "—";
    if (number < 1024) return `${number} B`;
    if (number < 1024 ** 2) return `${(number / 1024).toFixed(1)} KB`;
    return `${(number / 1024 ** 2).toFixed(1)} MB`;
  }

  function displayElapsedSeconds(result) {
    const clientElapsed = Number(result?.client_elapsed_seconds);
    return Number.isFinite(clientElapsed) ? clientElapsed : result?.elapsed_seconds;
  }

  function formatAnswerInline(value) {
    let html = esc(value);
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*\*/g, "");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/(?:【|\[|（|\()?\s*证据\s*(\d{1,2})\s*(?:】|\]|）|\))?/g, (_match, n) => {
      return `<button type="button" class="cite" data-evidence-rank="${n}" title="定位到证据 ${n}">证据${n}</button>`;
    });
    return html;
  }

  function splitAnswerParagraph(value) {
    const text = String(value || "").trim();
    if (text.length < 80) return text ? [text] : [];
    const sentences = text.match(/[^。！？!?；;]+[。！？!?；;]?(?:\*\*)?/g) || [text];
    const groups = [];
    let current = "";
    let sentenceCount = 0;
    sentences.forEach((raw) => {
      const sentence = raw.trim();
      if (!sentence) return;
      if (current && (sentenceCount >= 2 || current.length + sentence.length > 140)) {
        groups.push(current);
        current = sentence;
        sentenceCount = 1;
      } else {
        current += sentence;
        sentenceCount += 1;
      }
    });
    if (current) groups.push(current);
    return groups.length ? groups : [text];
  }

  function formatAnswer(text) {
    let cleaned = String(text || "当前没有生成答案。")
      .replace(/[【\[（(]?\s*(?:证据|引用)\s*[:：]?\s*(?:undefined|null|NaN|\[object Object\])\s*[】\]）)]?/gi, "")
      .replace(/\r\n?/g, "\n")
      .split("\n")
      .map((line) => line.replace(/[ \t]+/g, " ").replace(/\s+([，。；：！？])/g, "$1").trim())
      .join("\n")
      .trim();
    if (!cleaned) return "当前没有生成答案。";

    if ((cleaned.match(/(?:^|\s)\d{1,2}[.、]\s+/g) || []).length >= 2) {
      cleaned = cleaned.replace(/\s+(?=\d{1,2}[.、]\s+)/g, "\n");
    }
    if ((cleaned.match(/(?:^|\s)[•\-*]\s+/g) || []).length >= 2) {
      cleaned = cleaned.replace(/\s+(?=[•\-*]\s+)/g, "\n");
    }

    const blocks = [];
    let listType = "";
    let listItems = [];
    const flushList = () => {
      if (!listType || !listItems.length) return;
      blocks.push(`<${listType}>${listItems.map((item) => `<li>${formatAnswerInline(item)}</li>`).join("")}</${listType}>`);
      listType = "";
      listItems = [];
    };
    const pushParagraph = (value) => {
      splitAnswerParagraph(value).forEach((part) => {
        blocks.push(`<p>${formatAnswerInline(part)}</p>`);
      });
    };

    cleaned.split("\n").forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) { flushList(); return; }
      const heading = line.match(/^#{1,4}\s+(.+)$/);
      if (heading) {
        flushList();
        blocks.push(`<h4>${formatAnswerInline(heading[1])}</h4>`);
        return;
      }
      const ordered = line.match(/^\d{1,2}[.、]\s+(.+)$/);
      if (ordered) {
        if (listType && listType !== "ol") flushList();
        listType = "ol";
        listItems.push(ordered[1]);
        return;
      }
      const bullet = line.match(/^[•\-*]\s+(.+)$/);
      if (bullet) {
        if (listType && listType !== "ul") flushList();
        listType = "ul";
        listItems.push(bullet[1]);
        return;
      }
      flushList();
      pushParagraph(line);
    });
    flushList();
    return `<div class="answer-blocks">${blocks.join("")}</div>`;
  }

  function toast(message) {
    const node = $("toast");
    node.textContent = message;
    node.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => node.classList.remove("show"), 2200);
  }

  async function copyText(value, label = "标识") {
    const text = String(value ?? "").trim();
    if (!text) return;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const helper = document.createElement("textarea");
        helper.value = text;
        helper.setAttribute("readonly", "readonly");
        helper.style.position = "fixed";
        helper.style.opacity = "0";
        document.body.appendChild(helper);
        helper.select();
        const copied = document.execCommand("copy");
        helper.remove();
        if (!copied) throw new Error("浏览器未允许复制");
      }
      toast(`${label}已复制`);
    } catch (error) {
      toast(`复制失败：${error?.message || error}`);
    }
  }

  function createAgentProgress() {
    return AGENT_PHASES.map(([tool, detail], index) => ({
      tool,
      detail,
      status: index === 0 ? "active" : "pending",
    }));
  }

  function advanceAgentProgress(message) {
    const steps = message.progress || [];
    const activeIndex = steps.findIndex((step) => step.status === "active");
    if (activeIndex < 0 || activeIndex >= steps.length - 1) return false;
    steps[activeIndex].status = "done";
    steps[activeIndex + 1].status = "active";
    return true;
  }

  function renderAgentProgress(steps = []) {
    const activeIndex = steps.findIndex((step) => step.status === "active");
    const activeStep = activeIndex >= 0 ? steps[activeIndex] : steps[steps.length - 1];
    const stepNumber = activeIndex >= 0 ? activeIndex + 1 : steps.length;
    return `
      <div class="agent-progress">
        <div class="agent-progress-head"><span class="agent-spinner"></span><b>正在核对证据与条件</b><span class="agent-step-count">第 ${stepNumber} / ${steps.length} 步</span></div>
        <div class="agent-steps">
          <div class="agent-step active">
            <span class="agent-step-dot"></span>
            <div><b>${esc(activeStep?.tool || "正在组织回答")}</b><small>${esc(activeStep?.detail || "汇总证据并生成答案")}</small></div>
            <em>进行中</em>
          </div>
        </div>
      </div>
    `;
  }

  function updateAgentProgressDom(message) {
    const host = $("messages");
    const current = host?.querySelector(".agent-progress");
    if (!current) {
      renderMessages();
      return;
    }
    const template = document.createElement("template");
    template.innerHTML = renderAgentProgress(message.progress || []).trim();
    const next = template.content.firstElementChild;
    if (next) current.replaceWith(next);
    updateChatScrollbar();
  }

  function activeLoadingMessage() {
    return activeSession()?.messages?.find((message) => message.loading) || null;
  }

  function liveThinkingState() {
    const message = activeLoadingMessage();
    const steps = message?.progress?.length ? message.progress : createAgentProgress();
    const activeIndex = steps.findIndex((step) => step.status === "active");
    const doneCount = steps.filter((step) => step.status === "done").length;
    const activeStep = activeIndex >= 0 ? steps[activeIndex] : null;
    const progress = Math.min(96, Math.max(7, Math.round(((doneCount + (activeStep ? .62 : .12)) / steps.length) * 100)));
    const elapsed = message?.startedAt ? Math.max(0, Math.round((Date.now() - message.startedAt) / 1000)) : 0;
    return { message, steps, activeIndex, doneCount, activeStep, progress, elapsed };
  }

  function renderLiveThinkingPanel(host) {
    const { steps, doneCount, activeStep, progress, elapsed } = liveThinkingState();
    const card = document.createElement("div");
    card.className = "live-agent-card";
    card.innerHTML = `
      <div class="live-agent-head">
        <div class="live-orb" aria-hidden="true"></div>
        <div>
          <span class="live-kicker">适禾 · 证据核对</span>
          <h4>${esc(activeStep?.tool || "正在组织回答")}</h4>
          <p>${esc(activeStep?.detail || "智能体正在汇总检索结果并组织证据引用。")}</p>
        </div>
      </div>
      <div class="live-progress-track"><span class="live-progress-fill" style="width:${progress}%"></span></div>
      <div class="live-progress-meta"><span>${doneCount} / ${steps.length} 阶段完成</span><b>${progress}%</b></div>
      <div class="live-step-list live-step-list-current">
        <div class="live-step active">
          <i></i>
          <div><b>${esc(activeStep?.tool || "正在组织回答")}</b><small>${esc(activeStep?.detail || "汇总检索结果并组织证据引用")}</small></div>
          <em>进行中</em>
        </div>
      </div>
      <div class="live-foot"><span>系统正在完成分析流程</span><span>已用时 ${elapsed}s</span></div>
    `;
    host.appendChild(card);
  }

  function refreshLivePanel() {
    if (!state.running || !state.livePanelActive) return;
    const host = $("drawerContent");
    if (!host) return;
    const card = host.querySelector(".live-agent-card");
    if (!card) {
      host.innerHTML = "";
      renderLiveThinkingPanel(host);
      return;
    }
    const { steps, doneCount, activeStep, progress, elapsed } = liveThinkingState();
    const tool = activeStep?.tool || "正在组织回答";
    const detail = activeStep?.detail || "智能体正在汇总检索结果并组织证据引用。";
    const setText = (selector, text) => {
      const node = card.querySelector(selector);
      if (node && node.textContent !== text) node.textContent = text;
    };
    setText(".live-agent-head h4", tool);
    setText(".live-agent-head p", detail);
    const fill = card.querySelector(".live-progress-fill");
    if (fill && fill.style.width !== `${progress}%`) fill.style.width = `${progress}%`;
    const meta = card.querySelector(".live-progress-meta");
    if (meta) {
      const countNode = meta.querySelector("span");
      const percentNode = meta.querySelector("b");
      const countText = `${doneCount} / ${steps.length} 阶段完成`;
      const percentText = `${progress}%`;
      if (countNode && countNode.textContent !== countText) countNode.textContent = countText;
      if (percentNode && percentNode.textContent !== percentText) percentNode.textContent = percentText;
    }
    const step = card.querySelector(".live-step");
    if (step) {
      const titleNode = step.querySelector("b");
      const detailNode = step.querySelector("small");
      const stepDetail = activeStep?.detail || "汇总检索结果并组织证据引用";
      if (titleNode && titleNode.textContent !== tool) titleNode.textContent = tool;
      if (detailNode && detailNode.textContent !== stepDetail) detailNode.textContent = stepDetail;
    }
    const elapsedNode = card.querySelector(".live-foot span:last-child");
    const elapsedText = `已用时 ${elapsed}s`;
    if (elapsedNode && elapsedNode.textContent !== elapsedText) elapsedNode.textContent = elapsedText;
  }

  function searchUrl(title) {
    return `https://www.baidu.com/s?wd=${encodeURIComponent(title || "")}`;
  }

  function docIdCandidates(item = {}) {
    const ids = [];
    const add = (value) => {
      const text = String(value ?? "").trim();
      if (text) ids.push(text);
    };
    (Array.isArray(item.doc_ids) ? item.doc_ids : []).forEach(add);
    add(item.doc_id);
    [item.evidence_uid, item.chunk_uid, ...(Array.isArray(item.chunk_uids) ? item.chunk_uids : [])]
      .forEach((value) => {
        const match = String(value ?? "").match(/^(\d+)(?:_|$)/);
        if (match) add(match[1]);
      });
    return [...new Set(ids)];
  }

  function resolveDocTitle(item = {}) {
    const direct = String(item.doc_title || item.doc_titles?.[0] || "").trim();
    if (direct) return direct;
    for (const docId of docIdCandidates(item)) {
      const title = state.docTitles.get(String(docId));
      if (title) return title;
    }
    return "";
  }

  function resolveDocAuthor(item = {}) {
    const direct = String(item.doc_author || item.doc_authors?.[0] || "").trim();
    if (direct) return direct;
    for (const docId of docIdCandidates(item)) {
      const author = state.docAuthors.get(String(docId));
      if (author) return author;
    }
    return "";
  }

  function displayDocSource(item = {}) {
    const author = resolveDocAuthor(item);
    let title = resolveDocTitle(item);
    if (author) {
      for (const suffix of [`_${author}_专利`, `_${author}`, "_专利"]) {
        if (title.endsWith(suffix)) {
          title = title.slice(0, -suffix.length);
          break;
        }
      }
    }
    return title ? `${title}${author ? `_${author}` : ""}` : "";
  }

  function pageLabelFrom(item = {}) {
    const direct = String(item.pdf_page_label || "").trim();
    if (direct) return direct;
    const start = Number(item.pdf_page_start);
    const end = Number(item.pdf_page_end);
    if (!Number.isFinite(start) || start <= 0) return "";
    if (!Number.isFinite(end) || end < start) return `PDF 第 ${start} 页`;
    return start === end ? `PDF 第 ${start} 页` : `PDF 第 ${start}–${end} 页`;
  }

  function closeSourceDocument() {
    const dialog = $("sourceDocDialog");
    const image = $("sourceDocPageImage");
    const pdfHost = $("sourceDocPdf");
    const toolbar = $("sourceDocToolbar");
    sourceDocViewer.requestSeq += 1;
    if (image) image.removeAttribute("src");
    if (pdfHost) pdfHost.hidden = true;
    if (toolbar) toolbar.hidden = true;
    if (dialog?.open) dialog.close();
  }

  function showSourceDocPage(pageNumber) {
    const image = $("sourceDocPageImage");
    const loading = $("sourceDocLoading");
    const errorBox = $("sourceDocError");
    const pageStatus = $("sourceDocPageStatus");
    const prevBtn = $("sourceDocPrevBtn");
    const nextBtn = $("sourceDocNextBtn");
    const openLink = $("sourceDocOpenLink");
    if (!image || !loading || !errorBox || sourceDocViewer.pageCount < 1) return;

    const page = Math.max(1, Math.min(Number(pageNumber) || 1, sourceDocViewer.pageCount));
    sourceDocViewer.page = page;
    sourceDocViewer.requestSeq += 1;
    const requestSeq = sourceDocViewer.requestSeq;
    loading.hidden = false;
    errorBox.hidden = true;
    errorBox.textContent = "";
    if (pageStatus) pageStatus.textContent = `第 ${page} / ${sourceDocViewer.pageCount} 页`;
    if (prevBtn) prevBtn.disabled = page <= 1;
    if (nextBtn) nextBtn.disabled = page >= sourceDocViewer.pageCount;
    if (openLink) {
      openLink.href = `${sourceDocViewer.pdfUrl}#page=${page}&view=FitH`;
      openLink.hidden = false;
    }

    image.onload = () => {
      if (requestSeq !== sourceDocViewer.requestSeq) return;
      loading.hidden = true;
      errorBox.hidden = true;
    };
    image.onerror = () => {
      if (requestSeq !== sourceDocViewer.requestSeq) return;
      loading.hidden = true;
      errorBox.textContent = "该页渲染失败，可点击“新窗口打开”查看原始 PDF。";
      errorBox.hidden = false;
    };
    image.alt = `原始文献第 ${page} 页`;
    image.src = `/api/documents/${sourceDocViewer.docId}/pages/${page}.png`;
  }

  function changeSourceDocPage(delta) {
    if (sourceDocViewer.pageCount < 1) return;
    showSourceDocPage(sourceDocViewer.page + Number(delta || 0));
  }

  async function openSourceDocument(docId, { title = "", page = "" } = {}) {
    const targetId = Number(docId);
    const dialog = $("sourceDocDialog");
    const textHost = $("sourceDocText");
    const loading = $("sourceDocLoading");
    const errorBox = $("sourceDocError");
    const titleNode = $("sourceDocTitle");
    const metaNode = $("sourceDocMeta");
    const openLink = $("sourceDocOpenLink");
    const toolbar = $("sourceDocToolbar");
    const pdfHost = $("sourceDocPdf");
    const image = $("sourceDocPageImage");
    if (!dialog || !textHost || !loading || !errorBox || !titleNode || !metaNode || !toolbar || !pdfHost || !image) {
      toast("原文预览组件未就绪");
      return;
    }
    if (!Number.isFinite(targetId) || targetId <= 0) {
      toast("无法识别文献编号");
      return;
    }
    const pageMatch = String(page || "").match(/\d+/);
    const pageNumber = pageMatch ? Number(pageMatch[0]) : 0;
    titleNode.textContent = title || `文献 ${targetId}`;
    metaNode.textContent = "正在读取文献来源与页码信息…";
    loading.hidden = false;
    errorBox.hidden = true;
    errorBox.textContent = "";
    textHost.hidden = true;
    textHost.innerHTML = "";
    toolbar.hidden = true;
    pdfHost.hidden = true;
    image.removeAttribute("src");
    sourceDocViewer.docId = targetId;
    sourceDocViewer.pdfUrl = "";
    sourceDocViewer.page = pageNumber || 1;
    sourceDocViewer.pageCount = 0;
    sourceDocViewer.requestSeq += 1;
    if (openLink) {
      openLink.hidden = true;
      openLink.href = "#";
    }
    if (!dialog.open) dialog.showModal();
    let imageLoading = false;
    try {
      const sourceParams = new URLSearchParams();
      if (title) sourceParams.set("title", title);
      const sourceQuery = sourceParams.toString();
      const response = await fetch(`/api/documents/${targetId}/source${sourceQuery ? `?${sourceQuery}` : ""}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      titleNode.textContent = String(payload.title || title || `文献 ${targetId}`);
      const pdfPageCount = Math.max(0, Number(payload.pdf_page_count) || 0);
      metaNode.textContent = [
        payload.source_name,
        pageNumber ? `定位到第 ${pageNumber} 页` : "打开文档首页",
        payload.pdf_available && pdfPageCount ? `PDF 原文 · 共 ${pdfPageCount} 页` : (payload.pdf_available ? "PDF 原文" : "解析原文"),
      ].filter(Boolean).join(" · ");
      if (payload.pdf_available && payload.pdf_url) {
        if (!pdfPageCount) throw new Error("PDF 页数读取失败，请使用“新窗口打开”");
        sourceDocViewer.pdfUrl = payload.pdf_url;
        sourceDocViewer.pageCount = pdfPageCount;
        toolbar.hidden = false;
        pdfHost.hidden = false;
        imageLoading = true;
        showSourceDocPage(pageNumber || 1);
      } else {
        const chunks = Array.isArray(payload.text_chunks) ? payload.text_chunks : [];
        textHost.innerHTML = chunks.length
          ? chunks.map((chunk) => {
            const heading = Array.isArray(chunk.title_path) && chunk.title_path.length
              ? chunk.title_path.join(" / ")
              : (chunk.title || "正文");
            return `<article class="source-doc-chunk"><header><span>${esc(heading)}</span><span>${esc(chunk.page_label || "")} · ${esc(chunk.chunk_uid || "")}</span></header><p>${esc(chunk.content || "暂无可展示正文")}</p></article>`;
          }).join("")
          : '<div class="source-doc-error">该文献没有可用的 PDF，也未找到解析文本。</div>';
        textHost.hidden = false;
      }
    } catch (error) {
      errorBox.textContent = `原文读取失败：${String(error?.message || error)}`;
      errorBox.hidden = false;
    } finally {
      if (!imageLoading) loading.hidden = true;
    }
  }

  function hydrateEvidencePages(pages = {}) {
    let changed = false;
    state.sessions.forEach((session) => {
      const results = [session.lastResult, ...(session.messages || []).map((message) => message.result)];
      results.forEach((result) => {
        (result?.evidence || []).forEach((item) => {
          const page = pages[String(item.evidence_uid || "")] || {};
          const start = page.pdf_page_start ?? item.pdf_page_start;
          const end = page.pdf_page_end ?? item.pdf_page_end;
          const pageList = page.pdf_pages ?? item.pdf_pages;
          if (start === undefined || start === null) return;
          if (item.pdf_page_start !== start) { item.pdf_page_start = start; changed = true; }
          if (item.pdf_page_end !== end) { item.pdf_page_end = end; changed = true; }
          if (JSON.stringify(item.pdf_pages || []) !== JSON.stringify(pageList || [])) {
            item.pdf_pages = pageList || [];
            changed = true;
          }
          if (item.pdf_page_exact !== Boolean(page.pdf_page_exact ?? item.pdf_page_exact)) {
            item.pdf_page_exact = Boolean(page.pdf_page_exact ?? item.pdf_page_exact);
            changed = true;
          }
          if (item.page_status !== (page.page_status ?? item.page_status ?? "")) {
            item.page_status = page.page_status ?? item.page_status ?? "";
            changed = true;
          }
          const label = pageLabelFrom(item);
          if (label && item.pdf_page_label !== label) {
            item.pdf_page_label = label;
            changed = true;
          }
        });
      });
    });
    if (changed) saveSessions();
  }

  function hydrateDocTitles(documents = []) {
    const index = new Map();
    const authors = new Map();
    documents.forEach((doc) => {
      const id = String(doc?.doc_id ?? doc?.id ?? "").trim();
      const title = String(doc?.title ?? doc?.doc_title ?? "").trim();
      const author = String(doc?.author ?? doc?.doc_author ?? "").trim();
      if (id && title) index.set(id, title);
      if (id && author) authors.set(id, author);
    });
    if (index.size) state.docTitles = index;
    if (authors.size) state.docAuthors = authors;
    let changed = false;
    state.sessions.forEach((session) => {
      const results = [session.lastResult, ...(session.messages || []).map((message) => message.result)];
      results.forEach((result) => {
        (result?.evidence || []).forEach((item) => {
          const title = resolveDocTitle(item);
          const author = resolveDocAuthor(item);
          if (!title) return;
          if (!item.doc_title) { item.doc_title = title; changed = true; }
          if (!Array.isArray(item.doc_titles) || !item.doc_titles.length) { item.doc_titles = [title]; changed = true; }
          if (author && !item.doc_author) { item.doc_author = author; changed = true; }
          if (!Array.isArray(item.doc_ids) || !item.doc_ids.length) {
            const ids = docIdCandidates(item);
            if (ids.length) { item.doc_ids = ids; changed = true; }
          }
        });
      });
    });
    if (changed) saveSessions();
  }

  function activeSession() {
    return state.sessions.find((session) => session.id === state.activeId) || null;
  }

  function currentPanelResult() {
    return state.panelResult || activeSession()?.lastResult || null;
  }

  function panelScopeLabel() {
    if (!state.panelResult) return "最新一轮";
    return state.panelRound ? `历史第 ${state.panelRound} 轮` : "历史轮次";
  }

  function saveSessions() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
    } catch (_) {
      // localStorage 不可用时仍保留当前会话。
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
    } catch (_) {}
  }

  function loadSettings() {
    try {
      const raw = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      state.settings = {
        replayPlan: raw.replayPlan !== false,
        usePlanner: raw.usePlanner !== false,
        useSynth: raw.useSynth !== false,
      };
    } catch (_) {}
  }

  function isAdmin() {
    return state.role === "admin" || state.role === "superadmin";
  }

  function isSuperAdmin() {
    return state.role === "superadmin";
  }

  function showPermissionDenied() {
    const dialog = $("permissionDeniedDialog");
    const copy = $("permissionDeniedCopy");
    if (copy) {
      copy.textContent = state.role === "user"
        ? "当前为游客账户，只能进行问答和浏览图谱，不能访问或修改知识库数据。"
        : "当前为管理员只读账户，可以查看和检索，但不能导入、编辑、审核、删除或发布知识库数据。";
    }
    if (dialog && typeof dialog.showModal === "function") {
      if (!dialog.open) dialog.showModal();
      return;
    }
    if (dialog) dialog.setAttribute("open", "");
    toast("没有数据修改权限，请使用超级管理员账户");
  }

  function requireSuperAdmin() {
    if (isSuperAdmin()) return true;
    showPermissionDenied();
    return false;
  }

  function canAccessView(view) {
    const target = $(`view-${view}`);
    if (!target) return false;
    return target.dataset.access !== "admin" || isAdmin();
  }

  function applyRole() {
    const meta = ROLE_META[state.role] || ROLE_META.user;
    document.body.dataset.role = state.role;

    const roleSelect = $("roleSelect");
    if (roleSelect) {
      roleSelect.value = state.role;
      roleSelect.disabled = true;
      roleSelect.title = state.authenticated
        ? `当前账号：${state.displayName || state.username || meta.label}（${meta.label}）`
        : "当前登录身份";
    }
    const roleSwitch = $("roleSwitch");
    if (roleSwitch) {
      roleSwitch.title = state.authenticated
        ? `当前账号：${state.displayName || state.username || meta.label}（${state.username || meta.label}）`
        : "当前登录身份";
    }
    const roleAvatar = $("roleAvatar");
    if (roleAvatar) roleAvatar.textContent = meta.avatar;
    const kbRoleBadge = $("kbWorkspaceRoleBadge");
    if (kbRoleBadge) kbRoleBadge.textContent = isSuperAdmin() ? "超级管理员 · 可修改" : "管理员 · 只读";
    const kbWorkspaceKicker = $("kbWorkspaceKicker");
    if (kbWorkspaceKicker) kbWorkspaceKicker.textContent = isSuperAdmin() ? "知识运营 / 超级管理员" : "知识运营 / 管理员（只读）";

    document.querySelectorAll(".navbtn[data-access='admin']").forEach((button) => {
      button.hidden = !isAdmin();
    });
    document.querySelectorAll("[data-admin-only]").forEach((node) => {
      node.hidden = !isAdmin();
    });

    const graphRoleCopy = $("graphRoleCopy");
    if (graphRoleCopy) graphRoleCopy.textContent = meta.graphHint;
    if (!isAdmin()) {
      state.graph.depth = 1;
      toggleGraphPanel("");
      state.kb.revisionTarget = null;
      toggleKbImportPanel(false);
    }
    if (!isSuperAdmin()) {
      ["kbAssetEditDialog", "kbRiskReviewDialog", "kbDeleteDialog"].forEach((id) => {
        const dialog = $(id);
        if (dialog?.open && typeof dialog.close === "function") dialog.close();
      });
      state.kb.deleteTarget = null;
      state.kb.riskReviewTarget = null;
    }
    state.graph.payload = null;
    updateGraphMode();

    const activeView = document.querySelector(".view.active");
    const activeName = String(activeView?.id || "").replace(/^view-/, "");
    if (activeName === "graph" && !isAdmin()) {
      const detailBody = $("graphDetailBody");
      if (detailBody) {
        detailBody.innerHTML = `
          <div class="graph-detail-empty">
            <span class="graph-detail-seal">图</span>
            <h2>当前为游客视图</h2>
            <p>管理员来源标识已隐藏，正在重新读取公开的一跳关系。</p>
          </div>
        `;
      }
    }
    if (activeName && !canAccessView(activeName)) switchView("home");
    if (activeName === "graph" && state.graph.loaded) {
      loadGraphView().catch(() => {});
    }
  }

  function setLoginError(message = "") {
    const error = $("loginError");
    if (!error) return;
    error.textContent = message;
    error.hidden = !message;
  }

  function setLoginSubmitting(submitting, activeRole = "") {
    state.loginSubmitting = submitting;
    document.querySelectorAll("[data-experience-role]").forEach((button) => {
      const active = button.dataset.experienceRole === activeRole;
      const defaultLabel = button.dataset.experienceRole === "superadmin" ? "验证进入 →" : "进入 →";
      button.disabled = submitting;
      button.classList.toggle("is-entering", submitting && active);
      const label = button.querySelector(".login-experience-enter");
      if (label) label.textContent = submitting && active ? "正在进入…" : defaultLabel;
    });
  }

  function setSuperAdminLoginError(message = "") {
    const error = $("superAdminLoginError");
    if (!error) return;
    error.textContent = message;
    error.hidden = !message;
  }

  function openSuperAdminLogin() {
    const dialog = $("superAdminLoginDialog");
    const input = $("superAdminPassword");
    setLoginError("");
    setSuperAdminLoginError("");
    if (input) input.value = "";
    if (!dialog) return;
    if (typeof dialog.showModal === "function") {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute("open", "");
    }
    window.requestAnimationFrame(() => input?.focus());
  }

  function closeSuperAdminLogin() {
    if (state.loginSubmitting) return;
    const dialog = $("superAdminLoginDialog");
    const input = $("superAdminPassword");
    if (input) input.value = "";
    setSuperAdminLoginError("");
    if (dialog?.open && typeof dialog.close === "function") dialog.close();
    else dialog?.removeAttribute("open");
  }

  async function submitSuperAdminLogin(event) {
    event.preventDefault();
    if (state.loginSubmitting) return;
    const input = $("superAdminPassword");
    const password = String(input?.value || "");
    if (!password) {
      setSuperAdminLoginError("请输入超级管理员密码。");
      input?.focus();
      return;
    }
    setLoginError("");
    setSuperAdminLoginError("");
    setLoginSubmitting(true, "superadmin");
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: "superadmin01", password, role: "superadmin" }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || "超级管理员密码不正确。");
      }
      const dialog = $("superAdminLoginDialog");
      if (dialog?.open && typeof dialog.close === "function") dialog.close();
      else dialog?.removeAttribute("open");
      if (input) input.value = "";
      await enterAuthenticatedApp(payload);
      toast("已进入超级管理员工作区");
    } catch (error) {
      setSuperAdminLoginError(String(error?.message || "验证失败，请稍后重试。"));
      if (input) {
        input.focus();
        input.select();
      }
    } finally {
      setLoginSubmitting(false);
    }
  }

  function showLoginScreen(message = "") {
    state.authenticated = false;
    state.username = "";
    state.displayName = "";
    const superDialog = $("superAdminLoginDialog");
    if (superDialog?.open && typeof superDialog.close === "function") superDialog.close();
    else superDialog?.removeAttribute("open");
    setSuperAdminLoginError("");
    document.body.classList.remove("auth-ready");
    document.body.classList.add("auth-pending");
    const screen = $("loginScreen");
    if (screen) screen.setAttribute("aria-hidden", "false");
    setLoginError(message);
    setLoginSubmitting(false);
  }

  async function initializeAuthenticatedApp() {
    if (state.appInitialized) return;
    state.appInitialized = true;
    initChatScrollbar();
    loadSessions();

    try {
      const response = await fetch("/api/meta", { cache: "no-store" });
      const meta = await response.json();
      state.meta = meta;
      hydrateDocTitles(meta.documents || []);
      if (meta.default_location) state.meta.default_location = meta.default_location;
    } catch (error) {
      toast(`页面元数据加载失败：${error?.message || error}`);
    }

    try {
      const response = await fetch("/api/evidence-pages", { cache: "no-store" });
      const payload = await response.json();
      hydrateEvidencePages(payload.pages || {});
    } catch (error) {
      console.warn("证据页码加载失败", error);
    }

    await refreshHealth();
    await loadWeather(state.meta?.default_location || "北京市昌平区", { quiet: true, defaultOnly: true });
    renderAll();
  }

  async function enterAuthenticatedApp(session) {
    state.authenticated = true;
    state.role = ROLE_META[session.role] ? session.role : "user";
    state.username = String(session.username || "");
    state.displayName = String(session.display_name || state.username || ROLE_META[state.role].label);
    document.body.classList.remove("auth-pending");
    document.body.classList.add("auth-ready");
    const screen = $("loginScreen");
    if (screen) screen.setAttribute("aria-hidden", "true");
    applyRole();
    await initializeAuthenticatedApp();
  }

  async function enterExperienceAccount(role) {
    if (state.loginSubmitting || !ROLE_META[role]) return;
    if (role === "superadmin") {
      openSuperAdminLogin();
      return;
    }
    setLoginError("");
    setLoginSubmitting(true, role);
    try {
      const response = await fetch("/api/auth/enter", {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || `进入失败（HTTP ${response.status}）`);
      }
      await enterAuthenticatedApp(payload);
      toast(`已进入${ROLE_META[payload.role]?.label || "体验"}工作区`);
    } catch (error) {
      setLoginError(String(error?.message || "进入系统失败，请稍后重试。"));
    } finally {
      setLoginSubmitting(false);
    }
  }

  async function logoutCurrentAccount() {
    if (!state.authenticated) return;
    if (!window.confirm("确定退出当前账号吗？")) return;
    try {
      const response = await fetch("/api/auth/logout", {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      window.location.assign("/");
    } catch (error) {
      toast(`退出登录失败：${error?.message || error}`);
    }
  }

  async function syncRoleFromServer() {
    try {
      const response = await fetch("/api/session", {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (!payload.authenticated) {
        showLoginScreen();
        return payload;
      }
      if (ROLE_META[payload.role]) {
        state.role = payload.role;
        applyRole();
      }
      state.username = String(payload.username || "");
      state.displayName = String(payload.display_name || payload.username || "");
      applyRole();
      return payload;
    } catch (error) {
      console.warn("角色会话同步失败", error);
      showLoginScreen("会话校验失败，请检查服务后重新登录。");
      return null;
    }
  }

  async function loadAdminOverview() {
    if (!isAdmin()) return;
    const badge = $("adminBackendState");
    if (badge) {
      badge.textContent = "权限校验中";
      badge.className = "workspace-backend-state";
      badge.title = "";
    }
    try {
      const response = await fetch("/api/admin/overview", {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      if (badge) {
        badge.textContent = "后端权限已连接";
        badge.className = "workspace-backend-state is-ok";
        badge.title = `知识域：${payload.knowledge_domain || "未配置"}`;
      }
      renderKbReadiness(payload.readiness);
      if (payload.active_publication) {
        renderKbPublication({
          ...payload.active_publication,
          manifest: payload.release_manifest || payload.active_publication.manifest || null,
        });
      }
    } catch (error) {
      if (badge) {
        badge.textContent = "权限服务不可用";
        badge.className = "workspace-backend-state is-bad";
        badge.title = String(error?.message || error);
      }
    }
  }

  function renderKbReadiness(readiness) {
    const strip = $("kbReadinessStrip");
    if (!strip || !readiness) return;
    const status = String(readiness.status || "blocked");
    const labels = {
      ready: "运行链路就绪",
      degraded: "部分能力降级",
      blocked: "运行链路存在阻断",
    };
    const details = {
      ready: "知识库、图谱与在线检索依赖均已通过当前检查。",
      degraded: "核心页面可用，但存在非阻断组件异常或未配置项。",
      blocked: `阻断项：${(readiness.blocking_components || []).join("、") || "未知组件"}`,
    };
    strip.hidden = false;
    const dot = $("kbReadinessDot");
    if (dot) dot.className = `kb-readiness-dot is-${status}`;
    $("kbReadinessTitle").textContent = labels[status] || `运行状态：${status}`;
    $("kbReadinessText").textContent = `${details[status] || "状态未知。"} 检查时间 ${readiness.checked_at || "—"}`;
    const host = $("kbReadinessComponents");
    if (!host) return;
    host.innerHTML = (readiness.components || []).map((item) => {
      const tone = item.status || "configured";
      const optional = item.required === false ? " is-optional" : "";
      return `<span class="kb-readiness-item is-${esc(tone)}${optional}" title="${esc(item.detail || "")}"><i></i>${esc(item.label || item.key)} · ${esc({
        ready: "就绪",
        degraded: "降级",
        blocked: "阻断",
        configured: "已配置",
      }[tone] || tone)}</span>`;
    }).join("");
  }

  function setKbBadge(text, tone = "") {
    const badge = $("kbIndexState");
    if (!badge) return;
    badge.textContent = text;
    badge.className = "workspace-state" + (tone ? ` ${tone}` : "");
  }

  function renderKbSummary(payload) {
    const kb = state.kb;
    kb.summary = payload;
    const counts = payload?.counts || {};
    const dataset = payload?.dataset || {};
    const quality = payload?.quality || {};
    const severity = quality.severity || {};

    $("kbDocCount").textContent = fmtCount(counts.documents);
    $("kbSectionCount").textContent = fmtCount(counts.sections);
    $("kbChunkCount").textContent = fmtCount(counts.chunks);
    $("kbEvidenceCount").textContent = fmtCount(counts.evidence);
    $("kbFactCount").textContent = fmtCount(counts.facts);

    const version = String(dataset.version || "").trim();
    $("kbDatasetBadge").textContent = version ? `知识库 ${version}` : "知识库 v30";

    const high = Number(severity.high || 0);
    const medium = Number(severity.medium || 0);
    const auditTotal = Number(quality.audit_findings || high + medium || 0);
    const riskReview = payload?.risk_review || {};
    const activeHigh = Number(riskReview.active_high ?? high ?? 0);
    const activeMedium = Number(riskReview.active_medium ?? medium ?? 0);
    const clearedFindings = Number(riskReview.cleared_findings || 0);
    const openFindings = Number(riskReview.open_findings ?? activeHigh + activeMedium);
    const riskyDocs = Number(
      quality.documents_with_active_high_risk ?? quality.documents_with_high_risk ?? 0
    );
    const qualityStatus = String(quality.quality_status || "");
    const statusDot = $("kbHealthDot");

    $("kbAuditCount").textContent = fmtCount(auditTotal);
    $("kbRiskCount").textContent = fmtCount(riskyDocs);
    if (statusDot) {
      statusDot.className = "kb-health-dot" + (activeHigh > 0 ? " is-warn" : " is-ok");
    }
    $("kbQualityBadge").textContent = activeHigh > 0
      ? "索引完整 · 存在待复核边界风险"
      : (clearedFindings > 0 || qualityStatus === "complete" ? "索引完整 · 审计通过" : "知识索引已连接");
    const completed = String(quality.completed_at || "").trim();
    const draftCount = Number(payload?.drafts?.pending || 0);
    const draftNote = draftCount > 0
      ? `；管理草稿 ${fmtCount(draftCount)} 条待应用，当前 R13 仍使用已发布数据`
      : "";
    $("kbQualityText").textContent = activeHigh > 0
      ? `已载入 ${fmtCount(counts.documents)} 篇文献；仍有 ${fmtCount(activeHigh)} 条高风险、${fmtCount(activeMedium)} 条需复核记录待处理${draftNote}。`
      : clearedFindings > 0
        ? `已载入 ${fmtCount(counts.documents)} 篇文献；现有边界风险已完成人工复核并取消 ${fmtCount(clearedFindings)} 条提示，原始审计记录仍保留${draftNote}。`
      : `已载入 ${fmtCount(counts.documents)} 篇文献，共 ${fmtCount(counts.sections)} 个章节与 ${fmtCount(counts.evidence)} 条证据${completed ? `；构建完成于 ${completed}` : ""}${draftNote}。`;

    setKbBadge(
      draftCount > 0 && openFindings > 0
        ? `已连接 · ${fmtCount(draftCount)} 条待应用 · ${fmtCount(openFindings)} 条风险待处理`
        : draftCount > 0
          ? `已连接 · ${fmtCount(draftCount)} 条待应用`
          : (openFindings > 0 ? "已连接 · 待复核" : "索引已连接"),
      openFindings > 0 || draftCount > 0 ? "workspace-state-soft" : ""
    );
    if (payload?.publication) renderKbPublication(payload.publication);
  }

  function renderKbPublication(publication) {
    const kb = state.kb;
    if (!publication) return;
    kb.publication = publication;
    const isRelease = publication.source === "release";
    const activeRelease = $("kbActiveRelease");
    const activeMeta = $("kbActiveReleaseMeta");
    const dot = $("kbPublicationDot");
    const rollbackButton = $("kbRollbackBtn");
    if (activeRelease) {
      activeRelease.textContent = isRelease
        ? `活动版本：${publication.active_release_id || "未知发布"}`
        : "活动版本：基线 v30";
    }
    if (activeMeta) {
      const previous = publication.previous_release_id
        ? ` · 上一版本 ${publication.previous_release_id}`
        : "";
      const fingerprint = String(publication.manifest?.dataset_fingerprint || "").trim();
      const fingerprintText = fingerprint ? ` · 数据指纹 ${fingerprint.slice(0, 20)}…` : "";
      activeMeta.textContent = isRelease
        ? `${fmtCount(publication.document_count)} 篇文献 · 发布时间 ${publication.activated_at || "—"}${previous}${fingerprintText}`
        : `直接读取当前 v30 数据集${previous}${fingerprintText}`;
    }
    if (dot) dot.className = "kb-publication-dot" + (isRelease ? " is-release" : " is-baseline");
    if (rollbackButton) {
      rollbackButton.disabled = !isRelease || Boolean(kb.releaseAction);
      rollbackButton.title = isRelease
        ? `回滚到 ${publication.previous_release_id || "基线 v30"}`
        : "当前已是基线版本";
    }
  }

  function kbReleaseStateLabel(state) {
    return {
      prepared: "待发布",
      published: "已发布",
      building: "构建中",
      review_required: "待审核",
      failed: "构建失败",
    }[state] || (state || "未知状态");
  }

  function kbPublicationActionMeta(action) {
    return {
      publish: { label: "发布", tone: "publish" },
      rollback: { label: "回滚", tone: "rollback" },
      baseline: { label: "基线", tone: "baseline" },
    }[action] || { label: action || "操作", tone: "unknown" };
  }

  function renderKbReleaseHistory(rows = state.kb.releaseHistory) {
    const host = $("kbReleaseHistory");
    const count = $("kbReleaseHistoryCount");
    if (!host) return;
    const items = Array.isArray(rows) ? rows : [];
    if (count) count.textContent = items.length ? `最近 ${fmtCount(items.length)} 次` : "暂无记录";
    if (!items.length) {
      host.innerHTML = '<div class="kb-release-empty">暂无发布或回滚记录。首次切换活动版本后会在这里留痕。</div>';
      return;
    }
    host.innerHTML = items.map((row) => {
      const meta = kbPublicationActionMeta(String(row.action || ""));
      const release = row.release_id || "基线 v30";
      const previous = row.previous_release_id || "基线 v30";
      const targetIds = Array.isArray(row.target_doc_ids) ? row.target_doc_ids.map(Number).filter(Number.isFinite) : [];
      const sample = targetIds.length
        ? `#${targetIds.slice(0, 8).join(", #")}${targetIds.length > 8 ? ` 等 ${fmtCount(targetIds.length)} 篇` : ""}`
        : "无目标文献";
      const counts = row.validation?.counts || {};
      const validation = counts.documents || counts.evidence || counts.facts
        ? `文献 ${fmtCount(counts.documents)} · 证据 ${fmtCount(counts.evidence)} · 事实 ${fmtCount(counts.facts)}`
        : "未记录校验计数";
      return `
        <article class="kb-release-history-item">
          <div class="kb-release-history-item-top">
            <div>
              <b>${esc(meta.label)} · ${esc(release)}</b>
              <small>${esc(row.activated_at || "—")} · ${esc(row.activated_by || "未记录操作者")}</small>
            </div>
            <span class="kb-release-history-action is-${esc(meta.tone)}">${esc(meta.label)}</span>
          </div>
          <p>${esc(previous)} → ${esc(release)} · ${fmtCount(row.document_count || targetIds.length)} 篇目标文献</p>
          <div class="kb-release-history-meta">
            <span title="${esc(sample)}">${esc(sample)}</span>
            <span>${esc(validation)}</span>
          </div>
        </article>
      `;
    }).join("");
  }

  function kbReleaseMatchesFocus(row, focus = state.kb.releaseFocus) {
    if (!row || !focus) return false;
    if (focus.releaseId && String(row.release_id || "") === String(focus.releaseId)) return true;
    return focus.jobDocId !== null && focus.jobDocId !== undefined
      && Number(row.job_doc_id) === Number(focus.jobDocId);
  }

  function renderKbReleases(payload) {
    const kb = state.kb;
    const list = $("kbReleaseList");
    if (!list) return;
    kb.releases = Array.isArray(payload?.items) ? payload.items : [];
    if (Array.isArray(payload?.history)) kb.releaseHistory = payload.history;
    kb.releasesLoaded = true;
    if (payload?.active) renderKbPublication(payload.active);
    renderKbReleaseHistory();
    const active = payload?.active || kb.publication || {};
    const activeIsBaseline = active.source !== "release";
    const focus = kb.releaseFocus;
    const focusedRelease = focus ? kb.releases.find((row) => kbReleaseMatchesFocus(row, focus)) : null;
    const focusNotice = focus ? `
      <div class="kb-release-focus">
        <div>
          <b>${focusedRelease ? "已定位到对应发布" : "暂未找到对应发布"}</b>
          <span>导入任务 ${esc(focus.label || `#${focus.jobDocId ?? "—"}`)}${focusedRelease ? ` · ${esc(focusedRelease.release_id || "")}` : " · 可能仍在构建或已被替代"}</span>
        </div>
        <button type="button" data-release-clear>显示全部版本</button>
      </div>
    ` : "";
    const baseline = `
      <article class="kb-release-item${activeIsBaseline ? " is-active" : ""}">
        <div class="kb-release-item-top">
          <div><b>基线 v30</b><small>原始正式数据集</small></div>
          <span class="kb-release-state is-baseline">${activeIsBaseline ? "当前活动" : "可回滚"}</span>
        </div>
        <p>未启用发布工作区时直接读取的原始知识库版本。</p>
      </article>
    `;
    if (!kb.releases.length) {
      list.innerHTML = focusNotice + baseline + '<div class="kb-release-empty">暂无隔离 release。完成一次后台导入后会在这里出现待发布版本。</div>';
      return;
    }
    const orderedReleases = kb.releases
      .map((row, index) => ({ row, index, focused: kbReleaseMatchesFocus(row, focus) }))
      .sort((left, right) => Number(right.focused) - Number(left.focused) || left.index - right.index)
      .map((entry) => entry.row);
    list.innerHTML = focusNotice + baseline + orderedReleases.map((row) => {
      const activeRow = Boolean(row.active);
      const focusedRow = kbReleaseMatchesFocus(row, focus);
      const stateName = String(row.state || "");
      const counts = row.validation?.counts || {};
      const canPublish = row.activatable && !activeRow && !kb.releaseAction;
      const action = stateName === "published" ? "rollback" : "publish";
      const actionText = stateName === "published" ? "回滚到此版本" : "发布此版本";
      const diff = row.change_preview || null;
      const diffCount = (key) => Number(diff?.[key] || 0);
      const diffSample = (key, label) => {
        const ids = Array.isArray(diff?.[key]) ? diff[key].map(Number).filter(Number.isFinite) : [];
        if (!ids.length) return "";
        return ` · ${label} #${ids.slice(0, 5).join(", #")}${ids.length > 5 ? " …" : ""}`;
      };
      const diffText = diff
        ? `新增 ${fmtCount(diffCount("added_count"))} · 移除 ${fmtCount(diffCount("removed_count"))} · 保留 ${fmtCount(diffCount("retained_count"))}${diffSample("added_document_ids", "新增")}${diffSample("removed_document_ids", "移除")}`
        : "变更预览不可用";
      const diffHint = diff
        ? `相对当前在线版本的 ${fmtCount(diff.base_document_count || 0)} 篇文献`
        : "无法读取当前在线文献清单";
      const review = row.review || null;
      const reviewPending = Boolean(review?.required && !review?.applied);
      const reviewText = review
        ? `事实候选 ${fmtCount(review.total || 0)} · 待审 ${fmtCount(review.pending || 0)}${review.required ? (review.applied ? " · 已应用" : "") : " · 无需审核"}`
        : "未生成事实审核账本";
      const incremental = row.incremental_reuse && typeof row.incremental_reuse === "object"
        ? row.incremental_reuse
        : null;
      const extractedIds = Array.isArray(incremental?.extracted_doc_ids)
        ? incremental.extracted_doc_ids.map(Number).filter(Number.isFinite)
        : [];
      const incrementalText = incremental
        ? `复用 ${fmtCount(incremental.reused_document_count || 0)} 篇 · 本次抽取 ${fmtCount(incremental.extracted_document_count || 0)} 篇${extractedIds.length ? ` · #${extractedIds.slice(0, 5).join(", #")}${extractedIds.length > 5 ? " …" : ""}` : ""}`
        : "";
      const reviewButton = reviewPending
        ? `<button type="button" data-release-action="review" data-release-id="${esc(row.release_id)}">审核事实${review.pending ? ` ${fmtCount(review.pending)}` : ""}</button>`
        : "";
      const normalization = row.normalization_review || null;
      const normalizationPending = Boolean(normalization?.required && !normalization?.applied);
      const normalizationText = normalization
        ? `待确认 ${fmtCount(normalization.pending || 0)} · 共 ${fmtCount(normalization.total || 0)}${normalization.applied ? " · 已应用" : ""}`
        : "无待确认词项";
      const normalizationButton = normalizationPending
        ? `<button type="button" data-release-action="normalization" data-release-id="${esc(row.release_id)}">审核归一化${normalization.pending ? ` ${fmtCount(normalization.pending)}` : ""}</button>`
        : "";
      return `
        <article class="kb-release-item${activeRow ? " is-active" : ""}${focusedRow ? " is-target" : ""}"${focusedRow ? ' id="kbFocusedRelease"' : ""}>
          <div class="kb-release-item-top">
            <div><b>${esc(row.release_id || "未命名发布")}</b><small>任务文献 #${esc(row.job_doc_id ?? "—")} · ${fmtCount(row.target_document_count || 0)} 篇目标文献${focusedRow ? " · 当前定位" : ""}</small></div>
            <span class="kb-release-state is-${esc(stateName || "unknown")}">${activeRow ? "当前活动" : esc(kbReleaseStateLabel(stateName))}</span>
          </div>
          <p>文献 ${fmtCount(counts.documents)} · 证据 ${fmtCount(counts.evidence)} · 事实 ${fmtCount(counts.facts)} · 创建于 ${esc(row.created_at || "—")}</p>
          <div class="kb-release-diff${diff?.has_changes ? " is-changed" : " is-same"}" title="${esc(diffHint)}">
            <b>${diff?.has_changes ? "变更预览" : "版本范围"}</b>
            <span>${esc(diffText)}</span>
          </div>
          <div class="kb-release-diff${reviewPending ? " is-changed" : " is-same"}">
            <b>事实审核</b>
            <span>${esc(reviewText)}</span>
          </div>
          <div class="kb-release-diff${normalizationPending ? " is-changed" : " is-same"}">
            <b>归一化审核</b>
            <span>${esc(normalizationText)}</span>
          </div>
          ${incrementalText ? `
          <div class="kb-release-diff is-same">
            <b>增量范围</b>
            <span>${esc(incrementalText)}</span>
          </div>` : ""}
          <div class="kb-release-item-foot">
            <small>${esc(row.release_id || "")}</small>
            <div class="kb-release-item-actions">${normalizationButton}${reviewButton}${canPublish ? `<button type="button" data-release-action="${action}" data-release-id="${esc(row.release_id)}">${actionText}</button>` : (activeRow ? '<em>当前在线</em>' : (focusedRow ? '<em>已定位</em>' : ""))}</div>
          </div>
        </article>
      `;
    }).join("");
    if (focusedRelease) {
      window.requestAnimationFrame(() => {
        $("kbFocusedRelease")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
      });
    }
  }

  async function loadKbReleases({ force = false } = {}) {
    if (!isAdmin()) return null;
    const kb = state.kb;
    if (kb.releasesLoading) return null;
    if (!force && kb.releasesLoaded) return kb.releases;
    kb.releasesLoading = true;
    const list = $("kbReleaseList");
    const history = $("kbReleaseHistory");
    if (list) list.innerHTML = '<div class="kb-release-empty"><span class="kb-loading-orbit"></span>正在读取发布版本…</div>';
    if (history) history.innerHTML = '<div class="kb-release-empty"><span class="kb-loading-orbit"></span>正在读取操作记录…</div>';
    const historyCount = $("kbReleaseHistoryCount");
    if (historyCount) historyCount.textContent = "读取中";
    try {
      const response = await fetch("/api/admin/kb/releases", {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return null;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      renderKbReleases(payload);
      return payload;
    } catch (error) {
      if (list) list.innerHTML = `<div class="kb-release-empty is-error">${esc(String(error?.message || error))}</div>`;
      if (history) history.innerHTML = `<div class="kb-release-empty is-error">${esc(String(error?.message || error))}</div>`;
      if (historyCount) historyCount.textContent = "读取失败";
      return null;
    } finally {
      kb.releasesLoading = false;
    }
  }

  function toggleKbReleasePanel(forceOpen, focus = undefined) {
    const panel = $("kbReleasePanel");
    const button = $("kbReleasesBtn");
    if (!panel) return;
    const open = typeof forceOpen === "boolean" ? forceOpen : panel.hidden;
    if (focus !== undefined) state.kb.releaseFocus = focus;
    if (!open) state.kb.releaseFocus = null;
    panel.hidden = !open;
    button?.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) loadKbReleases({ force: focus !== undefined }).catch(() => {});
  }

  async function refreshAfterPublication(activePublication) {
    const kb = state.kb;
    kb.releasesLoaded = false;
    kb.releases = [];
    kb.releaseHistory = [];
    kb.releaseFocus = null;
    state.graph.loaded = false;
    state.graph.summary = null;
    state.graph.selected = null;
    state.graph.payload = null;
    state.graph.depth = 1;
    hideGraphSearch();
    renderKbPublication(activePublication);
    await loadKnowledgeBase({ force: true });
    if ($("kbReleasePanel") && !$("kbReleasePanel").hidden) {
      await loadKbReleases({ force: true });
    }
    if ($("view-graph")?.classList.contains("active")) {
      await loadGraphView({ force: true });
    }
  }

  async function publishKbRelease(releaseId) {
    if (!requireSuperAdmin() || !releaseId) return;
    if (!window.confirm(`确认将 ${releaseId} 发布为活动版本？\\n\\n系统会先完整校验并预热知识库与图谱；失败时继续使用当前版本。`)) return;
    const kb = state.kb;
    kb.releaseAction = releaseId;
    renderKbReleases({ active: kb.publication, items: kb.releases });
    showKbImportBanner("正在发布活动版本", `${releaseId} · 完整校验与索引预热可能需要数秒。`);
    try {
      const params = new URLSearchParams({ confirm: "true", actor: "超级管理员" });
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(releaseId)}/publish?${params.toString()}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      showKbImportBanner(
        payload.warning ? "发布完成，但存在登记同步警告" : "活动版本已切换",
        payload.warning || `${payload.active?.active_release_id || releaseId} 已生效；知识库与图谱已同步刷新。`,
        payload.warning ? "is-warn" : "is-ok"
      );
      toast("活动版本已切换");
      await refreshAfterPublication(payload.active);
    } catch (error) {
      showKbImportBanner("发布失败，当前版本未改变", String(error?.message || error), "is-error");
      toast(`发布失败：${error?.message || error}`);
    } finally {
      kb.releaseAction = "";
      renderKbReleases({ active: kb.publication, items: kb.releases });
    }
  }

  async function rollbackKbPublication(targetReleaseId = "") {
    if (!requireSuperAdmin()) return;
    const target = String(targetReleaseId || "").trim();
    const active = state.kb.publication || {};
    const targetLabel = target || active.previous_release_id || "基线 v30";
    if (!window.confirm(`确认回滚到 ${targetLabel}？\\n\\n系统会先校验目标版本并预热索引，成功后同时切换知识库与图谱。`)) return;
    const kb = state.kb;
    kb.releaseAction = target || "rollback";
    renderKbReleases({ active: kb.publication, items: kb.releases });
    showKbImportBanner("正在回滚活动版本", `${targetLabel} · 正在校验并预热目标索引。`);
    try {
      const params = new URLSearchParams({ confirm: "true", actor: "超级管理员" });
      if (target) params.set("target_release_id", target);
      const response = await fetch(`/api/admin/kb/publication/rollback?${params.toString()}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      showKbImportBanner(
        payload.warning ? "回滚完成，但存在登记同步警告" : "活动版本已回滚",
        payload.warning || `当前活动版本：${payload.active?.active_release_id || "基线 v30"}。`,
        payload.warning ? "is-warn" : "is-ok"
      );
      toast("活动版本已回滚");
      await refreshAfterPublication(payload.active);
    } catch (error) {
      showKbImportBanner("回滚失败，当前版本未改变", String(error?.message || error), "is-error");
      toast(`回滚失败：${error?.message || error}`);
    } finally {
      kb.releaseAction = "";
      renderKbReleases({ active: kb.publication, items: kb.releases });
    }
  }

  function renderKbListState(title, detail, { error = false, loading = false } = {}) {
    const list = $("kbDocumentList");
    if (!list) return;
    list.innerHTML = `
      <div class="kb-empty-state${error ? " is-error" : ""}">
        ${loading ? '<span class="kb-loading-orbit"></span>' : ""}
        <b>${esc(title)}</b>
        <p>${esc(detail)}</p>
      </div>
    `;
  }

  function riskCell(row) {
    const high = Number(row?.risk_high || 0);
    const medium = Number(row?.risk_medium || 0);
    const cleared = Number(row?.risk_cleared || 0);
    if (high > 0) {
      return `<span class="kb-doc-risk is-high" title="高风险审计 ${high} 条；中风险 ${medium} 条">高风险 ${high}</span>`;
    }
    if (medium > 0) {
      return `<span class="kb-doc-risk is-medium" title="中风险审计 ${medium} 条">需复核 ${medium}</span>`;
    }
    if (cleared > 0) {
      return `<span class="kb-doc-risk is-clear" title="原始审计 ${cleared} 条，已全部由人工复核取消">已核验</span>`;
    }
    return '<span class="kb-doc-risk is-clear" title="未发现边界审计风险">已核验</span>';
  }

  function highlightKbSearch(value, query) {
    const source = String(value || "");
    const needle = String(query || "").trim();
    if (!needle) return esc(source);
    const position = source.toLocaleLowerCase().indexOf(needle.toLocaleLowerCase());
    if (position < 0) return esc(source);
    return `${esc(source.slice(0, position))}<mark>${esc(source.slice(position, position + needle.length))}</mark>${esc(source.slice(position + needle.length))}`;
  }

  function renderKbAssetMatches(kb) {
    if (!kb.query || !kb.assetMatches.length) return "";
    const groups = [
      ["chunks", "文本块"],
      ["keypoints", "知识点"],
      ["evidence", "证据"],
      ["facts", "结构化事实"],
    ];
    const groupHtml = groups.map(([kind, label]) => {
      const rows = kb.assetMatches.filter((item) => item.kind === kind);
      if (!rows.length) return "";
      return `
        <section class="kb-asset-search-group">
          <div class="kb-asset-search-group-head"><b>${label}</b><em>${fmtCount(kb.assetMatchCounts[kind] || rows.length)} 条命中</em></div>
          ${rows.map((item) => `
            <button type="button" class="kb-asset-hit" data-kb-doc-id="${Number(item.doc_id)}" data-kb-search-kind="${esc(kind)}" data-kb-search-uid="${esc(item.uid || "")}" title="打开文献并定位到该${label}">
              <span class="kb-asset-hit-kind">${label}</span>
              <span class="kb-asset-hit-main">
                <b title="${esc(item.matched_value || item.text || "")}"><span class="kb-match-field">${esc(item.matched_field || "字段")}</span><span class="kb-match-equals">=</span>${esc(item.matched_value || item.text || "")}</b>
                <small>文献 #${Number(item.doc_id)} · ${esc(item.doc_title || "")}${item.page_label ? ` · ${esc(item.page_label)}` : ""}${item.context_label ? ` · ${esc(item.context_label)}` : ""} · ${esc(item.uid || "")}</small>
              </span>
              <span class="kb-asset-hit-open" aria-hidden="true">›</span>
            </button>
          `).join("")}
        </section>
      `;
    }).join("");
    return `
      <div class="kb-asset-search">
        <div class="kb-asset-search-head"><b>字段精确命中</b><small>共 ${fmtCount(kb.assetMatchTotal)} 条，展示前 ${fmtCount(kb.assetMatches.length)} 条</small></div>
        ${groupHtml}
        <div class="kb-asset-search-foot">仅当某个字段的完整值与检索词完全相等时命中；点击结果可打开对应文献并定位。</div>
      </div>
    `;
  }

  function renderKbDocuments() {
    const kb = state.kb;
    const list = $("kbDocumentList");
    if (!list) return;
    $("kbResultCount").textContent = kb.query
      ? `文献 ${fmtCount(kb.total)} 篇 · 字段精确命中 ${fmtCount(kb.assetMatchTotal)} 条`
      : `共 ${fmtCount(kb.total)} 篇`;
    $("kbPageInfo").textContent = `第 ${kb.page} / ${Math.max(1, kb.pages)} 页`;
    $("kbPrevBtn").disabled = kb.page <= 1;
    $("kbNextBtn").disabled = kb.page >= kb.pages;

    if (!kb.documents.length && !kb.assetMatches.length) {
      renderKbListState(
        kb.query ? "没有匹配的文献或内容" : "知识库暂无文献",
        kb.query ? "请输入某个字段的完整值，例如完整标题、UID、主体、客体、事件类型或证据原文。" : "请检查知识库数据目录与索引状态。"
      );
      return;
    }

    const documentHtml = kb.documents.map((row) => {
      const active = Number(kb.selectedId) === Number(row.doc_id);
      const source = String(row.source_name || "来源文件未登记");
      const pageHint = Number(row.pdf_page_max || 0) > 0 ? ` · ${row.pdf_page_max} 页` : "";
      const contentHits = Number(row.asset_match_count || 0);
      const contentHint = contentHits > 0 ? ` · 字段精确命中 ${fmtCount(contentHits)}` : "";
      const evidenceDelta = Number(row.draft_evidence_delta || 0);
      const factDelta = Number(row.draft_facts_delta || 0);
      const deltaMark = (value) => value ? `<sup>${value > 0 ? "+" : ""}${value}</sup>` : "";
      return `
        <button type="button" class="kb-doc-row${active ? " is-active" : ""}" data-kb-doc-id="${Number(row.doc_id)}" aria-pressed="${active}">
          <span class="kb-doc-main">
            <span class="kb-doc-titleline"><b title="${esc(row.title)}">${esc(row.title)}</b>${riskCell(row)}</span>
            <small title="${esc(source)}">#${Number(row.doc_id)} · ${esc(source)}${esc(pageHint)}${esc(contentHint)}</small>
          </span>
          <span class="kb-doc-assets" aria-label="章节 ${fmtCount(row.sections)}，文本块 ${fmtCount(row.chunks)}，证据 ${fmtCount(row.evidence)}，事实 ${fmtCount(row.facts)}">
            <em title="章节"><i>章</i>${fmtCount(row.sections)}</em>
            <em title="文本块"><i>块</i>${fmtCount(row.chunks)}</em>
            <em title="证据${evidenceDelta ? `，草稿 ${evidenceDelta > 0 ? "+" : ""}${evidenceDelta}` : ""}"><i>证</i>${fmtCount(row.evidence)}${deltaMark(evidenceDelta)}</em>
            <em title="事实${factDelta ? `，草稿 ${factDelta > 0 ? "+" : ""}${factDelta}` : ""}"><i>实</i>${fmtCount(row.facts)}${deltaMark(factDelta)}</em>
          </span>
          <span class="kb-doc-open" aria-hidden="true">›</span>
        </button>
      `;
    }).join("");
    const emptyDocumentHint = !kb.documents.length && kb.assetMatches.length
      ? '<div class="kb-inline-empty">文献标题未直接匹配，请从上方内容命中进入对应文献。</div>'
      : "";
    list.innerHTML = renderKbAssetMatches(kb) + emptyDocumentHint + documentHtml;
  }

  function renderKbDetailEmpty() {
    const body = $("kbDetailBody");
    if (!body) return;
    body.innerHTML = `
      <div class="kb-detail-empty">
        <span class="kb-detail-seal">证</span>
        <h2>选择一篇文献</h2>
        <p>查看章节层级、证据数量、结构化事实与原始来源信息。</p>
        <small>游客无法访问本页；管理员仅可只读查看。</small>
      </div>
    `;
  }

  function renderKbDetailLoading() {
    const body = $("kbDetailBody");
    if (!body) return;
    body.innerHTML = `
      <div class="kb-detail-empty">
        <span class="kb-loading-orbit"></span>
        <h2>正在读取文献详情</h2>
        <p>加载章节结构、证据预览与结构化事实…</p>
      </div>
    `;
  }

  function kbDraftActionLabel(action) {
    return {
      create: "新增草稿",
      update: "已修改",
      delete: "待删除",
    }[String(action || "")] || "草稿";
  }

  function kbAssetActions(kind, item) {
    const target = String(kind === "evidence" ? item.evidence_uid : item.fact_id || "");
    const draftId = String(item.draft_id || "");
    return `
      <span class="kb-record-actions">
        <button type="button" data-kb-asset-edit="${esc(kind)}" data-kb-asset-id="${esc(target)}">编辑</button>
        <button type="button" class="is-danger" data-kb-asset-delete="${esc(kind)}" data-kb-asset-id="${esc(target)}">删除</button>
        ${draftId ? `<button type="button" data-kb-draft-discard="${esc(draftId)}">撤销草稿</button>` : ""}
      </span>
    `;
  }

  function kbDraftBadge(item) {
    if (!item?.draft_action) return "";
    return `<span class="kb-draft-mark is-${esc(item.draft_action)}">${esc(kbDraftActionLabel(item.draft_action))}</span>`;
  }

  function kbFieldMatchBadge(item) {
    const fields = Array.isArray(item?.match_fields)
      ? item.match_fields.filter(Boolean)
      : [];
    if (!fields.length) return "";
    return `<span class="kb-field-match-badge">命中字段 · ${fields.map((field) => esc(field)).join(" / ")}</span>`;
  }

  function kbEvidenceContext(item) {
    const context = item?.context;
    if (!context || (!context.before && !context.after)) return "";
    return `
      <details class="kb-evidence-context">
        <summary>查看同块上下文 · 第 ${Number(context.sentence_index || 0)} / ${Number(context.sentence_count || 0)} 句</summary>
        <div class="kb-context-flow">
          ${context.before ? `<span class="is-before">${esc(context.before)}</span>` : ""}
          <mark>${esc(item.text || "")}</mark>
          ${context.after ? `<span class="is-after">${esc(context.after)}</span>` : ""}
        </div>
      </details>
    `;
  }

  function kbRiskStatusMeta(status) {
    return {
      pending: { label: "待审核", tone: "is-pending" },
      confirmed: { label: "已确认", tone: "is-confirmed" },
      false_positive: { label: "已标记误报", tone: "is-false-positive" },
      deferred: { label: "已暂缓", tone: "is-deferred" },
      resolved: { label: "已解决", tone: "is-resolved" },
      mixed: { label: "部分已审核", tone: "is-mixed" },
    }[String(status || "pending")] || { label: "待审核", tone: "is-pending" };
  }

  function kbRiskCard(group) {
    const severity = String(group.severity || "medium");
    const tone = severity === "high" ? "is-high" : severity === "medium" ? "is-medium" : "is-low";
    const severityLabel = severity === "high" ? "高风险" : severity === "medium" ? "需复核" : "审计提示";
    const review = group.review || { status: "pending" };
    const reviewMeta = kbRiskStatusMeta(review.status);
    const impact = group.impact || {};
    const members = Array.isArray(group.members) ? group.members : [];
    const evidenceUids = Array.isArray(impact.evidence_uids) ? impact.evidence_uids : [];
    const findingIds = (Array.isArray(group.member_finding_ids) ? group.member_finding_ids : [group.finding_id]).filter(Boolean);
    const reviewActions = [
      ["confirmed", "确认问题"],
      ["false_positive", "标记误报"],
      ["deferred", "暂缓处理"],
      ["resolved", "标记已解决"],
    ].map(([status, label]) => `
      <button type="button" class="kb-risk-review-btn is-${esc(status)}" data-kb-risk-review-status="${esc(status)}" data-kb-risk-group-id="${esc(group.group_id)}">${esc(label)}</button>
    `).join("");
    const location = [group.page_label, group.chunk_uid ? `文本块 ${group.chunk_uid}` : "文献级检查"].filter(Boolean).join(" · ");
    const detected = group.foreign_title
      ? `另一篇文章「${group.foreign_title}」`
      : (group.chunk_uid ? `异常文本块 ${group.chunk_uid}` : "文献级结构异常");
    return `
      <article class="kb-risk-card ${tone}" data-kb-risk-card="${esc(group.group_id)}">
        <header>
          <div class="kb-risk-heading">
            <span class="kb-risk-severity">${esc(severityLabel)}</span>
            <h3>${esc(group.title || "边界审计提示")}</h3>
            <span class="kb-risk-status ${esc(reviewMeta.tone)}">${esc(reviewMeta.label)}</span>
          </div>
          <em>${esc(location || "位置待核对")}</em>
        </header>
        <div class="kb-risk-found">
          <span>检测到</span>
          <b>${esc(detected)}</b>
        </div>
        <p class="kb-risk-cause">${esc(group.cause || "自动审计发现当前文本与文献边界可能不一致。")}</p>
        ${group.snippet ? `<blockquote class="kb-risk-snippet">${esc(group.snippet)}</blockquote>` : ""}
        <div class="kb-risk-impact" aria-label="影响范围">
          <div><span>受影响文本块</span><b>${fmtCount(impact.chunk_count || 0)}</b></div>
          <div><span>证据</span><b>${fmtCount(impact.evidence_count || 0)}</b></div>
          <div><span>结构化事实</span><b>${fmtCount(impact.fact_count || 0)}</b></div>
        </div>
        ${group.related_summary ? `<p class="kb-risk-related">${esc(group.related_summary)}</p>` : ""}
        <div class="kb-risk-suggestion"><b>处理建议</b><span>${esc(group.suggestion || "核对原文与来源映射，再记录人工审核结论。")}</span></div>
        ${review.note ? `<div class="kb-risk-review-note"><b>${esc(kbRiskStatusMeta(review.status).label)}</b><span>${esc(review.note)}</span>${review.reviewer ? `<small>${esc(review.reviewer)} · ${esc(review.reviewed_at || "")}</small>` : ""}</div>` : ""}
        ${evidenceUids.length ? `
          <details class="kb-risk-evidence-details">
            <summary>查看受影响证据 ${fmtCount(evidenceUids.length)} 条</summary>
            <div class="kb-source-links">
              ${evidenceUids.slice(0, 18).map((uid) => `<button type="button" data-kb-evidence-jump="${esc(uid)}">${esc(uid)}</button>`).join("")}
              ${evidenceUids.length > 18 ? `<span>另有 ${fmtCount(evidenceUids.length - 18)} 条</span>` : ""}
            </div>
          </details>
        ` : ""}
        <details class="kb-risk-raw-details">
          <summary>查看自动检测依据（${fmtCount(members.length)} 条）</summary>
          <div class="kb-risk-member-list">
            ${members.map((member) => `
              <div class="kb-risk-member">
                <span>${esc(member.severity === "high" ? "高风险" : "需复核")}</span>
                <code>${esc((member.flags || []).join(" · ") || "boundary_audit")}</code>
                ${member.page_label ? `<em>${esc(member.page_label)}</em>` : ""}
                ${member.snippet ? `<p>${esc(member.snippet)}</p>` : ""}
              </div>
            `).join("")}
          </div>
        </details>
        <div class="kb-risk-actions">
          <div class="kb-risk-inspect">
            ${group.chunk_uid ? `<button type="button" data-kb-risk-view-chunks="${esc(group.chunk_uid)}">查看文本块</button>` : ""}
            ${impact.evidence_count ? `<button type="button" data-kb-risk-view-evidence="${esc(group.chunk_uid || "")}">查看证据</button>` : ""}
            <button type="button" data-kb-risk-copy-findings="${esc(findingIds.join(","))}">复制审计 ID</button>
          </div>
          <div class="kb-risk-review-actions">${reviewActions}</div>
        </div>
        <small class="kb-risk-overlay-note">审核结论写入独立覆盖层；原始审计记录与知识库 JSONL 不会被改写。</small>
      </article>
    `;
  }

  function kbAssetBrowser(kind, total) {
    const kb = state.kb;
    const current = Number(kb.assetPage[kind] || 1);
    const pages = Math.max(1, Number(kb.assetPages[kind] || 1));
    const query = String(kb.assetQuery[kind] || "");
    const draftOnly = Boolean(kb.assetDraftOnly[kind]);
    const filtered = Boolean(query || draftOnly);
    const supportsDraft = kind === "evidence" || kind === "facts";
    const placeholder = {
      chunks: "精确匹配文本块 UID、章节标题或完整正文",
      keypoints: "精确匹配知识点 UID、完整摘要或事件类型",
      evidence: "精确匹配证据 UID、完整原文或事件类型",
      facts: "精确匹配事实 ID、主体、谓词或客体",
    }[kind] || "精确匹配当前资产字段值";
    return `
      <div class="kb-asset-browser">
        <form class="kb-asset-search" data-kb-asset-search="${esc(kind)}">
          <input name="q" value="${esc(query)}" maxlength="200" placeholder="${esc(placeholder)}">
          <button type="submit">查找</button>
          ${query ? `<button type="button" class="is-quiet" data-kb-asset-search-clear="${esc(kind)}">清除</button>` : ""}
        </form>
        ${supportsDraft ? `<button type="button" class="kb-asset-filter${draftOnly ? " is-active" : ""}" data-kb-asset-draft-toggle="${esc(kind)}" aria-pressed="${draftOnly}">仅看草稿</button>` : ""}
        <span class="kb-asset-page-status">${filtered ? `匹配 ${fmtCount(total)} 条 · ` : `共 ${fmtCount(total)} 条 · `}第 ${current} / ${pages} 页</span>
        <span class="kb-asset-page-actions">
          <button type="button" data-kb-asset-page-kind="${esc(kind)}" data-kb-asset-page="${current - 1}" ${current <= 1 ? "disabled" : ""}>上一页</button>
          <button type="button" data-kb-asset-page-kind="${esc(kind)}" data-kb-asset-page="${current + 1}" ${current >= pages ? "disabled" : ""}>下一页</button>
        </span>
      </div>
    `;
  }

  function renderKbDetail(doc, job = null) {
    const body = $("kbDetailBody");
    if (!body) return;
    const sections = Array.isArray(doc.sections_tree) ? doc.sections_tree : [];
    const assetsLoaded = Number(state.kb.assetDocId) === Number(doc.doc_id);
    const chunks = assetsLoaded
      ? state.kb.assetChunks
      : [];
    const keypoints = assetsLoaded
      ? state.kb.assetKeypoints
      : [];
    const evidence = assetsLoaded
      ? state.kb.assetEvidence
      : (Array.isArray(doc.evidence_preview) ? doc.evidence_preview : []);
    const facts = assetsLoaded
      ? state.kb.assetFacts
      : (Array.isArray(doc.facts_preview) ? doc.facts_preview : []);
    const chunksTotal = assetsLoaded ? Number(state.kb.assetChunksTotal || 0) : Number(doc.chunks || 0);
    const keypointsTotal = assetsLoaded ? Number(state.kb.assetKeypointsTotal || 0) : Number(doc.keypoints || 0);
    const evidenceTotal = assetsLoaded ? Number(state.kb.assetEvidenceTotal || 0) : Number(doc.evidence || evidence.length);
    const factsTotal = assetsLoaded ? Number(state.kb.assetFactsTotal || 0) : Number(doc.facts || facts.length);
    const docChunksTotal = Number(doc.chunks || 0);
    const docKeypointsTotal = Number(doc.keypoints || 0);
    const docEvidenceTotal = Number(doc.evidence || 0);
    const docFactsTotal = Number(doc.facts || 0);
    const chunksQuery = String(state.kb.assetQuery?.chunks || "");
    const keypointsQuery = String(state.kb.assetQuery?.keypoints || "");
    const evidenceQuery = String(state.kb.assetQuery?.evidence || "");
    const factsQuery = String(state.kb.assetQuery?.facts || "");
    const evidenceDraftOnly = Boolean(state.kb.assetDraftOnly?.evidence);
    const factsDraftOnly = Boolean(state.kb.assetDraftOnly?.facts);
    const hasEvidenceContext = evidence.some((item) => item?.context && (item.context.before || item.context.after));
    const draftCount = Number(doc?.draft_pending || 0);
    const riskSummary = doc.risk_summary && typeof doc.risk_summary === "object" ? doc.risk_summary : {};
    const rawHigh = Number(doc.risk_high_raw ?? riskSummary.high ?? doc.risk_high ?? 0);
    const rawMedium = Number(doc.risk_medium_raw ?? riskSummary.medium ?? doc.risk_medium ?? 0);
    const high = Number(doc.risk_active_high ?? riskSummary.active_high ?? doc.risk_high ?? 0);
    const medium = Number(doc.risk_active_medium ?? riskSummary.active_medium ?? doc.risk_medium ?? 0);
    const riskFindings = Array.isArray(doc.risk_findings) ? doc.risk_findings : [];
    const riskGroups = Array.isArray(doc.risk_groups) ? doc.risk_groups : [];
    const riskStatus = (item) => String(item?.review?.status || "pending");
    const activeRiskGroups = riskGroups.filter((item) => !["false_positive", "resolved"].includes(riskStatus(item)));
    const clearedRiskGroups = riskGroups.filter((item) => ["false_positive", "resolved"].includes(riskStatus(item)));
    const pendingRiskGroups = activeRiskGroups.filter((item) => riskStatus(item) === "pending").length;
    const reviewedRiskGroups = Number(riskSummary.reviewed_groups ?? Math.max(0, riskGroups.length - pendingRiskGroups));
    state.kb.riskGroups = riskGroups;
    const sourceName = String(doc.source_name || "");
    const jobStatus = String(job?.status || "active");
    const jobMeta = kbImportStatusMeta(jobStatus);
    const revisionHint = job?.revision_of
      ? ` · 旧版本 #${Number(job.revision_of)}`
      : "";
    const releaseHint = job?.release_id ? ` · 发布 ${esc(job.release_id)}` : "";

    let riskNote = "";
    if (high > 0) {
      riskNote = `<p class="kb-risk-note is-high">仍有 ${fmtCount(high)} 条高风险、${fmtCount(medium)} 条需复核记录待处理。优先核对跨文章拼接和来源映射；审核结论单独保存，不修改原始 JSONL。</p>`;
    } else if (medium > 0) {
      riskNote = `<p class="kb-risk-note">仍有 ${fmtCount(medium)} 条需复核记录待处理。审核结论单独保存，不修改原始 JSONL。</p>`;
    } else if (clearedRiskGroups.length > 0) {
      riskNote = `<p class="kb-risk-note is-clear">人工复核已完成，已取消 ${fmtCount(clearedRiskGroups.length)} 组风险提示。原始审计记录仍保留在覆盖层中，可追溯且未修改源数据。</p>`;
    }

    const sectionHtml = sections.length ? sections.map((section) => `
      <div class="kb-section-item" style="--depth:${Math.max(0, Math.min(Number(section.depth || 0), 5))}">
        <i></i><span title="${esc(section.title)}">${esc(section.title)}</span><em>${fmtCount(section.chunks)} 块</em>
      </div>
    `).join("") : '<div class="kb-inline-empty">该文献暂未记录章节结构。</div>';

    const chunksHtml = chunks.length ? chunks.map((item) => `
      <article class="kb-preview-card kb-asset-record kb-structure-record">
        <header><span>文本块 · ${esc(item.title || "未归属章节")}</span><span class="kb-record-head-meta">${kbFieldMatchBadge(item)}<code>${esc(item.chunk_uid || "")}</code></span></header>
        <p class="kb-record-fulltext">${esc(item.content || "暂无可展示文本")}</p>
        <div class="kb-record-idline">
          <button type="button" data-kb-copy="${esc(item.chunk_uid || "")}" data-kb-copy-label="文本块 UID">复制 UID</button>
          ${item.page_label ? `<span>${esc(item.page_label)}</span>` : ""}
          <span>${fmtCount(item.char_count)} 字符</span>
          <span>章节 #${Number(item.section_id || 0)}</span>
        </div>
        ${Array.isArray(item.title_path) && item.title_path.length ? `<small class="kb-record-path">${esc(item.title_path.join(" / "))}</small>` : ""}
      </article>
    `).join("") : `<div class="kb-inline-empty">${chunksQuery ? "没有匹配当前筛选条件的文本块。" : "该文献暂无文本块。"}</div>`;

    const keypointsHtml = keypoints.length ? keypoints.map((item) => `
      <article class="kb-preview-card kb-asset-record kb-structure-record">
        <header><span>${esc(item.event_type_name || "知识点")}</span><span class="kb-record-head-meta">${kbFieldMatchBadge(item)}<code>${esc(item.keypoint_uid || "")}</code></span></header>
        <p class="kb-record-fulltext">${esc(item.summary || "暂无可展示知识点摘要")}</p>
        <div class="kb-record-idline">
          <button type="button" data-kb-copy="${esc(item.keypoint_uid || "")}" data-kb-copy-label="知识点 UID">复制 UID</button>
          ${item.chunk_uid ? `<span>文本块 <code>${esc(item.chunk_uid)}</code></span>` : ""}
          ${item.page_label ? `<span>${esc(item.page_label)}</span>` : ""}
          ${Array.isArray(item.evidence_sentence_ids) && item.evidence_sentence_ids.length ? `<span>句 ${item.evidence_sentence_ids.join("、")}</span>` : ""}
        </div>
      </article>
    `).join("") : `<div class="kb-inline-empty">${keypointsQuery ? "没有匹配当前筛选条件的知识点。" : "该文献暂无知识点。"}</div>`;

    const evidenceHtml = evidence.length ? evidence.map((item) => `
      <article class="kb-preview-card kb-asset-record">
        <header><span>${esc(item.event_type_name || "证据单元")}</span><span class="kb-record-head-meta">${kbFieldMatchBadge(item)}${kbDraftBadge(item)}</span></header>
        <p>${esc(item.text || item.keypoint_summary || "暂无可展示证据文本")}</p>
        <div class="kb-record-idline">
          <code>${esc(item.evidence_uid || "")}</code>
          <button type="button" data-kb-copy="${esc(item.evidence_uid || "")}" data-kb-copy-label="证据 UID">复制 UID</button>
          ${item.page_label ? `<span>${esc(item.page_label)}</span>` : ""}
          ${item.chunk_uid ? `<span>文本块 <code>${esc(item.chunk_uid)}</code></span>` : ""}
        </div>
        ${item.keypoint_summary ? `<small class="kb-record-summary">${esc(item.keypoint_summary)}</small>` : ""}
        ${kbEvidenceContext(item)}
        ${kbAssetActions("evidence", item)}
      </article>
    `).join("") : `<div class="kb-inline-empty">${evidenceQuery || evidenceDraftOnly ? "没有匹配当前筛选条件的证据。" : "该文献暂无可展示证据。"}</div>`;

    const factsHtml = facts.length ? facts.map((item) => {
      const qualifierValues = Object.entries(item.qualifiers || {}).map(([key, value]) => `${key}:${value}`);
      const qualifierText = qualifierValues.length ? `条件 ${qualifierValues.join(" · ")}` : "未附加条件";
      return `
        <article class="kb-fact-card kb-asset-record">
          <header><span>结构化事实</span><span class="kb-record-head-meta">${kbFieldMatchBadge(item)}${kbDraftBadge(item)}</span></header>
          <div class="kb-fact-spo"><span>${esc(item.s || "—")}</span><b>${esc(item.p || "—")}</b><span>${esc(item.o || "—")}</span></div>
          <div class="kb-record-idline is-fact">
            <code>Fact #${esc(item.fact_id ?? "—")}</code>
            <button type="button" data-kb-copy="${esc(item.fact_id ?? "")}" data-kb-copy-label="事实 ID">复制 ID</button>
            <span>${esc(qualifierText)}</span>
            <span>${fmtCount(item.source_count)} 条来源</span>
          </div>
          ${Array.isArray(item.source_evidence_uids) && item.source_evidence_uids.length ? `
            <div class="kb-source-links">
              <span>来源证据</span>
              ${item.source_evidence_uids.map((uid) => `<button type="button" data-kb-evidence-jump="${esc(uid)}" title="在证据页中定位 ${esc(uid)}">${esc(uid)}</button>`).join("")}
            </div>
          ` : ""}
          ${kbAssetActions("facts", item)}
        </article>
      `;
    }).join("") : `<div class="kb-inline-empty">${factsQuery || factsDraftOnly ? "没有匹配当前筛选条件的结构化事实。" : "该文献暂无结构化事实。"}</div>`;

    const activeRiskCardsHtml = activeRiskGroups.length
      ? activeRiskGroups.map((item) => kbRiskCard(item)).join("")
      : '';
    const clearedRiskCardsHtml = clearedRiskGroups.length
      ? `<details class="kb-risk-raw-details"><summary>查看已取消的风险（${fmtCount(clearedRiskGroups.length)} 组）</summary><div class="kb-preview-list">${clearedRiskGroups.map((item) => kbRiskCard(item)).join("")}</div></details>`
      : '';
    const riskCardsHtml = activeRiskGroups.length
      ? activeRiskCardsHtml + clearedRiskCardsHtml
      : clearedRiskGroups.length
        ? '<div class="kb-inline-empty">当前没有待处理风险，已取消的风险仍可展开查看。</div>' + clearedRiskCardsHtml
        : (riskFindings.length
          ? '<div class="kb-inline-empty">风险分组暂不可用，请刷新页面后重试；原始审计记录仍然保留。</div>'
          : '<div class="kb-inline-empty">当前文献没有可展示的风险审计明细。</div>');

    const activeTab = ["sections", "chunks", "keypoints", "evidence", "facts", "risk"].includes(state.kb.detailTab)
      ? state.kb.detailTab
      : "sections";

    let activePaneHtml = "";
    if (activeTab === "sections") {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="sections">
          <div class="kb-pane-head"><div><b>章节结构</b><span>按原始文献层级恢复，保留 section_id 与 parent_section_id。点击上方“文本块”可继续查看章节落块内容。</span></div></div>
          <div class="kb-section-list">${sectionHtml}</div>
        </section>
      `;
    } else if (activeTab === "chunks") {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="chunks">
          <div class="kb-pane-head">
            <div><b>文本块</b><span>${chunksQuery ? `关键词命中 ${fmtCount(chunksTotal)} 条，当前第 ${state.kb.assetPage.chunks} / ${state.kb.assetPages.chunks} 页` : `当前展示 ${Math.min(20, chunks.length)} / ${fmtCount(docChunksTotal)} 条`}；文本块保留章节归属、页码与完整正文。</span></div>
          </div>
          ${kbAssetBrowser("chunks", chunksTotal)}
          <div class="kb-preview-list">${chunksHtml}</div>
        </section>
      `;
    } else if (activeTab === "keypoints") {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="keypoints">
          <div class="kb-pane-head">
            <div><b>知识点</b><span>${keypointsQuery ? `关键词命中 ${fmtCount(keypointsTotal)} 条，当前第 ${state.kb.assetPage.keypoints} / ${state.kb.assetPages.keypoints} 页` : `当前展示 ${Math.min(20, keypoints.length)} / ${fmtCount(docKeypointsTotal)} 条`}；知识点来自文本块抽取，并保留所属文本块与页码。</span></div>
          </div>
          ${kbAssetBrowser("keypoints", keypointsTotal)}
          <div class="kb-preview-list">${keypointsHtml}</div>
        </section>
      `;
    } else if (activeTab === "evidence") {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="evidence">
          <div class="kb-pane-head">
            <div><b>证据单元</b><span>${evidenceQuery || evidenceDraftOnly ? `${evidenceDraftOnly ? "草稿筛选" : "关键词命中"} ${fmtCount(evidenceTotal)} 条，当前第 ${state.kb.assetPage.evidence} / ${state.kb.assetPages.evidence} 页` : `当前展示 ${Math.min(20, evidence.length)} / ${fmtCount(docEvidenceTotal)} 条`}；编辑只写入管理草稿，不改动 R13 与原始索引。</span></div>
            <div class="kb-pane-actions">
              ${hasEvidenceContext ? '<button type="button" class="kb-pane-action is-quiet" data-kb-context-toggle="open">展开上下文</button><button type="button" class="kb-pane-action is-quiet" data-kb-context-toggle="close">收起</button>' : ""}
              <button type="button" class="kb-pane-action" data-kb-new-asset="evidence">新增证据</button>
            </div>
          </div>
          ${kbAssetBrowser("evidence", evidenceTotal)}
          <div class="kb-preview-list">${evidenceHtml}</div>
        </section>
      `;
    } else if (activeTab === "facts") {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="facts">
          <div class="kb-pane-head">
            <div><b>结构化事实</b><span>${factsQuery || factsDraftOnly ? `${factsDraftOnly ? "草稿筛选" : "关键词命中"} ${fmtCount(factsTotal)} 条，当前第 ${state.kb.assetPage.facts} / ${state.kb.assetPages.facts} 页` : `当前展示 ${Math.min(20, facts.length)} / ${fmtCount(docFactsTotal)} 条`}；来源证据与限定条件会在草稿中一并校验。</span></div>
            <button type="button" class="kb-pane-action" data-kb-new-asset="facts">新增事实</button>
          </div>
          ${kbAssetBrowser("facts", factsTotal)}
          <div class="kb-preview-list">${factsHtml}</div>
        </section>
      `;
    } else {
      activePaneHtml = `
        <section class="kb-detail-pane is-active" data-kb-detail-pane="risk">
          <div class="kb-pane-head"><div><b>风险与边界审计</b><span>自动审计负责定位，人工审核负责定性。同一根因会合并展示，审核结论写入独立覆盖层，不在管理页静默删除原文。</span></div></div>
          <div class="kb-risk-summary-grid">
            <div class="${rawHigh ? "is-high" : ""}"><span>原始高风险记录</span><b>${fmtCount(rawHigh)}</b><small>自动审计</small></div>
            <div class="${rawMedium ? "is-medium" : ""}"><span>原始需复核记录</span><b>${fmtCount(rawMedium)}</b><small>自动审计</small></div>
            <div class="${pendingRiskGroups ? "is-pending" : "is-clear"}"><span>待人工审核</span><b>${fmtCount(pendingRiskGroups)}</b><small>按根因合并</small></div>
            <div class="${clearedRiskGroups.length ? "is-reviewed" : ""}"><span>已取消</span><b>${fmtCount(clearedRiskGroups.length)}</b><small>人工复核</small></div>
          </div>
          ${riskNote}
          <div class="kb-preview-list">${riskCardsHtml}</div>
        </section>
      `;
    }

    const detailSwitches = [
      { key: "sections", order: "01", label: "章节", value: fmtCount(doc.sections), hint: "层级结构" },
      { key: "chunks", order: "02", label: "文本块", value: fmtCount(docChunksTotal), hint: "原文分段" },
      { key: "keypoints", order: "03", label: "知识点", value: fmtCount(docKeypointsTotal), hint: "抽取要点" },
      { key: "evidence", order: "04", label: "证据", value: fmtCount(docEvidenceTotal), hint: "可引用原文" },
      { key: "facts", order: "05", label: "结构化事实", value: fmtCount(docFactsTotal), hint: "条件与来源" },
      { key: "risk", order: "06", label: "风险", value: pendingRiskGroups ? `待审 ${fmtCount(pendingRiskGroups)}` : high ? `高 ${fmtCount(high)}` : medium ? `中 ${fmtCount(medium)}` : clearedRiskGroups.length ? `已取消 ${fmtCount(clearedRiskGroups.length)}` : "通过", hint: pendingRiskGroups ? "人工定性" : clearedRiskGroups.length ? "复核完成" : "审核独立保存", tone: pendingRiskGroups || high ? "is-high" : medium ? "is-medium" : "is-clear" },
    ];

    body.innerHTML = `
      <header class="kb-asset-head">
        <div class="kb-asset-copy">
          <div class="kb-asset-kicker">
            <span>文献 #${Number(doc.doc_id)}</span>
            <span class="kb-import-status is-${jobMeta.tone}">${esc(jobMeta.label)}</span>
          </div>
          <h2>${esc(doc.title || doc.source_name || "未命名文献")}</h2>
          <p class="kb-asset-source">${esc(doc.source_name || "来源文件未登记")}</p>
          <div class="kb-asset-meta">
            <span>${fmtCount(doc.pdf_page_max)} 页</span>
            <span>${fmtCount(doc.characters)} 字符</span>
            <span>doc_id #${Number(doc.doc_id)}${revisionHint}${releaseHint}</span>
            ${job?.published_at ? `<span>上线于 ${esc(job.published_at)}</span>` : ""}
            ${draftCount ? `<span class="kb-draft-count">${fmtCount(draftCount)} 条草稿待应用</span>` : ""}
          </div>
        </div>
        <div class="kb-asset-actions">
          <button type="button" class="kb-asset-action" data-kb-revision-doc-id="${Number(doc.doc_id)}" data-kb-revision-file="${esc(sourceName)}">导入新版本</button>
          <button type="button" class="kb-asset-action is-danger" data-kb-delete-doc-id="${Number(doc.doc_id)}" data-kb-delete-title="${esc(doc.title || sourceName || `文献 #${doc.doc_id}`)}" title="活动或待发布文献需通过发布管理切换版本">移出知识库</button>
        </div>
      </header>

      <div class="kb-detail-switcher" role="tablist" aria-label="文献详情分类">
        ${detailSwitches.map((item) => `
          <button type="button" role="tab" aria-controls="kbDetailPane" aria-selected="${activeTab === item.key}" class="kb-detail-switch${activeTab === item.key ? " is-active" : ""}${item.tone ? ` ${item.tone}` : ""}" data-kb-detail-tab="${item.key}">
            <span class="kb-detail-switch-top"><i>${item.order}</i><span>${item.label}</span></span>
            <b>${item.value}</b>
            <small>${item.hint}</small>
          </button>
        `).join("")}
      </div>

      <div class="kb-detail-stage" id="kbDetailPane">
        ${activePaneHtml}
      </div>
    `;
  }

  async function loadKbDocuments({ page = state.kb.page, quiet = false } = {}) {
    if (!isAdmin()) return null;
    const kb = state.kb;
    const requestId = ++kb.requestSeq;
    const params = new URLSearchParams({
      q: kb.query,
      page: String(Math.max(1, Number(page) || 1)),
      page_size: String(kb.pageSize),
      sort: kb.sort,
    });
    if (!quiet) {
      renderKbListState(
        "正在检索知识库",
        kb.query
          ? "检索词需与标题、UID、主体、客体、事件类型或证据原文等字段的完整值完全相等；首次内容检索需要建立索引，可能稍慢…"
          : "按标题、文件名或编号匹配，并读取分页统计…",
        { loading: true }
      );
      setKbBadge("文献读取中");
    }
    try {
      const response = await fetch(`/api/admin/kb/documents?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return null;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      if (requestId !== kb.requestSeq) return null;
      kb.documents = Array.isArray(payload.items) ? payload.items : [];
      kb.assetMatches = Array.isArray(payload.asset_matches) ? payload.asset_matches : [];
      kb.assetMatchCounts = payload.asset_match_counts && typeof payload.asset_match_counts === "object"
        ? payload.asset_match_counts
        : {};
      kb.assetMatchTotal = Number(payload.asset_match_total || 0);
      kb.total = Number(payload.pagination?.total || 0);
      kb.page = Number(payload.pagination?.page || 1);
      kb.pages = Number(payload.pagination?.pages || 1);
      kb.pageSize = Number(payload.pagination?.page_size || kb.pageSize);
      kb.loaded = true;
      kb.error = "";
      renderKbDocuments();
      setKbBadge(kb.total ? "真实数据" : "无匹配结果");
      return payload;
    } catch (error) {
      if (requestId !== kb.requestSeq) return null;
      kb.error = String(error?.message || error);
      renderKbListState("知识库读取失败", kb.error, { error: true });
      setKbBadge("读取失败");
      throw error;
    }
  }

  async function loadKnowledgeBase({ force = false, preserveSelection = false } = {}) {
    if (!isAdmin()) return;
    const kb = state.kb;
    if (kb.loading) return;
    kb.loading = true;
    kb.error = "";
    $("kbRefreshBtn").disabled = true;
    try {
      if (force || !kb.summary) {
        const response = await fetch("/api/admin/kb/summary", {
          cache: "no-store",
          credentials: "same-origin",
        });
        if (response.status === 403) {
          toast("管理员会话已失效，请重新登录");
          await syncRoleFromServer();
          applyRole();
          return;
        }
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
        renderKbSummary(payload);
      }
      if (force && !preserveSelection) {
        kb.selectedId = null;
        kb.detail = null;
        renderKbDetailEmpty();
      }
      await loadKbImportSummary();
      await loadKbDocuments({ page: force ? 1 : kb.page });
    } catch (error) {
      kb.error = String(error?.message || error);
      renderKbListState("知识库数据未连接", kb.error, { error: true });
      setKbBadge("数据未连接");
      const dot = $("kbHealthDot");
      if (dot) dot.className = "kb-health-dot is-bad";
      $("kbQualityBadge").textContent = "知识库数据不可用";
      $("kbQualityText").textContent = kb.error;
    } finally {
      kb.loading = false;
      $("kbRefreshBtn").disabled = false;
    }
  }

  async function refreshKnowledgeBase() {
    const selectedId = Number(state.kb.selectedId || 0);
    const refreshTarget = Number.isFinite(selectedId) && selectedId > 0 ? selectedId : null;
    await loadKnowledgeBase({ force: true, preserveSelection: Boolean(refreshTarget) });
    if (refreshTarget && Number(state.kb.selectedId) === refreshTarget) {
      await loadKbDocument(refreshTarget, { preserveTab: true, quiet: true });
    }
  }

  async function loadKbDocument(docId, { preserveTab = false, quiet = false } = {}) {
    if (!isAdmin()) return;
    const kb = state.kb;
    const targetId = Number(docId);
    if (!Number.isFinite(targetId)) return;
    kb.selectedId = targetId;
    if (!preserveTab) kb.detailTab = "sections";
    if (!preserveTab) {
      kb.assetQuery = { chunks: "", keypoints: "", evidence: "", facts: "" };
      kb.assetPage = { chunks: 1, keypoints: 1, evidence: 1, facts: 1 };
      kb.assetPages = { chunks: 1, keypoints: 1, evidence: 1, facts: 1 };
      kb.assetDraftOnly = { evidence: false, facts: false };
      kb.assetChunks = [];
      kb.assetKeypoints = [];
      kb.assetEvidence = [];
      kb.assetFacts = [];
      kb.assetChunksTotal = 0;
      kb.assetKeypointsTotal = 0;
      kb.assetEvidenceTotal = 0;
      kb.assetFactsTotal = 0;
    }
    kb.detailLoading = true;
    kb.detailJob = null;
    renderKbDocuments();
    if (!quiet) renderKbDetailLoading();
    const requestId = ++kb.detailSeq;
    try {
      const jobRequest = fetch(`/api/admin/kb/import/jobs/${targetId}`, {
        cache: "no-store",
        credentials: "same-origin",
      }).then((response) => response.ok ? response.json() : null).catch(() => null);
      const chunksParams = new URLSearchParams({
        page: String(kb.assetPage.chunks || 1),
        page_size: String(kb.assetPageSize),
        q: kb.assetQuery.chunks || "",
      });
      const keypointsParams = new URLSearchParams({
        page: String(kb.assetPage.keypoints || 1),
        page_size: String(kb.assetPageSize),
        q: kb.assetQuery.keypoints || "",
      });
      const evidenceParams = new URLSearchParams({
        page: String(kb.assetPage.evidence || 1),
        page_size: String(kb.assetPageSize),
        q: kb.assetQuery.evidence || "",
        draft_only: kb.assetDraftOnly.evidence ? "true" : "false",
      });
      const factsParams = new URLSearchParams({
        page: String(kb.assetPage.facts || 1),
        page_size: String(kb.assetPageSize),
        q: kb.assetQuery.facts || "",
        draft_only: kb.assetDraftOnly.facts ? "true" : "false",
      });
      const [response, chunksResponse, keypointsResponse, evidenceResponse, factsResponse] = await Promise.all([
        fetch(`/api/admin/kb/documents/${targetId}?preview_limit=8`, {
          cache: "no-store",
          credentials: "same-origin",
        }),
        fetch(`/api/admin/kb/documents/${targetId}/chunks?${chunksParams.toString()}`, {
          cache: "no-store",
          credentials: "same-origin",
        }),
        fetch(`/api/admin/kb/documents/${targetId}/keypoints?${keypointsParams.toString()}`, {
          cache: "no-store",
          credentials: "same-origin",
        }),
        fetch(`/api/admin/kb/documents/${targetId}/evidence?${evidenceParams.toString()}`, {
          cache: "no-store",
          credentials: "same-origin",
        }),
        fetch(`/api/admin/kb/documents/${targetId}/facts?${factsParams.toString()}`, {
          cache: "no-store",
          credentials: "same-origin",
        }),
      ]);
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      const [payload, chunksPayload, keypointsPayload, evidencePayload, factsPayload] = await Promise.all([
        response.json().catch(() => ({})),
        chunksResponse.json().catch(() => ({})),
        keypointsResponse.json().catch(() => ({})),
        evidenceResponse.json().catch(() => ({})),
        factsResponse.json().catch(() => ({})),
      ]);
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      if (!chunksResponse.ok) throw new Error(chunksPayload.detail || `HTTP ${chunksResponse.status}`);
      if (!keypointsResponse.ok) throw new Error(keypointsPayload.detail || `HTTP ${keypointsResponse.status}`);
      if (!evidenceResponse.ok) throw new Error(evidencePayload.detail || `HTTP ${evidenceResponse.status}`);
      if (!factsResponse.ok) throw new Error(factsPayload.detail || `HTTP ${factsResponse.status}`);
      if (requestId !== kb.detailSeq || kb.selectedId !== targetId) return;
      const jobPayload = await jobRequest;
      if (requestId !== kb.detailSeq || kb.selectedId !== targetId) return;
      kb.detail = payload;
      kb.detailJob = jobPayload?.document || null;
      kb.assetDocId = targetId;
      kb.assetChunks = Array.isArray(chunksPayload.items) ? chunksPayload.items : [];
      kb.assetKeypoints = Array.isArray(keypointsPayload.items) ? keypointsPayload.items : [];
      kb.assetEvidence = Array.isArray(evidencePayload.items) ? evidencePayload.items : [];
      kb.assetFacts = Array.isArray(factsPayload.items) ? factsPayload.items : [];
      kb.assetChunksTotal = Number(chunksPayload.pagination?.total || 0);
      kb.assetKeypointsTotal = Number(keypointsPayload.pagination?.total || 0);
      kb.assetEvidenceTotal = Number(evidencePayload.pagination?.total || 0);
      kb.assetFactsTotal = Number(factsPayload.pagination?.total || 0);
      kb.assetPage.chunks = Number(chunksPayload.pagination?.page || 1);
      kb.assetPage.keypoints = Number(keypointsPayload.pagination?.page || 1);
      kb.assetPage.evidence = Number(evidencePayload.pagination?.page || 1);
      kb.assetPage.facts = Number(factsPayload.pagination?.page || 1);
      kb.assetPages.chunks = Number(chunksPayload.pagination?.pages || 1);
      kb.assetPages.keypoints = Number(keypointsPayload.pagination?.pages || 1);
      kb.assetPages.evidence = Number(evidencePayload.pagination?.pages || 1);
      kb.assetPages.facts = Number(factsPayload.pagination?.pages || 1);
      renderKbDetail(payload, kb.detailJob);
    } catch (error) {
      if (requestId !== kb.detailSeq) return;
      const message = String(error?.message || error);
      $("kbDetailBody").innerHTML = `
        <div class="kb-detail-empty">
          <span class="kb-detail-seal">!</span>
          <h2>文献详情读取失败</h2>
          <p>${esc(message)}</p>
        </div>
      `;
      toast(`文献 #${targetId} 读取失败：${message}`);
    } finally {
      if (requestId === kb.detailSeq) kb.detailLoading = false;
    }
  }

  async function loadKbAssetPage(kind, { page = null, query = null, draftOnly = null } = {}) {
    if (!isAdmin() || !state.kb.selectedId || !["chunks", "keypoints", "evidence", "facts"].includes(kind)) return;
    const kb = state.kb;
    if (kb.assetLoading) return;
    const targetId = Number(kb.selectedId);
    if (query !== null) kb.assetQuery[kind] = String(query || "").trim();
    if (draftOnly !== null) kb.assetDraftOnly[kind] = Boolean(draftOnly);
    if (page !== null) kb.assetPage[kind] = Math.max(1, Number(page) || 1);
    const params = new URLSearchParams({
      page: String(kb.assetPage[kind] || 1),
      page_size: String(kb.assetPageSize),
      q: kb.assetQuery[kind] || "",
    });
    if (kind === "evidence" || kind === "facts") {
      params.set("draft_only", kb.assetDraftOnly[kind] ? "true" : "false");
    }
    kb.assetLoading = true;
    try {
      const response = await fetch(
        `/api/admin/kb/documents/${targetId}/${kind}?${params.toString()}`,
        { cache: "no-store", credentials: "same-origin" }
      );
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      if (Number(kb.selectedId) !== targetId) return;
      if (kind === "chunks") {
        kb.assetChunks = Array.isArray(payload.items) ? payload.items : [];
        kb.assetChunksTotal = Number(payload.pagination?.total || 0);
        kb.assetPages.chunks = Number(payload.pagination?.pages || 1);
      } else if (kind === "keypoints") {
        kb.assetKeypoints = Array.isArray(payload.items) ? payload.items : [];
        kb.assetKeypointsTotal = Number(payload.pagination?.total || 0);
        kb.assetPages.keypoints = Number(payload.pagination?.pages || 1);
      } else if (kind === "evidence") {
        kb.assetEvidence = Array.isArray(payload.items) ? payload.items : [];
        kb.assetEvidenceTotal = Number(payload.pagination?.total || 0);
        kb.assetPages.evidence = Number(payload.pagination?.pages || 1);
      } else {
        kb.assetFacts = Array.isArray(payload.items) ? payload.items : [];
        kb.assetFactsTotal = Number(payload.pagination?.total || 0);
        kb.assetPages.facts = Number(payload.pagination?.pages || 1);
      }
      kb.assetPage[kind] = Number(payload.pagination?.page || 1);
      kb.assetQuery[kind] = String(payload.query || "");
      if (kind === "evidence" || kind === "facts") {
        kb.assetDraftOnly[kind] = Boolean(payload.draft_only);
      }
      if (kb.detail) renderKbDetail(kb.detail, kb.detailJob);
    } catch (error) {
      toast(`知识资产读取失败：${error?.message || error}`);
    } finally {
      kb.assetLoading = false;
    }
  }

  function currentKbAsset(kind, targetId) {
    const rows = kind === "evidence" ? state.kb.assetEvidence : state.kb.assetFacts;
    const key = kind === "evidence" ? "evidence_uid" : "fact_id";
    return rows.find((row) => String(row?.[key] || "") === String(targetId || "")) || null;
  }

  function kbApiError(payload, status) {
    const detail = payload?.detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => {
        const field = Array.isArray(item?.loc) ? item.loc.filter((part) => part !== "body").join(".") : "";
        return `${field ? `${field}: ` : ""}${item?.msg || "参数无效"}`;
      }).join("；");
    }
    if (detail && typeof detail === "object") return detail.message || JSON.stringify(detail);
    return `HTTP ${status}`;
  }

  function renderKbAssetEditorFields(kind, item) {
    if (kind === "evidence") {
      const first = state.kb.assetEvidence[0] || {};
      const chunkUid = item?.chunk_uid || first.chunk_uid || "";
      const keypointUid = item?.keypoint_uid || first.keypoint_uid || "";
      return `
        <div class="kb-editor-note">证据修改会保留原文定位链。已有证据不能更换文本块或关键点；如需更换，请新建证据并删除旧记录。</div>
        <div class="kb-editor-grid is-two">
          <label><span>文本块 UID</span><input name="chunk_uid" required maxlength="160" value="${esc(chunkUid)}" ${item ? "readonly" : ""} placeholder="例如 30_2"></label>
          <label><span>关键点 UID</span><input name="keypoint_uid" required maxlength="160" value="${esc(keypointUid)}" ${item ? "readonly" : ""} placeholder="例如 30_2_1"></label>
        </div>
        <label><span>证据原文</span><textarea name="text" rows="6" required maxlength="20000" placeholder="输入能够直接支撑事实的原文证据">${esc(item?.text || "")}</textarea></label>
        <label><span>关键点摘要</span><textarea name="keypoint_summary" rows="3" maxlength="5000" placeholder="概括该证据表达的关键结论">${esc(item?.keypoint_summary || "")}</textarea></label>
        <div class="kb-editor-grid is-three">
          <label><span>事件类型</span><input name="event_type_name" maxlength="120" value="${esc(item?.event_type_name || "其他")}"></label>
          <label><span>起始页</span><input name="pdf_page_start" type="number" min="1" required value="${Number(item?.pdf_page_start || 1)}"></label>
          <label><span>结束页</span><input name="pdf_page_end" type="number" min="1" required value="${Number(item?.pdf_page_end || item?.pdf_page_start || 1)}"></label>
        </div>
      `;
    }
    const qualifierText = item?.qualifiers && Object.keys(item.qualifiers).length
      ? JSON.stringify(item.qualifiers, null, 2)
      : "{}";
    const defaultEvidence = state.kb.assetEvidence[0]?.evidence_uid || "";
    const sourceText = Array.isArray(item?.source_evidence_uids) && item.source_evidence_uids.length
      ? item.source_evidence_uids.join("\n")
      : defaultEvidence;
    return `
      <div class="kb-editor-note">事实必须能够回到当前文献的证据。限定条件使用 JSON 键值对象保存；来源证据可填写多条 UID。</div>
      <div class="kb-editor-grid is-three">
        <label><span>主体 S</span><input name="s" required maxlength="500" value="${esc(item?.s || "")}" placeholder="药剂、品种或病害"></label>
        <label><span>关系 P</span><input name="p" required maxlength="500" value="${esc(item?.p || "")}" placeholder="防治、适用或位于"></label>
        <label><span>客体 O</span><input name="o" required maxlength="500" value="${esc(item?.o || "")}" placeholder="对象、地区或结论"></label>
      </div>
      <label><span>限定条件 JSON</span><textarea name="qualifiers" rows="4" spellcheck="false" placeholder='{"时期":"发病初期","地区":"河南"}'>${esc(qualifierText)}</textarea></label>
      <label><span>来源证据 UID</span><textarea name="source_evidence_uids" rows="3" required placeholder="每行一条 evidence_uid">${esc(sourceText)}</textarea></label>
    `;
  }

  function openKbAssetEditor(kind, item = null) {
    if (!requireSuperAdmin()) return;
    if (!["evidence", "facts"].includes(kind)) return;
    if (!state.kb.selectedId) return;
    const dialog = $("kbAssetEditDialog");
    if (!dialog) return;
    state.kb.editor = { kind, mode: item ? "edit" : "create", target: item, running: false };
    const isEvidence = kind === "evidence";
    const targetId = item ? String(isEvidence ? item.evidence_uid : item.fact_id || "") : "";
    $("kbAssetEditKicker").textContent = isEvidence ? "证据资产 · 管理草稿" : "结构化事实 · 管理草稿";
    $("kbAssetEditTitle").textContent = item
      ? `编辑${isEvidence ? "证据" : "事实"} ${targetId}`
      : `新增${isEvidence ? "证据" : "结构化事实"}`;
    $("kbAssetEditCopy").textContent = item
      ? "保存后会生成可撤销草稿。当前 R13 检索和已发布索引保持冻结，完成重建发布后才会生效。"
      : "新记录先进入待应用草稿；统计会即时更新，但不会直接写入活动 JSONL 或向量库。";
    $("kbAssetEditorFields").innerHTML = renderKbAssetEditorFields(kind, item);
    const save = $("kbAssetEditSaveBtn");
    save.disabled = false;
    save.textContent = item ? "保存修改草稿" : "保存新增草稿";
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
  }

  function closeKbAssetEditor() {
    const dialog = $("kbAssetEditDialog");
    if (state.kb.editor.running) return;
    if (dialog?.open && typeof dialog.close === "function") dialog.close();
    else dialog?.removeAttribute("open");
    state.kb.editor = { kind: "", mode: "create", target: null, running: false };
  }

  async function refreshKbDraftViews() {
    const docId = state.kb.selectedId;
    const summaryResponse = await fetch("/api/admin/kb/summary", {
      cache: "no-store",
      credentials: "same-origin",
    });
    const summary = await summaryResponse.json().catch(() => ({}));
    if (!summaryResponse.ok) throw new Error(summary.detail || `HTTP ${summaryResponse.status}`);
    renderKbSummary(summary);
    await loadKbDocuments({ page: state.kb.page, quiet: true });
    if (docId) await loadKbDocument(docId, { preserveTab: true, quiet: true });
  }

  async function saveKbAssetDraft(event) {
    event.preventDefault();
    if (!requireSuperAdmin()) return;
    const editor = state.kb.editor;
    if (!editor.kind || editor.running || !state.kb.selectedId) return;
    const form = $("kbAssetEditForm");
    const data = new FormData(form);
    let payload;
    if (editor.kind === "evidence") {
      payload = {
        chunk_uid: String(data.get("chunk_uid") || "").trim(),
        keypoint_uid: String(data.get("keypoint_uid") || "").trim(),
        text: String(data.get("text") || "").trim(),
        keypoint_summary: String(data.get("keypoint_summary") || "").trim(),
        event_type_name: String(data.get("event_type_name") || "其他").trim(),
        pdf_page_start: Number(data.get("pdf_page_start") || 0),
        pdf_page_end: Number(data.get("pdf_page_end") || 0),
      };
    } else {
      let qualifiers;
      try {
        qualifiers = JSON.parse(String(data.get("qualifiers") || "{}"));
      } catch (_error) {
        toast("限定条件不是有效 JSON");
        return;
      }
      if (!qualifiers || Array.isArray(qualifiers) || typeof qualifiers !== "object") {
        toast("限定条件必须是 JSON 键值对象");
        return;
      }
      const sources = String(data.get("source_evidence_uids") || "")
        .split(/[\s,，;；]+/)
        .map((value) => value.trim())
        .filter(Boolean);
      payload = {
        s: String(data.get("s") || "").trim(),
        p: String(data.get("p") || "").trim(),
        o: String(data.get("o") || "").trim(),
        qualifiers,
        source_evidence_uids: sources,
      };
    }
    const isEvidence = editor.kind === "evidence";
    const targetId = editor.target
      ? String(isEvidence ? editor.target.evidence_uid : editor.target.fact_id || "")
      : "";
    const url = editor.mode === "edit"
      ? `/api/admin/kb/documents/${state.kb.selectedId}/${isEvidence ? "evidence" : "facts"}/drafts/${encodeURIComponent(targetId)}`
      : `/api/admin/kb/documents/${state.kb.selectedId}/${isEvidence ? "evidence" : "facts"}/drafts`;
    const button = $("kbAssetEditSaveBtn");
    editor.running = true;
    button.disabled = true;
    button.textContent = "正在保存…";
    try {
      const response = await fetch(url, {
        method: editor.mode === "edit" ? "PUT" : "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(result, response.status));
      editor.running = false;
      closeKbAssetEditor();
      toast("草稿已保存；R13 仍使用已发布数据");
      try {
        await refreshKbDraftViews();
      } catch (refreshError) {
        toast(`草稿已保存，但页面刷新失败：${refreshError?.message || refreshError}`);
      }
    } catch (error) {
      toast(`草稿保存失败：${error?.message || error}`);
      button.disabled = false;
      button.textContent = editor.mode === "edit" ? "保存修改草稿" : "保存新增草稿";
    } finally {
      editor.running = false;
    }
  }

  async function deleteKbAssetRecord(kind, targetId) {
    if (!requireSuperAdmin()) return;
    const item = currentKbAsset(kind, targetId);
    if (!item) return;
    const isEvidence = kind === "evidence";
    const label = isEvidence ? "证据" : "结构化事实";
    if (!window.confirm(`将${label} ${targetId} 标记为待删除草稿？\n\n草稿不会立即改变 R13；可随后撤销。`)) return;
    try {
      const response = await fetch(
        `/api/admin/kb/documents/${state.kb.selectedId}/${isEvidence ? "evidence" : "facts"}/drafts/${encodeURIComponent(targetId)}`,
        { method: "DELETE", credentials: "same-origin" }
      );
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(result, response.status));
      toast(result.cancelled ? "新增草稿已取消" : "删除草稿已记录");
      try {
        await refreshKbDraftViews();
      } catch (refreshError) {
        toast(`删除已记录，但页面刷新失败：${refreshError?.message || refreshError}`);
      }
    } catch (error) {
      toast(`删除失败：${error?.message || error}`);
    }
  }

  async function discardKbEditDraft(draftId) {
    if (!requireSuperAdmin()) return;
    if (!draftId) return;
    if (!window.confirm("撤销这条草稿并恢复到已发布数据？")) return;
    try {
      const response = await fetch(`/api/admin/kb/drafts/${encodeURIComponent(draftId)}`, {
        method: "DELETE",
        credentials: "same-origin",
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(result, response.status));
      toast("草稿已撤销");
      try {
        await refreshKbDraftViews();
      } catch (refreshError) {
        toast(`草稿已撤销，但页面刷新失败：${refreshError?.message || refreshError}`);
      }
    } catch (error) {
      toast(`撤销失败：${error?.message || error}`);
    }
  }

  function openKbDeleteDialog(docId, title) {
    if (!requireSuperAdmin()) return;
    const dialog = $("kbDeleteDialog");
    if (!dialog) return;
    const targetId = Number(docId);
    if (!Number.isFinite(targetId)) return;
    state.kb.deleteTarget = { docId: targetId, title: String(title || `文献 #${targetId}`) };
    $("kbDeleteDialogTarget").innerHTML = `<b>${esc(state.kb.deleteTarget.title)}</b><span>doc_id #${targetId}</span>`;
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
  }

  function closeKbDeleteDialog() {
    const dialog = $("kbDeleteDialog");
    if (dialog?.open && typeof dialog.close === "function") dialog.close();
    else dialog?.removeAttribute("open");
    state.kb.deleteTarget = null;
  }

  function currentKbRiskGroup(groupId) {
    const target = String(groupId || "");
    return (state.kb.riskGroups || []).find((group) => String(group?.group_id || "") === target) || null;
  }

  function openKbRiskReview(groupId, status = "confirmed") {
    if (!requireSuperAdmin()) return;
    const group = currentKbRiskGroup(groupId);
    const dialog = $("kbRiskReviewDialog");
    if (!group || !dialog) return;
    state.kb.riskReviewTarget = { groupId: group.group_id, group };
    const statusSelect = $("kbRiskReviewStatus");
    if (statusSelect) statusSelect.value = status;
    const note = $("kbRiskReviewNote");
    if (note) note.value = String(group?.review?.note || "");
    const target = $("kbRiskReviewTarget");
    if (target) {
      const memberCount = Array.isArray(group.member_finding_ids) ? group.member_finding_ids.length : 1;
      const impact = group.impact || {};
      target.innerHTML = `
        <span>${esc(group.severity === "high" ? "高风险" : "需复核")} · ${esc(group.title || "边界审计提示")}</span>
        <b>${esc([group.page_label, group.chunk_uid ? `文本块 ${group.chunk_uid}` : ""].filter(Boolean).join(" · ") || "文献级检查")}</b>
        <small>合并 ${fmtCount(memberCount)} 条审计记录 · 影响 ${fmtCount(impact.chunk_count || 0)} 个文本块、${fmtCount(impact.evidence_count || 0)} 条证据、${fmtCount(impact.fact_count || 0)} 条事实</small>
      `;
    }
    const save = $("kbRiskReviewSaveBtn");
    if (save) {
      save.disabled = false;
      save.textContent = "保存审核结论";
    }
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
  }

  function closeKbRiskReview() {
    if (state.kb.riskReviewRunning) return;
    const dialog = $("kbRiskReviewDialog");
    if (dialog?.open && typeof dialog.close === "function") dialog.close();
    else dialog?.removeAttribute("open");
    state.kb.riskReviewTarget = null;
  }

  async function saveKbRiskReview(event) {
    event.preventDefault();
    if (!requireSuperAdmin()) return;
    const target = state.kb.riskReviewTarget;
    if (!target || state.kb.riskReviewRunning) return;
    const status = String($("kbRiskReviewStatus")?.value || "confirmed");
    const note = String($("kbRiskReviewNote")?.value || "").trim();
    if (note.length > 2000) {
      toast("审核备注不能超过 2000 个字符");
      return;
    }
    const findingIds = (target.group?.member_finding_ids || [target.group?.finding_id])
      .map((value) => String(value || "").trim())
      .filter(Boolean);
    if (!findingIds.length) {
      toast("当前风险缺少有效的审计 ID");
      return;
    }
    state.kb.riskReviewRunning = true;
    const save = $("kbRiskReviewSaveBtn");
    if (save) {
      save.disabled = true;
      save.textContent = "正在保存…";
    }
    try {
      const response = await fetch(`/api/admin/kb/documents/${Number(state.kb.selectedId)}/risks/review`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ finding_ids: findingIds, status, note }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      const dialog = $("kbRiskReviewDialog");
      if (dialog?.open && typeof dialog.close === "function") dialog.close();
      else dialog?.removeAttribute("open");
      state.kb.riskReviewTarget = null;
      toast(`审核结论已保存：${kbRiskStatusMeta(status).label}`);
      await loadKbDocument(state.kb.selectedId, { preserveTab: true, quiet: true });
    } catch (error) {
      toast(`审核保存失败：${error?.message || error}`);
      if (save) {
        save.disabled = false;
        save.textContent = "保存审核结论";
      }
    } finally {
      state.kb.riskReviewRunning = false;
    }
  }

  async function confirmKbDeleteDocument() {
    if (!requireSuperAdmin()) return;
    const target = state.kb.deleteTarget;
    if (!target || state.kb.deleteRunning) return;
    const button = $("kbDeleteConfirmBtn");
    state.kb.deleteRunning = true;
    if (button) {
      button.disabled = true;
      button.textContent = "处理中…";
    }
    try {
      const reason = encodeURIComponent("知识库管理页移出文献");
      const response = await fetch(`/api/admin/kb/import/jobs/${target.docId}/delete?reason=${reason}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      closeKbDeleteDialog();
      state.kb.selectedId = null;
      state.kb.detail = null;
      renderKbDetailEmpty();
      toast("文献已移出当前工作队列");
      await loadKnowledgeBase({ force: true });
    } catch (error) {
      const message = String(error?.message || error);
      closeKbDeleteDialog();
      showKbImportBanner(
        "无法直接移出文献",
        `${message}。活动或待发布文献需要先通过发布管理创建并切换新版本。`,
        "is-error"
      );
    } finally {
      state.kb.deleteRunning = false;
      if (button) {
        button.disabled = false;
        button.textContent = "确认移出";
      }
    }
  }

  function showKbImportBanner(title, detail, tone = "") {
    const banner = $("kbImportBanner");
    if (!banner) return;
    banner.className = "kb-import-banner" + (tone ? ` ${tone}` : "");
    banner.innerHTML = `<div><b>${esc(title)}</b>${detail ? `<br>${esc(detail)}` : ""}</div>`;
    banner.hidden = false;
  }

  async function loadKbImportSummary() {
    if (!isAdmin()) return null;
    try {
      const response = await fetch("/api/admin/kb/import/summary", {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      state.kb.importSummary = payload;
      const counts = payload.status_counts || {};
      const pending = Number(counts.staged || 0) + Number(counts.processing || 0) + Number(counts.prepared || 0);
      $("kbPendingCount").textContent = fmtCount(pending);
      const queueCount = $("kbImportQueueCount");
      if (queueCount) queueCount.textContent = pending ? String(pending) : "";
      renderKbImportCounts();
      return payload;
    } catch (error) {
      $("kbPendingCount").textContent = "—";
      console.warn("导入队列状态读取失败", error);
      return null;
    }
  }

  function kbImportStatusMeta(status) {
    return {
      staged: { label: "待构建", tone: "staged" },
      processing: { label: "构建中", tone: "processing" },
      review_required: { label: "待审核", tone: "review" },
      prepared: { label: "待发布", tone: "prepared" },
      active: { label: "已上线", tone: "active" },
      failed: { label: "失败", tone: "failed" },
      deleted: { label: "已删除", tone: "deleted" },
      superseded: { label: "已替代", tone: "superseded" },
    }[status] || { label: status || "未知", tone: "unknown" };
  }

  function renderKbImportCounts() {
    const host = $("kbImportCounts");
    if (!host) return;
    const counts = state.kb.importSummary?.status_counts || {};
    const items = [
      ["staged", "待构建"],
      ["processing", "构建中"],
      ["review_required", "待审核"],
      ["prepared", "待发布"],
      ["active", "已上线"],
      ["failed", "失败"],
      ["deleted", "已删除"],
    ];
    const expired = Number(state.kb.importSummary?.expired_processing || 0);
    host.innerHTML = items.map(([status, label]) => {
      const meta = kbImportStatusMeta(status);
      return `<span class="kb-import-count is-${meta.tone}"><i></i>${esc(label)} <b>${fmtCount(counts[status] || 0)}</b></span>`;
    }).join("") + (expired
      ? `<span class="kb-import-count is-failed" title="processing 状态中租约已经到期、等待回收的任务数"><i></i>租约超时 <b>${fmtCount(expired)}</b></span>`
      : "");
  }

  function renderKbImportJobDetails(job) {
    const docId = Number(job.doc_id);
    const timeline = [
      ["登记", job.created_at],
      ["最后更新", job.updated_at],
      ["开始构建", job.processing_started_at],
      ["构建结束", job.processing_finished_at],
      ["准备发布", job.prepared_at],
      ["正式上线", job.published_at],
      ["软删除", job.deleted_at],
      ["获得租约", job.lease_acquired_at],
      ["最近心跳", job.heartbeat_at],
      ["租约到期", job.lease_expires_at],
    ].filter(([, value]) => Boolean(value));
    const revisionChain = job.revision_of
      ? `#${Number(job.revision_of)} → #${docId}`
      : `#${docId}`;
    const superseded = job.superseded_by ? ` → #${Number(job.superseded_by)}` : "";
    const sha256 = String(job.sha256 || "");
    const error = job.last_error
      ? `<div class="kb-import-detail-error"><b>最近错误</b><p>${esc(job.last_error)}</p></div>`
      : "";
    const deleteReason = job.delete_reason
      ? `<div class="kb-import-detail-note"><b>删除原因</b><span>${esc(job.delete_reason)}</span></div>`
      : "";
    return `
      <div class="kb-import-detail" id="kb-import-detail-${docId}">
        <div class="kb-import-detail-grid">
          <div><span>文件大小</span><b>${fmtBytes(job.size)}</b></div>
          <div><span>版本关系</span><b>${esc(revisionChain + superseded)}</b></div>
          <div><span>发布编号</span><b title="${esc(job.release_id || "")}">${esc(job.release_id || "尚未生成发布")}</b></div>
          <div><span>工作进程</span><b title="${esc(job.worker_id || "")}">${esc(job.worker_id || "尚未领取")}</b></div>
          <div><span>租约状态</span><b>${job.lease_expired ? "已超时，等待回收" : (job.worker_id ? "有效或已释放" : "未领取")}</b></div>
          <div><span>超时回收次数</span><b>${fmtCount(job.lease_recoveries || 0)}</b></div>
        </div>
        <div class="kb-import-detail-timeline">
          ${timeline.map(([label, value]) => `<span><i>${esc(label)}</i><b>${esc(value)}</b></span>`).join("")}
        </div>
        ${error}
        ${deleteReason}
        <div class="kb-import-detail-hash"><span>SHA-256</span><code title="${esc(sha256)}">${esc(sha256 ? `${sha256.slice(0, 20)}${sha256.length > 20 ? "…" : ""}` : "—")}</code></div>
      </div>
    `;
  }

  function renderKbImportJobActions(job) {
    const status = String(job?.status || "");
    const docId = Number(job?.doc_id);
    const expanded = Number(state.kb.importExpandedId) === docId;
    const disabled = state.kb.importJobAction ? " disabled" : "";
    const action = (name, label, tone = "") => (
      `<button type="button" class="kb-import-action${tone ? ` is-${tone}` : ""}" data-import-action="${name}" data-import-doc-id="${docId}"${disabled}>${esc(label)}</button>`
    );
    const actions = [];
    if (status === "active") {
      actions.push(action("view", "查看文献"));
      actions.push(action("revision", "导入新版本", "primary"));
    } else if (status === "review_required") {
      actions.push(action("review", job?.review_kind === "normalization" ? "审核归一化" : "审核事实", "primary"));
      actions.push(action("releases", "查看发布"));
    } else if (status === "prepared") {
      actions.push(action("releases", "前往发布", "primary"));
    } else {
      if (status === "failed") actions.push(action("retry", "重试", "primary"));
      if (["staged", "failed"].includes(status)) actions.push(action("delete", "软删除", "danger"));
      if (status === "deleted") actions.push(action("restore", "恢复", "primary"));
    }
    actions.push(action("details", expanded ? "收起详情" : "详情"));
    return actions.join("");
  }

  function renderKbImportJobs(payload = null) {
    const kb = state.kb;
    const list = $("kbImportList");
    if (!list) return;
    if (payload) {
      kb.importJobs = Array.isArray(payload.items) ? payload.items : [];
      kb.importTotal = Number(payload.total || kb.importJobs.length);
      kb.importJobsLoaded = true;
    }
    const items = kb.importJobs.slice().sort((left, right) => Number(right.doc_id) - Number(left.doc_id));
    const filter = kb.importStatus ? ` · ${kbImportStatusMeta(kb.importStatus).label}` : "";
    if (!items.length) {
      list.innerHTML = `<div class="kb-import-empty">暂无导入任务${esc(filter)}。上传 PDF 后，编号预留、构建与发布状态会显示在这里。</div>`;
      return;
    }
    const truncated = kb.importTotal > items.length
      ? `<div class="kb-import-limit">当前显示最近 ${fmtCount(items.length)} 条，共 ${fmtCount(kb.importTotal)} 条${esc(filter)}。可使用状态筛选缩小范围。</div>`
      : "";
    list.innerHTML = truncated + items.map((job) => {
      const status = String(job.status || "");
      const meta = job.lease_expired
        ? { label: "构建超时", tone: "failed" }
        : kbImportStatusMeta(status);
      const revision = job.revision_of ? ` · 旧版本 #${Number(job.revision_of)}` : "";
      const release = job.release_id ? ` · ${esc(job.release_id)}` : "";
      const updated = job.updated_at || job.created_at || "—";
      const expanded = Number(kb.importExpandedId) === Number(job.doc_id);
      const error = job.last_error
        ? `<p class="kb-import-error" title="${esc(job.last_error)}">${esc(job.last_error)}</p>`
        : "";
      return `
        <article class="kb-import-item is-${meta.tone}" data-import-job-id="${Number(job.doc_id)}">
          <div class="kb-import-item-main">
            <div class="kb-import-item-copy">
              <b>#${Number(job.doc_id)} · ${esc(job.file_name || "未命名文献")}</b>
            <small>${esc(updated)} · 尝试 ${fmtCount(job.attempts || 0)} 次${job.lease_recoveries ? ` · 超时回收 ${fmtCount(job.lease_recoveries)} 次` : ""}${esc(revision)}${release}</small>
            </div>
            <span class="kb-import-status is-${meta.tone}">${esc(meta.label)}</span>
          </div>
          ${error}
          <div class="kb-import-item-foot">
            <small>${job.published_at ? `上线于 ${esc(job.published_at)}` : (job.prepared_at ? `构建完成于 ${esc(job.prepared_at)}` : "尚未发布")}</small>
            <div class="kb-import-actions">${renderKbImportJobActions(job)}</div>
          </div>
          ${expanded ? renderKbImportJobDetails(job) : ""}
        </article>
      `;
    }).join("");
  }

  async function loadKbImportJobs({ quiet = false } = {}) {
    if (!isAdmin()) return null;
    const kb = state.kb;
    const params = new URLSearchParams({ limit: "200", order: "desc" });
    if (kb.importStatus) params.set("status", kb.importStatus);
    if (!quiet) {
      $("kbImportList").innerHTML = '<div class="kb-import-empty is-loading">正在读取导入任务…</div>';
    }
    kb.importJobsLoading = true;
    try {
      const response = await fetch(`/api/admin/kb/import/jobs?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return null;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      renderKbImportJobs(payload);
      return payload;
    } catch (error) {
      $("kbImportList").innerHTML = `<div class="kb-import-empty is-error">任务读取失败：${esc(String(error?.message || error))}</div>`;
      return null;
    } finally {
      kb.importJobsLoading = false;
    }
  }

  async function recoverKbImportLeases() {
    if (!requireSuperAdmin()) return;
    const kb = state.kb;
    if (kb.importJobAction) return;
    if (!window.confirm("确认回收所有租约已超时的构建任务？回收后任务会重新排队，旧 worker 不能再写入结果。")) return;
    kb.importJobAction = "recover-expired";
    renderKbImportJobs();
    try {
      const response = await fetch("/api/admin/kb/import/leases/recover", {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof payload.detail === "string" ? payload.detail : `HTTP ${response.status}`;
        throw new Error(detail);
      }
      const count = Number(payload.recovered_count || 0);
      showKbImportBanner(
        count ? "超时任务已重新排队" : "没有需要回收的任务",
        count ? `已回收 ${fmtCount(count)} 个任务；旧 worker 的租约令牌已失效。` : "当前 processing 任务的租约均未超时。",
        "is-ok"
      );
      toast(count ? `已回收 ${count} 个超时任务` : "没有超时任务");
      await Promise.all([
        loadKbImportSummary(),
        loadKbImportJobs({ quiet: true }),
      ]);
    } catch (error) {
      showKbImportBanner("回收超时任务失败", String(error?.message || error), "is-error");
      toast(`回收失败：${error?.message || error}`);
    } finally {
      kb.importJobAction = "";
      renderKbImportJobs();
    }
  }

  function kbImportAuditMeta(result) {
    return {
      accepted: { label: "已接收", tone: "active" },
      revision_confirmation_required: { label: "待确认版本", tone: "staged" },
      rejected: { label: "已拒绝", tone: "failed" },
      rate_limited: { label: "已限流", tone: "failed" },
    }[result] || { label: result || "未知", tone: "unknown" };
  }

  function renderKbImportAudit() {
    const kb = state.kb;
    const host = $("kbImportAuditList");
    const count = $("kbImportAuditCount");
    if (!host || !count) return;
    if (!kb.importAuditLoaded) {
      count.textContent = "未读取";
      host.innerHTML = '<div class="kb-inline-empty">展开后读取上传审计。</div>';
      return;
    }
    const items = kb.importAudit.slice().reverse();
    count.textContent = `${fmtCount(items.length)} 条`;
    if (!items.length) {
      host.innerHTML = '<div class="kb-inline-empty">暂无上传审计记录。</div>';
      return;
    }
    const decisionLabels = {
      new: "新增文献",
      new_revision: "新增版本",
      duplicate: "内容重复",
    };
    host.innerHTML = items.map((item) => {
      const meta = kbImportAuditMeta(item.result);
      const fileName = item.filename || "未记录文件名";
      const docId = item.doc_id ? ` · doc_id #${Number(item.doc_id)}` : "";
      const size = Number(item.size || 0) ? ` · ${fmtBytes(Number(item.size))}` : "";
      const decision = decisionLabels[item.decision] || item.decision || "";
      const detail = item.result === "rate_limited"
        ? ` · ${fmtCount(item.retry_after_seconds || 0)} 秒后可重试`
        : (item.detail ? ` · ${item.detail}` : "");
      const hash = String(item.sha256 || "");
      return `
        <article class="kb-import-audit-item is-${meta.tone}">
          <div class="kb-import-audit-copy">
            <b title="${esc(fileName)}">${esc(fileName)}</b>
            <small>${esc(item.at || "—")} · ${esc(item.actor || "admin")}${esc(docId)}${esc(size)}${decision ? ` · ${esc(decision)}` : ""}${esc(detail)}</small>
          </div>
          <span class="kb-import-audit-result is-${meta.tone}">${esc(meta.label)}</span>
          <div class="kb-import-audit-meta">
            <span title="${esc(item.client || "")}">来源 ${esc(item.client || "未知")}</span>
            ${hash ? `<code title="${esc(hash)}">${esc(hash.slice(0, 16))}…</code>` : "<span>无内容指纹</span>"}
          </div>
        </article>
      `;
    }).join("");
  }

  async function loadKbImportAudit({ quiet = false } = {}) {
    if (!isAdmin()) return null;
    const kb = state.kb;
    if (kb.importAuditLoading) return null;
    kb.importAuditLoading = true;
    const host = $("kbImportAuditList");
    if (!quiet && host) {
      host.innerHTML = '<div class="kb-inline-empty is-loading">正在读取上传审计…</div>';
    }
    try {
      const response = await fetch("/api/admin/kb/import/audit?limit=100", {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return null;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `HTTP ${response.status}`);
      kb.importAudit = Array.isArray(payload.items) ? payload.items : [];
      kb.importAuditLoaded = true;
      renderKbImportAudit();
      return payload;
    } catch (error) {
      if (host) {
        host.innerHTML = `<div class="kb-inline-empty is-error">审计读取失败：${esc(String(error?.message || error))}</div>`;
      }
      return null;
    } finally {
      kb.importAuditLoading = false;
    }
  }

  function downloadKbImportAudit() {
    const items = state.kb.importAudit.slice().reverse();
    if (!items.length) {
      toast("暂无可导出的审计记录");
      return;
    }
    const content = items.map((item) => JSON.stringify(item)).join("\n") + "\n";
    const blob = new Blob([content], { type: "application/x-ndjson;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    link.href = url;
    link.download = `import_audit_${stamp}.jsonl`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast(`已导出 ${items.length} 条审计记录`);
  }

  function stopKbImportPolling() {
    if (state.kb.importTimer) {
      window.clearInterval(state.kb.importTimer);
      state.kb.importTimer = 0;
    }
  }

  function startKbImportPolling() {
    stopKbImportPolling();
    state.kb.importTimer = window.setInterval(() => {
      if (!isAdmin() || $("kbImportPanel")?.hidden) {
        stopKbImportPolling();
        return;
      }
      loadKbImportSummary().catch(() => {});
      loadKbImportJobs({ quiet: true }).catch(() => {});
      if ($("kbImportAuditShell")?.open) {
        loadKbImportAudit({ quiet: true }).catch(() => {});
      }
    }, 8000);
  }

  function toggleKbImportPanel(open = undefined) {
    const panel = $("kbImportPanel");
    const button = $("kbImportQueueBtn");
    if (!panel) return;
    const next = open === undefined ? panel.hidden : Boolean(open);
    panel.hidden = !next;
    if (button) button.setAttribute("aria-expanded", String(next));
    if (next) {
      loadKbImportSummary().catch(() => {});
      loadKbImportJobs().catch(() => {});
      if ($("kbImportAuditShell")?.open) {
        loadKbImportAudit().catch(() => {});
      }
      startKbImportPolling();
    } else {
      stopKbImportPolling();
    }
  }

  function requestKbRevision(docId, fileName = "") {
    if (!requireSuperAdmin()) return;
    const targetId = Number(docId);
    if (!Number.isFinite(targetId)) return;
    const input = $("kbImportInput");
    state.kb.revisionTarget = { docId: targetId, fileName: String(fileName || "") };
    input.value = "";
    showKbImportBanner(
      "准备导入同名新版本",
      `请选择与文献 #${targetId} 同名的 PDF。系统会分配新的 doc_id，旧版本不会被覆盖。`
    );
    input.click();
  }

  async function runKbImportAction(docId, action) {
    if (["revision", "retry", "delete", "restore"].includes(action) && !requireSuperAdmin()) return;
    const id = Number(docId);
    if (!Number.isFinite(id) || state.kb.importJobAction) return;
    const job = state.kb.importJobs.find((item) => Number(item.doc_id) === id);
    if (action === "details") {
      state.kb.importExpandedId = Number(state.kb.importExpandedId) === id ? null : id;
      renderKbImportJobs();
      return;
    }
    if (action === "view") {
      toast(`正在打开文献 #${id}`);
      await loadKbDocument(id);
      const detailPanel = $("kbDetailPanel");
      if (detailPanel) {
        detailPanel.scrollIntoView({ behavior: "smooth", block: "start" });
        detailPanel.classList.remove("is-view-focus");
        void detailPanel.offsetWidth;
        detailPanel.classList.add("is-view-focus");
        window.setTimeout(() => detailPanel.classList.remove("is-view-focus"), 1200);
      }
      return;
    }
    if (action === "releases") {
      toggleKbReleasePanel(true, {
        jobDocId: id,
        releaseId: String(job?.release_id || ""),
        label: job?.file_name ? `#${id} ${job.file_name}` : `#${id}`,
      });
      return;
    }
    if (action === "review") {
      if (!job?.release_id) {
        toast("该任务尚未生成发布编号");
        return;
      }
      if (job.review_kind === "normalization") openKbNormalization(job.release_id);
      else openKbReview(job.release_id, job.file_name ? `#${id} ${job.file_name}` : `#${id}`);
      return;
    }
    if (action === "revision") {
      requestKbRevision(id, job?.file_name || "");
      return;
    }
    let reason = "";
    if (action === "delete") {
      const supplied = window.prompt("请输入软删除原因（保留原文与历史来源）", "超级管理员软删除");
      if (supplied === null) return;
      reason = supplied.trim();
    }
    if (action === "retry" && !window.confirm(`确认重试文献 #${id}？系统会保留原 doc_id 并重新进入构建队列。`)) return;
    if (action === "restore" && !window.confirm(`确认恢复文献 #${id}？恢复后会重新进入待构建队列。`)) return;

    const kb = state.kb;
    kb.importJobAction = `${action}:${id}`;
    renderKbImportJobs();
    try {
      const params = new URLSearchParams();
      if (reason) params.set("reason", reason);
      const suffix = params.toString() ? `?${params.toString()}` : "";
      const response = await fetch(`/api/admin/kb/import/jobs/${id}/${action}${suffix}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof payload.detail === "string" ? payload.detail : (payload.detail?.message || `HTTP ${response.status}`);
        throw new Error(detail);
      }
      const labels = { retry: "已重新进入构建队列", delete: "文献已软删除", restore: "文献已恢复到待构建队列" };
      showKbImportBanner(labels[action] || "操作完成", `doc_id #${id} 的登记状态已更新。`, "is-ok");
      toast(labels[action] || "操作完成");
      await Promise.all([
        loadKbImportSummary(),
        loadKbImportJobs({ quiet: true }),
      ]);
      if (Number(kb.selectedId) === id) loadKbDocument(id).catch(() => {});
    } catch (error) {
      showKbImportBanner("任务操作失败", String(error?.message || error), "is-error");
      toast(`操作失败：${error?.message || error}`);
    } finally {
      kb.importJobAction = "";
      renderKbImportJobs();
    }
  }

  async function postKbImportFile(file, revisionOf = null) {
    const params = new URLSearchParams({ filename: file.name });
    if (revisionOf !== null && revisionOf !== undefined) {
      params.set("revision_of", String(revisionOf));
    }
    const response = await fetch(`/api/admin/kb/import/stage?${params.toString()}`, {
      method: "POST",
      cache: "no-store",
      credentials: "same-origin",
      headers: { "Content-Type": "application/pdf" },
      body: file,
    });
    const payload = await response.json().catch(() => ({}));
    return { response, payload };
  }

  async function stageKbImportFile(file, revisionOf = null) {
    if (!requireSuperAdmin() || !file) return;
    if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
      showKbImportBanner("文件格式不支持", "当前只接受 PDF 文献。", "is-error");
      return;
    }
    const button = $("kbImportBtn");
    button.disabled = true;
    showKbImportBanner(
      revisionOf === null ? "正在校验文献" : "正在校验新版本",
      `${file.name} · ${fmtCount(file.size)} bytes`
    );
    try {
      let { response, payload } = await postKbImportFile(file, revisionOf);
      let detail = payload?.detail;
      if (
        response.status === 409
        && detail
        && detail.code === "revision_confirmation_required"
      ) {
        const candidates = Array.isArray(detail.candidates) ? detail.candidates : [];
        const candidate = candidates[0];
        const candidateText = candidates
          .map((item) => `#${item.doc_id} ${item.file_name}`)
          .join("\n");
        const confirmed = window.confirm(
          `检测到同名但内容不同的文献：\n${candidateText}\n\n是否将本次文件作为其新版本导入？旧文献不会被覆盖，系统会分配新的 doc_id。`
        );
        if (!confirmed || !candidate) {
          showKbImportBanner(
            "已取消导入",
            "未写入暂存区，正式知识库没有发生变化。",
            "is-warn"
          );
          return;
        }
        ({ response, payload } = await postKbImportFile(file, candidate.doc_id));
        detail = payload?.detail;
      }
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      if (!response.ok) {
        const message = typeof detail === "string"
          ? detail
          : (detail?.message || `HTTP ${response.status}`);
        throw new Error(message);
      }
      if (payload.decision === "duplicate") {
        const doc = payload.document || {};
        showKbImportBanner(
          "文献已存在，未重复导入",
          `SHA-256 与现有文献 #${doc.doc_id ?? "—"} 完全一致，未分配新编号。`,
          "is-warn"
        );
        toast("检测到相同内容，已跳过");
      } else {
        const doc = payload.document || {};
        const revision = doc.revision_of
          ? `，旧版本为 #${doc.revision_of}`
          : "";
        showKbImportBanner(
          doc.revision_of ? "新版本已进入暂存区" : "文献已进入暂存区",
          `已分配 doc_id #${doc.doc_id}${revision}。当前仅完成去重与编号预留，等待后台解析；正式知识库尚未改变。`,
          "is-ok"
        );
        toast(`已暂存，doc_id #${doc.doc_id}`);
      }
      await loadKbImportSummary();
      state.kb.importStatus = "";
      $("kbImportStatusFilter").value = "";
      toggleKbImportPanel(true);
      await loadKbImportJobs({ quiet: true });
      if ($("kbImportAuditShell")?.open) {
        await loadKbImportAudit({ quiet: true });
      }
    } catch (error) {
      showKbImportBanner("文献导入失败", String(error?.message || error), "is-error");
      toast(`导入失败：${error?.message || error}`);
    } finally {
      button.disabled = false;
    }
  }

  function kbReviewStatusMeta(status) {
    return {
      pending: { label: "待审核", tone: "pending" },
      approved: { label: "已批准", tone: "approved" },
      edited: { label: "编辑批准", tone: "edited" },
      merged: { label: "已合并", tone: "merged" },
      rejected: { label: "已驳回", tone: "rejected" },
    }[status] || { label: status || "未知", tone: "unknown" };
  }

  function kbReviewSummaryChip(label, value, tone = "") {
    return `<span class="kb-review-chip${tone ? ` is-${tone}` : ""}">${esc(label)} <b>${fmtCount(value)}</b></span>`;
  }

  function renderKbReviewSummary(summary = null) {
    const host = $("kbReviewSummary");
    if (!host) return;
    const review = state.kb.factReview;
    const data = summary || review.summary;
    if (!data) {
      host.innerHTML = '<div class="kb-inline-empty">尚未读取审核摘要。</div>';
      return;
    }
    const pending = Number(data.pending || 0);
    const high = Number(data.risk_counts?.high || 0);
    const applied = Boolean(data.applied);
    const stateText = applied
      ? `审核已应用${data.applied_at ? ` · ${esc(data.applied_at)}` : ""}`
      : (pending ? `仍有 ${fmtCount(pending)} 条待审核` : "候选已处理，等待应用");
    host.innerHTML = [
      kbReviewSummaryChip("候选总数", Number(data.total || 0)),
      kbReviewSummaryChip("待审核", pending, pending ? "pending" : "ok"),
      kbReviewSummaryChip("阻断项待审", Number(data.blocking_pending || 0), Number(data.blocking_pending || 0) ? "blocking" : ""),
      kbReviewSummaryChip("高风险", high, high ? "high" : ""),
      kbReviewSummaryChip("计划变更", Number(data.planned_changes || 0), "ok"),
      `<span class="kb-review-chip${applied ? " is-ok" : (pending ? " is-pending" : "")}">${stateText}</span>`,
    ].join("");
    const applyButton = $("kbReviewApplyBtn");
    if (applyButton) {
      applyButton.disabled = isSuperAdmin() && (!data.can_apply || Boolean(review.action));
      applyButton.textContent = applied ? "审核结果已应用" : (review.action === "apply" ? "正在应用…" : "应用审核结果");
    }
    $("kbReviewTitle").textContent = review.releaseId ? `事实审核 · ${review.releaseId}` : "待审事实";
  }

  function kbReviewFactCard(fact, label, tone = "") {
    if (!fact) {
      return `<div class="kb-review-fact-card${tone ? ` ${tone}` : ""}"><span>${esc(label)}</span><p class="kb-inline-empty">无对应事实</p></div>`;
    }
    const qualifiers = Object.entries(fact.qualifiers || {})
      .filter(([, value]) => String(value || "").trim())
      .map(([name, value]) => `<span>${esc(name)}：${esc(value)}</span>`)
      .join("");
    return `
      <div class="kb-review-fact-card${tone ? ` ${tone}` : ""}">
        <span>${esc(label)}</span>
        <dl class="kb-review-spo">
          <dt>主体</dt><dd>${esc(fact.s || "—")}</dd>
          <dt>关系</dt><dd>${esc(fact.p || "—")}</dd>
          <dt>客体</dt><dd>${esc(fact.o || "—")}</dd>
        </dl>
        ${qualifiers ? `<div class="kb-review-qualifiers">${qualifiers}</div>` : ""}
      </div>
    `;
  }

  function renderKbReviewCandidates(payload = null) {
    const review = state.kb.factReview;
    const list = $("kbReviewList");
    if (!list) return;
    if (payload) {
      review.items = Array.isArray(payload.items) ? payload.items : [];
      review.total = Number(payload.total || 0);
      review.page = Number(payload.page || 1);
      review.pages = Number(payload.pages || 1);
      review.pageSize = Number(payload.page_size || review.pageSize);
      review.loaded = true;
      const visible = new Set(review.items.map((item) => String(item.candidate_id)));
      review.selected = new Set([...review.selected].filter((id) => visible.has(id)));
    }
    const items = review.items;
    const count = Number(review.total || 0);
    $("kbReviewCount").textContent = count ? `共 ${fmtCount(count)} 条` : "无匹配候选";
    $("kbReviewPageInfo").textContent = `第 ${review.page} / ${Math.max(1, review.pages)} 页`;
    $("kbReviewPrevBtn").disabled = review.page <= 1 || Boolean(review.loading);
    $("kbReviewNextBtn").disabled = review.page >= review.pages || Boolean(review.loading);
    if (!items.length) {
      list.innerHTML = '<div class="kb-inline-empty">当前筛选条件下没有候选事实。</div>';
      $("kbReviewSelectAll").checked = false;
      updateKbReviewSelectionState();
      return;
    }
    list.innerHTML = items.map((item) => {
      const status = kbReviewStatusMeta(item.status);
      const active = String(item.candidate_id) === String(review.selectedId);
      const checked = review.selected.has(String(item.candidate_id));
      const qualifiers = Object.entries(item.qualifiers || {})
        .filter(([, value]) => String(value || "").trim())
        .map(([name, value]) => `${name}=${value}`)
        .join(" · ");
      return `
        <article class="kb-review-row${active ? " is-active" : ""}" data-review-candidate="${esc(item.candidate_id)}" tabindex="0" role="button" aria-pressed="${active}">
          <input type="checkbox" data-review-select="${esc(item.candidate_id)}"${checked ? " checked" : ""}${item.status !== "pending" ? " disabled" : ""} aria-label="选择候选 ${esc(item.candidate_id)}" />
          <div class="kb-review-row-copy">
            <b title="${esc(`${item.s || ""} ${item.p || ""} ${item.o || ""}`)}">${esc(item.s || "—")} · ${esc(item.p || "—")} · ${esc(item.o || "—")}</b>
            <p>${esc(item.reason || "")}${qualifiers ? ` · ${esc(qualifiers)}` : ""}</p>
            <small>${esc((item.source_doc_ids || []).map((id) => `#${id}`).join(" · ") || "来源未记录")} · ${esc(item.candidate_id || "")}</small>
          </div>
          <div class="kb-review-row-meta">
            <span class="kb-review-tag is-${esc(item.risk || "medium")}">${esc(item.risk_label || item.risk || "")}</span>
            <span class="kb-review-tag is-${esc(status.tone)}">${esc(status.label)}</span>
          </div>
        </article>
      `;
    }).join("");
    const pendingIds = items.filter((item) => item.status === "pending").map((item) => String(item.candidate_id));
    $("kbReviewSelectAll").checked = Boolean(pendingIds.length) && pendingIds.every((id) => review.selected.has(id));
    updateKbReviewSelectionState();
  }

  function renderKbReviewDetail(item) {
    const host = $("kbReviewDetail");
    if (!host) return;
    const review = state.kb.factReview;
    if (!item) {
      host.innerHTML = '<div class="kb-inline-empty">选择左侧候选，查看旧值、新值、条件与证据原文。</div>';
      return;
    }
    const status = kbReviewStatusMeta(item.status);
    const pending = item.status === "pending";
    const warnings = Array.isArray(item.warnings) ? item.warnings : [];
    const evidence = Array.isArray(item.evidence_context) ? item.evidence_context : [];
    const decision = item.decision;
    const fact = item.proposed_fact || item.base_fact || {};
    const qualifiers = Object.entries(fact.qualifiers || {});
    const actions = pending ? `
      <div class="kb-review-detail-actions">
        <button type="button" class="is-primary" data-review-action="approve" data-candidate-id="${esc(item.candidate_id)}"${review.action ? " disabled" : ""}>批准</button>
        <button type="button" data-review-action="edit" data-candidate-id="${esc(item.candidate_id)}"${review.action ? " disabled" : ""}>编辑后批准</button>
        <button type="button" data-review-action="merge" data-candidate-id="${esc(item.candidate_id)}"${review.action ? " disabled" : ""}>合并到既有事实</button>
        <button type="button" data-review-action="reject" data-candidate-id="${esc(item.candidate_id)}"${review.action ? " disabled" : ""}>驳回</button>
      </div>
    ` : `<span class="kb-review-tag is-${esc(status.tone)}">${esc(status.label)}</span>`;
    const editForm = review.editing && pending ? `
      <div class="kb-review-edit-form">
        <label>主体<input data-review-edit-field="s" value="${esc(fact.s || "")}" /></label>
        <label>关系<input data-review-edit-field="p" value="${esc(fact.p || "")}" /></label>
        <label>客体<input data-review-edit-field="o" value="${esc(fact.o || "")}" /></label>
        <div class="kb-review-edit-qualifiers">
          ${qualifiers.map(([name, value]) => `<label>${esc(name)}<input data-review-qualifier="${esc(name)}" value="${esc(value || "")}" /></label>`).join("")}
        </div>
        <label>审核说明<input id="kbReviewEditNote" value="修正抽取结果后批准" /></label>
        <div class="kb-review-edit-form-actions">
          <button type="button" data-review-action="cancel-edit">取消</button>
          <button type="button" class="is-primary" data-review-action="save-edit" data-candidate-id="${esc(item.candidate_id)}"${review.action ? " disabled" : ""}>保存并批准</button>
        </div>
      </div>
    ` : "";
    const decisionNote = decision ? `
      <div class="kb-review-decision-note">
        <b>${esc(kbReviewStatusMeta(item.status).label)}</b> · ${esc(decision.actor || "未记录操作者")} · ${esc(decision.created_at || "")}
        ${decision.note ? `<div>${esc(decision.note)}</div>` : ""}
      </div>
    ` : "";
    host.innerHTML = `
      <div class="kb-review-detail-head">
        <div>
          <span class="kb-review-tag is-${esc(item.risk || "medium")}">${esc(item.risk_label || item.risk || "")}</span>
          <span class="kb-review-tag">${esc(item.type_label || item.type || "")}</span>
          <h3>${esc(item.s || "—")}</h3>
          <small>${esc(item.candidate_id || "")} · ${esc((item.source_doc_ids || []).map((id) => `文献 #${id}`).join(" · ") || "来源未记录")}</small>
        </div>
        ${actions}
      </div>
      ${item.blocking ? `<div class="kb-review-warning is-blocking"><b>阻断项</b><div>该项涉及删除、来源减少或数值冲突，必须明确处理后才能应用审核结果。</div></div>` : ""}
      ${warnings.length ? `<div class="kb-review-warning"><b>审核提示</b><ul>${warnings.map((warning) => `<li>${esc(warning)}</li>`).join("")}</ul></div>` : ""}
      ${editForm}
      <div class="kb-review-compare">
        ${kbReviewFactCard(item.base_fact, "发布前")}
        ${kbReviewFactCard(item.proposed_fact || decision?.edited_fact, "本次候选", "is-new")}
      </div>
      <div class="kb-review-evidence">
        <b>证据原文与位置</b>
        <div class="kb-review-evidence-list">
          ${evidence.length ? evidence.map((row) => `
            <div class="kb-review-evidence-item">
              <p>${esc(row.text || "—")}</p>
              <small>${esc(row.doc_title || (row.doc_id ? `文献 #${row.doc_id}` : "来源未记录"))}${row.section_title ? ` · ${esc(row.section_title)}` : ""}${row.page_start ? ` · 第 ${esc(row.page_start)}${row.page_end && row.page_end !== row.page_start ? `–${esc(row.page_end)}` : ""} 页` : ""}${row.evidence_uid ? ` · ${esc(row.evidence_uid)}` : ""}</small>
            </div>
          `).join("") : '<div class="kb-inline-empty">候选事实未记录证据原文。</div>'}
        </div>
      </div>
      ${decisionNote}
    `;
  }

  function updateKbReviewSelectionState() {
    const review = state.kb.factReview;
    const count = review.selected.size;
    const approve = $("kbReviewApproveSelectedBtn");
    const reject = $("kbReviewRejectSelectedBtn");
    if (approve) approve.disabled = isSuperAdmin() && (count === 0 || Boolean(review.action));
    if (reject) reject.disabled = isSuperAdmin() && (count === 0 || Boolean(review.action));
    if (approve) approve.textContent = count ? `批准选中 ${count}` : "批准选中";
    if (reject) reject.textContent = count ? `驳回选中 ${count}` : "驳回选中";
  }

  async function loadKbReviewSummary() {
    const review = state.kb.factReview;
    if (!review.releaseId) return null;
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/review/summary`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(kbApiError(payload, response.status));
    review.summary = payload;
    renderKbReviewSummary(payload);
    return payload;
  }

  async function loadKbReviewCandidates({ quiet = false } = {}) {
    const review = state.kb.factReview;
    if (!review.releaseId) return null;
    const params = new URLSearchParams({
      page: String(review.page),
      page_size: String(review.pageSize),
    });
    if (review.status) params.set("status", review.status);
    if (review.type) params.set("type", review.type);
    if (review.risk) params.set("risk", review.risk);
    if (review.query) params.set("q", review.query);
    if (!quiet) $("kbReviewList").innerHTML = '<div class="kb-inline-empty">正在读取候选事实…</div>';
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/review/candidates?${params.toString()}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      if (response.status === 403) {
        await syncRoleFromServer();
        applyRole();
      }
      throw new Error(kbApiError(payload, response.status));
    }
    renderKbReviewCandidates(payload);
    return payload;
  }

  async function loadKbReviewCandidate(candidateId) {
    const review = state.kb.factReview;
    if (!review.releaseId || !candidateId) return null;
    review.selectedId = String(candidateId);
    review.editing = false;
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/review/candidates/${encodeURIComponent(candidateId)}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(kbApiError(payload, response.status));
    review.detail = payload.item;
    renderKbReviewCandidates();
    renderKbReviewDetail(payload.item);
    return payload.item;
  }

  async function loadKbReview({ reset = false } = {}) {
    const review = state.kb.factReview;
    if (!review.releaseId) return;
    if (reset) {
      review.loaded = false;
      review.items = [];
      review.detail = null;
      review.selectedId = "";
      review.selected = new Set();
      review.editing = false;
      review.page = 1;
    }
    review.loading = true;
    try {
      await Promise.all([loadKbReviewSummary(), loadKbReviewCandidates({ quiet: true })]);
      const preferred = review.items.find((item) => String(item.candidate_id) === String(review.selectedId)) || review.items[0];
      if (preferred) await loadKbReviewCandidate(preferred.candidate_id);
      else {
        review.detail = null;
        review.selectedId = "";
        renderKbReviewDetail(null);
      }
    } catch (error) {
      $("kbReviewList").innerHTML = `<div class="kb-inline-empty is-error">事实审核读取失败：${esc(String(error?.message || error))}</div>`;
      toast(`事实审核读取失败：${error?.message || error}`);
    } finally {
      review.loading = false;
      renderKbReviewSummary();
    }
  }

  function openKbReview(releaseId, label = "") {
    if (!isAdmin() || !releaseId) return;
    const panel = $("kbReviewPanel");
    if (!panel) return;
    state.kb.factReview.releaseId = String(releaseId);
    state.kb.factReview.status = "pending";
    state.kb.factReview.type = "";
    state.kb.factReview.risk = "";
    state.kb.factReview.query = "";
    $("kbReviewStatusFilter").value = "pending";
    $("kbReviewTypeFilter").value = "";
    $("kbReviewRiskFilter").value = "";
    $("kbReviewSearch").value = "";
    panel.hidden = false;
    $("kbReviewTitle").textContent = label ? `事实审核 · ${label}` : `事实审核 · ${releaseId}`;
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
    loadKbReview({ reset: true }).catch(() => {});
  }

  async function decideKbReviewCandidates(candidateIds, action, note = "", extra = {}) {
    if (!requireSuperAdmin()) return null;
    const review = state.kb.factReview;
    if (!review.releaseId || !candidateIds.length || review.action) return null;
    review.action = `${action}:${candidateIds.join(",")}`;
    updateKbReviewSelectionState();
    renderKbReviewDetail(review.detail);
    try {
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/review/decisions`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_ids: candidateIds,
          action,
          note,
          ...extra,
        }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      review.summary = payload.summary;
      review.selected = new Set();
      review.editing = false;
      showKbImportBanner("事实审核已记录", `${fmtCount(payload.count || candidateIds.length)} 条候选已更新；尚未影响活动知识库。`, "is-ok");
      toast("审核结果已记录");
      await loadKbReview();
      return payload;
    } catch (error) {
      showKbImportBanner("事实审核失败", String(error?.message || error), "is-error");
      toast(`审核失败：${error?.message || error}`);
      return null;
    } finally {
      review.action = "";
      updateKbReviewSelectionState();
      renderKbReviewSummary();
      renderKbReviewDetail(review.detail);
    }
  }

  async function runKbReviewAction(action, candidateId = "") {
    if (action !== "cancel-edit" && !requireSuperAdmin()) return;
    const review = state.kb.factReview;
    const id = String(candidateId || review.selectedId || "").trim();
    if (!id) return;
    if (action === "approve") {
      await decideKbReviewCandidates([id], "approve", "审核通过");
    } else if (action === "reject") {
      const note = window.prompt("请输入驳回原因", "证据不足或事实不准确");
      if (note === null) return;
      await decideKbReviewCandidates([id], "reject", note.trim());
    } else if (action === "edit") {
      review.editing = true;
      renderKbReviewDetail(review.detail);
    } else if (action === "cancel-edit") {
      review.editing = false;
      renderKbReviewDetail(review.detail);
    } else if (action === "save-edit") {
      const edited = { s: "", p: "", o: "", qualifiers: {} };
      $("kbReviewDetail").querySelectorAll("[data-review-edit-field]").forEach((input) => {
        edited[input.dataset.reviewEditField] = input.value.trim();
      });
      $("kbReviewDetail").querySelectorAll("[data-review-qualifier]").forEach((input) => {
        edited.qualifiers[input.dataset.reviewQualifier] = input.value.trim();
      });
      const note = $("kbReviewEditNote")?.value.trim() || "修正抽取结果后批准";
      await decideKbReviewCandidates([id], "edit", note, { edited_fact: edited });
    } else if (action === "merge") {
      const target = window.prompt("输入要合并到的既有 fact_id", String(review.detail?.base_fact_id || ""));
      if (target === null) return;
      const targetId = Number(target);
      if (!Number.isFinite(targetId) || targetId <= 0) {
        toast("请输入有效的 fact_id");
        return;
      }
      const note = window.prompt("请输入合并说明", `合并到事实 #${targetId}`);
      if (note === null) return;
      await decideKbReviewCandidates([id], "merge", note.trim(), { target_fact_id: targetId });
    }
  }

  async function applyKbReview() {
    if (!requireSuperAdmin()) return;
    const review = state.kb.factReview;
    if (!review.releaseId || review.action) return;
    if (!window.confirm("确认应用当前审核结果？这会重写隔离发布目录中的事实表，但不会切换活动版本。")) return;
    review.action = "apply";
    renderKbReviewSummary();
    try {
      const params = new URLSearchParams({ actor: "超级管理员" });
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/review/apply?${params.toString()}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      review.summary = payload.summary;
      showKbImportBanner(
        payload.warning ? "审核已应用，但任务状态未同步" : "审核结果已应用",
        payload.warning || `最终事实 ${fmtCount(payload.summary?.final_fact_count || 0)} 条。下一步可在发布管理中切换活动版本。`,
        payload.warning ? "is-warn" : "is-ok"
      );
      toast("审核结果已应用");
      await loadKbReview();
      await Promise.all([
        loadKbImportSummary(),
        loadKbImportJobs({ quiet: true }),
      ]);
      state.kb.releasesLoaded = false;
    } catch (error) {
      showKbImportBanner("应用审核失败", String(error?.message || error), "is-error");
      toast(`应用失败：${error?.message || error}`);
    } finally {
      review.action = "";
      renderKbReviewSummary();
      updateKbReviewSelectionState();
    }
  }

  async function bulkReviewSelected(action) {
    if (!requireSuperAdmin()) return;
    const review = state.kb.factReview;
    const ids = [...review.selected];
    if (!ids.length) return;
    if (action === "approve") {
      if (!window.confirm(`确认批准选中的 ${ids.length} 条候选事实？其中若有高风险项也会一并批准。`)) return;
      await decideKbReviewCandidates(ids, "approve", "批量批准");
    } else if (action === "reject") {
      const note = window.prompt("请输入批量驳回原因", "主题不相关或证据不足");
      if (note === null) return;
      await decideKbReviewCandidates(ids, "reject", note.trim());
    }
  }

  function kbNormalizationCategoryLabel(value) {
    return {
      entities: "实体",
      relations: "关系",
      locations: "地点",
      times: "时间",
      crops: "作物",
      diseases: "病害",
    }[value] || value || "未分类";
  }

  function renderKbNormalizationSummary(summary = null) {
    const host = $("kbNormalizationSummary");
    if (!host) return;
    const review = state.kb.normalizationReview;
    const data = summary || review.summary;
    if (!data) {
      host.innerHTML = '<div class="kb-inline-empty">尚未读取归一化审核摘要。</div>';
      return;
    }
    const pending = Number(data.pending || 0);
    const applied = Boolean(data.applied);
    const status = data.status_counts || {};
    host.innerHTML = [
      kbReviewSummaryChip("待确认词项", Number(data.total || 0)),
      kbReviewSummaryChip("待审核", pending, pending ? "pending" : "ok"),
      kbReviewSummaryChip("批准合并", Number(status.approved || 0), "ok"),
      kbReviewSummaryChip("保留独立", Number(status.rejected || 0)),
      `<span class="kb-review-chip${applied ? " is-ok" : (pending ? " is-pending" : "")}">${applied ? `已应用${data.applied_at ? ` · ${esc(data.applied_at)}` : ""}` : (pending ? "等待审核决定" : "决定已完成，等待应用")}</span>`,
    ].join("");
    const applyButton = $("kbNormalizationApplyBtn");
    if (applyButton) {
      applyButton.disabled = isSuperAdmin() && (!data.can_apply || Boolean(review.action));
      applyButton.textContent = applied ? "归一化决定已应用" : (review.action === "apply" ? "正在应用…" : "应用归一化决定");
    }
    $("kbNormalizationTitle").textContent = review.releaseId ? `归一化审核 · ${review.releaseId}` : "待确认词项";
  }

  function renderKbNormalizationList(payload = null) {
    const review = state.kb.normalizationReview;
    const list = $("kbNormalizationList");
    if (!list) return;
    if (payload) {
      review.items = Array.isArray(payload.items) ? payload.items : [];
      review.total = Number(payload.total || 0);
      review.page = Number(payload.page || 1);
      review.pages = Number(payload.pages || 1);
      review.pageSize = Number(payload.page_size || review.pageSize);
      review.loaded = true;
    }
    const count = Number(review.total || 0);
    $("kbNormalizationCount").textContent = count ? `共 ${fmtCount(count)} 条` : "无待确认词项";
    $("kbNormalizationPageInfo").textContent = `第 ${review.page} / ${Math.max(1, review.pages)} 页`;
    $("kbNormalizationPrevBtn").disabled = review.page <= 1 || Boolean(review.loading);
    $("kbNormalizationNextBtn").disabled = review.page >= review.pages || Boolean(review.loading);
    if (!review.items.length) {
      list.innerHTML = '<div class="kb-inline-empty">当前筛选条件下没有待确认词项。</div>';
      return;
    }
    list.innerHTML = review.items.map((item) => {
      const status = String(item.status || "pending");
      const statusLabel = status === "approved" ? "批准合并" : status === "edited" ? "编辑目标" : status === "rejected" ? "保留独立" : "待审核";
      return `
        <article class="kb-review-row is-normalization${String(item.candidate_id) === String(review.selectedId) ? " is-active" : ""}" data-normalization-candidate="${esc(item.candidate_id)}" tabindex="0" role="button" aria-pressed="${String(item.candidate_id) === String(review.selectedId)}">
          <div class="kb-review-row-copy">
            <b>${esc(item.term || "—")}</b>
            <p>${esc(item.normalized_term || item.term || "—")} → ${esc(item.canonical || "—")}</p>
            <small>${esc(kbNormalizationCategoryLabel(item.category))} · ${esc(item.reason || "待确认")}</small>
          </div>
          <div class="kb-review-row-meta">
            <span class="kb-review-tag is-${esc(status)}">${statusLabel}</span>
          </div>
        </article>
      `;
    }).join("");
  }

  function renderKbNormalizationDetail(item = null) {
    const host = $("kbNormalizationDetail");
    if (!host) return;
    if (!item) {
      host.innerHTML = '<div class="kb-inline-empty">选择左侧词项，确认是否合并到既有 canonical。</div>';
      return;
    }
    const pending = String(item.status || "pending") === "pending";
    const decision = item.decision || null;
    const actions = pending ? `
      <div class="kb-review-detail-actions">
        <button type="button" class="is-primary" data-normalization-action="approve" data-candidate-id="${esc(item.candidate_id)}">批准合并</button>
        <button type="button" data-normalization-action="edit" data-candidate-id="${esc(item.candidate_id)}">编辑目标</button>
        <button type="button" data-normalization-action="reject" data-candidate-id="${esc(item.candidate_id)}">保留独立</button>
      </div>
    ` : `<span class="kb-review-tag is-${esc(item.status || "pending")}">${esc(item.status || "pending")}</span>`;
    const numeric = Array.isArray(item.numeric_signature) && item.numeric_signature.length
      ? item.numeric_signature.join(" · ")
      : "无数字签名";
    host.innerHTML = `
      <div class="kb-review-detail-head">
        <div>
          <span class="workspace-eyebrow">${esc(kbNormalizationCategoryLabel(item.category))}</span>
          <h3>${esc(item.term || "—")}</h3>
          <small>${esc(item.candidate_id || "")} · ${esc(item.reason || "待确认")}</small>
        </div>
        ${actions}
      </div>
      <div class="kb-review-warning is-blocking"><b>发布阻断项</b><div>未完成决定或未应用决定时，该 release 不能发布。拒绝表示保留为新 canonical，不会写入旧 canonical 映射。</div></div>
      <div class="kb-review-compare">
        <div class="kb-review-fact-card">
          <span>规范化形式</span>
          <dl class="kb-review-spo"><dt>词项</dt><dd>${esc(item.normalized_term || item.term || "—")}</dd><dt>数字签名</dt><dd>${esc(numeric)}</dd></dl>
        </div>
        <div class="kb-review-fact-card is-new">
          <span>拟采用的 canonical</span>
          <dl class="kb-review-spo"><dt>目标</dt><dd>${esc(decision?.canonical || item.canonical || "—")}</dd><dt>决定</dt><dd>${esc(decision?.action || "待审核")}</dd></dl>
        </div>
      </div>
      <div class="kb-review-evidence">
        <b>判定依据</b>
        <p>${esc(item.reason || "旧词表已有相同规范化词项，需要人工确认数值、单位或语义是否兼容。")}</p>
        ${decision ? `<small>${esc(decision.actor || "管理员")} · ${esc(decision.created_at || "")}${decision.note ? ` · ${esc(decision.note)}` : ""}</small>` : ""}
      </div>
    `;
  }

  async function loadKbNormalizationSummary() {
    const review = state.kb.normalizationReview;
    if (!review.releaseId) return null;
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/summary`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(kbApiError(payload, response.status));
    review.summary = payload;
    renderKbNormalizationSummary(payload);
    return payload;
  }

  async function loadKbNormalizationCandidates({ quiet = false } = {}) {
    const review = state.kb.normalizationReview;
    if (!review.releaseId) return null;
    const params = new URLSearchParams({ page: String(review.page), page_size: String(review.pageSize) });
    if (review.status) params.set("status", review.status);
    if (review.category) params.set("category", review.category);
    if (review.query) params.set("q", review.query);
    if (!quiet) $("kbNormalizationList").innerHTML = '<div class="kb-inline-empty">正在读取待确认词项…</div>';
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/candidates?${params.toString()}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(kbApiError(payload, response.status));
    renderKbNormalizationList(payload);
    return payload;
  }

  async function loadKbNormalizationItem(candidateId) {
    const review = state.kb.normalizationReview;
    if (!review.releaseId || !candidateId) return null;
    review.selectedId = String(candidateId);
    const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/candidates/${encodeURIComponent(candidateId)}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(kbApiError(payload, response.status));
    review.detail = payload.item;
    renderKbNormalizationList();
    renderKbNormalizationDetail(payload.item);
    return payload.item;
  }

  async function loadKbNormalization({ reset = false } = {}) {
    const review = state.kb.normalizationReview;
    if (!review.releaseId) return;
    if (reset) {
      review.loaded = false;
      review.items = [];
      review.detail = null;
      review.selectedId = "";
      review.page = 1;
    }
    review.loading = true;
    try {
      await Promise.all([loadKbNormalizationSummary(), loadKbNormalizationCandidates({ quiet: true })]);
      const preferred = review.items.find((item) => String(item.candidate_id) === String(review.selectedId)) || review.items[0];
      if (preferred) await loadKbNormalizationItem(preferred.candidate_id);
      else {
        review.detail = null;
        review.selectedId = "";
        renderKbNormalizationDetail(null);
      }
    } catch (error) {
      $("kbNormalizationList").innerHTML = `<div class="kb-inline-empty is-error">归一化审核读取失败：${esc(String(error?.message || error))}</div>`;
      toast(`归一化审核读取失败：${error?.message || error}`);
    } finally {
      review.loading = false;
      renderKbNormalizationSummary();
    }
  }

  function openKbNormalization(releaseId) {
    if (!isAdmin() || !releaseId) return;
    const panel = $("kbNormalizationPanel");
    if (!panel) return;
    const review = state.kb.normalizationReview;
    review.releaseId = String(releaseId);
    review.status = "pending";
    review.category = "";
    review.query = "";
    $("kbNormalizationStatusFilter").value = "pending";
    $("kbNormalizationCategoryFilter").value = "";
    $("kbNormalizationSearch").value = "";
    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
    loadKbNormalization({ reset: true }).catch(() => {});
  }

  async function decideKbNormalization(candidateIds, action, note = "", editedCanonical = "") {
    if (!requireSuperAdmin()) return null;
    const review = state.kb.normalizationReview;
    if (!review.releaseId || !candidateIds.length || review.action) return null;
    review.action = `${action}:${candidateIds.length}`;
    renderKbNormalizationSummary();
    try {
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/decisions`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_ids: candidateIds,
          action,
          note,
          edited_canonical: editedCanonical,
        }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      review.summary = payload.summary;
      showKbImportBanner("归一化决定已记录", `${fmtCount(payload.count || candidateIds.length)} 条词项已更新；尚未写入活动知识库。`, "is-ok");
      toast("归一化决定已记录");
      await loadKbNormalization();
      return payload;
    } catch (error) {
      showKbImportBanner("归一化审核失败", String(error?.message || error), "is-error");
      toast(`归一化审核失败：${error?.message || error}`);
      return null;
    } finally {
      review.action = "";
      renderKbNormalizationSummary();
    }
  }

  async function runKbNormalizationAction(action, candidateId = "") {
    if (!requireSuperAdmin()) return;
    const review = state.kb.normalizationReview;
    const id = String(candidateId || review.selectedId || "").trim();
    if (!id) return;
    if (action === "approve") {
      await decideKbNormalization([id], "approve", "批准合并到既有 canonical");
    } else if (action === "reject") {
      const note = window.prompt("请输入保留为独立词项的原因", "数值或语义不兼容，保留新 canonical");
      if (note === null) return;
      await decideKbNormalization([id], "reject", note.trim());
    } else if (action === "edit") {
      const target = window.prompt("输入要映射到的 canonical", String(review.detail?.canonical || ""));
      if (target === null) return;
      if (!target.trim()) {
        toast("目标 canonical 不能为空");
        return;
      }
      await decideKbNormalization([id], "edit", "人工指定 canonical", target.trim());
    }
  }

  async function approveAllPendingNormalization() {
    if (!requireSuperAdmin()) return;
    const review = state.kb.normalizationReview;
    if (!review.releaseId || review.action) return;
    const ids = [];
    let page = 1;
    let pages = 1;
    do {
      const params = new URLSearchParams({ page: String(page), page_size: "200", status: "pending" });
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/candidates?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      ids.push(...(payload.items || []).map((item) => String(item.candidate_id)));
      pages = Number(payload.pages || 1);
      page += 1;
    } while (page <= pages);
    if (!ids.length) {
      toast("没有待审核词项");
      return;
    }
    if (!window.confirm(`确认批准全部 ${ids.length} 条待审核词项？数值冲突项也会合并到现有 canonical。`)) return;
    await decideKbNormalization(ids, "approve", "批量批准全部待审词项");
  }

  async function applyKbNormalization() {
    if (!requireSuperAdmin()) return;
    const review = state.kb.normalizationReview;
    if (!review.releaseId || review.action) return;
    if (!window.confirm("确认应用归一化决定？系统会重建隔离版本的事实表，并重新生成事实审核候选；R13 活动知识库不会立即改变。")) return;
    review.action = "apply";
    renderKbNormalizationSummary();
    try {
      const params = new URLSearchParams({ actor: "超级管理员" });
      const response = await fetch(`/api/admin/kb/releases/${encodeURIComponent(review.releaseId)}/normalization/review/apply?${params.toString()}`, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(kbApiError(payload, response.status));
      await loadKbNormalizationSummary();
      state.kb.releasesLoaded = false;
      await Promise.all([loadKbImportSummary(), loadKbImportJobs({ quiet: true })]);
      const factTotal = Number(payload.fact_review?.total || 0);
      if (factTotal > 0) {
        showKbImportBanner("归一化已应用，进入事实审核", `已重建事实并生成 ${fmtCount(factTotal)} 条事实候选；请继续完成事实审核后再发布。`, "is-ok");
        openKbReview(review.releaseId, review.releaseId);
      } else {
        showKbImportBanner("归一化审核已应用", "事实已按新映射重建，当前版本可进入发布管理。", "is-ok");
      }
      toast("归一化决定已应用");
    } catch (error) {
      showKbImportBanner("应用归一化决定失败", String(error?.message || error), "is-error");
      toast(`应用失败：${error?.message || error}`);
    } finally {
      review.action = "";
      renderKbNormalizationSummary();
    }
  }

  function graphTypeClass(type) {
    return {
      "病害": "graph-node-disease",
      "病原": "graph-node-pathogen",
      "药剂": "graph-node-drug",
      "地区": "graph-node-region",
      "时期": "graph-node-stage",
      "品种": "graph-node-variety",
      "性状": "graph-node-trait",
    }[type] || "graph-node-other";
  }

  function graphLabelLines(value, width = 8) {
    const chars = Array.from(String(value || "未命名实体"));
    if (chars.length <= width) return [chars.join("")];
    const second = chars.slice(width, width * 2);
    if (chars.length > width * 2) {
      second.splice(Math.max(0, second.length - 1), 1, "…");
    }
    return [chars.slice(0, width).join(""), second.join("")];
  }

  function graphErrorDetail(payload, status) {
    const detail = payload?.detail;
    if (typeof detail === "string") return detail;
    if (detail?.message) return detail.message;
    return `HTTP ${status}`;
  }

  function setGraphCanvasState(title, detail, { error = false, loading = false } = {}) {
    stopGraphLayout();
    const empty = $("graphCanvasEmpty");
    if (!empty) return;
    empty.hidden = false;
    empty.classList.toggle("is-error", error);
    empty.innerHTML = `
      ${loading ? '<span class="graph-loading-orbit"></span>' : `<span>${error ? "!" : "◎"}</span>`}
      <b>${esc(title)}</b>
      <p>${esc(detail)}</p>
    `;
  }

  function renderGraphSummary(payload) {
    state.graph.summary = payload;
    state.graph.loaded = true;
    const badge = $("graphVersionBadge");
    if (badge) {
      badge.textContent = `v30 图谱 · ${fmtCount(payload.entities)} 实体`;
      badge.title = `${fmtCount(payload.documents)} 篇文献 · ${fmtCount(payload.facts)} 条事实 · ${fmtCount(payload.evidence)} 条证据`;
    }
    const dataChip = $("graphDataChip");
    if (dataChip) dataChip.textContent = `真实数据 · ${fmtCount(payload.facts)} 事实`;
    updateGraphMode();
  }

  function updateGraphMode() {
    const chip = $("graphModeChip");
    const depthButton = $("graphDepthBtn");
    if (state.graph.overview) {
      if (chip) chip.textContent = "全库缩略图";
      if (depthButton) depthButton.disabled = true;
      return;
    }
    const depth = isAdmin() && state.graph.depth === 2 ? 2 : 1;
    state.graph.depth = depth;
    if (chip) chip.textContent = depth === 2 ? "两跳关系" : "一跳关系";
    if (depthButton) {
      depthButton.textContent = depth === 2 ? "收回到一跳" : "展开两跳";
      depthButton.disabled = !state.graph.selected || state.graph.loading;
    }
  }

  function graphRelationCard(relation, { open = false, showInternal = false } = {}) {
    const qualifiers = Object.entries(relation.qualifiers || {});
    const sources = Array.isArray(relation.sources) ? relation.sources : [];
    const evidenceCount = Number(relation.evidence_count || sources.length || 0);
    const direction = relation.direction === "incoming" ? "反向关系" : "正向关系";
    const sourceHtml = sources.length
      ? sources.map((source) => `
          <figure class="graph-evidence">
            <p>${esc(cleanEvidenceText(source.text))}</p>
            <figcaption>
              <span>${esc(source.doc_title || "未标注文献")}</span>
              <small>${esc(source.page_label || "页码未定位")}</small>
            </figcaption>
          </figure>
        `).join("")
      : '<div class="graph-inline-empty">该事实暂无可定位的原文证据。</div>';
    const qualifierHtml = qualifiers.length
      ? `<div class="graph-condition-row">${qualifiers.map(([key, value]) => `<span>${esc(key)}：${esc(value)}</span>`).join("")}</div>`
      : "";
    const internalHtml = showInternal && relation.fact_id !== undefined
      ? `<small class="graph-fact-id">事实编号 #${esc(relation.fact_id)}</small>`
      : "";
    return `
      <details class="graph-relation-card"${open ? " open" : ""}>
        <summary>
          <span class="graph-relation-spo"><b>${esc(relation.subject)}</b><em>${esc(relation.predicate)}</em><b>${esc(relation.object)}</b></span>
          <small>${direction} · ${fmtCount(evidenceCount)} 条证据</small>
        </summary>
        <div class="graph-relation-body">
          ${qualifierHtml}
          ${internalHtml}
          ${sourceHtml}
          <div class="graph-relation-actions">
            <button type="button" data-graph-entity="${esc(relation.subject)}">以主体为中心</button>
            <button type="button" data-graph-entity="${esc(relation.object)}">以客体为中心</button>
          </div>
        </div>
      </details>
    `;
  }

  function renderGraphSearchResults(payload) {
    const box = $("graphSearchResults");
    const input = $("graphSearchInput");
    const hint = $("graphSearchHint");
    if (!box || !input) return;
    const items = Array.isArray(payload?.items) ? payload.items : [];
    state.graph.results = items;
    if (hint) hint.textContent = payload?.total ? `${fmtCount(payload.total)} 个匹配` : "实体搜索";
    if (!items.length) {
      box.innerHTML = '<div class="graph-search-empty">没有匹配实体，请尝试更短的关键词。</div>';
    } else {
      box.innerHTML = items.map((item) => `
        <button type="button" class="graph-search-item" data-graph-entity="${esc(item.entity)}">
          <span><b>${esc(item.entity)}</b><small>${esc(item.type)} · ${fmtCount(item.degree)} 条关系</small></span>
          <em>${fmtCount(item.doc_count)} 篇</em>
        </button>
      `).join("");
    }
    box.hidden = false;
    input.setAttribute("aria-expanded", "true");
  }

  function renderGraphSuggestions() {
    const summary = state.graph.summary;
    if (!summary) return;
    const items = (summary.top_entities || []).map((item) => ({
      entity: item.entity,
      type: item.type,
      degree: item.degree,
      doc_count: Number(item.doc_count || 0),
      predicate_count: Number(item.predicate_count || 0),
    }));
    renderGraphSearchResults({ items, total: items.length });
  }

  function hideGraphSearch() {
    const box = $("graphSearchResults");
    const input = $("graphSearchInput");
    if (box) box.hidden = true;
    if (input) input.setAttribute("aria-expanded", "false");
  }

  async function searchGraph(query) {
    const value = String(query || "").trim();
    state.graph.query = value;
    if (!value) {
      renderGraphSuggestions();
      return;
    }
    const requestId = ++state.graph.searchSeq;
    try {
      const params = new URLSearchParams({ q: value, limit: "12" });
      const response = await fetch(`/api/graph/search?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      if (requestId !== state.graph.searchSeq) return;
      renderGraphSearchResults(payload);
    } catch (error) {
      const box = $("graphSearchResults");
      if (box) {
        box.innerHTML = `<div class="graph-search-empty is-error">${esc(String(error?.message || error))}</div>`;
        box.hidden = false;
      }
    }
  }

  function stopGraphLayout() {
    const layout = state.graph.layout;
    if (!layout) return;
    stopGraphMotion(layout);
    if (layout.frame) window.cancelAnimationFrame(layout.frame);
    layout.frame = 0;
    layout.running = false;
  }

  function stopGraphMotion(layout = state.graph.layout) {
    if (!layout) return;
    if (layout.motionFrame) window.cancelAnimationFrame(layout.motionFrame);
    layout.motionFrame = 0;
    layout.motionRunning = false;
  }

  function graphViewport() {
    const svg = $("graphSvg");
    const rect = svg?.getBoundingClientRect();
    return {
      width: Math.max(640, Math.round(rect?.width || 1000)),
      height: Math.max(480, Math.round(rect?.height || 650)),
    };
  }

  function graphNodeRadius(node, dense = false, overview = false) {
    if (overview) {
      const degree = Math.max(0, Number(node.degree || 0));
      return Math.max(5, Math.min(16, 4.5 + Math.log10(degree + 1) * 3.2));
    }
    if (node.center) return 44;
    if (Number(node.hop || 1) > 1) return dense ? 16 : 22;
    return dense ? 18 : 26;
  }

  function initialGraphPositions(nodes, edges, width, height, overview = false) {
    const positions = new Map();
    if (overview) {
      const centerX = width / 2;
      const centerY = (height - 74) / 2;
      const maxRadiusX = Math.max(120, width * 0.46);
      const maxRadiusY = Math.max(100, (height - 74) * 0.46);
      const ranked = [...nodes].sort((left, right) => Number(right.degree || 0) - Number(left.degree || 0));
      ranked.forEach((node, index) => {
        const angle = index * 2.399963;
        const radius = Math.sqrt((index + 0.5) / Math.max(1, ranked.length));
        positions.set(node.id, {
          x: Math.max(34, Math.min(width - 34, centerX + Math.cos(angle) * maxRadiusX * radius)),
          y: Math.max(34, Math.min(height - 70, centerY + Math.sin(angle) * maxRadiusY * radius)),
          r: graphNodeRadius(node, true, true),
          ring: 1,
        });
      });
      return positions;
    }
    const center = nodes.find((node) => node.center) || nodes[0];
    if (!center) return positions;
    const dense = nodes.length > 45;
    const bottomInset = 74;
    const centerX = width / 2;
    const centerY = (height - bottomInset) / 2;
    positions.set(center.id, { x: centerX, y: centerY, r: graphNodeRadius(center, dense), ring: 0 });
    const visibleIds = new Set([center.id]);
    edges.forEach((edge) => {
      visibleIds.add(edge.source);
      visibleIds.add(edge.target);
    });
    const ringOne = nodes.filter((node) => !node.center && visibleIds.has(node.id) && Number(node.hop || 1) <= 1);
    const ringTwo = nodes.filter((node) => !node.center && visibleIds.has(node.id) && Number(node.hop || 1) > 1);
    const clampX = (value) => Math.max(42, Math.min(width - 42, value));
    const clampY = (value) => Math.max(42, Math.min(height - bottomInset, value));
    const placeRing = (ring, rx, ry, startAngle, radius, ringLevel) => {
      ring.forEach((node, index) => {
        const angle = startAngle + (Math.PI * 2 * index) / Math.max(1, ring.length);
        positions.set(node.id, {
          x: clampX(centerX + Math.cos(angle) * rx),
          y: clampY(centerY + Math.sin(angle) * ry),
          r: radius,
          ring: ringLevel,
        });
      });
    };
    const hasOuter = ringTwo.length > 0;
    const oneRx = hasOuter ? Math.min(width * 0.27, 300) : Math.min(width * 0.38, 380);
    const oneRy = hasOuter ? Math.min(height * 0.25, 190) : Math.min(height * 0.34, 270);
    if (dense && !hasOuter && ringOne.length > 34) {
      const innerCount = Math.ceil(ringOne.length * 0.42);
      placeRing(
        ringOne.slice(0, innerCount),
        Math.min(width * 0.24, 250),
        Math.min(height * 0.22, 150),
        -Math.PI / 2,
        18,
        1,
      );
      placeRing(
        ringOne.slice(innerCount),
        Math.min(width * 0.41, 430),
        Math.min(height * 0.37, 280),
        -Math.PI / 2 + 0.1,
        18,
        2,
      );
    } else {
      placeRing(ringOne, oneRx, oneRy, -Math.PI / 2, dense ? 18 : 26, 1);
    }
    if (ringTwo.length) {
      placeRing(ringTwo, Math.min(width * 0.43, 470), Math.min(height * 0.42, 315), -Math.PI / 2 + 0.16, dense ? 16 : 22, 2);
    }
    nodes.forEach((node, index) => {
      if (positions.has(node.id)) return;
      const angle = index * 2.399963;
      positions.set(node.id, {
        x: clampX(centerX + Math.cos(angle) * Math.min(width * 0.34, 340)),
        y: clampY(centerY + Math.sin(angle) * Math.min(height * 0.32, 250)),
        r: graphNodeRadius(node, dense),
        ring: 1,
      });
    });
    return positions;
  }

  function updateGraphGeometry(layout) {
    if (!layout) return;
    layout.nodes.forEach((node) => {
      node.el?.setAttribute("transform", `translate(${node.x.toFixed(2)} ${node.y.toFixed(2)})`);
    });
    layout.edges.forEach((edge) => {
      const source = edge.sourceNode;
      const target = edge.targetNode;
      if (!source || !target || !edge.lineEl) return;
      const dx = target.x - source.x;
      const dy = target.y - source.y;
      const distance = Math.max(0.01, Math.hypot(dx, dy));
      const ux = dx / distance;
      const uy = dy / distance;
      const x1 = source.x + ux * (source.radius + 4);
      const y1 = source.y + uy * (source.radius + 4);
      const x2 = target.x - ux * (target.radius + 9);
      const y2 = target.y - uy * (target.radius + 9);
      edge.lineEl.setAttribute("x1", x1.toFixed(2));
      edge.lineEl.setAttribute("y1", y1.toFixed(2));
      edge.lineEl.setAttribute("x2", x2.toFixed(2));
      edge.lineEl.setAttribute("y2", y2.toFixed(2));
      if (edge.labelEl) {
        edge.labelEl.setAttribute("x", ((x1 + x2) / 2).toFixed(2));
        edge.labelEl.setAttribute("y", (((y1 + y2) / 2) - 6).toFixed(2));
      }
    });
  }

  function stepGraphLayout(layout, alpha) {
    const nodes = layout.nodes;
    const centerX = layout.width / 2;
    const centerY = (layout.height - 74) / 2;
    for (let leftIndex = 0; leftIndex < nodes.length; leftIndex += 1) {
      const left = nodes[leftIndex];
      for (let rightIndex = leftIndex + 1; rightIndex < nodes.length; rightIndex += 1) {
        const right = nodes[rightIndex];
        let dx = right.x - left.x;
        let dy = right.y - left.y;
        if (Math.abs(dx) + Math.abs(dy) < 0.01) {
          dx = ((leftIndex + rightIndex) % 2 ? 1 : -1) * 0.6;
          dy = 0.6;
        }
        const distance = Math.max(0.1, Math.hypot(dx, dy));
        const minDistance = left.radius + right.radius + 18;
        const repulsion = (13000 * alpha) / (distance * distance);
        const collision = distance < minDistance ? (minDistance - distance) * 0.04 : 0;
        const force = repulsion + collision;
        const ux = dx / distance;
        const uy = dy / distance;
        if (!left.fixed) {
          left.vx -= ux * force;
          left.vy -= uy * force;
        }
        if (!right.fixed) {
          right.vx += ux * force;
          right.vy += uy * force;
        }
      }
    }
    layout.edges.forEach((edge) => {
      const source = edge.sourceNode;
      const target = edge.targetNode;
      if (!source || !target) return;
      const dx = target.x - source.x;
      const dy = target.y - source.y;
      const distance = Math.max(0.1, Math.hypot(dx, dy));
      const outerNode = source.center ? target : (target.center ? source : null);
      const centerDesired = outerNode?.ring === 2 ? 300 : 180;
      const desired = source.center || target.center
        ? Math.max(centerDesired, source.radius + target.radius + 105)
        : Math.max(118, source.radius + target.radius + 65);
      const force = (distance - desired) * 0.006 * alpha;
      const ux = dx / distance;
      const uy = dy / distance;
      if (!source.fixed) {
        source.vx += ux * force;
        source.vy += uy * force;
      }
      if (!target.fixed) {
        target.vx -= ux * force;
        target.vy -= uy * force;
      }
    });
    nodes.forEach((node) => {
      if (node.fixed) {
        node.vx = 0;
        node.vy = 0;
        return;
      }
      node.vx += (centerX - node.x) * (node.center ? 0.025 : 0.0018) * alpha;
      node.vy += (centerY - node.y) * (node.center ? 0.025 : 0.0018) * alpha;
      node.vx *= 0.85;
      node.vy *= 0.85;
      const speed = Math.hypot(node.vx, node.vy);
      if (speed > 15) {
        node.vx = (node.vx / speed) * 15;
        node.vy = (node.vy / speed) * 15;
      }
      node.x = Math.max(node.radius + 28, Math.min(layout.width - node.radius - 28, node.x + node.vx));
      node.y = Math.max(node.radius + 28, Math.min(layout.height - node.radius - 76, node.y + node.vy));
    });
  }

  function startGraphLayout(layout, { alpha = 1 } = {}) {
    if (!layout || layout !== state.graph.layout) return;
    stopGraphMotion(layout);
    if (layout.frame) window.cancelAnimationFrame(layout.frame);
    layout.alpha = Math.max(alpha, layout.alpha || 0);
    layout.running = true;
    const tick = () => {
      if (layout !== state.graph.layout || !layout.running) return;
      const steps = layout.nodes.length > 46 ? 1 : 2;
      for (let step = 0; step < steps; step += 1) stepGraphLayout(layout, layout.alpha);
      updateGraphGeometry(layout);
      layout.alpha *= steps > 1 ? 0.977 : 0.987;
      if (layout.alpha > 0.012) {
        layout.frame = window.requestAnimationFrame(tick);
      } else {
        layout.frame = 0;
        layout.running = false;
      }
    };
    layout.frame = window.requestAnimationFrame(tick);
  }

  function startOverviewMotion(layout) {
    if (!layout?.overview || layout !== state.graph.layout) return;
    stopGraphMotion(layout);
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const baseNodes = layout.nodes.map((node, index) => ({
      node,
      x: node.x,
      y: node.y,
      phase: index * 0.83,
      amplitude: 12 + (index % 7) * 1.35 + node.radius * 0.22,
      speed: 0.46 + (index % 11) * 0.022,
      orbit: 0.18 + (index % 5) * 0.025,
    }));
    const startedAt = performance.now();
    let previous = 0;
    layout.motionRunning = true;
    const tick = (now) => {
      if (layout !== state.graph.layout || !layout.motionRunning) return;
      if (now - previous >= 33) {
        previous = now;
        const elapsed = (now - startedAt) / 1000;
        baseNodes.forEach((item) => {
          const drift = elapsed * item.speed + item.phase;
          const secondary = elapsed * item.orbit + item.phase * 0.7;
          item.node.x = Math.max(
            item.node.radius + 24,
            Math.min(layout.width - item.node.radius - 24, item.x + Math.cos(drift) * item.amplitude + Math.sin(secondary) * item.amplitude * 0.3),
          );
          item.node.y = Math.max(
            item.node.radius + 24,
            Math.min(layout.height - item.node.radius - 72, item.y + Math.sin(drift) * item.amplitude * 0.68 + Math.cos(secondary) * item.amplitude * 0.26),
          );
        });
        updateGraphGeometry(layout);
      }
      layout.motionFrame = window.requestAnimationFrame(tick);
    };
    layout.motionFrame = window.requestAnimationFrame(tick);
  }

  function wakeGraphLayout(layout, alpha = 0.32) {
    if (!layout) return;
    if (layout.overview) {
      startOverviewMotion(layout);
      return;
    }
    layout.alpha = Math.max(layout.alpha || 0, alpha);
    if (!layout.running) startGraphLayout(layout, { alpha: layout.alpha });
  }

  function graphPointerPoint(svg, event) {
    const matrix = svg?.getScreenCTM?.();
    if (!matrix) return null;
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    return point.matrixTransform(matrix.inverse());
  }

  function beginGraphDrag(event) {
    const svg = $("graphSvg");
    const layout = state.graph.layout;
    if (!svg || !layout) return;
    const nodeEl = event.target.closest?.(".graph-node");
    if (!nodeEl || !svg.contains(nodeEl)) return;
    const node = layout.nodeById.get(nodeEl.dataset.graphId);
    if (!node) return;
    if (layout.overview) stopGraphMotion(layout);
    const wasFixed = Boolean(node.fixed);
    node.fixed = true;
    node.vx = 0;
    node.vy = 0;
    nodeEl.classList.add("is-dragging");
    state.graph.drag = {
      node,
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      moved: false,
      wasFixed,
    };
    try {
      svg.setPointerCapture(event.pointerId);
    } catch (_error) {
      // Pointer capture is best-effort on older browsers.
    }
  }

  function moveGraphDrag(event) {
    const drag = state.graph.drag;
    const layout = state.graph.layout;
    const svg = $("graphSvg");
    if (!drag || !layout || !svg || event.pointerId !== drag.pointerId) return;
    if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 3) drag.moved = true;
    const point = graphPointerPoint(svg, event);
    if (!point) return;
    drag.node.x = Math.max(drag.node.radius + 28, Math.min(layout.width - drag.node.radius - 28, point.x));
    drag.node.y = Math.max(drag.node.radius + 28, Math.min(layout.height - drag.node.radius - 76, point.y));
    drag.node.vx = 0;
    drag.node.vy = 0;
    drag.node.fixed = true;
    updateGraphGeometry(layout);
    if (!layout.overview) wakeGraphLayout(layout, 0.28);
  }

  function endGraphDrag(event) {
    const drag = state.graph.drag;
    const svg = $("graphSvg");
    const layout = state.graph.layout;
    if (!drag || (event.pointerId !== undefined && event.pointerId !== drag.pointerId)) return;
    let selectEntity = false;
    if (drag.moved) {
      state.graph.suppressClickUntil = Date.now() + 420;
      drag.node.el?.classList.add("is-pinned");
      if (layout?.overview) {
        drag.node.fixed = false;
        drag.node.el?.classList.remove("is-pinned");
      }
    } else if (!drag.wasFixed) {
      drag.node.fixed = false;
      if (!layout?.overview) wakeGraphLayout(layout, 0.16);
      selectEntity = event.type === "pointerup";
    } else {
      selectEntity = event.type === "pointerup";
    }
    drag.node.el?.classList.remove("is-dragging");
    try {
      if (svg?.hasPointerCapture?.(drag.pointerId)) svg.releasePointerCapture(drag.pointerId);
    } catch (_error) {
      // Ignore capture release failures after pointer cancellation.
    }
    state.graph.drag = null;
    if (layout?.overview && !selectEntity) startOverviewMotion(layout);
    if (selectEntity) {
      state.graph.suppressClickUntil = Date.now() + 420;
      selectGraphEntity(drag.node.label).catch(() => {});
    }
  }

  function resetGraphLayout() {
    const layout = state.graph.layout;
    const svg = $("graphSvg");
    if (!layout || !svg) return;
    const positions = initialGraphPositions(layout.nodes, layout.edges, layout.width, layout.height, Boolean(layout.overview));
    layout.nodes.forEach((node) => {
      const position = positions.get(node.id);
      if (position) {
        node.x = position.x;
        node.y = position.y;
        node.ring = position.ring;
      }
      node.vx = 0;
      node.vy = 0;
      node.fixed = Boolean(node.center);
      node.el?.classList.remove("is-pinned", "is-dragging");
    });
    svg.setAttribute("viewBox", `0 0 ${layout.width} ${layout.height}`);
    updateGraphGeometry(layout);
    if (layout.overview) {
      startOverviewMotion(layout);
      return;
    }
    layout.alpha = 1;
    startGraphLayout(layout, { alpha: 1 });
  }

  function fitGraphViewport() {
    const layout = state.graph.layout;
    const svg = $("graphSvg");
    if (!layout || !svg || !layout.nodes.length) return;
    const minX = Math.min(...layout.nodes.map((node) => node.x - node.radius));
    const minY = Math.min(...layout.nodes.map((node) => node.y - node.radius));
    const maxX = Math.max(...layout.nodes.map((node) => node.x + node.radius));
    const maxY = Math.max(...layout.nodes.map((node) => node.y + node.radius));
    const padding = 64;
    const rect = svg.getBoundingClientRect();
    const aspect = rect.width > 0 && rect.height > 0 ? rect.width / rect.height : layout.width / layout.height;
    let width = Math.max(560, maxX - minX + padding * 2);
    let height = Math.max(400, maxY - minY + padding * 2);
    if (width / height > aspect) height = width / aspect;
    else width = height * aspect;
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;
    svg.setAttribute("viewBox", `${(centerX - width / 2).toFixed(2)} ${(centerY - height / 2).toFixed(2)} ${width.toFixed(2)} ${height.toFixed(2)}`);
  }

  function renderGraphCanvas(payload) {
    const svg = $("graphSvg");
    const empty = $("graphCanvasEmpty");
    if (!svg) return;
    stopGraphLayout();
    state.graph.layout = null;
    const nodes = Array.isArray(payload?.graph?.nodes) ? payload.graph.nodes : [];
    const allEdges = Array.isArray(payload?.graph?.edges) ? payload.graph.edges : [];
    const overviewMode = Boolean(payload?.overview);
    const edgeLimit = payload?.depth === 2 ? GRAPH_LIMITS.twoHop : GRAPH_LIMITS.oneHop;
    const edges = overviewMode ? allEdges : allEdges.slice(0, edgeLimit);
    const title = $("graphCanvasTitle");
    const status = $("graphCanvasStatus");
    const eyebrow = $("graphCanvasEyebrow");
    const footLeft = $("graphCanvasFootLeft");
    const footRight = $("graphCanvasFootRight");
    if (title) title.textContent = payload?.entity?.label || "知识图谱";
    if (eyebrow) eyebrow.textContent = overviewMode ? "全库缩略图" : (payload?.depth === 2 ? "两跳邻域" : "一跳关系");
    if (status) {
      status.textContent = overviewMode
        ? "全局概览 · 缩略展示"
        : (payload?.graph?.truncated ? "真实关系 · 已限量展示" : "真实关系 · 完整展示");
    }
    if (footLeft) {
      footLeft.textContent = overviewMode
        ? `缩略图展示 ${fmtCount(nodes.length)} 个实体 · ${fmtCount(edges.length)} 条关系 · 点击节点下钻`
        : `中心实体 ${fmtCount(payload?.stats?.center_degree)} 条关系 · 当前展示 ${edges.length} 条 · 拖动节点可固定位置`;
    }
    if (footRight) {
      const summary = state.graph.summary;
      footRight.textContent = summary
        ? `来源：v30 知识库 · ${fmtCount(summary.entities)} 个实体`
        : "来源：v30 知识库";
    }
    if (!nodes.length) {
      svg.innerHTML = "";
      setGraphCanvasState("该实体暂无可展示关系", "可以尝试搜索其他实体，或由管理员检查知识抽取结果。");
      return;
    }
    const denseGraph = nodes.length > 45 || overviewMode;
    const viewport = graphViewport();
    svg.classList.toggle("is-dense", denseGraph);
    svg.classList.toggle("is-overview", overviewMode);
    svg.setAttribute("viewBox", `0 0 ${viewport.width} ${viewport.height}`);
    const positions = initialGraphPositions(nodes, edges, viewport.width, viewport.height, overviewMode);
    const layout = {
      width: viewport.width,
      height: viewport.height,
      overview: overviewMode,
      nodes: [],
      edges: [],
      nodeById: new Map(),
      frame: 0,
      running: false,
      alpha: 0,
    };
    layout.nodes = nodes.map((node) => {
      const position = positions.get(node.id) || { x: viewport.width / 2, y: viewport.height / 2, r: graphNodeRadius(node, denseGraph, overviewMode) };
      return {
        ...node,
        x: position.x,
        y: position.y,
        radius: position.r,
        ring: position.ring,
        vx: 0,
        vy: 0,
        fixed: Boolean(node.center),
        el: null,
      };
    });
    layout.nodeById = new Map(layout.nodes.map((node) => [node.id, node]));
    layout.edges = edges.map((edge, index) => ({
      ...edge,
      index,
      sourceNode: layout.nodeById.get(edge.source),
      targetNode: layout.nodeById.get(edge.target),
      lineEl: null,
      labelEl: null,
      showLabel: !overviewMode && index < 28,
    })).filter((edge) => edge.sourceNode && edge.targetNode);
    state.graph.layout = layout;
    const edgeMarkup = layout.edges.map((edge) => {
      const label = edge.predicate ? Array.from(String(edge.predicate)).slice(0, 9).join("") : "";
      return `
        <g class="graph-edge${edge.direction === "incoming" ? " is-incoming" : ""}" data-graph-edge="${edge.index}">
          <line marker-end="url(#graphArrow)"/>
          ${edge.showLabel && label ? `<text class="graph-edge-label">${esc(label)}</text>` : ""}
        </g>
      `;
    }).join("");
    const orderedNodes = [...layout.nodes].sort((left, right) => Number(Boolean(left.center)) - Number(Boolean(right.center)));
    const labelRank = new Map(
      [...nodes]
        .sort((left, right) => Number(right.degree || 0) - Number(left.degree || 0))
        .map((node, index) => [node.id, index]),
    );
    const nodeMarkup = orderedNodes.map((node) => {
      const showNodeLabel = !overviewMode || (labelRank.get(node.id) ?? Number.MAX_SAFE_INTEGER) < 48;
      const lines = showNodeLabel
        ? graphLabelLines(node.label, node.center ? 8 : (overviewMode ? 3 : (denseGraph ? 4 : 6)))
        : [];
      const lineMarkup = lines.map((line, index) => {
        const offset = lines.length === 1 ? 4 : (index === 0 ? -3 : 12);
        return `<tspan x="0" y="${offset}">${esc(line)}</tspan>`;
      }).join("");
      return `
        <g class="graph-node ${graphTypeClass(node.type)}${node.center ? " is-center" : ""}${node.fixed ? " is-pinned" : ""}" data-graph-id="${esc(node.id)}" data-graph-entity="${esc(node.label)}" tabindex="0" role="button" aria-label="拖动 ${esc(node.label)}，或点击查看关系">
          <title>${esc(node.label)} · ${esc(node.type)} · ${fmtCount(node.degree)} 条关系</title>
          <circle class="graph-node-halo" r="${node.radius + 10}"/>
          <circle class="graph-node-body" r="${node.radius}"/>
          <text text-anchor="middle">${lineMarkup}</text>
        </g>
      `;
    }).join("");
    svg.innerHTML = `
      <defs>
        <marker id="graphArrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#A9C1B2"></path>
        </marker>
        <radialGradient id="graphCenterGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#E8F3EA" stop-opacity=".96"/>
          <stop offset="100%" stop-color="#E8F3EA" stop-opacity="0"/>
        </radialGradient>
      </defs>
      <circle class="graph-center-glow" cx="${viewport.width / 2}" cy="${(viewport.height - 74) / 2}" r="${Math.min(viewport.width, viewport.height) * 0.37}" fill="url(#graphCenterGlow)"/>
      <g class="graph-dynamic-edges">${edgeMarkup}</g>
      <g class="graph-dynamic-nodes">${nodeMarkup}</g>
    `;
    svg.querySelectorAll(".graph-node").forEach((element) => {
      const node = layout.nodeById.get(element.dataset.graphId);
      if (node) node.el = element;
    });
    svg.querySelectorAll(".graph-edge").forEach((element) => {
      const edge = layout.edges.find((item) => String(item.index) === element.dataset.graphEdge);
      if (!edge) return;
      edge.lineEl = element.querySelector("line");
      edge.labelEl = element.querySelector(".graph-edge-label");
    });
    updateGraphGeometry(layout);
    if (overviewMode) startOverviewMotion(layout);
    else startGraphLayout(layout, { alpha: 1 });
    if (empty) empty.hidden = true;
  }

  function renderGraphDetail(payload) {
    const body = $("graphDetailBody");
    if (!body) return;
    const entity = payload?.entity || {};
    const stats = payload?.stats || {};
    const relations = Array.isArray(payload?.relations) ? payload.relations : [];
    const graphNodes = Array.isArray(payload?.graph?.nodes) ? payload.graph.nodes : [];
    const graphEdges = Array.isArray(payload?.graph?.edges) ? payload.graph.edges : [];
    const centerId = entity.id || graphNodes.find((node) => node.center)?.id;
    const nodeById = new Map(graphNodes.map((node) => [node.id, node]));
    const neighbors = new Map();
    graphEdges.forEach((edge) => {
      const otherId = edge.source === centerId ? edge.target : (edge.target === centerId ? edge.source : null);
      if (!otherId || otherId === centerId) return;
      const node = nodeById.get(otherId);
      if (!node) return;
      const item = neighbors.get(otherId) || { node, relationCount: 0, predicates: new Set() };
      item.relationCount += 1;
      if (edge.predicate) item.predicates.add(edge.predicate);
      neighbors.set(otherId, item);
    });
    const neighborRows = Array.from(neighbors.values())
      .sort((left, right) => right.relationCount - left.relationCount || left.node.label.localeCompare(right.node.label, "zh-CN"));
    const visibleNeighbors = neighborRows.slice(0, 18);
    const neighborHtml = visibleNeighbors.length
      ? `
        <div class="graph-neighbor-list">
          ${visibleNeighbors.map(({ node, relationCount, predicates }) => `
            <button type="button" class="graph-neighbor-card" data-graph-entity="${esc(node.label)}">
              <span><b>${esc(node.label)}</b><small>${esc(node.type)} · ${fmtCount(relationCount)} 条关系${predicates.size ? ` · ${fmtCount(predicates.size)} 种谓词` : ""}</small></span>
              <em>查看</em>
            </button>
          `).join("")}
        </div>
        ${neighborRows.length > visibleNeighbors.length ? `<p class="graph-detail-more">另有 ${fmtCount(neighborRows.length - visibleNeighbors.length)} 个连接实体未在此展开，可使用搜索继续定位。</p>` : ""}
      `
      : '<div class="graph-inline-empty">当前画面中没有与该实体直接相连的其他实体。</div>';
    const relationHtml = relations.length
      ? relations.map((relation, index) => graphRelationCard(relation, {
          open: index < 2,
          showInternal: isAdmin(),
        })).join("")
      : '<div class="graph-inline-empty">该实体暂无已抽取的事实关系。</div>';
    body.innerHTML = `
      <div class="graph-detail-top">
        <span class="graph-node-type">${esc(entity.type || "实体")}</span>
        <span class="graph-detail-state">${isAdmin() ? "管理员 · 可回查事实编号" : "关系可回查"}</span>
      </div>
      <h2>${esc(entity.label || "未命名实体")}</h2>
      <p class="graph-detail-lead">该实体连接 ${fmtCount(stats.center_degree)} 条事实关系，涉及 ${fmtCount(stats.center_predicates)} 种谓词与 ${fmtCount(stats.center_documents)} 篇文献。展开任一关系可查看支撑原文和页码。</p>
      <div class="graph-detail-metrics">
        <div><span>事实关系</span><b>${fmtCount(stats.center_degree)}</b></div>
        <div><span>谓词类型</span><b>${fmtCount(stats.center_predicates)}</b></div>
        <div><span>涉及文献</span><b>${fmtCount(stats.center_documents)}</b></div>
        <div><span>当前返回</span><b>${fmtCount(stats.edges_returned)}</b></div>
      </div>
      <div class="graph-detail-block">
        <span class="workspace-eyebrow">连接实体</span>
        ${neighborHtml}
      </div>
      <div class="graph-detail-block">
        <span class="workspace-eyebrow">关系与证据</span>
        <div class="graph-relation-list">${relationHtml}</div>
        ${Number(stats.relations_total || 0) > relations.length ? `<p class="graph-detail-more">共 ${fmtCount(stats.relations_total)} 组关系，当前显示前 ${relations.length} 组；使用搜索或关系查询可继续定位。</p>` : ""}
      </div>
      <div class="graph-detail-note">
        <span>${isAdmin() ? "管理员视图" : "游客视图"}</span>
        <p>${isAdmin() ? "可执行两跳、关系过滤与路径查询；内部事实编号和证据 UID 仅用于回溯。" : "仅展示一跳关系、原文证据、文献标题和页码；不返回内部 UID、检索分数和候选池。"}</p>
      </div>
    `;
  }

  function renderGraphDetailError(title, detail) {
    const body = $("graphDetailBody");
    if (!body) return;
    body.innerHTML = `
      <div class="graph-detail-empty is-error">
        <span class="graph-detail-seal">!</span>
        <h2>${esc(title)}</h2>
        <p>${esc(detail)}</p>
      </div>
    `;
  }

  function renderGraphOverviewDetail(payload) {
    const body = $("graphDetailBody");
    if (!body) return;
    const stats = payload?.stats || {};
    const topEntities = Array.isArray(state.graph.summary?.top_entities)
      ? state.graph.summary.top_entities.slice(0, 8)
      : [];
    const topHtml = topEntities.map((item) => `
      <button type="button" class="graph-neighbor-card" data-graph-entity="${esc(item.entity)}">
        <span><b>${esc(item.entity)}</b><small>${esc(item.type)} · ${fmtCount(item.degree)} 条关系</small></span>
        <em>${fmtCount(item.doc_count)} 篇</em>
      </button>
    `).join("");
    body.innerHTML = `
      <div class="graph-detail-top">
        <span class="graph-node-type">全库</span>
        <span class="graph-detail-state">缩略图</span>
      </div>
      <h2>知识图谱总览</h2>
      <p class="graph-detail-lead">从全部文献、事实与证据中抽取多类核心实体，形成可下钻的全局关系缩略图。</p>
      <div class="graph-detail-metrics">
        <div><span>文献</span><b>${fmtCount(stats.total_documents)}</b></div>
        <div><span>实体</span><b>${fmtCount(stats.total_entities)}</b></div>
        <div><span>事实关系</span><b>${fmtCount(stats.total_facts)}</b></div>
        <div><span>缩略节点</span><b>${fmtCount(stats.overview_nodes)}</b></div>
      </div>
      <div class="graph-detail-block">
        <span class="workspace-eyebrow">核心实体</span>
        <div class="graph-neighbor-list">${topHtml}</div>
      </div>
      <div class="graph-detail-note">
        <span>缩略图模式</span>
        <p>节点大小表示连接度，仅标注核心实体。点击任一节点可进入实体邻域并查看证据与来源。</p>
      </div>
    `;
  }

  async function selectGraphEntity(entity, { depth = state.graph.depth } = {}) {
    const name = String(entity || "").trim();
    if (!name) return;
    if (depth > 1 && !isAdmin()) depth = 1;
    state.graph.overview = false;
    state.graph.selected = name;
    state.graph.depth = depth;
    state.graph.loading = true;
    updateGraphMode();
    const requestId = ++state.graph.requestSeq;
    setGraphCanvasState("正在读取实体关系", `${name} · 首次查询可能需要建立索引。`, { loading: true });
    const title = $("graphCanvasTitle");
    if (title) title.textContent = name;
    const status = $("graphCanvasStatus");
    if (status) status.textContent = "查询中";
    try {
      const params = new URLSearchParams({
        entity: name,
        depth: String(depth),
        limit: String(depth === 2 ? GRAPH_LIMITS.twoHop : GRAPH_LIMITS.oneHop),
      });
      const response = await fetch(`/api/graph/neighbors?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (response.status === 403 && depth === 2) {
        state.graph.depth = 1;
        toast("两跳查询需要管理员权限，已回到一跳视图");
        return selectGraphEntity(name, { depth: 1 });
      }
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      if (requestId !== state.graph.requestSeq) return;
      state.graph.payload = payload;
      state.graph.error = "";
      renderGraphCanvas(payload);
      renderGraphDetail(payload);
      hideGraphSearch();
    } catch (error) {
      if (requestId !== state.graph.requestSeq) return;
      state.graph.error = String(error?.message || error);
      setGraphCanvasState("实体关系读取失败", state.graph.error, { error: true });
      renderGraphDetailError("无法读取该实体", state.graph.error);
      const status = $("graphCanvasStatus");
      if (status) status.textContent = "读取失败";
    } finally {
      if (requestId === state.graph.requestSeq) {
        state.graph.loading = false;
        updateGraphMode();
      }
    }
  }

  async function loadGraphOverview({ force = false } = {}) {
    if (state.graph.loading && !force) return;
    state.graph.loading = true;
    state.graph.overview = true;
    state.graph.selected = null;
    state.graph.payload = null;
    state.graph.error = "";
    const requestId = ++state.graph.requestSeq;
    updateGraphMode();
    setGraphCanvasState("正在生成全库缩略图", "正在抽取多类核心实体与关系。", { loading: true });
    try {
      const response = await fetch("/api/graph/overview", {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      if (requestId !== state.graph.requestSeq) return;
      state.graph.payload = payload;
      state.graph.overview = true;
      renderGraphCanvas(payload);
      renderGraphOverviewDetail(payload);
      hideGraphSearch();
    } catch (error) {
      if (requestId !== state.graph.requestSeq) return;
      state.graph.error = String(error?.message || error);
      setGraphCanvasState("全库缩略图读取失败", state.graph.error, { error: true });
      renderGraphDetailError("无法读取图谱总览", state.graph.error);
    } finally {
      if (requestId === state.graph.requestSeq) {
        state.graph.loading = false;
        updateGraphMode();
      }
    }
  }

  async function loadGraphView({ force = false } = {}) {
    if (state.graph.loading) return;
    state.graph.loading = true;
    try {
      if (force || !state.graph.summary) {
        setGraphCanvasState("正在读取图谱", "正在连接 v30 事实、证据与文献索引。", { loading: true });
        const response = await fetch("/api/graph/summary", {
          cache: "no-store",
          credentials: "same-origin",
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
        renderGraphSummary(payload);
      }
      if (force || !state.graph.payload) {
        state.graph.loading = false;
        await loadGraphOverview({ force });
        return;
      }
    } catch (error) {
      state.graph.error = String(error?.message || error);
      setGraphCanvasState("图谱数据未连接", state.graph.error, { error: true });
      renderGraphDetailError("图谱数据不可用", state.graph.error);
      const status = $("graphCanvasStatus");
      if (status) status.textContent = "数据未连接";
      const chip = $("graphDataChip");
      if (chip) chip.textContent = "数据未连接";
    } finally {
      state.graph.loading = false;
      updateGraphMode();
    }
  }

  function toggleGraphPanel(kind = "") {
    const relationPanel = $("graphRelationPanel");
    const pathPanel = $("graphPathPanel");
    const relationButton = $("graphRelationBtn");
    const pathButton = $("graphPathBtn");
    const openRelation = kind === "relation" && relationPanel?.hidden;
    const openPath = kind === "path" && pathPanel?.hidden;
    if (relationPanel) relationPanel.hidden = !openRelation;
    if (pathPanel) pathPanel.hidden = !openPath;
    relationButton?.setAttribute("aria-expanded", openRelation ? "true" : "false");
    pathButton?.setAttribute("aria-expanded", openPath ? "true" : "false");
    if (openRelation) $("graphRelationForm")?.querySelector("input")?.focus();
    if (openPath) $("graphPathForm")?.querySelector("input")?.focus();
  }

  function renderGraphAdminRelations(payload, host) {
    if (!host) return;
    const relations = Array.isArray(payload?.relations) ? payload.relations : [];
    if (!relations.length) {
      host.innerHTML = '<div class="graph-query-empty">没有匹配的关系。可以缩短主体或客体名称后重试。</div>';
      return;
    }
    host.innerHTML = `
      <div class="graph-query-summary">匹配 ${fmtCount(payload.total)} 组关系${payload.truncated ? "，当前显示前 " + relations.length + " 组" : ""}</div>
      ${relations.map((relation) => graphRelationCard(relation, { showInternal: true })).join("")}
    `;
  }

  async function runGraphRelationQuery(event) {
    event.preventDefault();
    if (!isAdmin()) return;
    const form = event.currentTarget;
    const data = new FormData(form);
    const params = new URLSearchParams();
    ["subject", "predicate", "object"].forEach((key) => {
      const value = String(data.get(key) || "").trim();
      if (value) params.set(key, value);
    });
    const host = $("graphRelationResult");
    if (![...params.keys()].length) {
      toast("请至少填写主体、谓词或客体之一");
      return;
    }
    if (host) host.innerHTML = '<div class="graph-query-loading"><span class="graph-loading-orbit"></span>正在查询关系…</div>';
    try {
      const response = await fetch(`/api/admin/graph/relation?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      renderGraphAdminRelations(payload, host);
    } catch (error) {
      if (host) host.innerHTML = `<div class="graph-query-empty is-error">${esc(String(error?.message || error))}</div>`;
    }
  }

  function renderGraphPath(payload, host) {
    if (!host) return;
    if (!payload?.found) {
      host.innerHTML = `<div class="graph-query-empty">在限定跳数内未找到路径${payload?.truncated ? "；搜索空间已触发保护上限，可缩短端点名称或改用关系查询" : ""}。</div>`;
      return;
    }
    const nodes = Array.isArray(payload.nodes) ? payload.nodes : [];
    const edges = Array.isArray(payload.edges) ? payload.edges : [];
    const chain = nodes.map((node, index) => {
      const link = `<button type="button" data-graph-entity="${esc(node.label)}">${esc(node.label)}</button>`;
      if (index >= edges.length) return link;
      return `${link}<span class="graph-path-predicate">${esc(edges[index].predicate)} →</span>`;
    }).join("");
    host.innerHTML = `
      <div class="graph-query-summary">找到 ${fmtCount(payload.hops)} 跳路径${payload.truncated ? "（搜索过程触发保护上限）" : ""}</div>
      <div class="graph-path-chain">${chain}</div>
      <div class="graph-path-evidence">
        ${edges.map((edge) => graphRelationCard(edge, { showInternal: true })).join("")}
      </div>
    `;
  }

  async function runGraphPathQuery(event) {
    event.preventDefault();
    if (!isAdmin()) return;
    const form = event.currentTarget;
    const data = new FormData(form);
    const source = String(data.get("source") || "").trim();
    const target = String(data.get("target") || "").trim();
    const maxHops = String(data.get("max_hops") || "3");
    const host = $("graphPathResult");
    if (!source || !target) {
      toast("请填写路径起点和终点");
      return;
    }
    const params = new URLSearchParams({ source, target, max_hops: maxHops });
    if (host) host.innerHTML = '<div class="graph-query-loading"><span class="graph-loading-orbit"></span>正在搜索受限路径…</div>';
    try {
      const response = await fetch(`/api/admin/graph/path?${params.toString()}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      const payload = await response.json().catch(() => ({}));
      if (response.status === 403) {
        toast("管理员会话已失效，请重新登录");
        await syncRoleFromServer();
        applyRole();
        return;
      }
      if (!response.ok) throw new Error(graphErrorDetail(payload, response.status));
      renderGraphPath(payload, host);
    } catch (error) {
      if (host) host.innerHTML = `<div class="graph-query-empty is-error">${esc(String(error?.message || error))}</div>`;
    }
  }

  function loadSessions() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      if (Array.isArray(raw) && raw.length) {
        state.sessions = raw;
        state.activeId = raw[0].id;
        saveSessions();
        return;
      }
    } catch (_) {}
    createSession({ activate: true, seed: true });
  }

  function createSession({ activate = true, seed = true } = {}) {
    const session = {
      id: uid(),
      title: "新的田间咨询",
      subtitle: "等待输入田间问题",
      context: {},
      messages: [],
      lastResult: null,
      createdAt: Date.now(),
    };
    if (seed) {
      session.messages.push({
        role: "assistant",
        text: "你好，我是适禾。你可以直接描述地区、作物、生育期、症状和想解决的问题；如果问题涉及田间天气，我也会读取天气与未来三天预报。",
        welcome: true,
      });
    }
    state.sessions.unshift(session);
    if (activate) state.activeId = session.id;
    saveSessions();
    if (activate) renderAll();
    return session;
  }

  function selectSession(id) {
    state.activeId = id;
    saveSessions();
    renderAll();
  }

  function deleteSession(session) {
    if (!session) return;
    const index = state.sessions.findIndex((item) => item.id === session.id);
    if (index < 0) return;
    if (state.running && session.id === state.activeId) {
      toast("当前会话正在生成答案，请完成后再删除。");
      return;
    }
    const title = session.title || "新的田间咨询";
    if (!window.confirm(`确定删除会话“${title}”吗？删除后无法恢复。`)) return;
    const deletingActive = session.id === state.activeId;
    state.sessions.splice(index, 1);
    if (!state.sessions.length) {
      state.activeId = null;
      createSession({ activate: true, seed: true });
      toast("会话已删除，已新建空白会话。");
      return;
    }
    if (deletingActive) {
      state.activeId = state.sessions[Math.min(index, state.sessions.length - 1)].id;
    }
    saveSessions();
    renderAll();
    toast("会话已删除。");
  }

  function sessionUsableTitle(session) {
    return session?.title && session.title !== "新的田间咨询";
  }

  function beginRenameSession(session, item) {
    if (!session || item.querySelector(".chat-rename-input")) return;
    const original = session.title || "新的田间咨询";
    item.innerHTML = "";
    const input = document.createElement("input");
    input.className = "chat-rename-input";
    input.value = original;
    input.maxLength = 60;
    input.setAttribute("aria-label", "会话名称");
    item.appendChild(input);
    let finished = false;
    const finish = (save) => {
      if (finished) return;
      finished = true;
      if (save) {
        const next = input.value.trim();
        session.title = next || original || "未命名会话";
        saveSessions();
      }
      renderHistory();
    };
    input.addEventListener("click", (event) => event.stopPropagation());
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); finish(true); }
      if (event.key === "Escape") { event.preventDefault(); finish(false); }
    });
    input.addEventListener("blur", () => finish(true));
    requestAnimationFrame(() => { input.focus(); input.select(); });
  }

  function renderHistory() {
    const host = $("historyList");
    host.innerHTML = "";
    state.sessions.forEach((session) => {
      const item = document.createElement("div");
      item.className = `chat-item${session.id === state.activeId ? " active" : ""}`;
      const title = document.createElement("b");
      title.textContent = session.title || "新的田间咨询";
      const sub = document.createElement("small");
      sub.textContent = session.subtitle || "等待输入田间问题";
      const rename = document.createElement("button");
      rename.type = "button";
      rename.className = "chat-rename-btn";
      rename.textContent = "✎";
      rename.title = "重命名会话";
      rename.setAttribute("aria-label", `重命名会话：${session.title || "新的田间咨询"}`);
      rename.addEventListener("click", (event) => {
        event.stopPropagation();
        beginRenameSession(session, item);
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chat-delete-btn";
      remove.textContent = "×";
      remove.title = "删除会话";
      remove.setAttribute("aria-label", `删除会话：${session.title || "新的田间咨询"}`);
      remove.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteSession(session);
      });
      item.appendChild(title);
      item.appendChild(sub);
      item.appendChild(rename);
      item.appendChild(remove);
      item.addEventListener("dblclick", (event) => {
        if (event.target.closest("button")) return;
        beginRenameSession(session, item);
      });
      item.addEventListener("click", () => selectSession(session.id));
      host.appendChild(item);
    });
  }

  function renderContextBar(context = {}) {
    const host = $("contextBar");
    host.innerHTML = "";
    const entries = [
      context.location,
      [context.crop, context.disease].filter(Boolean).join(" · "),
      context.growth_stage,
      context.environment_date ? `环境 ${context.environment_date}` : "",
      context.weather_summary ? "天气已获取" : "",
    ].filter(Boolean);
    if (!entries.length) {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = "尚未识别条件 · 可直接描述地区与田间情况";
      host.appendChild(pill);
      return;
    }
    entries.forEach((text) => {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = text;
      host.appendChild(pill);
    });
  }

  function weatherForSession() {
    const session = activeSession();
    if (!session) return null;
    if (session.lastResult?.weather) return session.lastResult.weather;
    if (state.weatherSessionId === session.id) return state.weather;
    const hasUserQuestion = (session.messages || []).some((message) => message.role === "user");
    return hasUserQuestion ? null : state.defaultWeather;
  }

  function weatherShortText(weather) {
    if (!weather) return "暂无天气数据 · 提问后按需获取";
    const location = weather.location?.name || weather.request?.location || "当前地区";
    const values = weather.values || {};
    const temp = values.temperature_c;
    const humidity = values.humidity_pct;
    const condition = values.condition_day || weather.forecast_days?.[0]?.condition_day || "";
    const replay = weather.mode === "historical_replay" || state.meta?.weather_mode === "replay";
    const scenarioDate = weather.scenario_date || state.meta?.weather_scenario_date || "";
    const prefix = replay && scenarioDate ? `${scenarioDate.slice(5)} · ` : "";
    return `${prefix}${location} · ${fmt(temp)}°C · 湿度 ${fmt(humidity, 0)}%${condition ? ` · ${condition}` : ""}`;
  }

  function renderWeather() {
    const weather = weatherForSession();
    const text = weatherShortText(weather);
    $("weatherStripText").textContent = text;
    $("homeWeatherText").textContent = text;
    $("sidebarWeatherText").textContent = weather
      ? "天气已更新"
      : "暂无天气数据";
    $("sidebarWeatherDot").className = `dot ${weather ? "ok" : ""}`;
    $("composerWeatherBtn").textContent = "天气";
  }

  function contextNote(context = {}) {
    const parts = [
      context.location,
      [context.crop, context.disease].filter(Boolean).join(" · "),
      context.growth_stage,
      context.weather_summary ? "天气已更新" : "",
    ].filter(Boolean);
    return parts.length ? `已从对话中保留：${parts.join(" · ")}` : "";
  }

  function actionButton(label, handler) {
    const button = document.createElement("button");
    button.className = "actionbtn";
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", handler);
    return button;
  }

  function renderWelcome(container) {
    const wrap = document.createElement("div");
    wrap.className = "welcome";
    wrap.innerHTML = `
      <div class="welcome-icon">🌽</div>
      <b>开始一个新的田间问题</b>
      <span class="welcome-scope">当前知识域：${esc(state.meta?.knowledge_domain || "玉米南方锈病")}</span>
      <p>可以直接描述地区、生育期、症状，也可以继续追问天气变化、防治窗口或药剂选择。</p>
    `;
    const examplesHost = document.createElement("div");
    examplesHost.className = "example-grid";
    const demoQuestions = state.meta?.weather_mode === "replay"
      ? (state.meta.demo_questions || [])
      : [];
    const examples = demoQuestions.length ? demoQuestions : (state.meta?.examples || []);
    examples.slice(0, demoQuestions.length ? 3 : 4).forEach((item) => {
      const button = document.createElement("button");
      button.className = "example-chip";
      button.type = "button";
      button.textContent = `${item.tag} · ${item.question.length > 28 ? item.question.slice(0, 28) + "…" : item.question}`;
      button.title = item.question;
      button.addEventListener("click", () => {
        $("composer").value = item.question;
        $("composer").focus();
      });
      examplesHost.appendChild(button);
    });
    wrap.appendChild(examplesHost);
    container.appendChild(wrap);
  }

  function updateChatScrollbar() {
    const host = $("messages");
    const rail = $("chatScrollbar");
    const thumb = $("chatScrollbarThumb");
    if (!host || !rail || !thumb) return;

    const composer = host.closest(".chat")?.querySelector(".composer-wrap");
    const railHeight = Math.max(96, host.clientHeight - (composer?.offsetHeight || 0) - 18);
    rail.style.top = `${host.offsetTop + 9}px`;
    rail.style.height = `${railHeight}px`;

    const maxScroll = Math.max(0, host.scrollHeight - host.clientHeight);
    const visibleRatio = host.scrollHeight > 0 ? host.clientHeight / host.scrollHeight : 1;
    const thumbHeight = Math.max(42, Math.min(railHeight, Math.round(railHeight * visibleRatio)));
    const maxThumbTop = Math.max(0, railHeight - thumbHeight);
    const thumbTop = maxScroll > 0 ? Math.round((host.scrollTop / maxScroll) * maxThumbTop) : 0;

    thumb.style.height = `${thumbHeight}px`;
    thumb.style.transform = `translateY(${thumbTop}px)`;
    thumb.dataset.maxScroll = String(maxScroll);
    thumb.dataset.maxTop = String(maxThumbTop);
  }

  function initChatScrollbar() {
    const host = $("messages");
    const thumb = $("chatScrollbarThumb");
    if (!host || !thumb) return;

    host.addEventListener("scroll", () => requestAnimationFrame(updateChatScrollbar), { passive: true });
    window.addEventListener("resize", () => requestAnimationFrame(updateChatScrollbar), { passive: true });

    let drag = null;
    thumb.addEventListener("pointerdown", (event) => {
      const maxTop = Number(thumb.dataset.maxTop || 0);
      if (maxTop <= 0) return;
      drag = { pointerId: event.pointerId, startY: event.clientY, startScroll: host.scrollTop, maxTop };
      thumb.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    thumb.addEventListener("pointermove", (event) => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      const maxScroll = Math.max(0, host.scrollHeight - host.clientHeight);
      const delta = event.clientY - drag.startY;
      host.scrollTop = drag.startScroll + (delta / drag.maxTop) * maxScroll;
    });
    const endDrag = (event) => {
      if (!drag) return;
      drag = null;
      if (thumb.hasPointerCapture?.(event.pointerId)) thumb.releasePointerCapture(event.pointerId);
    };
    thumb.addEventListener("pointerup", endDrag);
    thumb.addEventListener("pointercancel", endDrag);
    thumb.addEventListener("lostpointercapture", () => { drag = null; });

    if ("ResizeObserver" in window) {
      const observer = new ResizeObserver(() => requestAnimationFrame(updateChatScrollbar));
      observer.observe(host);
    }
    if ("MutationObserver" in window) {
      const observer = new MutationObserver(() => requestAnimationFrame(updateChatScrollbar));
      observer.observe(host, { childList: true, subtree: true });
    }
    updateChatScrollbar();
  }

  function renderMessages() {
    const session = activeSession();
    const host = $("messages");
    host.innerHTML = "";
    if (!session) return;
    const wrapper = document.createElement("div");
    wrapper.className = "msg-wrap";

    const hasUserMessage = session.messages.some((message) => message.role === "user");
    if (!hasUserMessage) {
      renderWelcome(wrapper);
    }

    let assistantRound = 0;
    session.messages.forEach((message, messageIndex) => {
      if (message.role === "user") {
        const row = document.createElement("div");
        row.className = "msg user-msg";
        row.innerHTML = `
          <div class="avatar user">你</div>
          <div class="bubble">
            <div class="content"><div class="userbox">${esc(message.text)}</div></div>
          </div>
        `;
        wrapper.appendChild(row);
        return;
      }

      const row = document.createElement("div");
      row.className = "msg ai-msg";
      row.dataset.messageIndex = String(messageIndex);
      if (message.result && !message.loading) assistantRound += 1;
      row.dataset.assistantRound = String(assistantRound);
      const avatar = document.createElement("div");
      avatar.className = "avatar ai";
      avatar.textContent = "适";
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      const who = document.createElement("div");
      who.className = "who";
      who.textContent = "适禾";
      const content = document.createElement("div");
      content.className = "content";

      if (message.loading) {
        content.innerHTML = renderAgentProgress(message.progress);
      } else if (message.error) {
        content.innerHTML = `<span style="color:var(--danger)">${esc(message.text)}</span>`;
      } else if (message.welcome) {
        content.textContent = message.text;
      } else {
        content.innerHTML = `<div class="ai-text">${formatAnswer(message.text)}</div>`;
      }
      bubble.appendChild(who);
      bubble.appendChild(content);

      if (message.result && !message.loading) {
        const actions = document.createElement("div");
        actions.className = "ai-actions";
        const evidenceCount = message.result.evidence?.length || 0;
        const usedCount = message.result.answer?.used_evidence_uids?.length || 0;
        const weatherOnly = Boolean(message.result.weather && usedCount === 0);
        const isClarification = Boolean(message.result.plan?.need_clarification);
        const openMessagePanel = (type) => openPanel(type, {
          result: message.result,
          messageIndex,
          round: assistantRound,
        });
        if (!weatherOnly && !isClarification) actions.appendChild(actionButton(`查看审查 ${evidenceCount}`, () => openMessagePanel("audit")));
        actions.appendChild(actionButton("分析过程", () => openMessagePanel("trace")));
        if (message.result.weather) actions.appendChild(actionButton("天气依据", () => openMessagePanel("weather")));
        actions.appendChild(actionButton("当前情境", () => openPanel("context")));
        if (isClarification) actions.appendChild(actionButton("补充信息", () => $("composer").focus()));
        bubble.appendChild(actions);
      }
      row.appendChild(avatar);
      row.appendChild(bubble);
      wrapper.appendChild(row);

      if (message.result) {
        const noteText = contextNote(session.context);
        if (noteText) {
          const note = document.createElement("div");
          note.className = "system-note";
          note.textContent = noteText;
          wrapper.appendChild(note);
        }
      }
    });

    host.appendChild(wrapper);
    host.scrollTop = host.scrollHeight;
    requestAnimationFrame(updateChatScrollbar);
  }

  function renderChatHeader() {
    const session = activeSession();
    if (!session) return;
    $("chatTitle").textContent = session.title || "新的田间咨询";
    $("chatSubtitle").textContent = session.subtitle || "连续会话 · 当前上下文自动保留";
    renderContextBar(session.context);
    renderWeather();
  }

  function renderAll() {
    renderHistory();
    renderChatHeader();
    renderMessages();
    openPanel(state.lastPanel || "audit", { silent: true, reveal: false });
  }

  function mergeContext(session, result) {
    const slots = result.plan?.slots || {};
    const weather = result.weather;
    const old = session.context || {};
    const awaiting = Boolean(result.plan?.need_clarification);
    return {
      ...old,
      location: slots.location || weather?.location?.name || old.location || "",
      crop: slots.crop || old.crop || "",
      disease: slots.disease || old.disease || "",
      growth_stage: slots.time || old.growth_stage || "",
      symptom: slots.symptom || old.symptom || "",
      weather_summary: weather?.summary_text || old.weather_summary || "",
      awaiting_clarification: awaiting,
      pending_question: awaiting ? (result.question || old.pending_question || "") : "",
      last_question: result.question || old.last_question || "",
    };
  }

  function updateSessionAfterResult(session, result) {
    session.lastResult = result;
    session.context = mergeContext(session, result);
    if (!sessionUsableTitle(session)) {
      session.title = result.question.length > 18 ? `${result.question.slice(0, 18)}…` : result.question;
    }
    const parts = [
      session.context.location,
      [session.context.crop, session.context.disease].filter(Boolean).join(" · "),
      session.context.growth_stage,
    ].filter(Boolean);
    session.subtitle = parts.length ? parts.join(" · ") : (result.weather ? "包含天气上下文" : "连续会话");
    if (result.weather) {
      state.weather = result.weather;
      state.weatherSessionId = session.id;
      state.weatherLocation = result.weather.location?.name || result.weather.request?.location || "";
      state.weatherLoadedAt = Date.now();
    }
  }

  async function sendMessage() {
    if (state.running) return;
    const session = activeSession();
    if (!session) return;
    const text = $("composer").value.trim();
    if (!text) {
      toast("请先描述一个田间问题。");
      $("composer").focus();
      return;
    }

    const hadAssistantResult = session.messages.some((message) => message.role === "assistant" && message.result);
    session.messages.push({ role: "user", text });
    const loadingMessage = { role: "assistant", loading: true, text: "", progress: createAgentProgress(), startedAt: Date.now() };
    session.messages.push(loadingMessage);
    $("composer").value = "";
    state.running = true;
    $("sendBtn").disabled = true;
    renderMessages();
    openPanel("trace", { silent: true, reveal: true, live: true });
    const progressTimer = setInterval(() => {
      if (advanceAgentProgress(loadingMessage)) updateAgentProgressDom(loadingMessage);
      refreshLivePanel();
    }, 1100);

    const payload = {
      question: text,
      mode: "r13",
      top_k: 10,
      use_llm_planner: state.settings.usePlanner,
      use_llm_auditor: false,
      use_llm_synthesizer: state.settings.useSynth,
      replay_plan: state.settings.replayPlan,
      session_context: session.context || {},
      include_raw: false,
    };

    const requestStartedAt = performance.now();
    try {
      const response = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail || `请求失败（HTTP ${response.status}）`);

      const minDisplayMs = hadAssistantResult
        ? (data?.used_cached_answer ? CACHED_ANSWER_MIN_DISPLAY_MS : 0)
        : FIRST_TURN_MIN_DISPLAY_MS;
      if (minDisplayMs > 0) {
        const remainingMs = minDisplayMs - (performance.now() - requestStartedAt);
        if (remainingMs > 0) await new Promise((resolve) => setTimeout(resolve, remainingMs));
      }
      data.client_elapsed_seconds = (performance.now() - requestStartedAt) / 1000;

      const index = session.messages.indexOf(loadingMessage);
      session.messages[index] = {
        role: "assistant",
        text: data.answer?.text || "当前没有生成答案。",
        result: data,
      };
      updateSessionAfterResult(session, data);
      clearInterval(progressTimer);
      state.livePanelActive = false;
      state.running = false;
      $("sendBtn").disabled = false;
      state.lastPanel = data.plan?.need_clarification
        ? "context"
        : (data.evidence?.length ? "audit" : (data.weather ? "weather" : "context"));
      saveSessions();
      renderAll();
      refreshHealth();
    } catch (error) {
      clearInterval(progressTimer);
      state.livePanelActive = false;
      const index = session.messages.indexOf(loadingMessage);
      session.messages[index] = {
        role: "assistant",
        error: true,
        text: `本轮运行失败：${error?.message || error}`,
      };
      state.running = false;
      $("sendBtn").disabled = false;
      saveSessions();
      renderAll();
      toast("运行失败，请检查服务状态，并核对 BGE 向量服务、向量库、知识库或 LLM 配置。");
    }
  }

  function panelCard(title, body, className = "", badge = "") {
    const card = document.createElement("div");
    card.className = `panel-card ${className}`.trim();
    card.innerHTML = `
      <div class="panel-title"><b>${esc(title)}</b>${badge ? `<span class="badge ${className.includes("warn") ? "warn" : className.includes("bad") ? "bad" : "good"}">${esc(badge)}</span>` : ""}</div>
      <p>${body}</p>
    `;
    return card;
  }

  function renderContextPanel(host) {
    const session = activeSession();
    const result = session?.lastResult;
    const context = session?.context || {};
    const lastPlan = result?.plan || {};
    const weatherRequest = lastPlan.weather_request || {};

    const contextCard = document.createElement("div");
    contextCard.className = "panel-card good";
    contextCard.innerHTML = `
      <div class="panel-title"><b>已识别条件</b><span class="badge good">持续保留</span></div>
      <div class="panel-grid">
        <div class="panel-metric"><span>地区</span><strong>${esc(context.location || "未识别")}</strong></div>
        <div class="panel-metric"><span>作物 / 病害</span><strong>${esc([context.crop, context.disease].filter(Boolean).join(" / ") || "未识别")}</strong></div>
        <div class="panel-metric"><span>生育期 / 时间</span><strong>${esc(context.growth_stage || "未识别")}</strong></div>
        <div class="panel-metric"><span>天气</span><strong>${esc(context.weather_summary ? "已获取" : "未触发")}</strong></div>
      </div>
      <p>${esc(contextNote(context) || "当前会话还没有识别出可复用的田间条件。")}</p>
    `;
    host.appendChild(contextCard);

    const environmentCard = document.createElement("div");
    environmentCard.className = "panel-card env-editor-card";
    const envValue = (key) => esc(context[key] ?? "");
    environmentCard.innerHTML = `
      <div class="panel-title"><b>环境条件</b><span class="badge good">可编辑</span></div>
      <p class="env-hint">当前在线天气支持今天与未来 7 天；历史日期请手工补充环境值。修改后从下一轮问答开始生效。</p>
      <div class="env-grid">
        <label class="env-field"><span>地区</span><input data-env-key="location" value="${envValue("location")}" placeholder="如：郑州市"></label>
        <label class="env-field"><span>天气日期</span><input data-env-key="environment_date" type="date" value="${envValue("environment_date")}"></label>
        <label class="env-field"><span>作物</span><input data-env-key="crop" value="${envValue("crop")}" placeholder="如：玉米"></label>
        <label class="env-field"><span>病害</span><input data-env-key="disease" value="${envValue("disease")}" placeholder="如：南方锈病"></label>
        <label class="env-field"><span>生育期 / 时间</span><input data-env-key="growth_stage" value="${envValue("growth_stage")}" placeholder="如：抽雄期"></label>
        <label class="env-field"><span>温度 °C</span><input data-env-key="environment_temperature_c" inputmode="decimal" value="${envValue("environment_temperature_c")}" placeholder="如：26.5"></label>
        <label class="env-field"><span>相对湿度 %</span><input data-env-key="environment_humidity_pct" inputmode="decimal" value="${envValue("environment_humidity_pct")}" placeholder="如：85"></label>
        <label class="env-field"><span>降水 mm</span><input data-env-key="environment_precipitation_mm" inputmode="decimal" value="${envValue("environment_precipitation_mm")}" placeholder="如：8.2"></label>
        <label class="env-field"><span>风速 m/s</span><input data-env-key="environment_wind_speed_ms" inputmode="decimal" value="${envValue("environment_wind_speed_ms")}" placeholder="如：2.0"></label>
        <label class="env-field wide"><span>环境备注</span><input data-env-key="environment_note" value="${envValue("environment_note")}" placeholder="如：连续阴雨、田间积水"></label>
      </div>
      <div class="env-actions">
        <button type="button" class="env-save">保存条件</button>
        <button type="button" class="env-clear">清空手工环境</button>
      </div>
      <div class="env-foot">识别条件与手工环境会一并进入下一轮规划。</div>
    `;
    const collectEnvironment = () => {
      const values = {};
      environmentCard.querySelectorAll("[data-env-key]").forEach((input) => {
        const key = input.dataset.envKey;
        const value = input.value.trim();
        if (key && value) values[key] = value;
      });
      return values;
    };
    environmentCard.querySelector(".env-save").addEventListener("click", () => {
      const values = collectEnvironment();
      ["location", "crop", "disease", "growth_stage"].forEach((key) => {
        if (values[key]) context[key] = values[key];
        else delete context[key];
      });
      ["environment_date", "environment_temperature_c", "environment_humidity_pct", "environment_precipitation_mm", "environment_wind_speed_ms", "environment_note"].forEach((key) => {
        if (values[key]) context[key] = values[key];
        else delete context[key];
      });
      context.manual_environment = Object.keys(values).some((key) => key.startsWith("environment_"));
      saveSessions();
      renderContextBar(context);
      openPanel("context", { silent: true, reveal: false });
      toast("环境条件已保存，将用于下一轮问答。");
    });
    environmentCard.querySelector(".env-clear").addEventListener("click", () => {
      ["environment_date", "environment_temperature_c", "environment_humidity_pct", "environment_precipitation_mm", "environment_wind_speed_ms", "environment_note", "manual_environment"].forEach((key) => delete context[key]);
      saveSessions();
      renderContextBar(context);
      openPanel("context", { silent: true, reveal: false });
      toast("手工环境值已清空。");
    });
    host.appendChild(environmentCard);

    const weatherCard = document.createElement("div");
    weatherCard.className = "panel-card";
    weatherCard.innerHTML = `
      <div class="panel-title"><b>天气请求</b><span class="badge ${weatherRequest.needed ? "good" : "warn"}">${weatherRequest.needed ? "已调用" : "未触发"}</span></div>
      <div class="panel-grid">
        <div class="panel-metric"><span>地点</span><strong>${esc(weatherRequest.location || "—")}</strong></div>
        <div class="panel-metric"><span>日期</span><strong>${esc(weatherRequest.date || "—")}</strong></div>
        <div class="panel-metric"><span>预报天数</span><strong>${esc(weatherRequest.forecast_days ?? "—")}</strong></div>
        <div class="panel-metric"><span>原因</span><strong>${esc(weatherRequest.reason || "—")}</strong></div>
      </div>
    `;
    host.appendChild(weatherCard);

    const settingsCard = document.createElement("div");
    settingsCard.className = "panel-card";
    settingsCard.innerHTML = `
      <div class="panel-title"><b>本轮运行设置</b><span class="badge">可切换</span></div>
      <div class="settings-list">
        <label class="setting-line"><span>优先复用预设解析</span><input type="checkbox" data-setting="replayPlan" ${state.settings.replayPlan ? "checked" : ""}></label>
        <label class="setting-line"><span>LLM 解析问题</span><input type="checkbox" data-setting="usePlanner" ${state.settings.usePlanner ? "checked" : ""}></label>
        <label class="setting-line"><span>LLM 生成答案</span><input type="checkbox" data-setting="useSynth" ${state.settings.useSynth ? "checked" : ""}></label>
      </div>
      <p>当前固定使用 R13 双路线检索与 Top-10 候选排序；连续追问时会自动沿用本会话已识别的田间条件。</p>
    `;
    host.appendChild(settingsCard);
    settingsCard.querySelectorAll("input[data-setting]").forEach((input) => {
      input.addEventListener("change", () => {
        state.settings[input.dataset.setting] = input.checked;
        saveSettings();
        toast("设置已更新");
      });
    });
  }

  function renderWeatherPanel(host) {
    const weather = state.panelResult ? state.panelResult.weather : weatherForSession();
    if (!weather) {
      host.appendChild(panelCard(
        "天气数据",
        state.panelResult
          ? "本轮回答没有调用天气，暂无天气数据。"
          : "暂无天气数据。提问后系统会按需获取；也可以点击“查看天气”手动加载。"
      ));
      return;
    }
    const values = weather.values || {};
    const replay = weather.mode === "historical_replay" || state.meta?.weather_mode === "replay";
    const scenarioDate = weather.scenario_date || state.meta?.weather_scenario_date || "";
    const card = document.createElement("div");
    card.className = "panel-card good";
    const location = weather.location?.name || weather.request?.location || "当前地区";
    card.innerHTML = `
      <div class="panel-title"><b>${esc(location)} · ${replay && scenarioDate ? esc(scenarioDate) : "天气"}</b><span class="badge good">${esc(weather.status || "ok")}</span></div>
      <div class="weather-current">
        <div class="weather-value"><span>温度</span><strong>${fmt(values.temperature_c)}°C</strong></div>
        <div class="weather-value"><span>相对湿度</span><strong>${fmt(values.humidity_pct, 0)}%</strong></div>
        <div class="weather-value"><span>降水</span><strong>${fmt(values.precipitation_mm, 1)} mm</strong></div>
        <div class="weather-value"><span>风速</span><strong>${fmt(values.wind_speed_ms, 1)} m/s</strong></div>
      </div>
      <p>${esc(weather.summary_text || "")}</p>
    `;
    host.appendChild(card);

    if (weather.forecast_days?.length) {
      const forecastCard = document.createElement("div");
      forecastCard.className = "panel-card";
      forecastCard.innerHTML = `<div class="panel-title"><b>未来 ${weather.forecast_days.length} 天</b><span class="badge">逐日预报</span></div>`;
      const list = document.createElement("div");
      list.className = "forecast-list";
      weather.forecast_days.forEach((day) => {
        const row = document.createElement("div");
        row.className = "forecast-row";
        row.innerHTML = `
          <b>${esc(day.date || "—")}</b>
          <span>${esc(day.condition_day || "—")} · 湿度 ${fmt(day.humidity_pct, 0)}% · 降水 ${fmt(day.precipitation_mm, 1)} mm</span>
          <span class="forecast-temp">${fmt(day.temperature_min_c)}–${fmt(day.temperature_max_c)}°C</span>
        `;
        list.appendChild(row);
      });
      forecastCard.appendChild(list);
      host.appendChild(forecastCard);
    }

    const metaCard = panelCard(
      "数据来源",
      `来源：${esc(weather.source || "—")}<br>观测时间：${esc(weather.observation_time || "—")}<br>缺失字段：${esc((weather.missing || []).join("、") || "无")}${weather.note ? `<br>说明：${esc(weather.note)}` : ""}`,
      "",
      "可追溯"
    );
    host.appendChild(metaCard);
  }

  function conditionMeta(rawScore) {
    const score = Number(rawScore);
    if (rawScore === null || rawScore === undefined || !Number.isFinite(score)) {
      return { hidden: true, label: "", tone: "muted", width: 0, value: "" };
    }
    if (score < 0) {
      return { label: "条件存在冲突", tone: "bad", width: Math.min(100, Math.abs(score) * 100), value: fmt(score, 2) };
    }
    if (score >= 0.75) {
      return { label: "条件一致性高", tone: "good", width: Math.min(100, score * 100), value: fmt(score, 2) };
    }
    if (score >= 0.45) {
      return { label: "部分条件一致", tone: "warn", width: score * 100, value: fmt(score, 2) };
    }
    if (score > 0) {
      return { label: "条件一致性较低", tone: "warn", width: score * 100, value: fmt(score, 2) };
    }
    return { label: "未命中明确条件", tone: "muted", width: 0, value: "0.00" };
  }

  function renderAuditPanel(host) {
    const result = currentPanelResult();
    const evidence = result?.evidence || [];
    if (!evidence.length) {
      host.appendChild(panelCard("证据审查", "本轮还没有候选证据。先运行一个问题后再查看。", "warn", "空"));
      return;
    }
    const used = new Set(result.answer?.used_evidence_uids || []);
    const citedCount = evidence.filter((item) => used.has(item.evidence_uid)).length;
    const uncitedCount = evidence.length - citedCount;
    const activeFilter = ["all", "used", "unused"].includes(state.auditFilter) ? state.auditFilter : "all";
    const visibleEvidence = evidence.filter((item) => {
      if (activeFilter === "used") return used.has(item.evidence_uid);
      if (activeFilter === "unused") return !used.has(item.evidence_uid);
      return true;
    });
    const numericScores = visibleEvidence
      .map((item) => item.condition_score === null || item.condition_score === undefined ? null : Number(item.condition_score))
      .filter((score) => score !== null && Number.isFinite(score));
    const averageScore = numericScores.length
      ? numericScores.reduce((sum, score) => sum + score, 0) / numericScores.length
      : null;
    const rawConflictCount = result.audit?.conflict_count;
    const rawCoverage = result.audit?.coverage;
    const conflictCount = rawConflictCount === null || rawConflictCount === undefined ? null : Number(rawConflictCount);
    const coverage = rawCoverage === null || rawCoverage === undefined ? null : Number(rawCoverage);
    const needsSecondary = Boolean(result.audit?.need_secondary_retrieval);

    const hero = document.createElement("div");
    hero.className = "audit-hero";
    hero.innerHTML = `
      <div class="audit-hero-head">
        <span>证据核对 · ${esc(panelScopeLabel())}</span>
        <span class="badge ${needsSecondary ? "warn" : "good"}">${needsSecondary ? "需补充证据" : "审查已完成"}</span>
      </div>
      <h4>先核条件，再定依据</h4>
      <p>下方列出本轮候选证据的文献来源、命中方式与条件兼容分；被答案实际采用的证据会标注“已用于回答”。</p>
      <div class="audit-stats">
        <button class="audit-stat${activeFilter === "all" ? " active" : ""}" type="button" data-audit-filter="all" aria-pressed="${activeFilter === "all"}"><b>${evidence.length}</b><span>候选证据</span></button>
        <button class="audit-stat${activeFilter === "used" ? " active" : ""}" type="button" data-audit-filter="used" aria-pressed="${activeFilter === "used"}"><b>${citedCount}</b><span>已用于回答</span></button>
        <button class="audit-stat${activeFilter === "unused" ? " active" : ""}" type="button" data-audit-filter="unused" aria-pressed="${activeFilter === "unused"}"><b>${uncitedCount}</b><span>未被采用</span></button>
      </div>
      <div class="audit-hero-foot">
        <span>当前显示 <b>${visibleEvidence.length}</b> 条 · 当前列表平均条件兼容分 <b>${averageScore === null ? "—" : fmt(averageScore, 2)}</b></span>
        ${Number.isFinite(coverage) ? `<span>条件覆盖率 <b>${fmt(coverage * 100, 0)}%</b></span>` : ""}
      </div>
    `;
    host.appendChild(hero);

    hero.querySelectorAll("[data-audit-filter]").forEach((button) => {
      button.addEventListener("click", () => {
        const nextFilter = button.dataset.auditFilter || "all";
        if (state.auditFilter === nextFilter) return;
        state.auditFilter = nextFilter;
        host.innerHTML = "";
        renderAuditPanel(host);
      });
    });

    if (needsSecondary) {
      const callout = document.createElement("div");
      callout.className = "audit-callout warn";
      callout.innerHTML = `<b>证据覆盖不足</b><span>系统判断当前证据覆盖仍不充分，建议继续检索或补充地区、时期、生育阶段等条件。</span>`;
      host.appendChild(callout);
    }
    if (Number.isFinite(conflictCount) && conflictCount > 0) {
      const callout = document.createElement("div");
      callout.className = "audit-callout bad";
      callout.innerHTML = `<b>证据冲突</b><span>系统判断存在 ${fmt(conflictCount, 0)} 处冲突，相关结论需要谨慎采用。</span>`;
      host.appendChild(callout);
    }

    const list = document.createElement("div");
    list.className = "evidence-drawer";
    if (!visibleEvidence.length) {
      const empty = document.createElement("div");
      empty.className = "audit-callout";
      empty.innerHTML = `<b>暂无证据</b><span>${activeFilter === "used" ? "本轮回答没有采用候选证据。" : activeFilter === "unused" ? "本轮候选证据均已用于回答。" : "本轮没有可展示的证据。"}</span>`;
      host.appendChild(empty);
    }
    visibleEvidence.forEach((item, index) => {
      const card = document.createElement("div");
      const rank = Number(item.rank) || index + 1;
      const isUsed = used.has(item.evidence_uid);
      const condition = conditionMeta(item.condition_score);
      card.className = `evidence-item audit-evidence${isUsed ? " used" : ""}`;
      card.id = `evidence-rank-${rank}`;
      card.dataset.evidenceRank = String(rank);
      const docTitle = resolveDocTitle(item);
      const docSource = displayDocSource(item);
      const pageLabel = pageLabelFrom(item);
      const docIds = docIdCandidates(item);
      const docLabel = docIds.length ? `文献 ${docIds[0]}` : "文献";
      const sourceLabel = docSource || docTitle || "查看原始文献";
      const sourceTrigger = docIds.length
        ? `<button type="button" class="evidence-source" data-source-doc-id="${esc(docIds[0])}" data-source-doc-page="${esc(pageLabel)}" data-source-doc-title="${esc(docTitle || sourceLabel)}" title="查看原始文档">${esc(sourceLabel)}</button>`
        : '<span class="evidence-source missing">文献信息待补全</span>';
      card.innerHTML = `
        <div class="evidence-meta">
          <span class="evidence-rank">${esc(item.rank)}</span>
          <span class="badge ${isUsed ? "good" : ""}">${isUsed ? "已用于回答" : "未被采用"}</span>
          ${condition.hidden ? "" : `<span class="badge ${condition.tone}">${condition.label}</span>`}
          <span class="badge">${esc((item.source_views || []).join(" / ") || "—")}</span>
          <span class="badge">score ${fmt(item.final_score, 4)}</span>
        </div>
        <div class="evidence-source-row">
          <span class="evidence-doc-label">${esc(docLabel)}</span>
          ${sourceTrigger}
          ${pageLabel ? `<span class="evidence-page">${esc(pageLabel)}</span>` : ""}
        </div>
        ${condition.hidden ? "" : `<div class="condition-meter ${condition.tone}">
          <span>条件兼容</span>
          <span class="condition-track"><i style="width:${Math.max(0, Math.min(100, condition.width))}%"></i></span>
          <b>${condition.value}</b>
        </div>`}
        <div class="evidence-text">${esc(cleanEvidenceText(item.evidence_text || ""))}</div>
        ${item.keypoint_summary ? `<div class="evidence-text" style="margin-top:6px;color:var(--muted)"><b>关键点：</b>${esc(cleanEvidenceText(item.keypoint_summary))}</div>` : ""}
        <div class="evidence-uid">证据 ID ${esc(item.evidence_uid || "—")} · 原文片段 ${esc(item.chunk_uid || "—")}</div>
      `;
      list.appendChild(card);
    });
    host.appendChild(list);
    host.appendChild(panelCard(
      "指标说明",
      "条件兼容分比较问题中的作物、病害、地区、时期等条件与证据事实条件的吻合程度，取值为 −1 到 1。分数越高表示条件越一致，负分表示存在明显冲突；平均分仅统计当前列表中提供条件分的证据。该分数不等同于证据质量或答案正确率。",
      "",
      "口径"
    ));
  }


  function renderTracePanel(host) {
    const result = currentPanelResult();
    if (!result) {
      host.appendChild(panelCard("分析过程", "本轮还没有运行记录。", "warn", "空"));
      return;
    }
    if (result.plan?.need_clarification) {
      host.appendChild(panelCard(
        "等待补充关键信息",
        esc(result.plan?.clarifying_question || result.answer?.text || "请补充作物、病害或地区等信息。"),
        "warn",
        "暂停检索"
      ));
      return;
    }
    const trace = document.createElement("div");
    trace.className = "trace";
    const rows = [
      ["理解问题", `${result.plan?.intent || "—"} · ${result.plan?.answer_type || "—"}`, "完成"],
      ["多视图检索", Object.entries(result.view_counts || {}).map(([key, value]) => `${key}:${value}`).join(" · "), "完成"],
      ["证据融合", `Top-${result.evidence?.length || 0} · ${fmt(displayElapsedSeconds(result), 2)}s`, "完成"],
      ["条件审查", result.audit?.need_secondary_retrieval ? "建议继续检索" : "通过", "完成"],
      ["天气感知", result.weather ? "已结合天气" : "未触发", result.weather ? "完成" : "跳过"],
      ["答案生成", result.weather && !(result.answer?.used_evidence_uids?.length) ? "仅依据天气回答" : result.answer?.insufficient_evidence ? (result.answer?.used_evidence_uids?.length ? "依据有限" : "证据不足") : "已生成", "完成"],
    ];
    if (result.question_normalization?.changed) {
      rows.splice(1, 0, [
        "问题标准化",
        `${result.question_normalization.original_text} → ${result.question_normalization.normalized_text}`,
        "完成",
      ]);
    }
    rows.forEach(([title, detail, status]) => {
      const row = document.createElement("div");
      row.className = "trace-row";
      row.innerHTML = `<div class="trace-icon">✓</div><div><b>${esc(title)}</b><small>${esc(detail)}</small></div><small>${esc(status)}</small>`;
      trace.appendChild(row);
    });
    host.appendChild(trace);
    const technicalDetails = document.createElement("details");
    technicalDetails.className = "panel-card technical-details";
    technicalDetails.innerHTML = `
      <summary>技术详情</summary>
      <p>模式：${esc(result.mode_label || result.mode)}<br>问题标准化：${result.question_normalization?.changed ? "已由 planner 改写" : "无需改写"}<br>复用预设解析：${result.used_cached_plan ? "是" : "否"}<br>检索结果复用：${result.used_cached_retrieval ? "命中" : "未命中"}<br>回答模型：${esc(result.llm_runtime?.active_backend || "—")}<br>端到端耗时：${fmt(displayElapsedSeconds(result), 2)}s</p>
    `;
    host.appendChild(technicalDetails);
  }

  function renderReportPanel(host) {
    const session = activeSession();
    const result = currentPanelResult();
    if (!result) {
      host.appendChild(panelCard("完整决策报告", "先运行一个问题，再生成报告。", "warn", "空"));
      return;
    }
    const sheet = document.createElement("div");
    sheet.className = "report-sheet";
    sheet.innerHTML = `
      <div class="eyebrow">Decision Report</div>
      <h3>玉米南方锈病辅助决策</h3>
      <div class="report-meta">${esc(session.title)} · ${esc(session.subtitle || "")}</div>
      <div class="report-block"><b>当前判断</b><p>${formatAnswer(result.answer?.text || "")}</p></div>
      <div class="report-block"><b>当前情境</b><p>${esc(contextNote(session.context) || "尚未识别条件")}</p></div>
      <div class="report-block"><b>天气依据</b><p>${esc(result.weather?.summary_text || "本轮未调用天气。")}</p></div>
      <div class="report-block"><b>证据概况</b><p>检索到 ${result.evidence?.length || 0} 条候选证据，回答采用 ${result.answer?.used_evidence_uids?.length || 0} 条；可在“证据审查”中逐条核对。</p></div>
    `;
    host.appendChild(sheet);
  }

  function openPanel(type, { silent = false, reveal = true, live = false, result, messageIndex = null, round = null } = {}) {
    if (!live) state.livePanelActive = false;
    state.lastPanel = type;
    if (result !== undefined) {
      state.panelResult = result;
      state.panelMessageIndex = messageIndex;
      state.panelRound = round;
    } else {
      state.panelResult = null;
      state.panelMessageIndex = null;
      state.panelRound = null;
    }
    document.querySelector(".main")?.classList.toggle("drawer-open", reveal);
    const titles = {
      context: ["Context", "当前情境"],
      weather: ["Weather", "天气依据"],
      audit: ["证据核对", "证据审查"],
      evidence: ["证据核对", "证据审查"],
      trace: ["Trace", "本轮分析过程"],
      report: ["Report", "完整决策报告"],
    };
    const [eyebrow, title] = live ? ["Live Agent", "智能体实时分析"] : (titles[type] || titles.context);
    $("drawerEyebrow").textContent = live ? eyebrow : `${eyebrow} · ${panelScopeLabel()}`;
    $("drawerTitle").textContent = title;
    document.querySelectorAll(".panel-tab").forEach((button) => {
      const active = button.dataset.panel === type;
      button.classList.toggle("active", active);
      button.setAttribute("aria-selected", active ? "true" : "false");
    });
    const host = $("drawerContent");
    host.innerHTML = "";
    if (live) {
      state.livePanelActive = true;
      renderLiveThinkingPanel(host);
    } else if (type === "context") renderContextPanel(host);
    else if (type === "weather") renderWeatherPanel(host);
    else if (type === "audit" || type === "evidence") renderAuditPanel(host);
    else if (type === "trace") renderTracePanel(host);
    else if (type === "report") renderReportPanel(host);
    if (!silent) $("drawer").scrollTop = 0;
  }

  function closePanel() {
    state.livePanelActive = false;
    document.querySelector(".main")?.classList.remove("drawer-open");
  }

  function revealEvidence(rank, { result, messageIndex = null, round = null } = {}) {
    const targetRank = Number(rank);
    if (!Number.isInteger(targetRank) || targetRank < 1) return;
    state.auditFilter = "all";
    openPanel("audit", { silent: true, reveal: true, result, messageIndex, round });
    const focus = () => {
      const target = document.getElementById(`evidence-rank-${targetRank}`);
      const drawer = $("drawer");
      if (!target || !drawer) {
        toast(`未找到证据${targetRank}`);
        return;
      }
      const top = drawer.scrollTop + target.getBoundingClientRect().top - drawer.getBoundingClientRect().top - 14;
      drawer.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
      target.classList.remove("evidence-focus");
      void target.offsetWidth;
      target.classList.add("evidence-focus");
      target.addEventListener("animationend", () => target.classList.remove("evidence-focus"), { once: true });
    };
    window.setTimeout(focus, document.querySelector(".main")?.classList.contains("drawer-open") ? 260 : 30);
  }

  function switchView(view, clicked = null) {
    if (!canAccessView(view)) {
      if (view !== "home") toast("当前身份无权访问该页面");
      view = "home";
    }
    const targetView = $(`view-${view}`);
    if (!targetView) return;
    document.querySelectorAll(".view").forEach((node) => node.classList.remove("active"));
    targetView.classList.add("active");
    document.querySelectorAll(".navbtn").forEach((node) => node.classList.toggle("active", node.dataset.view === view));
    const activeButton = document.querySelector(`.navbtn[data-view="${view}"]`);
    if (activeButton && !activeButton.hidden) activeButton.classList.add("active");
    else if (clicked && !clicked.hidden) clicked.classList.add("active");
    if (view === "assistant") renderAll();
    if (view === "knowledge") {
      loadAdminOverview();
      loadKnowledgeBase();
      if ($("kbImportPanel") && !$("kbImportPanel").hidden) {
        loadKbImportJobs({ quiet: true }).catch(() => {});
        startKbImportPolling();
      }
    } else {
      stopKbImportPolling();
    }
    if (view === "graph") loadGraphView();
    else stopGraphLayout();
    if (view === "home") {
      renderWeather();
      syncHomeSnapLayout();
    }
  }

  function syncHomeSnapLayout() {
    const home = $("view-home");
    if (!home) return;
    const enabled = window.matchMedia("(min-width: 900px) and (hover: hover) and (pointer: fine)").matches;
    home.classList.toggle("home-snap-enabled", enabled);
    if (home.clientHeight > 0) {
      home.style.setProperty("--home-screen-h", `${home.clientHeight}px`);
    }
  }

  function scrollToHomeSection(target) {
    const home = $("view-home");
    if (!home || !target) return;
    const section = target.closest(".home-band, .hero") || target;
    const rootTop = home.getBoundingClientRect().top;
    const sectionTop = home.scrollTop + section.getBoundingClientRect().top - rootTop;
    home.scrollTo({ top: Math.max(0, sectionTop), behavior: "smooth" });
  }

  function bindHomeSnap() {
    const home = $("view-home");
    if (!home) return;
    let wheelLockedUntil = 0;
    const advance = (direction) => {
      const sections = Array.from(home.querySelectorAll(".hero, .home-band"));
      if (!sections.length) return;
      const rootTop = home.getBoundingClientRect().top;
      const tops = sections.map((section) => Math.max(0, home.scrollTop + section.getBoundingClientRect().top - rootTop));
      const currentTop = home.scrollTop;
      let nextIndex = -1;
      if (direction > 0) {
        nextIndex = tops.findIndex((top) => top > currentTop + 4);
      } else {
        for (let index = tops.length - 1; index >= 0; index -= 1) {
          if (tops[index] < currentTop - 4) {
            nextIndex = index;
            break;
          }
        }
      }
      if (nextIndex < 0) return;
      home.scrollTo({ top: tops[nextIndex], behavior: "smooth" });
    };
    home.addEventListener("wheel", (event) => {
      if (!home.classList.contains("active") || !home.classList.contains("home-snap-enabled") || event.ctrlKey) return;
      const deltaY = Number(event.deltaY) || 0;
      const deltaX = Number(event.deltaX) || 0;
      if (Math.abs(deltaY) < 4 || Math.abs(deltaY) <= Math.abs(deltaX)) return;
      event.preventDefault();
      const now = performance.now();
      if (now < wheelLockedUntil) return;
      wheelLockedUntil = now + 1100;
      advance(deltaY > 0 ? 1 : -1);
    }, { passive: false });
    window.addEventListener("resize", syncHomeSnapLayout, { passive: true });
    if ("ResizeObserver" in window) {
      new ResizeObserver(syncHomeSnapLayout).observe(home);
    }
    syncHomeSnapLayout();
  }

  function bindHomeReveal() {
    const home = $("view-home");
    if (!home) return;
    home.classList.add("motion-ready");
    const items = Array.from(home.querySelectorAll(".reveal"));
    if (!items.length) return;
    if (!("IntersectionObserver" in window) || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      items.forEach((item) => item.classList.add("is-visible"));
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -42px 0px" });
    items.forEach((item) => observer.observe(item));
  }

  function setHealth(health) {
    state.health = health;
    const bgeReady = Boolean(health?.bge?.ok);
    const milvusReady = Boolean(health?.milvus?.ok);
    const retrievalReady = bgeReady && milvusReady;
    const readinessStatus = String(health?.readiness?.status || "");
    const readinessBlocked = readinessStatus === "blocked";
    const readinessDegraded = readinessStatus === "degraded";
    const weatherConfigured = health?.weather?.configured;
    $("healthDot").className = `dot ${retrievalReady && !readinessBlocked ? "ok" : "bad"}`;
    $("healthText").textContent = retrievalReady && !readinessBlocked
      ? (readinessDegraded ? "服务就绪 · 部分降级" : "检索服务就绪")
      : (readinessBlocked ? "运行链路存在阻断" : (bgeReady ? "向量库未就绪" : "向量服务未连接"));
    const readinessLines = (health?.readiness?.components || [])
      .filter((item) => item.required !== false || item.status === "blocked")
      .map((item) => `${item.label || item.key}: ${item.status}${item.detail ? ` · ${item.detail}` : ""}`);
    $("healthPill").title = [
      `总体状态: ${readinessStatus || "unknown"}`,
      `BGE: ${health?.bge?.ok ? "ok" : (health?.bge?.error || "down")}`,
      `Milvus: ${health?.milvus?.ok ? "ok" : (health?.milvus?.error || "down")}`,
      `天气配置: ${weatherConfigured ? "ok" : "missing"}`,
      `LLM: ${health?.llm?.model || "unknown"}`,
      ...readinessLines,
    ].join("\n");
    renderWeather();
  }

  async function refreshHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      setHealth(await response.json());
    } catch (error) {
      setHealth({ bge: { ok: false, error: String(error) }, milvus: { ok: false } });
    }
  }

  async function loadWeather(location, { force = false, quiet = false, currentOnly = false, defaultOnly = false } = {}) {
    const session = activeSession();
    const target = location || session?.context?.location || state.meta?.default_location || "河南省新乡市原阳县";
    const recentlyLoaded = (
      !currentOnly
      && state.weather
      && state.weatherSessionId === session?.id
      && state.weatherLocation === target
      && Date.now() - state.weatherLoadedAt < WEATHER_REFRESH_MS
    );
    if (!force && recentlyLoaded) {
      renderWeather();
      return state.weather;
    }
    try {
      const days = currentOnly ? 0 : 3;
      const response = await fetch(`/api/weather?location=${encodeURIComponent(target)}&days=${days}`, { cache: "no-store" });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail || `HTTP ${response.status}`);
      if (defaultOnly) {
        state.defaultWeather = data.weather;
        renderWeather();
        if (state.lastPanel === "weather") openPanel("weather", { silent: true, reveal: false });
        return state.defaultWeather;
      }
      if (currentOnly && state.weather && state.weatherLocation === target) {
        state.weather = {
          ...state.weather,
          ...data.weather,
          forecast_days: data.weather?.forecast_days?.length
            ? data.weather.forecast_days
            : state.weather.forecast_days,
        };
      } else {
        state.weather = data.weather;
      }
      state.weatherSessionId = session?.id || null;
      if (session?.lastResult?.weather) {
        session.lastResult.weather = state.weather;
        saveSessions();
      }
      state.weatherLocation = target;
      state.weatherLoadedAt = Date.now();
      renderWeather();
      if (state.lastPanel === "weather") openPanel("weather", { silent: true, reveal: false });
      return state.weather;
    } catch (error) {
      if (defaultOnly) {
        state.defaultWeather = null;
      } else if (state.weatherSessionId === activeSession()?.id) {
        state.weather = null;
        state.weatherSessionId = null;
      }
      renderWeather();
      if (state.lastPanel === "weather") openPanel("weather", { silent: true, reveal: false });
      console.warn("天气获取失败", error);
      return null;
    }
  }

  function bindEvents() {
    const loginExperienceList = $("loginExperienceList");
    loginExperienceList.addEventListener("click", (event) => {
      const button = event.target.closest("[data-experience-role]");
      if (!button) return;
      enterExperienceAccount(String(button.dataset.experienceRole || "")).catch(() => {});
    });
    $("superAdminLoginForm").addEventListener("submit", (event) => {
      submitSuperAdminLogin(event).catch(() => {});
    });
    $("superAdminLoginCancelBtn").addEventListener("click", closeSuperAdminLogin);
    $("superAdminLoginDialog").addEventListener("cancel", (event) => {
      event.preventDefault();
      closeSuperAdminLogin();
    });
    $("logoutBtn").addEventListener("click", () => {
      logoutCurrentAccount().catch(() => {});
    });
    $("newChatBtn").addEventListener("click", () => createSession({ activate: true, seed: true }));
    $("sendBtn").addEventListener("click", sendMessage);
    $("messages").addEventListener("click", (event) => {
      const citation = event.target.closest(".cite[data-evidence-rank]");
      if (!citation) return;
      const row = citation.closest(".ai-msg[data-message-index]");
      const session = activeSession();
      const messageIndex = Number(row?.dataset.messageIndex);
      const message = Number.isInteger(messageIndex) ? session?.messages?.[messageIndex] : null;
      const round = Number(row?.dataset.assistantRound);
      revealEvidence(citation.dataset.evidenceRank, {
        result: message?.result,
        messageIndex: Number.isInteger(messageIndex) ? messageIndex : null,
        round: Number.isInteger(round) && round > 0 ? round : null,
      });
    });
    $("composer").addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        sendMessage();
      }
    });
    $("composerContextBtn").addEventListener("click", () => openPanel("context"));
    $("drawerCloseBtn").addEventListener("click", closePanel);
    $("drawerContent").addEventListener("click", (event) => {
      const trigger = event.target.closest("[data-source-doc-id]");
      if (!trigger) return;
      event.preventDefault();
      openSourceDocument(trigger.dataset.sourceDocId, {
        title: trigger.dataset.sourceDocTitle || "",
        page: trigger.dataset.sourceDocPage || "",
      }).catch((error) => toast(error?.message || error));
    });
    $("composerWeatherBtn").addEventListener("click", async () => {
      if (!weatherForSession()) await loadWeather();
      else await loadWeather(undefined, { quiet: true, currentOnly: true });
      openPanel("weather");
    });
    document.querySelectorAll(".panel-tab").forEach((button) => {
      button.addEventListener("click", () => openPanel(button.dataset.panel));
    });
    $("homeCta").addEventListener("click", () => switchView("assistant"));
    $("homeBottomCta").addEventListener("click", () => switchView("assistant"));
    document.querySelectorAll("[data-demo-question]").forEach((button) => {
      button.addEventListener("click", () => {
        const question = String(button.dataset.demoQuestion || "").trim();
        if (!question) return;
        $("composer").value = question;
        switchView("assistant");
        requestAnimationFrame(() => {
          $("composer").focus();
          $("composer").setSelectionRange(question.length, question.length);
        });
      });
    });
    document.querySelectorAll("[data-home-scroll]").forEach((button) => {
      button.addEventListener("click", () => {
        const target = document.querySelector(button.dataset.homeScroll || "");
        if (!target) return;
        scrollToHomeSection(target);
      });
    });
    document.querySelectorAll(".navbtn").forEach((button) => {
      button.addEventListener("click", () => switchView(button.dataset.view, button));
    });
    $("roleSelect").addEventListener("change", (event) => {
      event.target.value = state.role;
      toast("当前身份由体验账户决定，请退出后重新选择体验账户");
    });
    let kbSearchTimer = 0;
    $("kbSearchInput").addEventListener("input", (event) => {
      state.kb.query = String(event.target.value || "").trim();
      window.clearTimeout(kbSearchTimer);
      kbSearchTimer = window.setTimeout(() => {
        loadKbDocuments({ page: 1 }).catch(() => {});
      }, 280);
    });
    $("kbSortSelect").addEventListener("change", (event) => {
      state.kb.sort = String(event.target.value || "doc_id");
      loadKbDocuments({ page: 1 }).catch(() => {});
    });
    $("kbRefreshBtn").addEventListener("click", () => {
      refreshKnowledgeBase().catch(() => {});
    });
    $("kbImportBtn").addEventListener("click", () => {
      if (!requireSuperAdmin()) return;
      state.kb.revisionTarget = null;
      showKbImportBanner("准备导入新文献", "请选择 PDF 文件；系统会先做 SHA-256 去重并预留 doc_id。");
      $("kbImportInput").click();
    });
    $("kbImportInput").addEventListener("change", (event) => {
      const file = event.target.files?.[0];
      event.target.value = "";
      const revision = state.kb.revisionTarget;
      state.kb.revisionTarget = null;
      if (!file) return;
      if (revision?.fileName && file.name !== revision.fileName) {
        showKbImportBanner(
          "文件名不匹配",
          `为文献 #${revision.docId} 导入新版本时，请选择原文件名“${revision.fileName}”。`,
          "is-error"
        );
        return;
      }
      stageKbImportFile(file, revision?.docId ?? null);
    });
    $("kbImportInput").addEventListener("cancel", () => {
      state.kb.revisionTarget = null;
    });
    $("kbImportQueueBtn").addEventListener("click", () => toggleKbImportPanel());
    $("kbImportCloseBtn").addEventListener("click", () => toggleKbImportPanel(false));
    $("kbImportRefreshBtn").addEventListener("click", () => {
      loadKbImportSummary().catch(() => {});
      loadKbImportJobs().catch(() => {});
      if ($("kbImportAuditShell")?.open) {
        loadKbImportAudit().catch(() => {});
      }
    });
    $("kbImportRecoverBtn").addEventListener("click", () => {
      recoverKbImportLeases().catch(() => {});
    });
    $("kbImportStatusFilter").addEventListener("change", (event) => {
      state.kb.importStatus = String(event.target.value || "");
      loadKbImportJobs().catch(() => {});
    });
    $("kbImportAuditShell").addEventListener("toggle", (event) => {
      if (event.currentTarget.open) loadKbImportAudit().catch(() => {});
    });
    $("kbImportAuditRefreshBtn").addEventListener("click", () => {
      loadKbImportAudit().catch(() => {});
    });
    $("kbImportAuditDownloadBtn").addEventListener("click", () => {
      downloadKbImportAudit();
    });
    $("kbImportList").addEventListener("click", (event) => {
      const button = event.target.closest("[data-import-action]");
      if (!button) return;
      runKbImportAction(button.dataset.importDocId, button.dataset.importAction).catch(() => {});
    });
    $("kbReviewCloseBtn").addEventListener("click", () => {
      $("kbReviewPanel").hidden = true;
    });
    $("kbReviewReleasesBtn").addEventListener("click", () => {
      const releaseId = state.kb.factReview.releaseId;
      toggleKbReleasePanel(true, releaseId ? { releaseId, jobDocId: null, label: releaseId } : undefined);
    });
    $("kbReviewApplyBtn").addEventListener("click", () => applyKbReview().catch(() => {}));
    $("kbReviewApproveSelectedBtn").addEventListener("click", () => bulkReviewSelected("approve").catch(() => {}));
    $("kbReviewRejectSelectedBtn").addEventListener("click", () => bulkReviewSelected("reject").catch(() => {}));
    $("kbReviewSelectAll").addEventListener("change", (event) => {
      const review = state.kb.factReview;
      const pendingIds = review.items
        .filter((item) => item.status === "pending")
        .map((item) => String(item.candidate_id));
      if (event.target.checked) pendingIds.forEach((id) => review.selected.add(id));
      else pendingIds.forEach((id) => review.selected.delete(id));
      renderKbReviewCandidates();
    });
    $("kbReviewPrevBtn").addEventListener("click", () => {
      const review = state.kb.factReview;
      if (review.page <= 1) return;
      review.page -= 1;
      loadKbReview().catch(() => {});
    });
    $("kbReviewNextBtn").addEventListener("click", () => {
      const review = state.kb.factReview;
      if (review.page >= review.pages) return;
      review.page += 1;
      loadKbReview().catch(() => {});
    });
    ["kbReviewStatusFilter", "kbReviewTypeFilter", "kbReviewRiskFilter"].forEach((id) => {
      $(id).addEventListener("change", () => {
        const review = state.kb.factReview;
        review.status = $("kbReviewStatusFilter").value;
        review.type = $("kbReviewTypeFilter").value;
        review.risk = $("kbReviewRiskFilter").value;
        review.page = 1;
        review.selected = new Set();
        loadKbReview().catch(() => {});
      });
    });
    $("kbReviewSearch").addEventListener("input", () => {
      const review = state.kb.factReview;
      window.clearTimeout(review.searchTimer);
      review.searchTimer = window.setTimeout(() => {
        review.query = $("kbReviewSearch").value.trim();
        review.page = 1;
        loadKbReview().catch(() => {});
      }, 260);
    });
    $("kbReviewList").addEventListener("click", (event) => {
      const review = state.kb.factReview;
      const checkbox = event.target.closest("[data-review-select]");
      if (checkbox) {
        const id = String(checkbox.dataset.reviewSelect || "");
        if (checkbox.checked) review.selected.add(id);
        else review.selected.delete(id);
        event.stopPropagation();
        updateKbReviewSelectionState();
        return;
      }
      const row = event.target.closest("[data-review-candidate]");
      if (!row) return;
      loadKbReviewCandidate(row.dataset.reviewCandidate).catch((error) => {
        toast(`候选读取失败：${error?.message || error}`);
      });
    });
    $("kbReviewList").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const row = event.target.closest("[data-review-candidate]");
      if (!row) return;
      event.preventDefault();
      loadKbReviewCandidate(row.dataset.reviewCandidate).catch(() => {});
    });
    $("kbReviewDetail").addEventListener("click", (event) => {
      const button = event.target.closest("[data-review-action]");
      if (!button || state.kb.factReview.action) return;
      runKbReviewAction(button.dataset.reviewAction, button.dataset.candidateId).catch(() => {});
    });
    $("kbNormalizationCloseBtn").addEventListener("click", () => {
      $("kbNormalizationPanel").hidden = true;
    });
    $("kbNormalizationReleasesBtn").addEventListener("click", () => {
      const releaseId = state.kb.normalizationReview.releaseId;
      toggleKbReleasePanel(true, releaseId ? { releaseId, jobDocId: null, label: releaseId } : undefined);
    });
    $("kbNormalizationApplyBtn").addEventListener("click", () => applyKbNormalization().catch(() => {}));
    $("kbNormalizationApproveAllBtn").addEventListener("click", () => approveAllPendingNormalization().catch((error) => toast(error?.message || error)));
    $("kbNormalizationPrevBtn").addEventListener("click", () => {
      const review = state.kb.normalizationReview;
      if (review.page <= 1) return;
      review.page -= 1;
      loadKbNormalization().catch(() => {});
    });
    $("kbNormalizationNextBtn").addEventListener("click", () => {
      const review = state.kb.normalizationReview;
      if (review.page >= review.pages) return;
      review.page += 1;
      loadKbNormalization().catch(() => {});
    });
    ["kbNormalizationStatusFilter", "kbNormalizationCategoryFilter"].forEach((id) => {
      $(id).addEventListener("change", () => {
        const review = state.kb.normalizationReview;
        review.status = $("kbNormalizationStatusFilter").value;
        review.category = $("kbNormalizationCategoryFilter").value;
        review.page = 1;
        loadKbNormalization().catch(() => {});
      });
    });
    $("kbNormalizationSearch").addEventListener("input", () => {
      const review = state.kb.normalizationReview;
      window.clearTimeout(review.searchTimer);
      review.searchTimer = window.setTimeout(() => {
        review.query = $("kbNormalizationSearch").value.trim();
        review.page = 1;
        loadKbNormalization().catch(() => {});
      }, 260);
    });
    $("kbNormalizationList").addEventListener("click", (event) => {
      const row = event.target.closest("[data-normalization-candidate]");
      if (!row) return;
      loadKbNormalizationItem(row.dataset.normalizationCandidate).catch((error) => {
        toast(`词项读取失败：${error?.message || error}`);
      });
    });
    $("kbNormalizationList").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const row = event.target.closest("[data-normalization-candidate]");
      if (!row) return;
      event.preventDefault();
      loadKbNormalizationItem(row.dataset.normalizationCandidate).catch(() => {});
    });
    $("kbNormalizationDetail").addEventListener("click", (event) => {
      const button = event.target.closest("[data-normalization-action]");
      if (!button || state.kb.normalizationReview.action) return;
      runKbNormalizationAction(button.dataset.normalizationAction, button.dataset.candidateId).catch(() => {});
    });
    $("kbPrevBtn").addEventListener("click", () => {
      if (state.kb.page <= 1) return;
      loadKbDocuments({ page: state.kb.page - 1 }).catch(() => {});
    });
    $("kbNextBtn").addEventListener("click", () => {
      if (state.kb.page >= state.kb.pages) return;
      loadKbDocuments({ page: state.kb.page + 1 }).catch(() => {});
    });
    $("kbReleasesBtn").addEventListener("click", () => toggleKbReleasePanel());
    $("kbRollbackBtn").addEventListener("click", () => rollbackKbPublication().catch(() => {}));
    $("kbReleaseCloseBtn").addEventListener("click", () => toggleKbReleasePanel(false));
    $("kbReleaseList").addEventListener("click", (event) => {
      const clearButton = event.target.closest("[data-release-clear]");
      if (clearButton) {
        state.kb.releaseFocus = null;
        renderKbReleases({ active: state.kb.publication, items: state.kb.releases });
        return;
      }
      const button = event.target.closest("[data-release-action]");
      if (!button || state.kb.releaseAction) return;
      const releaseId = String(button.dataset.releaseId || "").trim();
      const action = String(button.dataset.releaseAction || "");
      if (!releaseId) return;
      if (action === "normalization") openKbNormalization(releaseId);
      else if (action === "review") openKbReview(releaseId, releaseId);
      else if (action === "publish") publishKbRelease(releaseId).catch(() => {});
      else if (action === "rollback") rollbackKbPublication(releaseId).catch(() => {});
    });
    $("kbDocumentList").addEventListener("click", (event) => {
      const asset = event.target.closest("[data-kb-search-kind]");
      if (asset) {
        const docId = Number(asset.dataset.kbDocId);
        const kind = String(asset.dataset.kbSearchKind || "");
        const uid = String(asset.dataset.kbSearchUid || "");
        if (!["chunks", "keypoints", "evidence", "facts"].includes(kind)) return;
        (async () => {
          await loadKbDocument(docId);
          state.kb.detailTab = kind;
          state.kb.assetQuery[kind] = uid;
          state.kb.assetPage[kind] = 1;
          if (state.kb.detail) renderKbDetail(state.kb.detail, state.kb.detailJob);
          await loadKbAssetPage(kind, { query: uid, page: 1 });
        })().catch((error) => toast(error?.message || error));
        return;
      }
      const row = event.target.closest("[data-kb-doc-id]");
      if (!row) return;
      loadKbDocument(row.dataset.kbDocId);
    });
    $("kbDetailBody").addEventListener("click", (event) => {
      const tab = event.target.closest("[data-kb-detail-tab]");
      if (tab) {
        const nextTab = String(tab.dataset.kbDetailTab || "sections");
        if (!["sections", "chunks", "keypoints", "evidence", "facts", "risk"].includes(nextTab)) return;
        state.kb.detailTab = nextTab;
        if (state.kb.detail) renderKbDetail(state.kb.detail, state.kb.detailJob);
        return;
      }
      const riskChunkButton = event.target.closest("[data-kb-risk-view-chunks]");
      if (riskChunkButton) {
        const chunkUid = String(riskChunkButton.dataset.kbRiskViewChunks || "").trim();
        state.kb.detailTab = "chunks";
        if (state.kb.detail) renderKbDetail(state.kb.detail, state.kb.detailJob);
        loadKbAssetPage("chunks", { query: chunkUid, page: 1 }).catch(() => {});
        return;
      }
      const riskEvidenceButton = event.target.closest("[data-kb-risk-view-evidence]");
      if (riskEvidenceButton) {
        const chunkUid = String(riskEvidenceButton.dataset.kbRiskViewEvidence || "").trim();
        state.kb.detailTab = "evidence";
        if (state.kb.detail) renderKbDetail(state.kb.detail, state.kb.detailJob);
        loadKbAssetPage("evidence", { query: chunkUid, page: 1 }).catch(() => {});
        return;
      }
      const riskCopyButton = event.target.closest("[data-kb-risk-copy-findings]");
      if (riskCopyButton) {
        copyText(riskCopyButton.dataset.kbRiskCopyFindings || "", "审计 ID").catch(() => {});
        return;
      }
      const riskReviewButton = event.target.closest("[data-kb-risk-review-status]");
      if (riskReviewButton) {
        openKbRiskReview(
          riskReviewButton.dataset.kbRiskGroupId,
          riskReviewButton.dataset.kbRiskReviewStatus
        );
        return;
      }
      const copyButton = event.target.closest("[data-kb-copy]");
      if (copyButton) {
        copyText(copyButton.dataset.kbCopy, copyButton.dataset.kbCopyLabel || "标识").catch(() => {});
        return;
      }
      const contextToggle = event.target.closest("[data-kb-context-toggle]");
      if (contextToggle) {
        const open = contextToggle.dataset.kbContextToggle === "open";
        $("kbDetailBody").querySelectorAll(".kb-evidence-context").forEach((details) => {
          details.open = open;
        });
        return;
      }
      const pageButton = event.target.closest("[data-kb-asset-page-kind]");
      if (pageButton && !pageButton.disabled) {
        loadKbAssetPage(
          String(pageButton.dataset.kbAssetPageKind || ""),
          { page: Number(pageButton.dataset.kbAssetPage || 1) }
        ).catch(() => {});
        return;
      }
      const clearSearchButton = event.target.closest("[data-kb-asset-search-clear]");
      if (clearSearchButton) {
        loadKbAssetPage(
          String(clearSearchButton.dataset.kbAssetSearchClear || ""),
          { query: "", page: 1 }
        ).catch(() => {});
        return;
      }
      const draftToggle = event.target.closest("[data-kb-asset-draft-toggle]");
      if (draftToggle) {
        const kind = String(draftToggle.dataset.kbAssetDraftToggle || "");
        if (!["evidence", "facts"].includes(kind)) return;
        loadKbAssetPage(kind, { draftOnly: !state.kb.assetDraftOnly[kind], page: 1 }).catch(() => {});
        return;
      }
      const evidenceJump = event.target.closest("[data-kb-evidence-jump]");
      if (evidenceJump) {
        const uid = String(evidenceJump.dataset.kbEvidenceJump || "").trim();
        if (!uid) return;
        state.kb.detailTab = "evidence";
        if (state.kb.detail) renderKbDetail(state.kb.detail, state.kb.detailJob);
        loadKbAssetPage("evidence", { query: uid, page: 1 })
          .then(() => $("kbDetailPanel")?.scrollTo({ top: 0, behavior: "smooth" }))
          .catch(() => {});
        return;
      }
      const createButton = event.target.closest("[data-kb-new-asset]");
      if (createButton) {
        openKbAssetEditor(String(createButton.dataset.kbNewAsset || ""));
        return;
      }
      const editButton = event.target.closest("[data-kb-asset-edit]");
      if (editButton) {
        const kind = String(editButton.dataset.kbAssetEdit || "");
        const item = currentKbAsset(kind, editButton.dataset.kbAssetId);
        if (item) openKbAssetEditor(kind, item);
        return;
      }
      const deleteAssetButton = event.target.closest("[data-kb-asset-delete]");
      if (deleteAssetButton) {
        deleteKbAssetRecord(
          String(deleteAssetButton.dataset.kbAssetDelete || ""),
          String(deleteAssetButton.dataset.kbAssetId || "")
        ).catch(() => {});
        return;
      }
      const discardButton = event.target.closest("[data-kb-draft-discard]");
      if (discardButton) {
        discardKbEditDraft(String(discardButton.dataset.kbDraftDiscard || "")).catch(() => {});
        return;
      }
      const revisionButton = event.target.closest("[data-kb-revision-doc-id]");
      if (revisionButton) {
        requestKbRevision(revisionButton.dataset.kbRevisionDocId, revisionButton.dataset.kbRevisionFile);
        return;
      }
      const deleteButton = event.target.closest("[data-kb-delete-doc-id]");
      if (deleteButton) {
        openKbDeleteDialog(deleteButton.dataset.kbDeleteDocId, deleteButton.dataset.kbDeleteTitle);
      }
    });
    $("kbDetailBody").addEventListener("submit", (event) => {
      const form = event.target.closest("[data-kb-asset-search]");
      if (!form) return;
      event.preventDefault();
      const kind = String(form.dataset.kbAssetSearch || "");
      const query = String(new FormData(form).get("q") || "").trim();
      loadKbAssetPage(kind, { query, page: 1 }).catch(() => {});
    });
    $("kbRiskReviewForm").addEventListener("submit", (event) => {
      saveKbRiskReview(event).catch(() => {});
    });
    $("kbRiskReviewCloseBtn").addEventListener("click", () => closeKbRiskReview());
    $("kbRiskReviewCancelBtn").addEventListener("click", () => closeKbRiskReview());
    $("kbAssetEditForm").addEventListener("submit", (event) => {
      saveKbAssetDraft(event).catch(() => {});
    });
    $("kbAssetEditCancelBtn").addEventListener("click", closeKbAssetEditor);
    $("kbAssetEditCloseBtn").addEventListener("click", closeKbAssetEditor);
    $("kbAssetEditDialog").addEventListener("close", () => {
      if (!state.kb.editor.running) {
        state.kb.editor = { kind: "", mode: "create", target: null, running: false };
      }
    });
    $("kbDeleteCancelBtn").addEventListener("click", closeKbDeleteDialog);
    $("kbDeleteConfirmBtn").addEventListener("click", () => confirmKbDeleteDocument().catch(() => {}));
    $("kbDeleteDialog").addEventListener("close", () => {
      if (!state.kb.deleteRunning) state.kb.deleteTarget = null;
    });
    let graphSearchTimer = 0;
    $("graphSearchInput").addEventListener("input", (event) => {
      const value = String(event.target.value || "").trim();
      window.clearTimeout(graphSearchTimer);
      graphSearchTimer = window.setTimeout(() => {
        searchGraph(value).catch(() => {});
      }, value ? 180 : 0);
    });
    $("graphSearchInput").addEventListener("focus", () => {
      if (!$("graphSearchInput").value.trim()) renderGraphSuggestions();
    });
    $("graphSearchInput").addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        const first = $("graphSearchResults")?.querySelector("[data-graph-entity]");
        if (first) {
          event.preventDefault();
          first.click();
        }
      }
      if (event.key === "Escape") hideGraphSearch();
    });
    $("graphRelationBtn").addEventListener("click", () => toggleGraphPanel("relation"));
    $("graphPathBtn").addEventListener("click", () => toggleGraphPanel("path"));
    $("graphDepthBtn").addEventListener("click", () => {
      state.graph.depth = state.graph.depth === 2 ? 1 : 2;
      updateGraphMode();
      if (state.graph.selected) {
        selectGraphEntity(state.graph.selected, { depth: state.graph.depth }).catch(() => {});
      }
    });
    $("graphOverviewBtn")?.addEventListener("click", () => loadGraphOverview({ force: true }));
    $("graphRelayoutBtn")?.addEventListener("click", resetGraphLayout);
    $("graphFitBtn")?.addEventListener("click", fitGraphViewport);
    const graphSvg = $("graphSvg");
    graphSvg?.addEventListener("pointerdown", beginGraphDrag);
    graphSvg?.addEventListener("pointermove", moveGraphDrag);
    graphSvg?.addEventListener("pointerup", endGraphDrag);
    graphSvg?.addEventListener("pointercancel", endGraphDrag);
    $("graphRelationForm").addEventListener("submit", runGraphRelationQuery);
    $("graphPathForm").addEventListener("submit", runGraphPathQuery);
    $("sourceDocCloseBtn").addEventListener("click", closeSourceDocument);
    $("sourceDocPrevBtn").addEventListener("click", () => changeSourceDocPage(-1));
    $("sourceDocNextBtn").addEventListener("click", () => changeSourceDocPage(1));
    $("sourceDocDialog").addEventListener("click", (event) => {
      if (event.target === event.currentTarget) closeSourceDocument();
    });
    $("sourceDocDialog").addEventListener("close", () => {
      sourceDocViewer.requestSeq += 1;
      const image = $("sourceDocPageImage");
      const toolbar = $("sourceDocToolbar");
      const pdfHost = $("sourceDocPdf");
      if (image) image.removeAttribute("src");
      if (toolbar) toolbar.hidden = true;
      if (pdfHost) pdfHost.hidden = true;
    });
    $("view-graph").addEventListener("click", (event) => {
      if (Date.now() < Number(state.graph.suppressClickUntil || 0)) return;
      const target = event.target.closest("[data-graph-entity]");
      if (!target || !$("view-graph")?.contains(target)) return;
      const entity = target.dataset.graphEntity;
      if (!entity) return;
      event.preventDefault();
      toggleGraphPanel("");
      selectGraphEntity(entity).catch(() => {});
    });
    $("view-graph").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const target = event.target.closest("[data-graph-entity]");
      if (!target) return;
      event.preventDefault();
      target.click();
    });
    document.addEventListener("click", (event) => {
      if (!event.target.closest(".graph-search-shell")) hideGraphSearch();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closePanel();
    });
    bindHomeReveal();
    bindHomeSnap();
  }

  async function boot() {
    loadSettings();
    bindEvents();
    applyRole();
    setLoginError("");
    setLoginSubmitting(false);
    const session = await syncRoleFromServer();
    if (!session?.authenticated) return;
    await enterAuthenticatedApp(session);
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
