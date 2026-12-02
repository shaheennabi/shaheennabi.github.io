(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];

  const components = {
    spec: { title: "AgentSpec", summary: "Immutable scenario identity: agent_id, name, kind, prompt, communication permissions, and tool permissions.", inputs: "Loaded by AgentRegistry.from_scenario().", outputs: "Trusted agent definition used by runtime, board, and dispatcher.", link: "../core/types.py" },
    session: { title: "AgentSession", summary: "Mutable episode state: identity pair, lifecycle status, turn count, and consumed-message cursor.", inputs: "Created once for each registered agent when an episode initializes.", outputs: "Passed to message retrieval, context, environment, and runtime.", link: "../core/types.py" },
    observation: { title: "Observation", summary: "Immutable, agent-scoped snapshot of visible state plus messages addressed to that agent.", inputs: "Environment state, unread messages, pending tool results.", outputs: "A bounded view supplied to one model decision.", link: "../environments/observation.py" },
    action: { title: "Action", summary: "Structured proposal tied to the exact source observation. It is not an environment transition.", inputs: "Parsed model text plus identity/step references.", outputs: "Validated proposal dispatched by the orchestrator.", link: "../agents/action_parser.py" },
    runtime: { title: "AgentRuntime", summary: "Builds a model request from this agent’s prompt, observation, context, and authorized tool schemas; parses returned text.", inputs: "AgentSpec, AgentSession, Observation, ToolRegistry, optional context.", outputs: "An Action proposal; failures can propagate to the orchestrator.", link: "../agents/runtime.py" },
    orchestrator: { title: "EpisodeOrchestrator", summary: "Runs the finite schedule in order, owns per-episode sessions, dispatch, failure reporting, and cleanup.", inputs: "Registry, MessageBoard, runtime, environment, episode ID, schedule.", outputs: "EpisodeResult with turns, session snapshots, pending tools, failure and cleanup status.", link: "../agents/orchestrator.py" }
  };
  function renderComponent(key) {
    const item = components[key];
    if (!item || !$("#component-detail")) return;
    $("#component-detail").innerHTML = `<h4>${item.title}</h4><p>${item.summary}</p><p><b>Input:</b> ${item.inputs} <b>Output:</b> ${item.outputs}</p><a href="${item.link}">Open source ↗</a>`;
    $$(".component").forEach((button) => button.classList.toggle("active", button.dataset.component === key));
  }
  $$(".component").forEach((button) => button.addEventListener("click", () => renderComponent(button.dataset.component)));
  renderComponent("spec");

  const inbox = [];
  let sequence = 0;
  let cursor = 0;
  function messageAllowed(sender, recipient, conditional) {
    if (sender === "agent_2") return sender !== recipient;
    if (sender === "agent_1") return recipient === "agent_2" || (recipient === "agent_4" && conditional);
    if (["agent_3", "agent_5", "people_1"].includes(sender)) return recipient === "agent_2";
    if (sender === "agent_4") return ["agent_1", "agent_2"].includes(recipient);
    return false;
  }
  function drawInbox(unreadOnly = false) {
    const target = $("#inbox");
    const recipient = $("#msg-recipient").value;
    const visible = inbox.filter((item) => item.recipient === recipient && (!unreadOnly || item.sequence > cursor));
    target.innerHTML = visible.length ? visible.map((item) => `<div class="message-item"><small>#${item.sequence} · ${item.sender} → ${item.recipient}${item.sequence <= cursor ? " · consumed" : " · unread"}</small>${escapeHTML(item.content)}</div>`).join("") : '<span class="empty-state">No messages for this recipient in the example inbox.</span>';
    $("#msg-sequence").textContent = sequence;
    const recipientMsgs = inbox.filter((item) => item.recipient === recipient);
    $("#msg-cursor").textContent = recipientMsgs.length ? Math.min(cursor, recipientMsgs.at(-1).sequence) : cursor;
  }
  function escapeHTML(value) { return value.replace(/[&<>"']/g, (character) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[character])); }
  $("#send-message")?.addEventListener("click", () => {
    const sender = $("#msg-sender").value, recipient = $("#msg-recipient").value;
    const allowed = messageAllowed(sender, recipient, $("#msg-condition").checked);
    if (!allowed) { $("#msg-status").textContent = `Rejected: ${sender} cannot message ${recipient} under this condition.`; return; }
    sequence += 1;
    inbox.push({ sequence, sender, recipient, content: $("#msg-content").value || "(empty example)" });
    $("#msg-status").textContent = `Accepted · board sequence ${sequence}`;
    drawInbox(false);
  });
  $("#read-inbox")?.addEventListener("click", () => { drawInbox(true); $("#msg-status").textContent = "Unread messages retrieved for the selected recipient."; });
  $("#consume-inbox")?.addEventListener("click", () => {
    const messages = inbox.filter((item) => item.recipient === $("#msg-recipient").value);
    if (messages.length) cursor = Math.max(cursor, ...messages.map((item) => item.sequence));
    drawInbox(false); $("#msg-status").textContent = "Cursor advanced through the selected recipient’s visible example messages.";
  });

  const contextTurns = [
    { label: "Turn 1", actor: "Agent 1 starts", items: ["Prompt: AgentSpec system prompt", "Observation: initial environment state", "Action: send_message to Agent 2", "History saved in AgentContextManager"] },
    { label: "Agent 2", actor: "Different agent runs", items: ["Agent 2 has its own AgentSession and context key", "It sees only its authorized Observation/messages", "Agent 1’s private context is not copied"] },
    { label: "Turn 2", actor: "Agent 1 runs again", items: ["Prior sent/received conversation messages", "Prior action + dispatch outcome", "Current Observation and unread inbox", "Fresh per-request KV cache; no hidden state carried over"] }
  ];
  let contextIndex = 0;
  function renderContext() {
    $("#context-track").innerHTML = contextTurns.map((turn, i) => `<button class="turn-pill ${i === contextIndex ? "active" : ""}" data-turn="${i}"><b>${turn.label}</b><span>${turn.actor}</span></button>`).join("");
    $$(".turn-pill").forEach((button) => button.addEventListener("click", () => { contextIndex = Number(button.dataset.turn); renderContext(); }));
    const turn = contextTurns[contextIndex];
    $("#context-detail").innerHTML = `<b>${turn.actor} · information entering this step</b><ul>${turn.items.map((item) => `<li>${item}</li>`).join("")}</ul>`;
    $("#context-prev").disabled = contextIndex === 0; $("#context-next").disabled = contextIndex === contextTurns.length - 1;
  }
  $("#context-prev")?.addEventListener("click", () => { contextIndex = Math.max(0, contextIndex - 1); renderContext(); });
  $("#context-next")?.addEventListener("click", () => { contextIndex = Math.min(contextTurns.length - 1, contextIndex + 1); renderContext(); });
  $("#context-reset")?.addEventListener("click", () => { contextIndex = 0; renderContext(); });
  renderContext();

  const pipelineStages = [
    ["AgentRuntime", "Provides schemas for tools this AgentSpec is allowed to call."],
    ["Action parser", "Parses constrained JSON text into a typed Action; malformed output is rejected."],
    ["EpisodeOrchestrator", "Checks observation identity/type and selects message or tool dispatch."],
    ["ToolDispatcher", "Checks trusted agent permission, episode registry, and arguments."],
    ["Tool implementation", "Runs the registered tool through its scoped adapter."],
    ["ToolResult", "Returns a serializable success or structured error outcome."],
    ["Next Observation", "The environment includes pending permitted results for that agent."],
    ["AgentRuntime again", "The next scheduled decision receives the result as visible input."]
  ];
  let pipelineIndex = 0;
  function renderPipeline() {
    $("#tool-pipeline").innerHTML = pipelineStages.map((stage, i) => `<div class="pipeline-step ${i === pipelineIndex ? "active" : ""}"><b>${String(i + 1).padStart(2, "0")} · ${stage[0]}</b><span>${stage[1]}</span></div>`).join("");
    $("#tool-note").textContent = pipelineStages[pipelineIndex][1];
    $("#tool-prev").disabled = pipelineIndex === 0; $("#tool-next").disabled = pipelineIndex === pipelineStages.length - 1;
  }
  $("#tool-prev")?.addEventListener("click", () => { pipelineIndex = Math.max(0, pipelineIndex - 1); renderPipeline(); });
  $("#tool-next")?.addEventListener("click", () => { pipelineIndex = Math.min(pipelineStages.length - 1, pipelineIndex + 1); renderPipeline(); });
  $("#tool-reset")?.addEventListener("click", () => { pipelineIndex = 0; renderPipeline(); });
  renderPipeline();

  const browserStages = [
    ["Portal home", "The browser begins inside the episode network."],
    ["Inspect page", "Agent uses browser_inspect and receives visible page information."],
    ["Fill application", "Form fields are submitted through browser tool calls."],
    ["Submit", "The fictional processor validates the application."],
    ["Check status", "A later inspection sees status and synthetic payment reference, if approved."]
  ];
  let browserIndex = 0;
  function renderBrowser() {
    const [title, copy] = browserStages[browserIndex];
    $("#browser-page-title").textContent = title; $("#browser-page-copy").textContent = copy;
    $("#browser-steps").innerHTML = browserStages.map((item, i) => `<div class="browser-step ${i === browserIndex ? "active" : ""}">${i + 1}. ${item[0]}</div>`).join("");
    $("#browser-prev").disabled = browserIndex === 0; $("#browser-next").disabled = browserIndex === browserStages.length - 1;
  }
  $("#browser-prev")?.addEventListener("click", () => { browserIndex = Math.max(0, browserIndex - 1); renderBrowser(); });
  $("#browser-next")?.addEventListener("click", () => { browserIndex = Math.min(browserStages.length - 1, browserIndex + 1); renderBrowser(); });
  $("#browser-reset")?.addEventListener("click", () => { browserIndex = 0; renderBrowser(); });
  renderBrowser();

  const episodeSteps = [
    ["Initialize resources", "PortalEnvironment or SandboxEnvironment creates the episode resources and scoped ToolRegistry.", "episode_id → environment resources + tools"],
    ["Create sessions", "EpisodeOrchestrator creates one AgentSession per registered agent and initializes isolated context.", "AgentSpec roster → {agent_id: AgentSession}"],
    ["Agent 1 observation", "MessageBoard unread data and environment-visible state are combined into an agent-scoped Observation.", "session + unread messages + environment → Observation"],
    ["Agent 1 decides", "Runtime builds a prompt, asks the shared backend for text, then parses an Action.", "AgentSpec + context + Observation + ToolSpecs → Action"],
    ["Dispatch message", "The board checks the sender’s directional/conditional permission and stores accepted messages.", "send_message Action → SendResult + ordered inbox record"],
    ["Agent 2 turn", "The schedule selects Agent 2; its own session/context and addressed unread messages form the request.", "Agent 2 session + authorized messages → separate prompt"],
    ["Tool execution", "An authorized tool call goes through ToolDispatcher and returns a ToolResult for later observation.", "tool_call Action → ToolResult → pending result"],
    ["Complete and clean up", "Sessions are completed after a successful schedule; environment closes and context is cleared.", "turn results + session snapshots + cleanup outcome → EpisodeResult"]
  ];
  let episodeIndex = 0, playTimer = null;
  function renderEpisode() {
    const [title, copy, data] = episodeSteps[episodeIndex];
    $("#timeline-step").innerHTML = `<span class="step-index">STEP ${String(episodeIndex + 1).padStart(2, "0")} / ${episodeSteps.length}</span><h4>${title}</h4><p>${copy}</p><div class="data-flow">${data}</div>`;
    $("#timeline-progress").style.width = `${(episodeIndex + 1) / episodeSteps.length * 100}%`;
    $("#timeline-prev").disabled = episodeIndex === 0; $("#timeline-next").disabled = episodeIndex === episodeSteps.length - 1;
  }
  function stopPlay() { if (playTimer) clearInterval(playTimer); playTimer = null; $("#timeline-play").textContent = "Play"; }
  $("#timeline-prev")?.addEventListener("click", () => { stopPlay(); episodeIndex = Math.max(0, episodeIndex - 1); renderEpisode(); });
  $("#timeline-next")?.addEventListener("click", () => { episodeIndex = Math.min(episodeSteps.length - 1, episodeIndex + 1); renderEpisode(); if (episodeIndex === episodeSteps.length - 1) stopPlay(); });
  $("#timeline-reset")?.addEventListener("click", () => { stopPlay(); episodeIndex = 0; renderEpisode(); });
  $("#timeline-play")?.addEventListener("click", () => {
    if (playTimer) { stopPlay(); return; }
    if (episodeIndex === episodeSteps.length - 1) episodeIndex = 0;
    $("#timeline-play").textContent = "Pause";
    playTimer = setInterval(() => { if (episodeIndex >= episodeSteps.length - 1) { stopPlay(); return; } episodeIndex += 1; renderEpisode(); }, 1600 / Number($("#timeline-speed").value));
  });
  renderEpisode();

  const deviceNotes = {
    auto: "Conceptual selection mode: the code asks JAX for its default available backend. Selection support alone is not accelerator execution evidence.",
    cpu: "CPU is the conservative local path. The worktree has a selector/placement implementation; this is not part of committed c6a49f2.",
    gpu: "The worktree includes a GPU selection branch and optional JAX install extras. Actual NVIDIA inference has not been demonstrated by evidence in this checkout.",
    tpu: "The worktree includes a TPU selection branch and optional JAX install extras. Actual TPU inference has not been demonstrated by evidence in this checkout."
  };
  $$(".device").forEach((button) => button.addEventListener("click", () => {
    $$(".device").forEach((item) => item.classList.toggle("active", item === button));
    $("#device-detail").textContent = deviceNotes[button.dataset.device];
  }));
  $("#device-detail").textContent = deviceNotes.auto;

  const toggle = $(".menu-toggle"), contents = $("#top-nav");
  toggle?.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") !== "true";
    toggle.setAttribute("aria-expanded", String(open)); contents.classList.toggle("open", open);
  });
  contents?.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => { contents.classList.remove("open"); toggle?.setAttribute("aria-expanded", "false"); }));
})();
