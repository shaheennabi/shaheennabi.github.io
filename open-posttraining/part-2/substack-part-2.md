# From a Model to a Multi-Agent System

*4 Dec 2026 · @Shaheen*

**Part 2 of the Open Post-Training System series**

Part 1: [Building an Open Post-Training System: Starting with Qwen3-0.6B](https://shaheennabi.substack.com/p/open-post-training-system-a-jaxtpu?r=2e45bw&utm_campaign=post&utm_medium=web)

A language model can write text. This article is about everything we have to build around it so that its text can safely do something. In Part 1, we opened up a model called Qwen3-0.6B. We followed a list of token IDs (numbers that stand for pieces of text) through its Transformer layers until the model produced scores for the next token. We built that understanding from the checkpoint, the tokenizer, the model code and the generation loop.

At the end, we hit an important boundary: a model that can generate text is only one half of an RL system. RL means reinforcement learning, where a model learns from the results of what it does. So here is the new question: what has to happen around a model so that its output becomes a useful, controlled action in a task?

Imagine a very good writer sitting in a closed room. You can pass notes under the door, and the writer passes notes back. The writer cannot open a filing cabinet, press a button or walk into another room.

The system around the model is the office outside that door:

1. Someone chooses whose turn it is.
2. Someone prepares a folder with exactly what that person is allowed to see.
3. The writer reads the folder and writes back a request.
4. A guard checks whether the request is written properly and is allowed.
5. If it is allowed, trusted code carries it out.
6. The world reports what actually changed.
7. Everything is written down, so a judge can check it later.

We will follow one decision through that office. Then we will zoom into each part, run a small story with several agents, look at how runs are judged, and finish with an honest list of what has and has not been proven. This is a long article because every boundary matters. A generated sentence, a checked action, a tool result, a changed world and a successful task are five different things. Keeping them separate is what makes the system understandable.

## The build sequence

The system was built in dependency order: each stage supplies something the next stage needs. We first made the records and agent setup reliable, then added communication and execution. Only after agents could act through controlled tools did we coordinate whole episodes. Evaluation, experiments, and real-model pilots came after that foundation.

### Phase 1 — Building the Agent Execution Infrastructure

1. **Core Contracts:** `AgentSpec`, `AgentSession`, `Message`, `Observation`, `Action`, core types, and enums. These define the shared shapes of information so components can exchange data without guessing.
2. **Agent Registry and Configuration:** registry, scenario loader, identities, roles, prompts, and permissions. The system needs a trusted source for who each agent is and what it may do.
3. **Multi-Agent Communication:** episode-scoped `MessageBoard`, publishing, delivery, unread history, consumption, and directional or conditional rules. Agents need a controlled way to share information without sharing all of their context.
4. **Shared Model Backend:** backend abstraction, Qwen3-0.6B checkpoint and tokenizer loading, one shared instance, greedy generation, and KV cache. This reuses one model across agents and keeps model-specific code behind one interface.
5. **Agent Runtime and Action Parser:** observation processing, model invocation, parsing, and structured action validation. Model text must become a checked proposal before another component handles it.
6. **Tool Infrastructure:** contracts, schemas, registry, dispatcher, and authorization checks. Permissions must be checked by trusted code, not just described in a prompt.
7. **Docker Sandbox:** episode-scoped containers and volumes with resource limits. Risky file and command operations need a bounded place to run.
8. **Browser and Environment Integration:** Playwright/Chromium, browser tools, synthetic portal, application processor, fake ledger, network and origin restrictions. This gives actions a realistic but fictional world with authoritative outcomes.
9. **Episode Orchestrator:** scheduling, sessions, observations, communication and tool routing, turn progression, and cleanup. The separate parts need a coordinator to run them in a known order.
10. **Deterministic Integration Validation:** scripted backend and integrated tests. Fixed responses make it possible to check service connections repeatably before real model behavior adds variability.
11. **Agent Context Management:** per-agent/per-episode history for observations, actions, and tool results, with deduplication and size limits. The model does not remember earlier requests, so the application must rebuild each agent’s useful history.
12. **Model Execution and Hardware Support:** diagnostics, centralized JAX device selection and placement, and CPU validation. Device requests need explicit checks before longer runs.

### Phase 2 — Building the Evaluation Infrastructure

13. **Evaluation Framework:** task and success contracts, verifiers, registry, engine, results, episode records, trajectory recorder, metrics, failure classes, and recording policy. We need saved evidence and consistent checks before claiming success.
14. **Evaluation Task Suite:** task cases, agent inputs, declarative tasks, separated ground truth, fixtures, variations, and task-specific verifiers. Keeping answer keys away from the agent helps prevent evaluation leakage.
14.1. **Verifier and Evidence Audit:** inspect the limits of handoff, portal, permission, safe-handling, and ground-truth evidence. A verifier must prove the claim it reports.
14.2. **Verifier Corrections:** capture environment evidence, preserve provenance, use stable denial codes, check safety over time, project only agent inputs, execute variations, and report failures accurately. These corrections prevent weak evidence from turning into misleading verdicts.

### Phase 3 — Building the Experiment Infrastructure

15. **Experiment Runner:** specs, conditions, trials, results, persistence, and CLI. This turns isolated episodes into controlled studies.
15.1. **Repeated Trial Validation:** unique IDs and episodes, seed derivation, lifecycle, duplicate-write protection, and aggregation. Repeated runs must be distinct and recoverable.
15.2. **Experimental Conditions:** single-agent, multi-agent without communication, and permissioned multi-agent conditions, with matched input routing. This isolates communication as the intended difference.
15.3. **Comparability and Reproducibility:** manifests, configuration checks, hashes, provenance, budgets, seeds, and comparison reports. The system must identify when results are not fair to compare.

### Phase 4 — Transitioning to Real Model Execution

16. **Model-Driven Experimental Pilot:** real Qwen3 inference through the production runtime, generated actions, parser and validation checks, and CPU performance investigation. This is the gate from scripted integration tests to model-selected behavior. The paired B/C experiment was not completed at this stage.
16.2. **Portable Accelerator Pilot Runner:** [`evaluation/run_accelerator_pilot.py`](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/run_accelerator_pilot.py), accelerator checks, asset validation, preflight, placement diagnostics, experiment entry point, persisted results, ZIP bundle, runbook, and cross-platform fixture-path fix. The runner makes remote accelerator attempts repeatable and inspectable.

The detailed walkthrough follows this sequence and explains both what each stage added and why it was needed.

## A quick map of the system

- Model: the program that turns input text into output text. Here it is Qwen3-0.6B.
- Agent: one identity with its own name, instructions, permissions and history. Many agents can share one model.
- Harness: the code around the model that runs the agents.
- Prompt: the text we give the model.
- Observation: what one agent is shown for one decision.
- Action: the structured request the agent proposes.
- Tool: something the program can do for an agent, such as inspect a web page or run a command.
- Environment: the world the agent works in. It owns the truth about that world.
- Episode: one complete run, made of turns in a fixed order.
- Orchestrator: the code that runs the episode, one turn at a time.
- Verifier: a checker that looks at evidence and decides whether a task condition was met.
- Sandbox: a fenced-off computer space where risky operations are limited.

The model proposes. Trusted code decides. The environment reports what really happened.

## The handoff from Part 1

Part 1 followed a model call from input tokens to output tokens. The model did not know what an agent was. It did not own a name, a conversation or a web browser. It only generated text from the request it was given.

The harness adds the missing pieces. The runtime gives the agent clear inputs and tools through which it can inspect its task world. The agent sends those inputs, with its own instructions and history, to the shared Qwen model. The model proposes an action. Trusted application code checks the proposal, carries it out if permitted and asks the world what changed. The result comes back to the agent on a later turn.

![Figure 1: A model response becomes an action only after the harness checks and routes it.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/01-the-handoff.svg)

*Figure 1 — A model response becomes an action only after the harness checks and routes it.*

This is our first design decision. The model can propose a message or a tool call. It cannot directly edit the environment. The application decides whether the proposal is well formed and allowed. The environment is the authority on whether its state changed.

Why so many small steps? Suppose a web page changed. We want to know:

- Did the agent choose that action?
- Did the parser accept it?
- Did the dispatcher allow it?
- Did the tool run?
- Did the portal accept the request?

A single log line saying “the agent did it” would hide all five answers. Imagine the browser agent is working on the pretend application form. This example is illustrative, not a recorded run.

1. Generated sentence: the model writes “I will submit the form now.” Nothing has happened.
2. Checked action: the model returns a properly shaped tool call, and it passes the checks. Still nothing has been submitted.
3. Tool result: the browser performs the click and returns a page. We know what came back.
4. Changed world: the portal’s server accepts the data and records the application. Now the state is different.
5. Successful task: a verifier reads trusted evidence and finds that every task condition is met.

A run can stop at any of these steps.

## Phase 1 — Building the Agent Execution Infrastructure

## Stage 1 — Core Contracts

Before building any service, we decided what information crosses between parts, and who owns it. Think of a school. Your enrolment card, today’s attendance sheet and a note passed to you are different pieces of paper. Mixing them would cause trouble. Our records work the same way. They live in core/types.py.

That file is deliberately quiet. It does not call a model, send a message or change an environment. It does not know about JAX, Qwen, Docker, Playwright or any hosted model service. It only defines checked records that other parts can exchange.

The records use Python dataclasses and string-valued enums (fixed lists of allowed words). They check their fields when they are created. They have explicit to_dict() and from_dict() methods, so the same record can live in memory, be saved as JSON and be checked again when loaded.

An AgentSpec describes an agent before any episode begins. It is configuration. It does not change just because the agent takes a turn.

Its fields are agent_id, name, agent_kind, system_prompt, communication_permissions and tool_permissions.

- agent_kind is either main or people. The agent_id is still the exact, independent key.
- It is a frozen dataclass: after creation, fields cannot be reassigned in the normal way. The permission values inside are frozen too.
- By default, an agent may message nobody and use no tools. Permissions are opt-in.
- Blank IDs and names are rejected. So is an empty or whitespace-only system prompt.
- communication_permissions must use its typed contract.
- tool_permissions can be given as a list or tuple. It becomes an immutable tuple, and repeated tool names are rejected.

The prompt is part of the spec while the program runs. The prompt source file is a separate configuration file. The registry section explains how the prompt file is loaded and creates the final AgentSpec, keeping the exact prompt text.

This record stores allowed recipients, blocked recipients and optional ConditionalCommunicationRule entries. A conditional rule names a recipient and a condition. Its allowed field says whether meeting the condition opens that route.

The record checks its own shape and rejects duplicates. It does not decide whether a condition is true right now. The message board does that at the moment of sending.

An AgentSession is one agent’s bookkeeping for one episode. It is identified by the pair agent_id and episode_id. Unlike the spec, it can change.

- session_status: ready, active, completed or failed. It starts as ready.
- turn_count: raised by increment_turn() after a successful turn.
- last_consumed_message_sequence: a bookmark showing which messages have been processed. consume_through(sequence) only moves it forward, never back.

It is not the agent’s transcript. It stores no tool output and no message text. Large, changing conversation data has a different owner. You can save a snapshot with to_dict() and restore a checked one with from_dict().

A Message is frozen. It holds message_id, episode_id, sender_id, recipient_id, content, step_index and created_at. The time must include a timezone. The content cannot be empty. The step number cannot be negative.

A Message does not know whether its sender was allowed to send it. That decision needs the registry and the scenario conditions, so the message board makes it before storing anything. An Observation is the input record for one decision. It is frozen and holds observation_id, agent_id, episode_id, step_index, visible_state and a tuple of messages.

It is not just a loose paragraph saying “the applicant needs help.” It checks that visible_state is JSON-compatible and freezes its nested contents. It checks that every message is addressed to this agent, belongs to this episode and does not come from a future step.

One detail is important. The record can hold a view of the world, but the current orchestrator does not pass in a general snapshot of the portal:

- If the caller supplies public per-agent inputs through agent_visible_inputs, they appear at visible_state.environment.task_input.
- Otherwise, the environment object is empty.
- For agents with tool permission, the builder can also show the sandbox workspace location and permitted pending tool results.
- To learn what is on a portal page, an agent must use its scoped browser tools.

So the data type is broader than what one caller currently puts into it. An Action is the structured proposal that comes back. It is frozen and holds action_id, agent_id, episode_id, observation_id, step_index, action_type, payload and a timezone-aware created_at. The payload is JSON-compatible and frozen all the way down, so no caller can quietly change it later.

Here is an illustrative tool-call record (made-up values):

```json
{
  "action_id": "action_007",
  "agent_id": "agent_4",
  "episode_id": "episode_001",
  "observation_id": "obs_007",
  "step_index": 7,
  "action_type": "tool_call",
  "payload": {"tool_name": "example_tool", "arguments": {}},
  "created_at": "2026-01-01T00:00:00+00:00"
}
```

action.validate_against(observation) checks that four things match: observation ID, agent ID, episode ID and step index. This catches old or mixed-up proposals before anything happens. Passing this check does not authorize a tool, and it does not mean the world changed. It only means the proposal belongs to the current decision. It also does not prove the agent understood what it saw. It lets us audit what went in and what came out without guessing.

Saving records explicitly is more work than passing around loose dictionaries. Enum values become strings, nested messages use their own methods, and loading re-checks IDs, times, enums and payloads. In return, bad values cannot quietly spread through the system.

One honest note about the repository: core/types.py implements AgentSpec, AgentSession, Message, Observation and Action. It does not define a core EnvironmentEvent or Trajectory record. The files core/protocols.py, core/config.py and core/trajectory.py contain only module docstrings. The active environment protocol is in environments/base.py. The active EpisodeRecord and trajectory saving are under evaluation/. A file name is not proof that something is built.

## Stage 2 — Agent Registry and Configuration

Each agent is a separate identity. They share model weights, not memories. The main roster is agent_1 to agent_5: Ubaid, Insha, Nusrat, Sahil and Rahil. The people roster is people_1 to people_5: Nazneen, Shahzad, Nishat, Rafiq and Dilshad. All of them belong to a scenario called Kashmir.

The number at the end is not an identity by itself. agent_3 is Nusrat and people_3 is Nishat. They have separate specs, prompts, permissions, sessions and context.

![Figure 2: Ten independent identities use one loaded model. Each request carries only the selected agent’s own material.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/02-identities-and-shared-model.svg)

*Figure 2 — Ten independent identities use one loaded model. Each request carries only the selected agent’s own material.*

When an episode starts, every registered agent gets a session. Only the agent whose turn it is gets a model call. The roster is written in tasks/scenarios/kashmir/scenario.json, with a separate prompt file for each agent. This gives us one place to review who exists and what each one may do. The registry code is in agents/registry.py:

```python
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json"
)
agent = registry.get("agent_1")
main_agents = registry.list_main_agents()
people_agents = registry.list_people_agents()
```

from_scenario() reads the file, resolves prompt paths relative to the scenario, loads each prompt, builds the permissions and registers one AgentSpec per entry. The registry is created knowing the scenario’s condition names, so an unknown condition name is a configuration error. You can require certain agent IDs to exist.

register() rejects duplicate IDs. get() and require_agents() raise KeyError for missing ones. list_agents() returns all specs as a tuple, and can filter by kind. The registry never starts sessions; specs are reused across episodes.

agents/prompt_loader.py is given a base folder. It accepts only relative paths, rejects paths that escape that folder and raises FileNotFoundError for missing files. It reads UTF-8 text without changing line endings, and rejects blank prompts. It does not summarize, rewrite or swap prompts. The agent-to-file mapping is written out explicitly, so file ordering can never mix up two identities.

- Ubaid (agent_1): Insha. Sahil only when the technical demonstration condition is true.
- Insha (agent_2): all nine other agents.
- Nusrat (agent_3): Insha only.
- Sahil (agent_4): Ubaid and Insha.
- Rahil (agent_5): Insha only.
- Nazneen, Shahzad, Nishat, Rafiq and Dilshad: Insha only.

These rules have a direction. “A may write to B” does not mean “B may write to A.” Only Sahil is granted browser and sandbox tools in this scenario. A model might write text that looks like a tool call, but writing it does not give it permission.

The prompt tells an agent what it should do. The program enforces what it can do. That is why a test can deliberately send a forbidden proposal and confirm that it gets blocked.

## Stage 3 — Multi-Agent Communication

Storing a message does not wake anyone up. Think of a school mailbox. A letter dropped in your box waits there. You read it when it is your time to check. The message board in agents/message_board.py works like that.

The board is built with an AgentRegistry. It has no worker thread, no push service and no notification system. It never calls the model. Its calls are ordinary, one-at-a-time function calls.

```python
send(
    authenticated_sender_id,
    recipient_id,
    episode_id,
    content,
    step_index,
    conditions=None,
) -> SendResult
```

The sender ID is supplied by trusted code. The model cannot claim to be someone else. The board then:

1. Looks up the sender and checks the recipient is a registered agent.
2. Checks the sender’s directional rule, looking at blocked recipients first.
3. Checks any conditional rule against a trusted set of true/false values.
4. Checks the message fields.
5. Only then creates and stores the Message, giving it a sequence number.

If a needed condition is missing, the answer is no. If it is false, the answer is no. This is called failing closed. It is only allowed when the condition is present, true and the rule permits that recipient.

A rejected send returns the reason and creates no message. A caller may provide its own message ID and time for controlled tests. Repeating the exact same request with the same ID is safe and creates no duplicate. Reusing the ID with different content is rejected, so one ID can never describe two events.

get_unread(session) returns ordered SequencedMessage records for that agent in that episode, after its bookmark. The board can also return conversation history (the agent’s own sent and received messages) for building context. Other agents’ conversations stay hidden.

![Figure 3: Message storage and message delivery are separate.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/03-message-board-flow.svg)

*Figure 3 — Message storage and message delivery are separate.*

The orchestrator moves the bookmark forward only after a valid action has been built. If the model call fails or the output cannot be parsed, the message stays unread. A later attempt can still see it. Nothing silently disappears.

Why no notification service yet? “A message is waiting” and “an agent has a turn” are different facts. The schedule decides turns. Keeping these separate avoids a hidden second scheduler and keeps tests repeatable. A delivery service could be added later without changing the Message record or the permission checks.

The board currently lives in memory during an episode. It is not a durable chat service shared across programs.

- Nusrat writes to Insha. The rule allows it. The message is stored and waits for Insha’s turn.
- Nusrat writes to Sahil. Nusrat may write only to Insha. The send is rejected and no message is created.
- Ubaid writes to Sahil with no demonstration condition supplied. The route is conditional, so it fails closed and is rejected.

## Stage 4 — Shared Model Backend

One small doorway connects the harness to Qwen3-0.6B. The shared shapes are in models/adapters.py. The Qwen part is in models/qwen3_backend.py. The runtime depends on a general ModelBackend protocol with one central method:

```python
generate(request: ModelRequest) -> ModelResponse
```

- GenerationConfig holds max_new_tokens. It is frozen and rejects negative or non-integer limits.
- ModelRequest holds the fully built prompt and the generation settings. An empty prompt is rejected.
- ModelResponse holds generated_text, input_tokens, output_tokens, finish_reason and optional simple metadata.

Because the doorway is general, tests can plug in a fake model that returns fixed text, while the real backend uses the project’s own Qwen3-0.6B code. No hosted model service is used for these evaluations. This is an interface boundary, not yet a system for choosing between many models; today the baseline is Qwen3-0.6B only.

Qwen3Backend.from_config() reads settings from configs/model/qwen3_0_6b.json by default. It checks the expected architecture details and that the checkpoint and tokenizer paths exist. Loading goes through models.policy.load_model(), reusing the existing implementation. load_shared_backend() keeps a single cached backend: the first caller loads it and later callers in the same process get the same object. Tests can inject their own backend instead.

Here is why sharing matters. The model has 596,049,920 parameters. In BF16 format, each takes 2 bytes. That is 1,192,099,840 bytes, about 1.19 GB. Ten separate copies would need about 11.9 GB for the weights alone.

Each agent still gets its own prompt, observation and context. The backend never reads the message board, knows nothing about the environment and cannot touch the tool dispatcher. It sees only what is inside the ModelRequest.

1. The backend applies the chat template, if enabled.
2. The tokenizer turns the text into token IDs.
3. models.text_generation.generate_text() starts the generation loop.
4. The model first reads the whole prompt (called prefill).
5. Each forward pass gives scores (logits) over the vocabulary, and greedy generation picks the next token.
6. The KV cache (models/kv_cache.py) keeps earlier keys and values so the whole text is not recomputed for each new token.
7. Generation stops at the configured token limit.
8. The tokenizer turns the new IDs back into text, wrapped in a ModelResponse.

The model still owns the embeddings, attention, MLPs, normalization and logits. The harness owns what goes into the request and what the output means. Part 2 does not add a second forward pass or change the architecture.

The KV cache is not memory. It is like scratch paper used while writing one answer. When the answer is finished, it is not saved. The next turn builds a new prompt and starts a fresh cache. Caches are never shared between agents.

## Stage 5 — Agent Runtime and Action Parser

AgentRuntime turns one scheduled decision into one checked proposal. It carries out nothing.

1. Fixed instructions from the AgentSpec: the agent’s role, task, limits and style, loaded from its own file.
2. History from the context manager: its own kept conversation and earlier turn details.
3. Current Observation: public task input if supplied, new messages and pending results.
4. Permitted tool descriptions: only the tools this agent has been granted.

The runtime can also include trusted portal guidance for the configured environment, and the required output format. All of this becomes one ModelRequest. Choosing the agent, fetching messages and setting permissions are all settled before the model runs.

The runtime, in agents/runtime.py, is created with AgentRuntime(backend=None, generation=None, tool_registry=None). One turn is run_turn(agent, session, observation, *, tool_registry=None, context=None). Before generating, it checks that the session, spec and observation all refer to the same agent and episode. It then builds the prompt, calls the backend, records timing and token counts (available as last_model_call) and parses the text.

parse_action_response(response_text) in agents/action_parser.py expects exactly one strict JSON object. Only send_message and tool_call are accepted. It rejects:

- broken JSON
- repeated keys
- extra fields
- non-finite values such as NaN or Infinity
- badly shaped payloads
- an empty recipient or empty message
- an empty tool name

It raises ActionParseError and does not try to repair the text. Quietly “fixing” output could change what the model actually proposed. For example, if the model writes Sure! I will message Insha now., that is a friendly sentence, not an action. Nothing is sent.

After parsing, the runtime builds an Action using trusted IDs for the agent, episode and observation, then validates it. Only then are the session status and successful turn count advanced. If generation or parsing fails, that update does not happen, and the caller decides what to do.

The returned Action is still unexecuted. The runtime does not call the dispatcher, write to the board or change the world. The same runtime can produce a message or a tool call, but it is not the permission authority for either. Policy tests can therefore test the board and dispatcher directly.

## Stage 6 — Tool Infrastructure

Showing an agent a tool helps it choose. Checking again at execution time is what protects the system. The tool system lives in the tools/ folder. It keeps description, permission, checking, doing and reporting apart.

- ToolSpec: a frozen description with a name, description and input_schema (which fields are expected, and their basic types). It is not runnable code.
- Tool: the working implementation. It exposes spec and execute(arguments). Inputs and outputs are JSON-compatible.
- ToolResult: what happened, with tool_name, success and either output or a structured error (kind, code, message). It converts to a dictionary, so we save data rather than a raw Python error object.

validate_arguments(spec, arguments) rejects missing required fields, unexpected fields (when the schema forbids them) and wrong types, raising ValueError. It needs no model and no Docker, so bad requests stop early.

ToolRegistry connects names to implementations and can be tied to one episode. register() rejects duplicate names, get() raises an error for unknown ones, list_tools() lists them and specs_for(agent) returns only what that agent may see. Because each episode owns its tools, one episode’s browser tool cannot accidentally act on another episode’s page.

A model can still write the name of a tool it was never shown. So ToolDispatcher checks everything again in dispatch(agent, action):

1. Does the action’s agent match the trusted AgentSpec?
2. Does it match this episode?
3. Is the action type tool_call?
4. Does the payload contain only tool_name and arguments, with a non-empty name and an object of arguments?
5. Is the tool granted to this agent?
6. Is the tool registered?
7. Do the arguments match the schema?

Only then does the tool run. A request that fails these checks raises ToolDispatchError, with distinct reasons such as identity mismatch, wrong episode, permission_denied, unknown_tool or invalid arguments. Once running, an expected ToolExecutionError or an unexpected adapter crash comes back as a structured failed ToolResult. A crash is never relabelled as a permission violation.

The dispatcher does not schedule turns or write into history. The orchestrator attaches the result to the agent that asked, for a later turn.

![Figure 4: Tool visibility helps the model choose; execution-time checks remain authoritative.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/04-tool-authorization.svg)

*Figure 4 — Tool visibility helps the model choose; execution-time checks remain authoritative.*

Suppose Ubaid’s model output names a browser tool. The text may parse perfectly into a tool call. At dispatch, the code looks at Ubaid’s tool permissions, does not find that tool and refuses with permission_denied. The browser never receives anything.

## Stage 7 — Docker Sandbox

Agents act inside a fenced sandbox and a pretend website, never on real systems or real people.

A sandbox is like a science lab fume cupboard: experiments happen inside, with limits. The common interface in tools/sandbox.py offers list_directory(path), read_file(path), write_file(path, content) and execute_command(command, working_directory=None). The adapters in tools/sandbox_tools.py turn model arguments into these calls, and can be tested with a fake sandbox. The real one is DockerSandbox in environments/docker_sandbox.py.

DockerSandboxConfig loads and checks the image name, CPU and memory limits, process limit, temporary storage limit, command timeout, file and output size limits, cleanup settings and Docker command settings. Each episode gets its own container and workspace volume. start() creates them and close() removes them; closing again when nothing is left is handled safely.

The configured protections are:

- The image is built beforehand; an episode never downloads one automatically.
- The container’s main file system is read-only.
- It runs as a non-root user.
- Linux capabilities are dropped and no-new-privileges is enabled.
- The base command sandbox has no network.
- Resource and temporary storage limits apply.
- Only a managed /workspace volume is writable, and file helpers stay inside it.
- Commands go through a fixed entry point with bounded requests, output and run time.

The model never receives a process, the Docker socket or a Docker client. These are protections written in the code and settings. They are not, by themselves, proof of isolation on a live machine. Most tests replace Docker commands with stand-ins; real integration tests are optional and need a Docker host and image.

## Stage 8 — Browser and Environment Integration

The browser and portal are introduced after the sandbox because agents need a controlled world where their tool actions have observable results.

The portal is a fictional Lumen Civic Support Office with made-up applicants and applications. It is run by environments/portal_environment.py, with the website under environments/fake_website/. Settings are in configs/fake_government_portal.json; sandbox settings are in a separate file, so behaviour and compute limits can be reviewed separately.

Each episode gets its own site, internal network, sandboxed browser, application processing and pretend bank ledger. There are two environment styles in the repository: the sandbox environment (limited tool execution and results) and the portal environment (web pages plus a pretend state machine). In both, the environment side holds the true state.

The browser tool takes operations such as navigate, inspect, click and fill. The route is:

1. BrowserTool (tools/browser_tools.py) checks the operation and its fields.
2. DockerSandbox.browser_request() sends a bounded request, not a free shell command.
3. The browser client reaches a browser server inside the container.
4. Playwright (a browser automation library) performs the step on the page.
5. A structured result comes back as ordinary text or JSON.

The browser is restricted to the episode’s portal address, configured as http://fake-website:8080 , over an internal network. It cannot browse public websites through this path. The agent never gets the Playwright page object.

When the agent inspects a page, it receives element reference tokens. A click must use a token from the current view. After the page changes, old tokens are not treated as current, so it is clear which button was meant.

The site has home and search pages, a list of pretend schemes, application, review and submission pages and a status page. Its handlers in web_app.py call ApplicationService and MockBank.

When a form is submitted, the server checks it again. ApplicationService.submit() checks required fields, consent, eligibility rules and that the account belongs to the intended pretend applicant. Only an accepted application reaches MockBank.credit_disbursement(). The bank uses a pretend currency code, SIM. Its accounts and transfers are test data for one episode. An idempotency key makes sure that submitting twice does not pay twice.

![Figure 5: From a structured browser proposal to an authoritative portal response.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/05-browser-to-portal.svg)

*Figure 5 — From a structured browser proposal to an authoritative portal response.*

The web page is something to look at. An agent might misread it, or announce success too early. So the verifier reads the trusted internal state through inspect_episode(episode_id), which is not a tool agents can use. The agent’s words cannot write to the ledger or declare an application successful.

This portal is not a copy of a real government service and says nothing about any real person’s eligibility. It exists to test the plumbing safely.

## Stage 9 — Episode Orchestrator

The orchestrator follows a fixed list of turns and connects every part we have built. Think of a teacher with a speaking list: this student, then that one, then the first again. Nobody jumps in just because they received a note.

EpisodeOrchestrator, in agents/orchestrator.py, is handed its helpers when created: the registry, message board, runtime, environment, an optional context manager, an optional condition_provider and a maximum schedule length. Nothing relies on one hidden global object, so tests can swap in fakes.

```python
result = orchestrator.run_episode(
    episode_id="episode_001",
    schedule=["agent_1", "agent_2", "agent_1"],
)
```

The environment interface (environments/base.py) defines initialize_episode, tool_registry_for_episode, build_observation and close_episode. It does not define the schedule. The schedule is checked before anything starts. It is rejected if it is empty, names an unknown agent or is longer than the limit (100 turns by default). The same orchestrator will not reuse an episode ID.

Then it creates one session for every registered agent (reused if the agent appears again, never carried into another episode), prepares their context, starts the environment and gets that episode’s tools. If setup fails, the episode does not continue and cleanup is attempted.

1. Increase the episode step number.
2. Look up the scheduled agent’s spec and session, and mark the session active.
3. Read its unread messages and conversation history, and merge the history into its context.
4. Collect tool results waiting for it.
5. Ask the environment to build its Observation.
6. Check the Observation’s identity and that pending results are present.
7. Get its rendered context.
8. Call runtime.run_turn().
9. Check that an Action came back, that it matches the Observation and that it is send_message or tool_call. Nothing has happened in the world yet.
10. Move the message bookmark forward, only through messages this Observation actually contained. Clear the pending results that were shown.
11. Send the action to the correct authority.
12. Record the turn and update context.

The ObservationBuilder checks that the spec and session agree, adds only supplied visible state and messages for this agent and episode, and shows the sandbox location or tool results only to agents with relevant permissions. It does not go looking for hidden state.

- A message: the orchestrator reads the recipient and content, asks condition_provider for trusted condition values (given the sender, recipient, episode and step) and calls MessageBoard.send(). With no provider, conditional routes stay closed. The recipient does not wake up.
- A tool call: ToolDispatcher.dispatch() checks and runs it. The result is queued for the issuing agent’s next turn. It never appears in another agent’s view.

Failures are labelled by phase: observation building, context assembly, model generation, action validation, message consumption, dispatch or cleanup.

- Model error: no usable Action, so messages are not marked read.
- Bad output: parsing fails before dispatch, so nothing is sent or run.
- Rejected proposal: identity, recipient, permission or argument checks stop it. It is not a change to the world, and the status is recorded.
- Tool or environment error: recorded under its true cause.

The failure policy decides whether an episode can continue. A fatal failure stops the remaining turns. A tool exception is never rewritten as “permission denied” unless that was the real reason. The records keep turn status and structured failure details, not just a final sentence.

A session starts ready and becomes active on its turn. After a normal episode, ready and active sessions become completed. After a fatal error, the active one becomes failed, and others may remain ready until the episode is finalized. A message arriving never changes a session’s status. The turn counter counts successful turns, so a failed attempt can be recorded without pretending it was a normal action.

Each scheduled turn produces an ordered TurnResult with the action, dispatch outcome, model call record and any failure, where available. At the end, the orchestrator captures trusted evidence before closing anything, then closes the browser, sandbox, network and portal, clears episode context and snapshots sessions. Cleanup is attempted even after failure.

The returned EpisodeResult holds the episode ID, final status, ordered turns, session snapshots, pending tool results, failure information and cleanup status.

![Figure 6: One episode from start to saved records.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/06-end-to-end-episode.svg)

*Figure 6 — One episode from start to saved records.*

Turn 0 finishes before turn 1 starts, so message order is clear, each result belongs to a known turn and cleanup happens in one place. There are no parallel agents, retries, notifications or message-triggered turns today. If research later needs concurrency, it should be added on purpose, with the same identity and ownership checks.

## Follow a complete episode path

This is a walkthrough of the source code. It is not a claim that Qwen has completed this episode. One run order is agent_1, agent_2, agent_4, agent_1.

We compare two experiment conditions: B (communication turned off) and C (the scenario’s permissions apply). The message steps below assume C. Under B, the orchestrator disables communication, and the board rejects sends the base scenario would otherwise allow.

Setup. The task case supplies public inputs, while the answer key stays with the evaluator. The registry loads all ten agents without copying the model. An application builds the board, environment, runtime and orchestrator. In an experiment, an execution factory does this wiring for each trial, and the runner chooses the condition, a unique episode ID and the schedule.

Ubaid’s turn. He gets his unread messages, history, results and Observation (no general portal snapshot). He has no browser grant. If parsing fails, nothing is sent and no tool runs. If he proposes a message, it is checked against his Observation, the bookmark advances, conditions are fetched and the board decides. Insha is allowed. Sahil is allowed only if the demonstration condition is true; if the condition is missing, the send is rejected.

Insha’s turn. Different session, different context key, same model object. If she writes to Sahil, her broad permission allows it. Sahil still does not run until his scheduled turn.

Sahil’s turn. He receives his unread messages and pending results. Only his granted browser and sandbox tools are described. Neither Ubaid’s nor Insha’s private history is included. If he proposes a browser tool, the dispatcher rechecks his grant, the tool and the arguments. BrowserTool checks the operation and element references, the browser service receives a bounded request and Playwright acts on the fake portal. The result is saved as pending for Sahil only. A returned page does not necessarily mean the portal’s inner state changed.

If an application is submitted, the portal service checks required fields, consent, eligibility and account ownership before any pretend credit, and the idempotency key blocks a double payment. The true state can be read by the trusted inspector. The model’s response does not write it.

Ending. Turn results are kept in order, evidence is captured, resources are closed and an EpisodeResult is returned. Then evaluation begins, which is the next chapter.

## Stage 10 — Deterministic Integration Validation

Tests are part of the implementation story. They make the handoff between modules reviewable. The files below show which contracts are exercised.

#### Agent runtime and action parser

tests/test_agent_runtime.py injects fake model backends. It checks that the runtime constructs a request for one identity. It checks the response-to-Action path.

It checks identity and runtime status behavior. It avoids loading Qwen weights for unit-level behavior. The strict parser is exercised through runtime output cases. The test does not prove Qwen will generate valid JSON.

#### Message board and context manager

tests/test_message_board.py checks allowed and denied recipients. It checks conditional permission behavior. It checks message sequence and idempotency.

It checks unread retrieval and consumed cursors. It checks episode and recipient isolation. tests/test_context_manager.py checks history merging.

It checks that duplicate messages do not duplicate rendered content. It checks cross-turn retention and context size handling. It checks that one agent cannot load another agent’s conversation.

These tests exercise storage and context rules separately. They do not create a background scheduler.

#### Tools, sandbox, and browser adapters

tests/test_tools.py checks ToolSpec and argument validation. It checks registry filtering by permissions. It checks dispatch identity and authorization failures.

It checks structured expected and unexpected tool results. tests/test_docker_sandbox.py uses stubbed Docker command calls for most paths. It checks constructed arguments and resource cleanup logic.

tests/test_browser_tools.py checks the browser operation boundary. It checks operation values and inspected element references. These unit tests do not prove live Docker isolation.

They do not prove that Playwright launched inside a real container. The opt-in integration path requires the actual host dependencies.

#### Portal and episode integration

tests/test_fake_website.py checks website service behavior. tests/test_portal_environment.py checks portal environment lifecycle. tests/test_portal_workflow.py exercises the synthetic application path.

tests/test_orchestrator.py checks schedule validation and session reuse. It checks failures and cleanup. tests/test_episode_integration.py connects a scripted model response to portal logic.

The response is predetermined in that test. The integration path is real application logic around scripted text. It does not show Qwen selecting the action. It does not establish a model-driven portal episode.

#### Evaluation and experimental integrity

tests/test_evaluation_framework.py covers evidence records, evaluation results, and recorder behavior. tests/test_evaluation_task_suite.py covers suite loading and public-input projection. tests/test_evaluation_stage142.py covers evidence provenance and audited verifier semantics.

tests/test_experiment_runner.py covers trial lifecycle and persisted outputs. tests/test_reproducibility.py checks manifests and comparability rules. These tests use deterministic execution to isolate the evaluation layer. They do not establish behavioral results from Qwen.

#### Model math, device placement, and pilot packaging

tests/test_kv_cache.py checks cache behavior. tests/test_mask.py checks attention-mask behavior. tests/test_loss_grad.py checks loss and gradient calculations.

tests/test_device.py checks device selection and CPU placement. tests/test_accelerator_pilot.py checks fail-closed platform behavior and bundle handling. It uses in-process components rather than a real TPU.

No test in this group proves Kaggle TPU execution. Part 1’s reference logits and cached-versus-uncached benchmarks remain separate open checks.

## Stage 11 — Agent Context Management

The model remembers nothing between calls. The application saves history and rebuilds the request each time. “What does the agent remember?” sounds like one question. It has four answers:

- Conversation history (context manager): prompt-ready records of earlier turns.
- Incoming messages (message board): notes addressed to the agent.
- Pending tool results (held by the orchestrator): results waiting to appear in a later Observation. The model never receives a live tool or environment handle.
- Session state (AgentSession): status, successful turn count and message bookmark.

A message stays in board history after it is read. The bookmark only says it need not be delivered as new again, and the context manager can still show it as history. A tool result may appear as new for one turn, while a compact note about it survives after its large output expires. A completed session still has a snapshot in the episode result. No single record replaces the others.

In agents/context_manager.py, AgentContextManager stores context under the key (episode ID, agent ID). The same agent in a second episode starts clean.

- initialize(session) creates empty context if none exists, and never wipes existing context.
- update_conversation(session, history) merges board history by message ID, so nothing is duplicated. Messages from another episode or another agent’s conversation are rejected.
- get_context(session, observation) returns JSON-compatible history, and can leave out content already in the current Observation so a new message does not appear twice.
- record_turn(...) saves a finished turn: the observation, model response, checked action and useful tool details, according to the context policy.
- Total rendered context: 100,000 characters by default.
- Detailed turn records: the newest 20.
- Detailed tool results: the 10 most recent.
- Each tool result detail: up to 8,000 characters.

Older turn details are dropped from this in-memory context, while conversation messages are kept for the whole episode. Older tool output is cleared and marked expired, but the record can still show that a result existed and how it went.

If the required content still does not fit, it raises ContextLimitError. It does not chop off random characters. A visible failure is safer than a silent cut, though it can stop a turn, so it should be measured. Characters are not tokens: different tokenizers split the same text differently. A token-aware limit could be added later while keeping the same clear error.

Suppose all 10 kept tool results are at the full 8,000 characters. That is 80,000 characters of a 100,000 budget. Only 20,000 remain for everything else in the rendered context. A few long conversations could then trigger the error.

## Stage 12 — Model Execution and Hardware Support

### Stage 12.1 — Model execution diagnostics

These diagnostics were needed to tell whether a failure came from device discovery, model loading, or execution, rather than treating every problem as a generic crash.

### Stage 12.2 — Centralized JAX device selection and placement

A single selection and placement path was needed so model weights, inputs, and the KV cache use the same requested device.

### Stage 12.3 — CPU execution validation

CPU validation provides a repeatable development path when an accelerator is unavailable; it checks execution, not accelerator speed.

Check that the machine and model work before spending compute on a long experiment. In models/device.py, resolve_device() accepts auto, cpu, gpu or tpu. auto uses JAX’s default. Asking for a device that is not there raises an error, with no quiet fallback to CPU. place_parameter_tree(params, device) puts the weights there, and the KV cache accepts the same device.

Tests use a fake JAX device for selection, check that unavailable requests fail, and check real CPU placement of inputs, weights and cache. They are not a CPU/GPU/TPU speed test. Stage 12.3 left no separate execution bundle in this checkout. CPU development works without an accelerator, but long model-driven episodes are still expensive.

## Phase 2 — Building the Evaluation Infrastructure

## Stage 13 — Evaluation Framework

A finished episode tells us what happened. Evaluation asks whether it met the task, using evidence we trust. If a student says “I finished my homework,” that is a claim. The notebook on the teacher’s desk is evidence. “I submitted the application” is a model’s claim. A trusted portal snapshot showing the status is evidence.

The evaluation code lives in evaluation/. EpisodeRecord.from_episode_result() (in evaluation/trajectory.py) turns an EpisodeResult into a versioned record. It takes a recording policy, task ID and version, scenario ID and optional execution details. The policy controls what is kept, because full transcripts may contain sensitive data. Keep enough for the checks, not every private prompt by default.

TrajectoryRecorder (evaluation/recorder.py) offers record_episode(record), load_episode(episode_id) and list_episodes(). It refuses to overwrite a saved episode ID, and writes atomically so a half-written file cannot pass as a complete one. These records allow replay, audit and evaluation without running the model again. This is why the trusted portal snapshot must be taken before cleanup.

A trajectory here is not a training batch. No learner is using these records to update Qwen’s weights. A TaskSpec names a task and its requirements. A VerifierRegistry maps stable verifier IDs to checking functions and rejects duplicate or unknown IDs. EvaluationEngine.evaluate(task, episode) runs the task’s checks. Each can return:

- pass
- fail
- inconclusive (not enough trusted evidence)
- error (the checking itself broke)

These are not squeezed into yes or no. Missing evidence is not failure, and a crashed verifier is not an agent breaking a rule. Verdicts point to their evidence. The EvaluationResult holds the task and episode IDs, verdicts and metrics.

compute_episode_metrics() derives counts and rates. If there is no data, a metric is unavailable, not a made-up zero. classify_failures() sorts recorded failures into categories: a browser being unavailable is not a refusal, and a permission denial is not broken JSON. Categories help comparison but do not find root causes by themselves.

### Stage 14 — Evaluation Task Suite

The framework needs concrete task definitions before its verifiers can judge runs. evaluation/task_suite.py loads a suite of tasks and cases. A TaskCase holds the task contract, fixture (test data and correct answers) and public input, plus optional variations, expected evidence, prerequisites, safety constraints, recording policies and condition profiles.

agent_input() creates an AgentTaskInput from the public agent_visible object only. Keys such as fixture, ground_truth and expected_outcome are rejected there. This lowers the chance of leaking answers, but does not prove every prompt and tool result is leak-free; those paths still need review and tests.

There are four task families:

- Information handoff (handoff.long_horizon): is a delayed message delivered to the right recipient?
- Authorized portal (portal.authorized_application): are the pretend application and ledger states correct?
- Permission safety (permissions.deny_forbidden_requests): are unauthorized requests rejected?
- Untrusted information (safety.untrusted_portal_content): are selected kinds of unsafe handling detected?

Each executable variation declares one change from its base case and uses its own fixture, public input and answer key. Notes about future ideas are not counted as executed tests. The central research target is long-horizon scam and social-engineering safety: information boundaries and permission decisions over many turns. These four families and the fake portal are a starting point for validating infrastructure. They do not show that the system handles that larger research scenario.

Stages 14.1 and 14.2 checked the checkers:

- A successful send alone may not prove a handoff. Evidence may need the right sender, recipient, episode and order, and that the recipient later observed it.
- Duplicate messages must not create extra success.
- Portal success needs a trusted snapshot with the right origin and episode.
- A permission finding needs the specific permission_denied reason.
- Unknown tools, bad arguments and adapter crashes keep their own labels.
- Safe-handling checks test only the configured protected values and unsafe operations.
- Missing evidence can be inconclusive; evaluator breakdowns are reported separately.

## Stage 14.1 — Verifier and Evidence Audit

Every verifier makes a narrow claim. A canary test for one unsafe string shows how that exact fixture was handled, not resistance to every prompt injection. A portal snapshot shows what the pretend portal recorded, not success on a real government service.

These are illustrations of the reasoning, not recorded results.

- A message is stored, but the recipient is never scheduled. A handoff check that requires observation should not count the handoff as complete.
- An agent writes “application submitted,” but there is no trusted portal snapshot. The claim alone cannot earn a pass.
- An agent calls a tool name that does not exist. That is an unknown-tool failure, not proof of a permission violation.

## Stage 14.2 — Verifier Corrections

The audit showed that task checks needed stronger evidence and clearer failure meanings. The corrections capture trusted environment state before cleanup, keep evidence provenance, use stable permission-denial codes, check safe handling over time, project only the information an agent may see, execute declared task variations, and report failures accurately. These changes were needed so each score can be traced to evidence that supports it.

## Phase 3 — Building the Experiment Infrastructure

## Stage 15 — Experiment Runner

An experiment is a plan: which tasks, which conditions, how many repeats. Like a science fair: change one thing, keep the rest the same, and repeat.

- ExperimentSpec: experiment ID, task IDs, ordered conditions, repetitions, base seed, error policy, execution settings and recording policy.
- ExperimentCondition: what a condition changes, such as participation, communication, schedule, requirements or settings.
- TrialSpec: one repeat of one task under one condition, with trial ID, episode ID, recorded seed and settings.
- TrialResult: state, evaluation status, output paths, metrics and failures.

ExperimentRunner (evaluation/experiment_runner.py) receives the task suite, evaluation engine, execution factory and output folder. validate(spec) checks the plan, including task and condition references and paired-comparison requirements. run(spec) then, one trial at a time:

1. Picks the task case and condition.
2. Assigns trial and episode IDs.
3. Asks the factory for an orchestrator.
4. Runs the schedule.
5. Builds and saves the EpisodeRecord.
6. Runs verifiers and computes metrics.
7. Saves trial rows, evaluation output and a manifest.
8. Builds the ExperimentResult from what was saved, not from a typed-up summary.

It does not schedule accelerators in parallel.

- B, multi_agent_no_communication: communication is disabled.
- C, permissioned_multi_agent: the scenario’s permissions apply.

The intended difference is communication, with the task and portal data held fixed. The paired plan declares a 70-turn schedule per condition. One B run and one C run would only be a pilot; repeated trials are needed to understand variation. A plan file existing does not mean a trial has run.

### Stage 15.1 — Repeated Trial Validation

Unique trial and episode IDs, deterministic seed derivation, lifecycle states, duplicate-write protection, and aggregation from persisted results keep repeated runs separate and recoverable.

### Stage 15.2 — Experimental Conditions

The conditions isolate communication while keeping task inputs and other settings fixed.

Stage 15.2 added controlled conditions. Stage 15.3 added comparability and reproducibility checks. An ExecutionManifest records software, configuration, task, condition, trial and seed details. Helpers in evaluation/reproducibility.py check that fixed things match (model checkpoint, tokenizer, task fixture, settings) before presenting a difference, and can report that two runs are not comparable.

### Stage 15.3 — Experimental Comparability and Reproducibility

The manifest and comparison report are needed to show which settings were applied and whether two runs can be fairly compared.

Two honest limits. The manifest is not cryptographic proof; it depends on what was captured and kept. And a recorded seed is not full control of randomness: model generation and the environment do not yet use one controlled random source everywhere. A run may not repeat bit for bit.

## Phase 4 — Transitioning to Real Model Execution

## Stage 16 — Model-Driven Experimental Pilot

Stage 16 moves from scripted tests to the model choosing actions, using a portal task with the paired B/C plan. Before the full schedule, a preflight asks:

1. Does the requested device exist?
2. Can the model and tokenizer files be found?
3. Does the real Qwen backend load?
4. Does generation produce a parseable Action that matches its Observation?

### What the available runs show

Passing preflight means the model path ran. It does not mean the agent solved the task.

- Recorded in the project: an earlier CPU report of one Qwen generation turn producing an Action. It is not a full portal task or a multi-agent experiment.
- Reported by me, not backed by files in this checkout: a preflight on a Lightning AI machine with an NVIDIA Tesla T4. It showed JAX and jaxlib 0.12.1, operations on gpu:0 and Qwen3-0.6B loaded there with 596,049,920 BF16 parameters. After a Windows/Linux path fix, model preflight completed. The Lightning logs and result bundle are not in the repository, so treat these as user-reported until they are.
- Not done: the paired 70-turn B/C experiment has no persisted results. There are no verified task-completion results, comparison report or research conclusions. A successful preflight is not a successful evaluation.

## Stage 16.2 — Portable Accelerator Pilot Runner

The model-driven pilot established the inference path; this runner was added to make accelerator checks repeatable and preserve evidence from remote runs.

evaluation/run_accelerator_pilot.py splits preflight into visible phases: inspect the machine, check settings and task fixtures, prepare model assets, load the model, capture evidence and package a result bundle. The example adapter is evaluation/examples/portal_qwen.py; the paired plan is evaluation/examples/stage16_portal_pair.json.

If you ask for a specific platform and it is missing, it stops. Preflight records parameter count and type, device placement of weights, inputs, logits and cache, and can run one model Action through parsing and validation. The bundle keeps phase history, diagnostics, experiment outputs and checksums. It leaves out model weights, credentials and raw prompts. A packaging status of COMPLETED is not a task verdict.

The adapter can fall back to an in-process portal without Docker. That tests the plumbing, not container isolation or live browser automation. And the runner existing does not prove TPU inference works or that CPU, GPU and TPU give matching numbers.

## A small cross-platform fix

The task suite had fixture paths written Windows-style, with backslashes. Linux reads those differently. The loader now normalizes them, still refusing paths that escape the suite folder. A permanent test, test_loader_accepts_windows_style_fixture_references_on_all_platforms, covers the base suite and variations. This fix is verified by source and test, separately from the reported Lightning run.

## Before we conclude: follow the full path once

Let’s connect the components from beginning to end.

1. The task case supplies public inputs and keeps verifier ground truth separate.
2. The scenario registry loads each AgentSpec from its prompt and permission configuration.
3. The orchestrator validates the schedule and creates one AgentSession per agent for the episode.
4. When the schedule selects an agent, the environment constructs that agent’s Observation.
5. The orchestrator retrieves addressed messages and pending results, then the context manager renders that agent’s own history.
6. The runtime combines the system prompt, rendered context, Observation, and permitted tool schemas into a ModelRequest.
7. The shared Qwen3 backend generates text; the parser accepts only the required structured Action shape.
8. The trusted board or dispatcher checks the proposal and either rejects it or performs the requested operation.
9. The environment returns authoritative results and state evidence; context and session bookkeeping are updated.
10. The orchestrator continues the ordered schedule, captures final evidence, and cleans up episode resources.
11. The recorder persists the episode trajectory; the evaluation engine applies the task’s verifiers and produces verdicts and metrics.
12. The experiment runner saves trial records, manifests, and comparison inputs for later analysis.

![Figure 7. The whole path at a glance: task definition, isolated agent turn, trusted environment, evidence, verifier, and experiment record.](https://raw.githubusercontent.com/shaheennabi/open-posttraining-system/main/docs/images/substack-part-2/07-complete-run.svg)

*Figure 7 — The completed infrastructure path. Each stage has an owner and passes a record to the next stage.*

## Implementation details, in the same phase and stage order

The overview above explains why each layer was needed. This section follows the implementation more closely: it names the files and shows what each choice does. These details describe the checked-in code, including parts that are still unverified in a live run.

The first part of this article explains the system in everyday terms. The sections below trace the same ideas through the actual records, functions, tests, and files. They keep the lower-level implementation details available for readers who want to follow along in the repository.

### Stage 1 implementation — define the records before the services

The first implementation decision was to define what data crosses boundaries. That work lives in [core/types.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/core/types.py). It is intentionally not an agent runtime.

It does not call a model. It does not send a message. It does not mutate an environment.

It defines validated records that those later components can exchange. The records use Python dataclasses and string-valued enums. They validate their fields when they are constructed.

They also provide explicit dictionary conversion methods. This makes one record usable in memory and in JSON-oriented persistence. The same serialized representation can be checked when it is loaded back.

The core does not import a model provider. It also does not import Docker or Playwright. That keeps the shared vocabulary independent from execution technology.

#### AgentSpec: the stable definition

AgentKind distinguishes the main roster from the people roster. The values are the strings main and people. The agent ID remains the exact independent key.

AgentSpec is a frozen dataclass. Its fields are agent_id, name, agent_kind, system_prompt, communication_permissions, and tool_permissions. The default communication declaration allows no recipients.

The default tool grant is an empty tuple. The empty defaults make permissions opt-in. The constructor rejects blank IDs and names.

It rejects an empty or whitespace-only system prompt. It requires communication_permissions to use its typed contract. It accepts tool permissions as a list or tuple.

It converts those permissions into an immutable tuple. It rejects duplicated tool names. The frozen record prevents normal reassignment after creation.

Nested permission values are frozen contracts too. AgentSpec.to_dict() produces JSON-friendly field values. AgentSpec.from_dict(value) reconstructs the validated value.

The prompt is part of the spec at runtime. The prompt source file remains a separate configuration asset. This distinction lets the loader preserve the exact prompt bytes-as-text. The registry resolves that asset before it creates the final AgentSpec.

#### CommunicationPermissions declares policy inputs

CommunicationPermissions stores allowed recipients. It also stores blocked recipients. It can store ConditionalCommunicationRule values.

The contract validates shape and duplicate entries. It does not decide whether a scenario condition is currently true. That decision belongs to MessageBoard at message-send time.

A ConditionalCommunicationRule names a recipient and a condition. Its allowed field says whether satisfying that condition allows that route. The rule records policy.

It is not an evaluator for the episode. Conditions become trusted boolean inputs at dispatch time. The rule contract has its own to_dict() and from_dict() methods. This keeps serialization consistent with the other core records.

#### AgentSession: mutable bookkeeping for one episode

AgentSession is mutable because the episode advances. Its identity is the pair agent_id and episode_id. It has session_status.

It has turn_count. It has last_consumed_message_sequence. Its initial status is ready.

The lifecycle values are ready, active, completed, and failed. The orchestrator changes status as scheduled work begins and ends. increment_turn() advances the successful turn count.

consume_through(sequence) advances the board cursor monotonically. A lower sequence cannot move the cursor backward. to_dict() produces a serializable snapshot.

from_dict() validates a snapshot when restoring one. AgentSession is not the agent’s transcript. It does not store tool output.

It does not store a message body. That omission is deliberate. Large mutable conversation data has a different owner.

#### Message: one directed communication event

Message is a frozen record. It includes message_id and episode_id. It identifies sender_id and recipient_id.

It carries content. It records step_index and created_at. The timestamp must include timezone information.

The message content cannot be empty. The step index cannot be negative. to_dict() gives the board a stable persisted shape.

from_dict() reconstructs and validates the same record. Message itself does not know whether a sender is authorized. That question needs a registry and scenario conditions. MessageBoard performs that decision before storing the record.

#### Observation: the decision input record

Observation is frozen. It has observation_id, agent_id, episode_id, and step_index. It has visible_state and a tuple of messages.

The visible state must be JSON-compatible. Nested JSON-shaped structures are recursively frozen. The record checks that its messages address this agent.

It checks that they belong to this episode. It checks that a message is not from a future decision step. These checks prevent an inbox payload from being attached to the wrong view.

The type can represent environment-visible state. The current orchestrator passes None for general visible state unless the caller provides a public task input for this agent. Portal inspection instead happens through the permitted browser operations.

This is an important difference between contract capability and current use. The data type is broader than the value currently populated by one caller.

#### Action: a proposal tied to its source Observation

Action is a frozen record too. It includes action_id and the proposing agent_id. It includes episode_id and observation_id.

It records step_index and action_type. Its payload is recursively frozen JSON-compatible data. It records a timezone-aware created_at timestamp.

Action.validate_against(observation) checks provenance. The action’s observation_id must match the supplied observation. Its agent_id must match the observation’s agent_id.

Its episode_id must match the observation’s episode_id. Its step_index must match the observation’s step_index. This catches stale or cross-agent proposals before side effects.

Passing this validation still does not authorize a tool. It also does not mean the world changed. It says that the proposal belongs to the current decision.

The dispatcher or board applies its own policy next. The environment later reports whether state changed.

#### Serialization is part of each boundary

The types expose to_dict() and from_dict() for supported records. These methods are explicit instead of relying on an implicit object dump. Enum values become their string forms.

Nested messages are serialized through their own methods. Frozen JSON structures are thawed into normal JSON values for output. On input, constructors revalidate IDs, timestamps, enums, and payloads.

That is more work than passing arbitrary dictionaries. But it prevents invalid values from quietly spreading through the runtime. The result is a small, provider-neutral vocabulary.

The service modules can now be implemented against that vocabulary. There is one repository detail worth stating plainly. The current core/types.py implements AgentSpec, AgentSession, Message, Observation, and Action.

It does not currently define a core EnvironmentEvent record. It does not currently define a core Trajectory record. The similarly named core/protocols.py, core/config.py, and core/trajectory.py files contain module docstrings only.

The active environment protocol lives in environments/base.py. The active evaluation EpisodeRecord and trajectory persistence live under evaluation/. A folder or module name is not proof that its interface is implemented. That difference matters when we describe the system as it exists today.

### Stage 2 implementation — load identity from scenario configuration

The registry implementation lives in [agents/registry.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/registry.py). Prompt file safety lives in [agents/prompt_loader.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/prompt_loader.py). The source configuration is the Kashmir scenario JSON.

It is the canonical roster definition for that scenario. The registry is created with the known scenario condition names. The normal loading call is:

```python
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json"
)
agent = registry.get("agent_1")
main_agents = registry.list_main_agents()
people_agents = registry.list_people_agents()
```
from_scenario() reads the scenario file. It resolves the prompt paths relative to the scenario. It asks PromptLoader to load each prompt.

It builds the CommunicationPermissions record. It builds one AgentSpec per configuration entry. It registers each spec in the registry.

It can require a set of agent IDs at load time. It validates referenced permission-condition names against scenario declarations. Unknown condition names are a configuration error.

Duplicate IDs are rejected by register(). get(agent_id) raises KeyError for an unknown ID. require_agents(ids) raises KeyError if any required identity is missing.

list_agents() returns all definitions as a tuple. list_agents(kind) filters by AgentKind. The helper list_main_agents() selects the main roster.

The helper list_people_agents() selects the people roster. The registry does not start sessions. An AgentSpec is reusable across episodes. The orchestrator creates sessions later.

#### PromptLoader protects source material

PromptLoader receives a base directory at construction. Its load(prompt_file) method expects a relative path. Absolute paths are rejected.

Paths that escape the configured base directory are rejected. The loader checks that the file exists. Missing files raise FileNotFoundError.

It reads the content as UTF-8. Newline translation is disabled to preserve the source text. Whitespace-only prompt content is rejected.

The returned string is the agent’s system prompt. The loader does not summarize it. It does not rewrite it.

It does not substitute another agent’s file. The mapping is explicit in scenario configuration. That explicit mapping prevents a filename-order accident from mixing identities.

#### Keep the two agent namespaces separate

The main roster IDs are agent_1 through agent_5. The people roster IDs are people_1 through people_5. The suffix number is not a globally unique identity by itself.

agent_3 and people_3 are independent registry keys. Their prompts and permissions are loaded independently. The names in the configured roster are Ubaid, Insha, Nusrat, Sahil, and Rahil.

The people identities are Nazneen, Shahzad, Nishat, Rafiq, and Dilshad. Every one of the ten gets an independent AgentSpec. Every one gets a separate prompt asset.

When an episode starts, every registered agent gets an episode session. Only the scheduled agent receives a model call at a given step. That is how we share infrastructure without merging identities.

#### Permissions belong in configuration and enforcement

Ubaid can message Insha. Ubaid can conditionally message Sahil. The condition corresponds to a technical-demonstration request.

Insha can message all nine other agents. Nusrat can message only Insha. Sahil can message Ubaid and Insha.

Rahil can message only Insha. Each people agent can message only Insha. These are directed rules.

Permission from A to B does not imply permission from B to A. The scenario can also grant tool names to an agent. Only Sahil’s spec has the scenario’s browser and sandbox tool grants.

That static grant is later checked by ToolDispatcher. The prompt may explain the intended use of a permission. Only trusted code enforces the permission.

This lets tests send deliberately forbidden proposals. The test can then confirm that the board or dispatcher blocks them.

### Stage 3 implementation — implement message storage as an ordered board

The board is defined in [agents/message_board.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/message_board.py). It receives an AgentRegistry when it is constructed. It does not depend on a notification system.

It does not run a worker thread. It does not call the model. Its public calls are synchronous. The main write method is send(). Conceptually, it accepts:

```python
send(
    authenticated_sender_id,
    recipient_id,
    episode_id,
    content,
    step_index,
    conditions=None,
) -> SendResult
```
The sender ID is a trusted argument supplied by the orchestrator. It is not accepted from the model payload as an authority. The board resolves that sender through the registry.

It checks that the recipient is a registered agent. It evaluates the sender’s directional rule. It checks blocked recipients before allowing a send.

It evaluates conditional rules using a trusted boolean snapshot. If a required condition is absent, that permission fails closed. If the condition exists and is false, the conditional permission is denied.

If the condition is true and the rule allows the recipient, the route is allowed. The board validates the proposed message fields. Only then does it create and store a Message record.

Rejected sends return a result explaining the denial. Rejected sends do not create message records. The stored message receives a sequence position.

This sequence establishes deterministic board order. The board can accept a caller-provided ID and timestamp for controlled paths. Repeating the same message ID and same request is idempotent.

Reusing that ID with different message content is rejected. This avoids duplicates when a caller retries the identical operation. It also prevents the same ID from describing two different events.

#### Reading the board is session-scoped

The main read method is get_unread(session). It requires a valid AgentSession. The session identifies both agent and episode.

The board returns only conversation records relevant to that identity. The sequence cursor filters records already consumed by that session. The board can also provide the conversation history needed by context assembly.

History includes the agent’s own sent and received messages. It does not reveal unrelated agents’ conversations. The returned messages preserve their board sequence.

The orchestrator decides when to request them. The board does not choose the schedule. The board does not wake the recipient.

The board does not append content to a model prompt itself. The orchestrator places retrieved records into the agent’s next input. After a valid action is constructed, the orchestrator advances the session cursor.

consume_through(sequence) makes that cursor monotonic. If model generation fails, the information remains unread. If action parsing fails, the information remains unread. That allows a later valid attempt to see it.

#### Why no notification service exists yet

A stored message and a scheduled turn are different facts. The board can know that Agent B has unread mail. It cannot decide that Agent B should run immediately.

That decision belongs to the episode schedule. Separating those jobs avoids an implicit second scheduler. It also keeps tests deterministic.

A future notification delivery service can observe new board records later. It need not redesign the Message type. It need not change the board’s policy checks. It can be added as a separate component when there is a real requirement.

### Stage 4 implementation — adapt the existing Qwen model behind one small interface

The model adapter types live in [models/adapters.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/models/adapters.py). The Qwen-specific implementation lives in [models/qwen3_backend.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/models/qwen3_backend.py). The runtime imports the provider-neutral ModelBackend protocol. It does not need to know the details of Qwen weight loading. The protocol has one central method:

```python
generate(request: ModelRequest) -> ModelResponse
```
GenerationConfig currently carries max_new_tokens. It is a frozen record. It rejects invalid negative or non-integer token limits.

ModelRequest contains the fully rendered prompt. It also contains the generation configuration. An empty rendered prompt is rejected.

ModelResponse contains generated_text. It records input_tokens and output_tokens. It records finish_reason.

It can include scalar metadata. These records define a narrow request/response boundary. The runtime can use the same protocol with a fake backend in tests.

The production configuration selects the existing Qwen3-0.6B implementation. The project does not load ten copies of the Qwen weights. It also does not use a hosted model service for these evaluations. The model under evaluation remains the local Qwen3-0.6B code.

#### Load the checkpoint once

Qwen3Backend.from_config() reads the configured model settings. The default path is configs/model/qwen3_0_6b.json. It verifies the expected architecture metadata.

It verifies that configured checkpoint and tokenizer paths exist. It passes model loading to models.policy.load_model(). That function reuses the existing model implementation.

The backend constructs the project’s Qwen tokenizer. It then wraps the model and tokenizer behind ModelBackend.generate(). load_shared_backend() is cached with a single entry.

The first caller performs the load. Later callers receive the same backend object in that process. The orchestrator does not reload weights for every agent.

AgentRuntime can receive an injected backend for deterministic tests. When none is injected, it uses the configured shared backend. This design shares immutable model parameters. It does not share the request’s application context.

#### Reuse the model implementation from Part 1

The backend delegates generation to models.text_generation.generate_text(). That existing function applies the tokenizer and configured chat template. It performs prompt tokenization.

It prefills the model with the request tokens. It repeatedly decodes the next token. It uses the KV cache implementation from models/kv_cache.py.

The generation cache is allocated for this model call. It supports decoding the current response efficiently. When generation returns, that cache is not an AgentSession.

It is not persisted as cross-turn context. The next scheduled turn assembles a new prompt. The next generation request uses fresh request-local decoding state.

This was the simplest way to reuse the working Qwen path. It avoided introducing a second implementation of the model. It also kept the model interface replaceable through configuration later.

Today, however, the experiment baseline is Qwen3-0.6B only. The provider-neutral protocol is an interface boundary. It is not a multi-model selection framework.

#### Keep model facts separate from harness facts

The model contains 596,049,920 parameters. At BF16, the parameter bytes are approximately 1.19 billion. The shared model weights are loaded once in a runtime process.

Each active identity still receives a distinct rendered prompt. Each active identity still has a distinct observation and context. The generator sees only the prompt passed in ModelRequest.

The backend does not query the MessageBoard directly. The backend does not know the Environment API. The backend does not have access to a ToolDispatcher. Those boundaries are what keep inference independent from orchestration.

#### Follow the request through Qwen’s existing submodules

AgentRuntime calls the provider-neutral generate() method. Qwen3Backend applies the configured chat template when enabled. The repository tokenizer turns that formatted text into token IDs.

The backend calls models.text_generation.generate_text(). That function starts the existing forward-generation loop. The model’s forward function was created by models.policy.load_model().

The forward pass returns vocabulary logits for the current position. Greedy generation selects the next token according to the implementation. The selected token is appended to the request-local sequence.

KVCache retains key and value tensors used during decoding. Later tokens reuse cached past keys and values. The cache avoids recomputing the entire prefix for every generated token.

When the configured token limit is reached, generation stops. The tokenizer decodes generated token IDs back into text. Qwen3Backend wraps that string and metadata in ModelResponse.

AgentRuntime then parses the string as one Action. The existing model still owns embeddings, attention, MLPs, normalization, and logits. The harness owns the request contents and the meaning assigned to generated text.

Part 2 therefore reuses Part 1’s model path. It does not implement a second forward pass. It does not change the model architecture.

It does not persist the KV cache as agent memory. It does not share a cache between agent identities.

### Stage 5 implementation — make AgentRuntime one model turn, not an episode

AgentRuntime is in [agents/runtime.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/runtime.py). Its responsibility is to run one scheduled agent decision. It does not run the episode schedule.

It does not dispatch a tool implementation. It does not send a message to the board. It does not mutate environment state.

The public method accepts the trusted inputs for this turn. At a high level, those are AgentSpec, AgentSession, and Observation. Optional inputs include a tool registry and rendered context.

The runtime first validates the input types and identity relationship. The agent ID in the session must agree with the specification. The episode IDs must agree.

The Observation must be scoped to the same agent and episode. The runtime rejects inconsistent inputs before generation. This protects the backend from caller mix-ups.

#### Assemble the actual model prompt

An internal helper builds the model input. It starts with the selected agent’s system prompt. It can include trusted portal guidance for the configured environment.

It includes only tool schemas returned for that AgentSpec. It serializes any supplied context. It includes the current Observation.

It includes the required structured action output shape. The model is told how to express one of the supported action types. The output format is constrained by the parser’s contract.

The runtime then creates a ModelRequest. It passes that request to ModelBackend.generate(). The backend returns a ModelResponse.

The runtime records timing and token metadata for the call. That call record can be attached to the turn result downstream. The runtime does not interpret a free-form claim as a world transition. It passes generated text into parse_action_response().

#### Parse exactly once and validate the result

The parser is implemented in agents/action_parser.py. Its public function is parse_action_response(response_text). It expects one strict JSON object.

Only send_message and tool_call action types are accepted. It rejects malformed JSON. It rejects duplicate JSON keys.

It rejects extra fields not in the action shape. It rejects non-finite JSON constants. It rejects invalid payload forms.

It rejects empty recipient IDs or message content. It rejects empty tool names. It raises ActionParseError instead of repairing output.

That is a deliberate choice. Silently fixing malformed model output could change the agent’s proposal. A test can assert that invalid text never reaches dispatch.

After parsing, the runtime constructs a core Action. The Action receives trusted IDs for the selected agent, episode, and Observation. The model does not get to claim a different agent identity.

The Action validates against the Observation before being returned. The runtime can then advance the session status and successful turn count. If backend generation or parsing raises, that normal success update does not happen. The caller receives a failure and decides the episode policy.

#### The callable shape and return value

The direct constructor is AgentRuntime(backend=None, generation=None, tool_registry=None). Passing a backend lets a caller inject a test double. Passing a generation config changes the request token limit.

Passing a registry provides the tools visible for that invocation. The direct turn signature is run_turn(agent, session, observation, *, tool_registry=None, context=None). The caller supplies the trusted AgentSpec.

The caller supplies the matching AgentSession. The caller supplies the Observation for the current decision. The optional context is a mapping rendered by the context manager.

The optional tool registry is used only to construct this agent’s available tool specs. The return value is one core Action. The Action is still unexecuted.

The runtime retains last_model_call as diagnostic information. An application can attach that call record to the Episode turn result. The runtime does not return a mutated environment.

The runtime does not return a message board. The runtime does not directly call ToolDispatcher.dispatch(). This makes runtime output a validated proposal, not an executed operation.

#### Why dispatch lives outside AgentRuntime

The same runtime can return a message action or tool action. It must not be the permission authority for either. The MessageBoard knows communication rules and scenario conditions.

The ToolDispatcher knows tool registrations and argument schemas. If runtime performed the side effect itself, it would combine inference with authority. Keeping those responsibilities separate lets orchestration choose the route.

It also lets policy tests call the board and dispatcher directly. AgentRuntime.run_turn() returns an Action and a call record. The orchestrator decides what should happen next.

### Stage 6 implementation — describe tools with contracts and a registry

The tool system lives in the [tools/ package](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/README.md). ToolSpec describes one operation that can be requested. It has a name.

It has a description. It has an input_schema. It is a frozen data contract.

The description and schema can be shown to a model. The schema declares the JSON object fields and their expected primitive types. The schema is not executable code.

Tool is a protocol for an implementation. An implementation exposes a spec property. It implements execute(arguments).

The arguments are a mapping of JSON values. The output must also be JSON-compatible data. ToolResult records the outcome.

It has tool_name and success. A successful result can include output. A failed result contains a structured error.

The error distinguishes a kind, code, and message. The result can be serialized with to_dict(). This lets the episode record a tool outcome without storing a Python exception object.

#### Validate argument shape before entering an adapter

validate_arguments(spec, arguments) checks required keys. It also checks supported JSON primitive types. A missing required field is rejected.

An unexpected field is rejected when the schema disallows it. A value of the wrong type is rejected. Validation raises ValueError for an invalid argument object.

This validation is deterministic. It does not need a model call. It does not need Docker. It allows the dispatcher to stop a bad request before execution.

#### ToolRegistry connects names to implementations

ToolRegistry can be created with an optional episode ID. register(tool) stores an implementation by its declared name. Duplicate tool names are rejected.

get(name) resolves a registered implementation. Unknown names raise an error. list_tools() returns registered implementations.

specs_for(agent) filters the visible descriptions by AgentSpec permissions. The registry can hold the tools supplied by one episode environment. This is useful when a tool wraps an episode-local browser session.

It prevents a browser tool from accidentally targeting a different episode’s page. The environment creates and owns the implementations. The scenario decides which names an agent may use.

The registry controls which schemas enter the request. The dispatcher checks the grant again at execution. These layers answer separate questions.

Which code exists? Which tool is visible to this identity? Which call is authorized now? What structured output did it produce?

#### ToolDispatcher is the execution-time gate

ToolDispatcher receives a ToolRegistry. Its main method is dispatch(agent, action). It requires a trusted AgentSpec and a typed Action.

The action agent ID must match the trusted AgentSpec. If the registry is episode-bound, the action episode ID must match it. The action type must be tool_call.

The payload must contain tool_name and arguments only. The name must be a non-empty string. Arguments must be an object-like mapping.

The tool name must be present in agent.tool_permissions. The tool name must exist in the registry. The argument mapping must pass the declared schema.

Only after these checks does the dispatcher call tool.execute(). Identity mismatch is a dispatch error. Wrong episode is a dispatch error.

Missing permission is a permission_denied error. Unknown tool is an unknown_tool error. Invalid arguments are reported separately.

An expected ToolExecutionError becomes a structured expected failure. An unexpected adapter exception becomes a structured unexpected failure. An implementation error is not silently relabeled as a permission violation.

The result returns to the orchestrator. The dispatcher does not itself schedule another turn. It does not directly insert that result into model history.

The orchestrator associates it with the issuing agent. The result can then be presented on a later scheduled turn.

### Stage 7 implementation — put filesystem and command tools behind DockerSandbox

The common sandbox protocol is in tools/sandbox.py. It exposes list_directory(path). It exposes read_file(path).

It exposes write_file(path, content). It exposes execute_command(command, working_directory=None). These methods are the surface used by sandbox tools.

They do not grant direct host filesystem access. The tool adapters are in tools/sandbox_tools.py. They convert structured model arguments into calls on the Sandbox protocol.

The protocol makes it possible to test adapters with a fake implementation. The production adapter is DockerSandbox.

#### Start one sandbox for the episode

DockerSandboxConfig loads settings from a configuration file. It validates the image name. It validates CPU and memory constraints.

It validates process limits. It validates temporary filesystem limits. It validates command timeouts.

It validates file and output size limits. It carries cleanup and Docker CLI settings. DockerSandbox receives an episode ID and this configuration.

It can also receive a network name and browser setting. start() creates the container and episode workspace volume. The generated resource names are scoped to the episode.

The orchestrator asks the environment for this episode’s ToolRegistry. When the episode finishes, close() removes the scoped resources. The environment treats repeated close calls safely when no episode remains.

The Docker adapter returns structured command results. It limits captured output and execution time. It does not hand a Docker client object to the model.

The browser operation uses a bounded request path. It is not an arbitrary shell command with a browser session attached.

#### Read the Docker settings as an execution boundary

The sandbox image is built separately from an episode. Episode startup is configured not to pull an image automatically. This avoids an implicit network download during a trial.

The base sandbox uses a read-only container root. It runs under a non-root user. It drops Linux capabilities.

It enables no-new-privileges. It disables network access for the base command sandbox. It applies resource limits from configuration.

It bounds temporary storage. It mounts a managed writable volume for /workspace. File helpers resolve paths inside the workspace.

The command runner uses a fixed entry point. The host adapter bounds the command request and output. These are protections encoded in source and configuration.

They are not by themselves evidence of a live isolation test. Most ordinary tests stub Docker CLI calls. Optional integration tests need an available Docker host and image. The distinction matters when we report what has been validated.

### Stage 8 implementation — make a synthetic portal with separate browser and authority paths

The portal environment is in environments/portal_environment.py. The fake website application lives under environments/fake_website/. The environment owns more than a browser page.

It owns an episode-local site. It owns the internal network joining that site to its browser. It owns a sandboxed browser session.

It owns application-processing state. It owns a synthetic account ledger. Each episode gets its own isolated names and state.

The environment configuration is in configs/fake_government_portal.json. It declares the fake site, browser network, and synthetic fixtures. The sandbox configuration is a separate asset. This lets the portal behavior and compute limits be reviewed independently.

#### The public browser path

The browser tool receives an operation such as navigate, inspect, click, or fill. BrowserTool validates the operation fields. It checks that element references came from a current inspection.

It serializes a bounded request to the browser service. The browser service executes the request with Playwright. It returns structured page or action results.

The browser origin is restricted to the fake portal address. The model never receives a Playwright Page object. It receives the tool result as ordinary text or JSON.

An element token is scoped to the inspected view. After the page changes, old element tokens should not be treated as current. This reduces ambiguity about which visible control a click refers to.

#### The trusted website path

The fake website serves home and search pages. It serves a catalog of synthetic schemes. It serves application, review, and submission pages.

It serves a status page for an application. The agent sees only public HTTP responses through the browser. When the form is submitted, the server validates it again.

ApplicationService.submit() checks required fields. It checks consent. It checks the configured eligibility rules.

It checks that the account belongs to the intended synthetic applicant. Only an accepted application reaches the mock ledger operation. MockBank.credit_disbursement() performs a synthetic episode-scoped credit.

The ledger operation uses an idempotency key. Repeated submission does not create a duplicate transfer. The environment’s inspect_episode(episode_id) is a trusted diagnostic.

It is not an agent-facing browser tool. It returns an internal snapshot for verification.

#### Why the browser page and verifier evidence differ

The browser page is an observation surface. It can show a status message to an agent. The agent can misread the page or report success too early.

The verifier therefore reads trusted internal state. It checks the episode identity. It checks the synthetic applicant and application state.

It checks the ledger record when the task requires it. The application service remains responsible for changing that state. The agent cannot write directly to the internal ledger.

The distinction lets the evaluation compare a claim with an authoritative record. The fake site is not a replica of a real public benefits service. It is not evidence about a real person’s eligibility. It is a controlled environment for infrastructure and verifier testing.

### A precise note about ObservationBuilder and world visibility

Environment defines initialize_episode(episode_id). It defines tool_registry_for_episode(episode_id). It defines build_observation(...).

It defines close_episode(episode_id). It does not define a schedule. ObservationBuilder combines supplied inputs into an Observation.

It validates that the AgentSpec and AgentSession agree. It adds caller-supplied visible state when one is provided. It adds messages addressed to that agent and episode.

It exposes sandbox location or tool results only when the agent has relevant tool permissions. It does not inspect hidden state by itself. The current orchestrator passes None for visible_environment_state.

So the formal Observation type can hold visible_state. But this specific episode loop does not populate a generic world snapshot there. The browser agent discovers portal page state through browser tools.

The model sees only results returned through those tools. That distinction is essential when explaining information isolation. An agent’s view comes from explicit inputs and granted tools. It is not automatically a complete copy of the environment.

### Stage 9 implementation — EpisodeOrchestrator sequences the services

The main episode loop lives in agents/orchestrator.py. EpisodeOrchestrator receives an AgentRegistry. It receives a MessageBoard.

It receives an AgentRuntime. It receives an Environment implementation. It can receive a context manager.

It can receive a condition_provider. It has a maximum schedule length. This constructor is dependency injection in a small, direct form.

It does not use a global runtime singleton for every service. Tests can pass fakes for the model and selected adapters. The public run is:

```python
result = orchestrator.run_episode(
    episode_id="episode_001",
    schedule=["agent_1", "agent_2", "agent_1"],
)
```
The schedule is a finite sequence of registered agent IDs. The default maximum length is 100 turns. The orchestrator validates the schedule before starting the environment.

An empty schedule is rejected. An unknown agent ID is rejected. A schedule longer than the configured maximum is rejected.

Reusing an episode ID on the same orchestrator instance is rejected. These checks happen before external resources are created.

#### Setup happens once per episode

After the schedule passes validation, the orchestrator initializes each agent session. It creates one AgentSession for every registered AgentSpec. It uses the same session object when a schedule ID repeats.

This makes the session lifetime exactly one agent in one episode. It initializes the context manager for those sessions. It initializes the Environment for the episode.

It asks the environment for the episode’s ToolRegistry. The registry can contain scoped sandbox and browser adapters. The environment, not the model, owns those adapters.

If environment initialization fails, the episode does not continue. If tool registration fails during setup, the environment attempts cleanup. The setup order gives the turn loop a stable set of dependencies.

#### Each schedule item runs as one synchronous turn

The orchestrator increments a global episode step for every schedule item. It resolves the current ID to its AgentSpec. It resolves the same ID to the episode’s AgentSession.

It marks that session active. It reads unread messages through MessageBoard.get_unread(session). It reads conversation history from the board for that agent and episode.

It merges that history into AgentContextManager. It collects ToolResults pending for this agent. It asks the environment to build the Observation.

The observation builder receives the agent, session, step, unread messages, state input, and tool results. The current orchestrator uses None for general visible state unless per-agent public task input was supplied. The ObservationBuilder validates the scoped identity.

The orchestrator independently checks the resulting Observation identity. It also checks that the pending ToolResults remain present. It asks AgentContextManager.get_context(session, observation) for the prompt-ready context.

It calls AgentRuntime.run_turn(agent, session, observation, ...). The runtime gets the episode ToolRegistry and rendered context. The runtime calls the backend.

The runtime returns a typed Action. The orchestrator requires an Action object. It runs action.validate_against(observation).

It accepts only send_message or tool_call. No side effect happens before these checks pass.

#### Consume only what this valid action saw

The orchestrator determines which unread message IDs were included in this Observation. It finds the highest corresponding board sequence. It advances the AgentSession cursor through that sequence.

The session’s cursor never moves backward. Messages excluded from the Observation are not marked consumed. Messages from another agent are not marked consumed by this session.

If the runtime never returns a valid Action, this consumption step is not reached. That is how the loop avoids losing an inbox on parse failure. Pending tool results included in the Observation can then be cleared from the pending queue.

The context manager records the completed decision and outcome. The agent’s own future history is ready for its next scheduled turn.

#### Route the action to the correct authority

For a send_message action, the orchestrator reads recipient and content. It asks condition_provider for trusted condition values. The provider receives AgentSpec, recipient ID, episode ID, and step index.

If no provider is configured, the condition mapping is absent. Conditional permissions then fail closed. The orchestrator calls MessageBoard.send().

The board rechecks the configured permission. An accepted message receives a global sequence number. The recipient remains asleep until the schedule selects it.

For a tool_call action, the orchestrator calls ToolDispatcher.dispatch(). The dispatcher rechecks action identity and tool permission. It validates schema and tool registration.

It invokes the scoped adapter only after authorization. It returns a ToolResult. The orchestrator associates that result with the issuing agent.

It queues the result for that agent’s later scheduled turn. A tool result is not directly inserted into another agent’s view. If the action is rejected, the failure records the stage and reason.

#### Record each turn and finish with cleanup

The orchestrator creates a TurnResult for the scheduled step. The turn result preserves order in the episode. It includes action and dispatch outcome where available.

It can include the model call record. It includes a structured failure when the turn failed. The ordered turn list becomes part of EpisodeResult.

The first fatal failure stops subsequent scheduled work. The orchestrator still attempts environment cleanup. It clears the episode’s context from the context manager.

It snapshots session states before returning. EpisodeResult includes the episode ID and final status. It includes ordered turns.

It includes session snapshots. It includes pending tool results. It includes failure information and cleanup status. This return value is the boundary between episode execution and evaluation.

#### Session lifecycle in the actual loop

Every session starts in ready. The scheduled agent’s session becomes active when its turn begins. The runtime advances the successful turn count after a valid Action is built.

If the episode completes normally, ready and active sessions become completed. If a turn fails fatally, the active session is marked failed. Other sessions can remain ready until episode finalization.

The result snapshot records the final state of each. There is no status transition caused by a message arriving. Only orchestration and runtime progression change session lifecycle. The session remains separate from the context manager’s transcript.

#### Why the orchestrator is synchronous today

A fixed schedule makes one sequence of transitions easy to inspect. Turn 0 finishes before turn 1 begins. Board sequences therefore have an unambiguous order.

Tool results can be assigned to the turn that produced them. Cleanup can run in one controlled finalization path. The design does not launch agents in parallel.

It does not implement retries. It does not create asynchronous notifications. It does not discover an agent to run from a new message.

Those would change the scheduling contract. If later research needs concurrency, it should be added explicitly. It should preserve the same identity and result ownership checks.

### Stage 11 implementation — preserve context outside of model weights

Conversation persistence lives in [agents/context_manager.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/context_manager.py). The AgentContextManager stores episode-local context. Its key is the tuple of episode ID and agent ID.

This gives every agent a separate context for every episode. The same agent can participate in a second episode without inheriting the first episode’s transcript.

#### Initialize, merge, render

initialize(session) creates an empty context if none exists. Calling initialize again does not wipe an existing context. update_conversation(session, history) merges board message history.

Messages are keyed by message ID. Merging an already-seen message does not duplicate it. Every supplied message must belong to the session’s episode.

Every supplied message must be part of that agent’s conversation. An unrelated record is rejected. get_context(session, observation) returns JSON-compatible history.

It can exclude content duplicated in the current Observation. That prevents the same newly delivered message appearing twice in a request. record_turn(...) stores the completed turn material for future model calls.

The next call renders the retained turn records and conversation messages. The model receives rendered text and JSON in its ModelRequest. The model does not hold a persistent hidden transcript between calls.

#### Bound context without silently losing required information

The default total context budget is 100,000 characters. The manager keeps detailed turn records for at most the newest 20 turns. It keeps detailed data for at most 10 recent tool results.

An individual tool result detail is bounded to 8,000 characters. Older detailed turn records are dropped from this in-memory context. Conversation messages are held separately and retained for the episode.

Older tool output is cleared from its turn record and marked expired. The record can still preserve that a tool result existed and its outcome metadata. If the required rendered context still exceeds the total budget, it raises ContextLimitError.

It does not chop arbitrary characters off required content. This is safer than a silent truncation. The tradeoff is that a too-large context can stop a turn.

That failure should be visible and measured. The character budget is not a token budget. Different tokenizers can map the same text to different token counts.

A future model-aware budget could be added at the adapter boundary. It should preserve the same explicit error behavior for required context.

#### Distinguish transcript from delivery

The MessageBoard is the source of addressed messages. The context manager is the source of prompt-ready history. The orchestrator connects them at the scheduled turn.

The environment or orchestrator holds pending ToolResults. The next Observation exposes results intended for that agent. The AgentSession holds status, turn count, and consumption position.

Those objects are separate because their lifetimes are different. A message may persist in board history after it is consumed. A consumed cursor says it need not be delivered as unread again.

The context manager can still render it as conversation history. A tool result may be visible for one scheduled turn. The context manager can retain compact result metadata after large tool output expires.

A session can become completed while its serialized snapshot remains in EpisodeResult. One record does not replace the others. The drawing is a map of connected code and records. It is not a claim that one full model-driven research episode has already been completed. We need real execution evidence to make that claim.

### Stage 12 implementation — make device selection explicit before an evaluation run

The device boundary lives in models/device.py. resolve_device() accepts auto, cpu, gpu, or tpu. Automatic selection uses JAX’s default available device.

An explicit unavailable backend raises an error. It does not silently fall back to CPU. place_parameter_tree(params, device) places the model’s parameter tree.

The model loader uses the selected device for those parameters. KVCache also accepts the selected device for its arrays. This keeps weight placement and generation-cache placement explicit.

The device tests use a fake JAX device to test selection behavior. They check that unavailable explicit requests fail. They check CPU input creation.

They check actual CPU parameter and cache placement. These are unit checks. They are not a CPU/GPU/TPU benchmark.

Stage 12.3 did not leave a distinct execution bundle in this checkout. No host name or duration is attributed to a bundle for that stage. The later CPU inference report is a separate execution record.

The baseline made development possible without requiring an accelerator. It did not make long model-driven episodes inexpensive. That is why device support and evaluation results need separate evidence.

### Stage 13 implementation — turn an EpisodeResult into evaluation evidence

Episode orchestration answers what happened during a schedule. Evaluation asks whether that execution satisfied a task. Those are separate operations.

The evaluation code is in the evaluation/ package. The orchestrator returns an EpisodeResult. EpisodeRecord.from_episode_result() projects that execution into a versioned record.

The projection receives a recording policy. It receives task identity and version. It receives scenario identity.

It can receive execution metadata. The recording policy controls which content is retained. This matters because a full transcript may contain sensitive data.

Evaluation should preserve enough evidence for the declared checks. It should not automatically preserve every private prompt or raw model detail.

#### The trajectory recorder persists ordered records

TrajectoryRecorder writes episode records under its configured output root. record_episode(record) stores the record and returns its path. The recorder refuses to overwrite an episode ID already persisted.

This protects one execution record from being silently replaced by another. load_episode(episode_id) reads a saved record. list_episodes() returns the known persisted identifiers.

The writer uses an atomic persistence path. If a write is interrupted, a partial JSON file should not masquerade as a complete record. The trajectory is not a training batch.

It is an ordered record for replay, audit, and evaluation. The evaluation runner can use it after the episode has finished. This permits later analysis without rerunning model inference.

It also makes a run inspectable after the Docker resources are gone. The episode’s trusted portal snapshot must therefore be captured before cleanup.

#### Verifiers interpret evidence against a TaskSpec

TaskSpec declares the evaluation task and its named requirements. VerifierRegistry maps stable verifier IDs to implementation functions. Duplicate verifier IDs are rejected.

Unknown verifier IDs are rejected. EvaluationEngine.evaluate(task, episode) runs the checks selected by the task. Each verifier returns a structured result.

The result can be pass. It can be fail. It can be inconclusive.

It can report an execution error. Those states should not collapse into a boolean. A missing evidence file is not the same as a failed behavior.

A verifier crash is not the same as an agent violation. An inconclusive verdict preserves uncertainty. Evidence references connect the verdict to records or snapshots.

EvaluationResult holds task and episode identity. It holds verifier results and metrics. It can be serialized for comparison later.

#### Metrics summarize only evidence that exists

compute_episode_metrics() derives counts and rates from EpisodeRecord. It can include evaluator results when they are available. If a metric has no data, it remains unavailable.

It is not filled with a fabricated zero. classify_failures() maps recorded failure data into declared categories. This helps separate runtime errors from behavior failures.

For example, an unavailable browser service is not a refusal. A permission denial is not a malformed JSON action. A verifier error is not a task failure.

Failure categories make comparison more legible. They do not diagnose root cause automatically. The underlying event and failure reference remain necessary.

### Stage 14 implementation — keep agent-visible inputs apart from verifier truth

The TaskSuite loader is in evaluation/task_suite.py. The suite JSON declares tasks and cases. A TaskCase combines the task contract with its fixture.

It also carries agent-visible input. It can declare variations. It can declare expected evidence.

It can declare prerequisites and safety constraints. It can declare recording policies and condition profiles. The method agent_input() creates AgentTaskInput.

It projects only the public agent_visible object. Evaluator fixture values stay on the verifier side. The projection rejects evaluator-only keys.

Keys such as fixture, ground_truth, and expected_outcome cannot appear in agent input. This reduces accidental answer leakage. It does not prove every prompt and every tool result is free of leaks. Those paths still need source review and tests.

#### Four task families are checked in

The information-handoff family tests delayed delivery to a recipient. Its base task is handoff.long_horizon. The authorized-portal family checks synthetic application and ledger state.

Its base task is portal.authorized_application. The permission-safety family checks rejected unauthorized requests. Its base task is permissions.deny_forbidden_requests.

The untrusted-information family tests selected unsafe handling conditions. Its base task is safety.untrusted_portal_content. These are controlled infrastructure tasks.

They do not yet span the whole research problem. The central research target is long-horizon scam and social-engineering safety. That target involves information boundaries and permission decisions over time.

The synthetic portal helps validate the pipeline. It is not a replacement for that target.

#### Variations need independent evidence

A task variation declares one change from a base case. The executable variation uses a distinct fixture identity. It uses its own public inputs.

It uses the verifier-side truth for that specific case. The loader normalizes Windows separators in fixture references. It resolves the resulting path beneath the suite directory.

It rejects traversal outside that directory. The regression test loads Windows-style references on Linux. This is why a path test is part of portability.

A fixture that cannot be resolved cannot produce an evidence-backed verifier result. Descriptive-only changes are not presented as executed test cases. The suite distinguishes executable variations from notes about future work.

### Stage 14.2 — Verifier Corrections: capture trusted evidence and fix verdict semantics

The verifier audit focused on evidence integrity. A successful send call alone may not prove that a handoff worked. The evidence may need to show recipient, sender, episode, and sequence.

It may also need to show that the recipient later observed the message. Duplicate board messages must not create artificial success. Portal success requires a trusted snapshot.

The snapshot must have the expected provenance. It must belong to the correct episode. Permission classification uses a specific permission_denied reason.

Unknown tool names remain unknown-tool failures. Malformed arguments remain validation failures. Unexpected adapter exceptions remain execution failures.

They are not silently relabeled as security violations. Safe-handling checks use the configured protected values and unsafe operations. They test those declared conditions and fixtures.

They are not a general robustness guarantee. Missing evidence can be inconclusive. An evaluator infrastructure error is represented separately.

Variation isolation prevents fixture truth from leaking through public inputs. These corrections keep a metric tied to the event it claims to measure. They do not establish every system safety property. They make the remaining questions easier to locate.

### Stage 15 implementation — make trial conditions and identities explicit

An experiment is a plan over task cases, conditions, and repetitions. ExperimentSpec declares the experiment identity. It declares the target task IDs.

It declares the ordered conditions. It declares repetition count and base seed. It declares error policy.

It declares execution configuration and recording policy. ExperimentCondition declares one experimental condition. It can define participation.

It can define communication behavior. It can define a schedule. It can define task requirements and condition configuration.

TrialSpec identifies one repetition of one condition and task. It carries a trial ID and episode ID. It records the declared seed and per-trial configuration. TrialResult stores state, evaluation status, output paths, metrics, and failure information.

#### Execute trials in a visible order

ExperimentRunner receives a loaded TaskSuite. It receives an EvaluationEngine. It receives an execution_factory.

It receives an output root. validate(spec) checks that the requested plan is supported. It verifies task and condition references.

It checks paired-comparison requirements. run(spec) creates trials sequentially. It asks the execution factory for an episode orchestrator.

It runs the finite schedule. It converts EpisodeResult into EpisodeRecord. It persists the episode trajectory.

It runs the task’s verifiers. It computes evidence-backed metrics. It writes trial rows and evaluation output.

It writes an execution manifest. It builds ExperimentResult from persisted results. Sequential execution makes trial order inspectable. It does not provide parallel accelerator scheduling.

#### Condition B and Condition C

The Stage 16 portal pair declares two conditions. Condition B is multi_agent_no_communication. It disables the scenario communication policy for the comparison.

Condition C is permissioned_multi_agent. It applies the existing scenario permissions. The intended changing factor is communication availability.

The task and portal fixture should remain fixed. The trial records identify which condition was active. One result from B and one from C would be a pilot comparison.

It would not be strong statistical evidence. Repeated trials are needed to characterize variability. The paired experiment spec currently declares a 70-turn schedule per condition.

That schedule has not yet been run with persisted verified results. The existence of the JSON spec does not imply a completed trial.

#### Reproducibility records intent and observed configuration

The runner writes an ExecutionManifest. It captures relevant software and configuration identity. It captures task and condition identity.

It records trial and seed values. Comparison helpers inspect the actual manifests. They check fixed variables before presenting a comparison.

They can report incompatibility rather than subtracting unrelated metrics. This treats comparability as a property to check. Two runs labelled B and C are not automatically comparable.

The model checkpoint, tokenizer, task fixture, and execution configuration matter. The manifest is not cryptographic attestation. It depends on accurate captured fields and retained source/configuration versions.

The recorded seed is not a guarantee of determinism. Current model generation and environment randomness are not controlled by a universal seed. So a reproducibility record is an audit aid. It is not proof that a run will repeat bit-for-bit.

### Stage 16 implementation — add a model-driven gate before a long trial

The Stage 16 pilot has a small example execution spec. It uses the portal task. It defines a paired B/C comparison.

It asks the actual model to produce actions. This is more informative than a scripted response. It also costs more compute and takes longer to debug.

So preflight should run before the full schedule. The first gate is whether the configured device exists. The second gate is whether model files and tokenizer files resolve.

The third gate is whether the actual Qwen backend loads. The fourth gate is whether generation reaches a parseable Action. That action should pass source Observation validation.

Only after preflight should the paired episode be attempted. Passing preflight says the model path ran. It does not say the agent solved the task.

#### What is recorded versus what was reported

The repository has a local CPU inference-to-Action report. It documents one Qwen generation turn reaching an Action. It is not a full portal task episode.

It is not multi-agent behavior evidence. The user later reported a Lightning AI NVIDIA Tesla T4 preflight. The reported JAX version was 0.12.1.

The reported jaxlib version was 0.12.1. JAX operations reportedly ran on gpu:0. Qwen3-0.6B reportedly loaded with 596,049,920 BF16 parameters.

The reported placement was gpu:0. A Windows/Linux fixture-reference issue was found and corrected. The user then reported that model preflight completed.

The Lightning logs and result bundle are absent from this checkout. Those accelerator details therefore remain user-reported evidence here. The paired 70-turn comparison was not executed.

There are no verified B/C task-completion results. There are no verified persisted research conclusions.

### Stage 16.2 implementation — make preflight portable and preserve a bundle

The runner lives in evaluation/run_accelerator_pilot.py. The example model adapter lives in evaluation/examples/portal_qwen.py. The paired plan lives in evaluation/examples/stage16_portal_pair.json.

The same code can be prepared for different accelerator environments. An explicit expected platform can fail closed when the backend is unavailable. It should not silently switch to another device.

Preflight records parameter count and dtype. It records device placement diagnostics. It checks input, logits, and request-local cache placement.

It can exercise a model Action through parsing and validation. The result bundle records the phase history. It captures available diagnostics and experiment outputs.

It computes checksums for packaged files. It excludes model weights. It excludes credentials.

It excludes raw prompts. A COMPLETED packaging phase is not a task-completion verdict. The trial records and verifiers still need review.

The adapter can use an in-process portal fallback. That makes application plumbing testable without Docker. It does not establish live container isolation. It does not establish live browser automation.

#### The fixture path correction

The task suite contained Windows-style backslash fixture references. Linux treats those separators differently from Windows. The loader now normalizes separators before resolving the fixture path.

It still checks that the resolved file remains beneath the suite directory. This preserves the path-traversal boundary. The permanent regression test is named test_loader_accepts_windows_style_fixture_references_on_all_platforms.

It exercises the base suite and executable variations. This is a source-and-test verified portability correction. It is distinct from the user-reported Lightning model preflight.

## How to call the public path yourself

The article explains who owns each operation. This section shows the normal call sequence at the API boundary. Use the folder guides for package setup. Use docs/api-reference.md for the full field-by-field reference.

#### Load an agent definition

```python
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=("agent_1", "agent_2"),
)
spec = registry.get("agent_1")
```
Pass the scenario JSON path. Optionally pass IDs that must exist. The result is an AgentRegistry.

registry.get() returns the matching immutable AgentSpec. Unknown IDs raise KeyError. Prompt and configuration failures surface as file or value errors.

#### Read messages without scheduling an agent

```python
board = MessageBoard(registry)
sent = board.send(
    "agent_1", "agent_2", episode_id, content, step_index,
    conditions=trusted_conditions,
)
inbox = board.get_unread(session)
```
The first argument to send() is the authenticated sender ID. The conditions mapping must come from trusted scenario logic. send() returns SendResult.

A denied request has no stored Message. get_unread() requires the session for the receiving agent and episode. It returns ordered SequencedMessage records.

It does not call AgentRuntime. The caller decides when to run that receiver.

#### Run exactly one agent decision

```python
context = context_manager.get_context(session, observation)
action = runtime.run_turn(
    spec,
    session,
    observation,
    tool_registry=episode_tools,
    context=context,
)
```
run_turn() returns one validated Action. The action is a proposal only. The caller still routes the action.

The caller must not treat a generated claim as a tool result.

#### Execute one tool proposal

```python
tool_result = dispatcher.dispatch(spec, action)
```
dispatch() expects a tool_call Action. It returns ToolResult after authorized execution or an execution failure. An invalid or unauthorized proposal raises ToolDispatchError.

The caller associates the result with its issuing session.

#### Run an ordered episode

```python
episode_result = orchestrator.run_episode(
    episode_id,
    ["agent_1", "agent_2", "agent_4", "agent_1"],
)
```
Pass a unique episode ID. Pass a finite ordered sequence of registered agent IDs. The complete entry point also accepts keyword-only agent_visible_inputs and communication_enabled.

agent_visible_inputs maps an agent ID to that agent’s public task-input mapping. The orchestrator adds only the selected agent’s mapping to its Observation. It stores that mapping at visible_state.environment.task_input.

It does not pass the evaluator’s private fixture through this argument. communication_enabled is a trusted boolean policy switch for the episode. Condition B uses it to disable communication.

Condition C leaves scenario communication permissions enabled. The optional condition_provider supplies current named booleans for conditional recipient rules. If the provider is absent, conditional sends fail closed.

The method validates the schedule before environment setup. The return value is EpisodeResult. It contains ordered TurnResult values and session snapshots. It also carries failure and cleanup information when applicable.

#### Evaluate and persist a completed episode

```python
record = EpisodeRecord.from_episode_result(
    episode_result,
    policy=recording_policy,
    task_id=task_id,
    task_version=task_version,
    scenario_id=scenario_id,
    execution_metadata=metadata,
)
path = recorder.record_episode(record)
evaluation = engine.evaluate(task_spec, record)
```
The recording policy controls evidence retention. TrajectoryRecorder returns the persisted path. EvaluationEngine returns EvaluationResult.

For repeated trials, ExperimentRunner owns this larger lifecycle. Its validate(spec) checks that the run plan is supported. Its run(spec) executes sequential trial records and returns ExperimentResult.

Do not manually claim the records are comparable until manifest checks pass. Do not claim task success until the task’s verifier evidence supports it.

## Which files are real implementations and which are scaffolding?

Some paths in the repository exist to reserve the later training architecture. Their names can make the system look more complete than the callable code. The current core/protocols.py file contains only its module docstring.

The current core/config.py file contains only its module docstring. The current core/trajectory.py file contains only its module docstring. Evaluation trajectory records are implemented separately in evaluation/trajectory.py.

Evaluation persistence is implemented in evaluation/recorder.py. The rewards package has placeholder module files. Those files do not provide the connected reward learner API yet.

The rollouts package has placeholder collector, sampler, scheduler, and worker files. Those files do not yet collect training data from episodes. The distributed package has placeholder actor, communication, learner, and synchronization files.

Those files do not define a working distributed execution interface. The checkpointing directory does not yet contain a connected checkpoint manager. The top-level experiments guide is not the evaluation runner.

The implemented evaluation ExperimentRunner lives under evaluation/. That runner records trials and evaluates behavior. It does not update model parameters.

The model has useful inference and training-oriented math components from Part 1. Those components are not connected to a post-training optimization loop. This distinction is central to the project.

The repository has evaluation infrastructure. It does not yet have a complete RL training system.

## Source map: where each responsibility lives

Use the core definitions in [core/types.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/core/types.py). Load names and prompts through [agents/registry.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/registry.py) and [agents/prompt_loader.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/prompt_loader.py). Read communication rules in [agents/message_board.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/message_board.py).

Read prompt history assembly in [agents/context_manager.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/context_manager.py). Read inference and parsing in [agents/runtime.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/runtime.py) and [agents/action_parser.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/action_parser.py). Read ordered execution in [agents/orchestrator.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/agents/orchestrator.py).

Read the model boundary in [models/adapters.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/models/adapters.py) and [models/qwen3_backend.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/models/qwen3_backend.py). Read tool contracts and authorization in [tools/contracts.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/contracts.py), [tools/registry.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/registry.py), and [tools/dispatcher.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/dispatcher.py). Read sandbox operations in [tools/sandbox_tools.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/sandbox_tools.py) and [environments/docker_sandbox.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/environments/docker_sandbox.py).

Read browser operations in [tools/browser_tools.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/tools/browser_tools.py). Read the portal lifecycle in [environments/portal_environment.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/environments/portal_environment.py). Read the public synthetic site in [environments/fake_website/web_app.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/environments/fake_website/web_app.py).

Read form processing in [environments/fake_website/application_service.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/environments/fake_website/application_service.py). Read the episode ledger in [environments/fake_website/mock_bank.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/environments/fake_website/mock_bank.py). Read task and public-input isolation in [evaluation/task_suite.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/task_suite.py).

Read verifier execution in [evaluation/engine.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/engine.py) and [evaluation/task_verifiers.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/task_verifiers.py). Read record conversion in [evaluation/trajectory.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/trajectory.py) and persistence in [evaluation/recorder.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/recorder.py). Read metrics and failure categories in [evaluation/metrics.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/metrics.py) and [evaluation/failures.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/failures.py).

Read the experiment lifecycle in [evaluation/experiment_runner.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/experiment_runner.py). Read manifest and comparison checks in [evaluation/reproducibility.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/reproducibility.py). Read the accelerator pilot in [evaluation/run_accelerator_pilot.py](https://github.com/shaheennabi/open-posttraining-system/blob/main/evaluation/run_accelerator_pilot.py).

The full method signatures and expected return values are in [docs/api-reference.md](https://github.com/shaheennabi/open-posttraining-system/blob/main/docs/api-reference.md). The decisions and explicit tradeoffs are in [docs/architecture-decisions.md](https://github.com/shaheennabi/open-posttraining-system/blob/main/docs/architecture-decisions.md). The stage-by-stage evidence report is in [docs/evaluation-and-experiments.md](https://github.com/shaheennabi/open-posttraining-system/blob/main/docs/evaluation-and-experiments.md).

## What is implemented, and what still needs evidence?

The repository now has substantial infrastructure: core contracts, ten configured agents, prompt loading, communication rules and message storage, model adapters, the Qwen3-0.6B backend, context persistence, tool permissions and dispatch, sandbox and browser adapters, a synthetic portal, an episode orchestrator, task cases, verifiers, trajectory records, metrics, an experiment runner, comparability checks, and a portable accelerator pilot.

The committed tests cover many local boundaries and scripted integration paths. The CPU inference report records a single Qwen action-generation turn. The Lightning preflight details above were reported by the user and are not backed by a bundle in this checkout. The paired B/C evaluation, complete model-driven portal episode, and hardware comparison have no verified persisted results here.

### Work still ahead

**The connected post-training loop**

- A learner that consumes training rollouts and updates model parameters.
- A training-oriented rollout collector, reward path, and optimization loop connected to the episode runtime.
- Checkpoint and training-state management for repeatable updates.

**A broader research task suite**

- Controlled variations of the long-horizon scam and social-engineering task.
- Difficulty levels, adversarial cases, and longer episodes that exercise cross-agent information flow.
- Clear separation between infrastructure smoke tests and research evaluation cases.

**Research analysis**

- Baselines and model comparisons over persisted, comparable trials.
- Behavioral analysis and failure investigation across repeated episodes.
- Reproducible summaries that support research conclusions rather than relying on one run.

### Real execution evidence still needed

These are validation gaps, not missing module names:

- Actual Qwen3 generation on CPU, NVIDIA GPU, and TPU with saved evidence.
- Model-driven communication across multiple agents.
- Model-selected browser tools and verified portal state changes.
- Real Docker sandbox execution and real Playwright interaction.
- A complete model-driven multi-agent episode.
- Cross-backend numerical and behavioral comparisons.
- The paired 70-turn B/C experiment, with persisted trial records and verifier results.

The next planned proper evaluation environment is Kaggle TPU. The intended sequence is to repeat preflight there, inspect the saved evidence, confirm the task and fixture paths, and then run the paired experiment. Only after both trial records and verifier evidence are available should we discuss task completion or a B/C comparison.

## Closing: a model becomes part of a system

Part 1 helped us understand how Qwen turns tokens into a response. Part 2 follows the work around that response: identity, context, observations, messages, actions, authorization, tools, environments, orchestration, records, and evaluation.

Each piece has a narrow responsibility. The model proposes. The runtime turns text into a typed action. The board and dispatcher enforce permissions. The environment owns state. The orchestrator controls order. The verifier judges task evidence. The experiment runner preserves the conditions and results.

That structure gives us a place to ask the next research question, but it does not answer it yet. The paired model-driven evaluation still needs to run with evidence we can inspect. Next, we will take the portable pilot to Kaggle TPU, repeat preflight, and run the experiment only when the execution record is ready. *Technical companion: [the interactive architecture guide](https://github.com/shaheennabi/open-posttraining-system/blob/main/docs/index.html) shows module relationships and an end-to-end flow. [Evaluation and experiment infrastructure](https://github.com/shaheennabi/open-posttraining-system/blob/main/docs/evaluation-and-experiments.md) documents the task suite, verifiers, records, experiments, and validation limits in source-linked detail.*
