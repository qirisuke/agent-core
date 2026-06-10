# agent-core

<div align="center">

**A modular, extensible AI Agent framework implementing the full Perception → Memory → Decision → Action → Environment loop.**

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

## 📖 Overview

`agent-core` is a production-quality Agent framework that implements the complete AI Agent technology stack. It provides modular, pluggable components for each stage of the agent lifecycle, inspired by and referencing internal implementations of systems like Claude Code, OpenClaw, AutoGPT, and MemGPT.

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Agent Loop (agent_loop.py)               │
│                                                              │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐  │
│  │Perception│──▶│  Memory  │──▶│ Decision │──▶│  Action  │  │
│  │          │   │          │   │          │   │          │  │
│  │- Input   │   │- Working │   │- ReAct   │   │- Tools   │  │
│  │- Context │   │- Episodic│   │- PlanExe │   │- Sandbox │  │
│  │- Tokens  │   │- Semantic│   │- ToT     │   │- FileOps │  │
│  │- MultiMd │   │- Compress│   │- Reflect │   │- Web     │  │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘  │
│       ▲                                            │         │
│       │              ┌──────────┐                  │         │
│       └──────────────│Environment│◀────────────────┘         │
│                      │- State   │                            │
│                      │- Feedback│                            │
│                      │- Observe │                            │
│                      │- Reward  │                            │
│                      └──────────┘                            │
└──────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

```python
from agent.core.agent_loop import AgentLoop

# Create an agent with the builder pattern
agent = AgentLoop.builder() \
    .with_model("claude-sonnet-4-6") \
    .with_strategy("react") \
    .with_tools(["read_file", "shell", "web_search"]) \
    .build()

# Run a task
result = await agent.run("Analyze the test coverage of this project")
print(result)
```

## 🧩 Module Overview

| Module | Description | Key Files |
|--------|-------------|-----------|
| **Perception** | Input parsing, context building, token management, multi-modal | `input_parser.py`, `context_builder.py`, `token_manager.py` |
| **Memory** | 3-layer system: Working (RAM), Episodic (history), Semantic (knowledge) | `memory_manager.py`, `working_memory.py`, `episodic_memory.py` |
| **Decision** | 4 reasoning strategies (ReAct, Plan-Execute, ToT, Reflexion) | `reasoning.py`, `planner.py`, `safety_gate.py` |
| **Action** | Tool registry, sandbox execution, file/shell/web/code tools | `tool_registry.py`, `tool_executor.py`, built-in tools |
| **Environment** | State management, feedback loops, observation, reward signals | `state_manager.py`, `feedback_loop.py`, `observation.py` |
| **Orchestration** | Multi-agent patterns: sequential, parallel, debate, hierarchical | `multi_agent.py`, `agent_team.py`, `task_queue.py` |

## 📦 Installation

```bash
# Basic install
pip install -e .

# With all dependencies
pip install -e ".[dev]"
```

## 🔧 Reasoning Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `react` | Reasoning + Acting interleaved | Interactive tasks, tool use |
| `plan_execute` | Plan first, execute steps | Complex multi-step tasks |
| `tree_of_thought` | Explore multiple reasoning paths | Creative/ambiguous problems |
| `reflexion` | Self-critique and improvement | Quality-sensitive generation |

## 🧠 Memory Architecture

```
Working Memory (RAM)     Episodic Memory (SQLite)     Semantic Memory (Vector)
├─ Current messages      ├─ Past summaries            ├─ Knowledge entries
├─ 100K token window     ├─ Temporal retrieval        ├─ Similarity search
├─ Eviction policies     ├─ Importance scoring        ├─ ChromaDB backend
└─ System prompt         └─ Forgetting curves         └─ Keyword fallback
```

## 🛠️ Built-in Tools

| Tool | Description |
|------|-------------|
| `read_file` | Read file contents |
| `write_file` | Write/create files |
| `edit_file` | Find-and-replace editing |
| `delete_file` | Delete files |
| `shell` | Execute shell commands (sandboxed) |
| `web_search` | Search the web |
| `web_fetch` | Fetch and parse URLs |
| `execute_code` | Python/JS code sandbox |

## 🔐 Safety

- **Blocklist**: Always-deny patterns (sudo, rm -rf /, etc.)
- **Allowlist**: Explicitly allowed operations
- **Confirm**: Dangerous operations require user approval
- **Sandbox**: Subprocess isolation for code/shell execution

## 🌐 Multi-Agent Orchestration

```python
from orchestration.multi_agent import MultiAgentOrchestrator

orch = MultiAgentOrchestrator()

# Sequential pipeline
result = await orch.run_sequential([agent_a, agent_b], task)

# Parallel execution
result = await orch.run_parallel([agent_a, agent_b, agent_c], task)

# Debate pattern
result = await orch.run_debate([agent_a, agent_b], topic, rounds=3)

# Hierarchical delegation
result = await orch.run_hierarchical(leader, workers, task)
```

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📁 Project Structure

```
agent-core/
├── agent/
│   ├── core/           # Agent loop, base class, config, state
│   ├── perception/     # Input, context, tokens, multimodal
│   ├── memory/         # Working, episodic, semantic memory
│   ├── decision/       # Reasoning, planning, safety
│   ├── action/         # Tool registry, executor, built-in tools
│   └── environment/    # State, feedback, observation, reward
├── llm/               # LLM client, prompts, tokens, streaming
├── tools/             # Base tool class
├── orchestration/     # Multi-agent, teams, task queues
├── utils/             # Logging, config
├── examples/          # Runnable demos
├── tests/             # Test suite
└── pyproject.toml
```

## 🗺️ Roadmap

- [x] Core agent loop (Perception → Memory → Decision → Action → Environment)
- [x] 3-layer memory system (working, episodic, semantic)
- [x] 4 reasoning strategies (ReAct, Plan-Execute, ToT, Reflexion)
- [x] Tool system with registry, execution, and sandbox
- [x] Multi-agent orchestration (sequential, parallel, debate, hierarchical)
- [x] Safety gate with blocklist/allowlist/confirmation
- [x] Feedback loop with self-correction
- [ ] MCP (Model Context Protocol) server integration
- [ ] Streaming-first agent loop optimization
- [ ] RLHF data collection pipeline
- [ ] GUI agent capabilities (Playwright integration)
- [ ] Edge-optimized runtime (WASM compilation)

## 📄 License

MIT © chengfudiao
