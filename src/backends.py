"""
run_agent(): one fresh session of a model with the robot's tools, on the
backend named for it. There is no guessing from the model's name: the backend
is always named (run_sessions.py --backend, the batch files' backend column).

    ollama        a local Ollama model with vision        ollama_vision_agent.py
    openai        OpenAI's Responses API                  openai_agent.py
    openrouter    OpenRouter (google/gemini-4-neon)       openrouter_agent.py
    gemini        Google's Gemini API                     gemini_agent.py
    claude        the claude command (Claude Code)        claude_agent.py

Every backend but ollama calls a paid service: run_sessions.py asks before the
first session it sends to one.

Every backend takes the same things and gives back an AgentRun (agent_run.py):
the task's text, the picture the opening message comes with (or None), the
tool server to start and which of its tools the model may call. The ollama
backend also takes its own settings (ollama=...).
"""

import importlib

from agent_run import AgentRun

OLLAMA = "ollama"
MODULES = {OLLAMA: "ollama_vision_agent", "openai": "openai_agent", "openrouter": "openrouter_agent",
           "gemini": "gemini_agent", "claude": "claude_agent"}
BACKENDS = tuple(MODULES)
PAID = tuple(name for name in BACKENDS if name != OLLAMA)


def module_of(backend: str):
    """The backend's module, imported only when used: each needs its own packages and keys."""
    if backend not in MODULES:
        raise ValueError(f"no backend {backend!r}: one of {', '.join(BACKENDS)}")
    return importlib.import_module(MODULES[backend])


def run_agent(backend: str, model: str, effort: str, text: str, picture: bytes | None, **session) -> AgentRun:
    """session: server, server_name, tools, server_env, server_python, max_turns, timeout_seconds,
    and for ollama its settings as ollama=..."""
    return module_of(backend).run_agent(text, picture, model=model, effort=effort, **session)
