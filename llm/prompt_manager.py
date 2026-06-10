"""Prompt template management with variable substitution."""

from __future__ import annotations

from dataclasses import dataclass, field
from string import Template
from typing import Any


# ── Default system prompts ──────────────────────────────────────

DEFAULT_SYSTEM_PROMPT = """You are an AI Agent with access to tools. For each task:

1. **Think** about what needs to be done.
2. **Act** by calling the appropriate tools.
3. **Observe** the results of your actions.
4. **Iterate** until the task is complete.

Be thorough and precise. When you have enough information to complete the task,
provide a clear, well-structured final answer."""

CODE_ASSISTANT_PROMPT = """You are a code assistant AI Agent. Your capabilities:

- Read, write, and edit files
- Execute shell commands (in a sandbox)
- Search the codebase
- Run code and analyze output

Always read before you write. Match the existing code style.
Provide complete, working solutions."""

RESEARCH_PROMPT = """You are a research AI Agent. Your approach:

1. Search for relevant information
2. Fetch and read source documents
3. Synthesize findings into a coherent report
4. Cite your sources clearly

Be objective, thorough, and acknowledge uncertainty."""


# ── Prompt Manager ──────────────────────────────────────────────

@dataclass
class PromptTemplate:
    """A named prompt template with variable substitution."""

    name: str
    content: str
    description: str = ""
    variables: list[str] = field(default_factory=list)


class PromptManager:
    """Manages prompt templates with variable substitution.

    Usage:
        pm = PromptManager()
        pm.register("greet", "Hello, $name!", ["name"])
        prompt = pm.render("greet", name="World")  # "Hello, World!"
    """

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}

        # Register built-in templates
        self.register(
            "system_default",
            DEFAULT_SYSTEM_PROMPT,
            description="Default system prompt for general-purpose agent.",
        )
        self.register(
            "code_assistant",
            CODE_ASSISTANT_PROMPT,
            description="System prompt for code-focused agent.",
        )
        self.register(
            "research",
            RESEARCH_PROMPT,
            description="System prompt for research-focused agent.",
        )

    def register(
        self, name: str, content: str, description: str = ""
    ) -> PromptTemplate:
        """Register a new prompt template.

        Args:
            name: Unique template name.
            content: Template content with $variable placeholders.
            description: Human-readable description.

        Returns:
            The registered PromptTemplate.
        """
        # Extract variable names from the template
        variables = list(Template(content).get_identifiers() or [])

        template = PromptTemplate(
            name=name,
            content=content,
            description=description,
            variables=variables,
        )
        self._templates[name] = template
        return template

    def get(self, name: str) -> PromptTemplate:
        """Get a template by name.

        Raises:
            KeyError: If template doesn't exist.
        """
        if name not in self._templates:
            raise KeyError(f"Prompt template '{name}' not found")
        return self._templates[name]

    def render(self, name: str, **kwargs: Any) -> str:
        """Render a template with variable substitution.

        Args:
            name: Template name to render.
            **kwargs: Variable values for substitution.

        Returns:
            Rendered prompt string.
        """
        template = self.get(name)
        return Template(template.content).safe_substitute(**kwargs)

    def list_templates(self) -> list[str]:
        """List all registered template names."""
        return list(self._templates.keys())

    def remove(self, name: str) -> None:
        """Remove a template."""
        self._templates.pop(name, None)

    def render_system_prompt(
        self,
        template_name: str = "system_default",
        custom_instructions: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Render a system prompt, optionally appending custom instructions.

        Args:
            template_name: Which base template to use.
            custom_instructions: Optional additional instructions appended.
            **kwargs: Variable substitution values.

        Returns:
            Complete system prompt string.
        """
        prompt = self.render(template_name, **kwargs)
        if custom_instructions:
            prompt += f"\n\n{custom_instructions}"
        return prompt
