"""Tool definitions the model sees, in the OpenAI function format that the Groq client accepts, and their dispatcher."""
from app.tools.policy_lookup import PolicyLookup, ToolOutcome  # the lookups the tools call


def policy_tool_schemas() -> list[dict[str, object]]:
    """The two tools, described so the model knows when to use each."""
    return [
        {
            "type": "function",  # the tool kind; Groq expects this exact value
            "function": {
                "name": "list_policy_sections",
                "description": "List the section titles of one HR policy file. Call this before get_policy_section if you do not know the exact title.",
                "parameters": {  # JSON schema for the arguments
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "policy file name, for example leave_policy.md"},
                    },
                    "required": ["source"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_policy_section",
                "description": "Return the full text of one section of an HR policy file. Use the exact section title.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "policy file name, for example leave_policy.md"},
                        "section": {"type": "string", "description": "exact section title, for example Sick Leave"},
                    },
                    "required": ["source", "section"],
                },
            },
        },
    ]


def dispatch(lookup: PolicyLookup, name: str, args: dict[str, str]) -> ToolOutcome:
    """Route a tool name to its lookup. Unknown names return an error text instead of raising."""
    source = str(args.get("source", ""))  # missing arguments become empty strings, which the lookup rejects
    if name == "list_policy_sections":
        return lookup.list_sections(source)
    if name == "get_policy_section":
        return lookup.get_section(source, str(args.get("section", "")))
    return ToolOutcome(text=f"Unknown tool '{name}'.")  # the model asked for something that does not exist