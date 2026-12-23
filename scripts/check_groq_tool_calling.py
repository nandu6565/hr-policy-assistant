"""One-off check: does the configured Groq model return structured tool calls? Not part of the app."""
import sys  # exit code for the shell: 0 on pass, 1 on fail

from langchain_core.messages import HumanMessage  # the user turn we send to the model
from langchain_core.tools import tool  # turns a Python function into a tool schema the model can read
from langchain_groq import ChatGroq  # the same chat model class the app uses

from app.core import get_settings  # reads GROQ_API_KEY and the model name from .env


@tool
def get_policy_section_titles(source: str) -> str:
    """Return the section titles of a policy file, for example leave_policy.md."""
    return "Sick Leave, Annual Leave"  # canned answer: this check tests the call, not the data


def main() -> int:
    """Send one question that should trigger the tool, then report what the model returned."""
    settings = get_settings()  # validated settings, including the API key from .env
    llm = ChatGroq(
        model=settings.groq_model,  # the model name the app uses
        api_key=settings.groq_api_key,  # the key as a secret value
        temperature=0,  # deterministic, so the check is repeatable
    )
    bound = llm.bind_tools([get_policy_section_titles])  # attach the tool schema to every request
    reply = bound.invoke(
        [HumanMessage(content="Which sections does leave_policy.md have? Use the tool.")]
    )
    print("tool_calls:", reply.tool_calls)  # the structured calls the model asked for
    if not reply.tool_calls:  # the model answered in plain text instead
        print("FAIL: the model answered in text instead of calling the tool")
        return 1
    call = reply.tool_calls[0]  # the first requested call
    print("PASS: tool", call["name"], "args", call["args"])
    return 0


if __name__ == "__main__":
    sys.exit(main())  # the exit code tells the shell whether the check passed