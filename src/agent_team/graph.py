from typing import TypedDict

from anthropic import Anthropic
from langgraph.graph import END, START, StateGraph


# 1. STATE: the shared notebook every agent reads and writes.
class TeamState(TypedDict, total=False):
    issue: str  # the GitHub issue text (input)
    verdict: str  # "ok" or "too_big" (written by the Lead)
    plan: str  # the Lead's plan for the engineer


client = Anthropic()  # finds ANTHROPIC_API_KEY in .env by itself

# 2. PROMPT: the Lead's job description.
LEAD_PROMPT = """You are the lead engineer of a small team working on martablog,
a Next.js + Supabase blog. Read the issue.
If it is too big for one small pull request (about 200 changed lines),
start your answer with VERDICT: too_big and suggest how to split it.
Otherwise start with VERDICT: ok and write a short numbered plan for the engineer."""


# 3. NODE: an agent is just a function: read state, think, return updates.
def lead(state: TeamState) -> dict:
    reply = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=800,
        system=LEAD_PROMPT,
        messages=[{"role": "user", "content": state["issue"]}],
    )
    text =     text = "".join(block.text for block in reply.content if block.type == "text")
    verdict = "too_big" if "VERDICT: too_big" in text else "ok"
    return {"verdict": verdict, "plan": text}


# 4. GRAPH: the wiring. Today: start → lead → end.
builder = StateGraph(TeamState)
builder.add_node("lead", lead)
builder.add_edge(START, "lead")
builder.add_edge("lead", END)
graph = builder.compile()