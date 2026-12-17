import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import TypedDict

from anthropic import Anthropic
from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


# 1. STATE: the shared notebook every agent reads and writes.
class TeamState(TypedDict, total=False):
    issue_number: int  # the GitHub issue to work on (the only input)
    title: str  # issue title, fetched from GitHub
    issue: str  # issue text, fetched from GitHub
    work_type: str  # feat, fix, test or chore (decided by the Lead)
    verdict: str  # "ok" or "too_big"
    plan: str  # the Lead's plan for the engineer
    branch: str  # e.g. feat/1-delete-own-comments
    changes: str  # the engineer's report
    feedback: str  # Carl's answer: "approve" or instructions


client = Anthropic()  # finds ANTHROPIC_API_KEY in .env by itself
REPO = Path.home() / "martablog"
GITHUB_REPO = "Carlhe4/martablog"

# 2. PROMPTS: each agent's job description.
LEAD_PROMPT = """You are the lead engineer of a small team working on martablog,
a Next.js + Supabase blog. Read the issue. Start your answer with two lines:
VERDICT: ok   or   VERDICT: too_big
TYPE: feat, fix, test or chore
If it needs more than about 50 changed lines or more than 2 files, the verdict is
too_big: suggest how to split it. Otherwise the verdict is ok: write a short
numbered plan for the engineer."""

ENGINEER_PROMPT = """You are the engineer on the martablog team (Next.js 16 + Supabase).
Follow the lead's plan. Make the smallest change that solves the issue.
Read AGENTS.md before changing Next.js code. Never open .env files.
Do not add dependencies. Do not commit or push.
Run `npm run lint` and `npx tsc --noEmit` before you finish.
If the plan is wrong or a decision is needed, do not edit: explain why and propose an alternative.
When done, summarise what you changed, file by file."""


# 3. HELPERS: plain code, no AI.
def fetch_issue(number: int) -> tuple[str, str]:
    out = subprocess.run(
        ["gh", "issue", "view", str(number), "--repo", GITHUB_REPO, "--json", "title,body"],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    return data["title"], data["body"]


def branch_name(state: TeamState) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", state["title"].lower()).strip("-")[:40].strip("-")
    return f"{state['work_type']}/{state['issue_number']}-{slug}"


def prepare_branch(branch: str) -> None:
    exists = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", branch]
    ).returncode == 0
    cmd = ["switch", branch] if exists else ["switch", "-c", branch, "main"]
    subprocess.run(["git", "-C", str(REPO), *cmd], check=True)


# 4. NODES: the agents.
def lead(state: TeamState) -> dict:
    title, body = fetch_issue(state["issue_number"])
    reply = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=800,
        system=LEAD_PROMPT,
        messages=[{"role": "user", "content": f"Issue #{state['issue_number']}: {title}\n\n{body}"}],
    )
    text = "".join(block.text for block in reply.content if block.type == "text")
    verdict = "too_big" if "VERDICT: too_big" in text else "ok"
    match = re.search(r"TYPE:\s*(feat|fix|test|chore)", text)
    work_type = match.group(1) if match else "feat"
    return {"title": title, "issue": body, "work_type": work_type, "verdict": verdict, "plan": text}


async def engineer(state: TeamState) -> dict:
    branch = state.get("branch") or branch_name(state)
    await asyncio.to_thread(prepare_branch, branch)
    prompt = state["plan"]
    if state.get("feedback"):  # later passes: include its last report and Carl's decision
        prompt += (
            f"\n\nYour previous report:\n{state['changes']}"
            f"\n\nCarl's decision:\n{state['feedback']}"
        )
    options = ClaudeAgentOptions(
        cwd=str(REPO),
        system_prompt=ENGINEER_PROMPT,
        allowed_tools=["Read", "Glob", "Grep", "Edit", "Write",
                       "Bash(npm run lint:*)", "Bash(npx tsc:*)", "Bash(npx eslint:*)"],
        permission_mode="acceptEdits",
        model="claude-haiku-5-5",
        max_turns=30,
    )
    summary = ""
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            summary = message.result or ""
    return {"branch": branch, "changes": summary}


# HUMAN: the graph pauses here until Carl answers in Studio.
def human(state: TeamState) -> dict:
    answer = interrupt({
        "branch": state["branch"],
        "changes": state["changes"],
        "question": "Type 'approve' to finish, or write instructions for the engineer.",
    })
    if isinstance(answer, dict):  # Studio may send a small object instead of plain text
        answer = next(iter(answer.values()), "")
    return {"feedback": str(answer)}


# ROUTING: who goes next.
def after_lead(state: TeamState) -> str:
    return "engineer" if state["verdict"] == "ok" else END


def after_human(state: TeamState) -> str:
    return END if state["feedback"].strip().lower() == "approve" else "engineer"


# 5. GRAPH: start → lead → engineer ⇄ human → end.
builder = StateGraph(TeamState)
builder.add_node("lead", lead)
builder.add_node("engineer", engineer)
builder.add_node("human", human)
builder.add_edge(START, "lead")
builder.add_conditional_edges("lead", after_lead, ["engineer", END])
builder.add_edge("engineer", "human")
builder.add_conditional_edges("human", after_human, ["engineer", END])
graph = builder.compile()