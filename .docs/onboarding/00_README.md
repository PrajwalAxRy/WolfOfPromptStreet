# Developer Onboarding & Architecture Guide

Welcome to **TradingAgents** — a multi-agent LLM framework that turns a ticker symbol and a date into a structured trading recommendation by simulating an entire trading desk: analysts, researchers, a research manager, a trader, risk debators, and a portfolio manager.

This guide is the canonical training material for every new joiner. Read it once, end to end, and you should be able to:

1. **Run the project locally** and explain what each step does.
2. **Draw the agent topology from memory** and name each agent's role.
3. **Locate the prompt, tools, and code for any given agent in under a minute.**
4. **Explain — to a non-technical PM — what financial decisions the system is making and on what basis.**
5. **Open a PR that adds a new tool, agent, or prompt change without senior review for "where does this go".**

## How this guide is organised

The guide is **a chronological walkthrough of how the project was built**. Each chapter picks up where the previous one left off, introducing concepts at the moment they first become necessary instead of front-loading theory. You should feel like you are sitting next to the original author, watching decisions get made in the order they were made.

For each major design decision (architecture, framework, retrieval strategy, agent topology, etc.) we follow the same pattern:

> **first principles → industry evolution → our choice → why**

When a topic is too deep to teach inline (transformers, options Greeks, LangGraph internals), the chapter ends with a **"Learn more" checklist** — papers, blog posts, courses you should work through if you want to go further.

## Reading path

| # | File | What you'll learn | Approx. read time |
|---|------|------------------|-------------------|
| 00 | [00_README.md](00_README.md) | This index. The learning path and how to navigate the guide. | 5 min |
| 01 | [01_planning.md](01_planning.md) | Why this project exists, who the user is, what success looks like, and a survey of the alternatives. | 20 min |
| 02 | [02_finance_for_devs.md](02_finance_for_devs.md) | Just-in-time finance primer — only what the rest of the guide assumes. | 60 min |
| 03 | [03_llms_and_agents_primer.md](03_llms_and_agents_primer.md) | From "what is an LLM" → tool use → single agent → multi-agent. Why we picked LangGraph. | 60 min |
| 04 | [04_designing_the_agents.md](04_designing_the_agents.md) | Walk-through of designing each of the 11 agents in the order they were added. The full prompts, schemas, and rationale. | 90 min |
| 05 | [05_orchestration_with_langgraph.md](05_orchestration_with_langgraph.md) | Wiring the agents together. The shared `AgentState`, conditional routing, checkpointing. | 45 min |
| 06 | [06_data_and_tools.md](06_data_and_tools.md) | The 9 tools. Vendor abstraction. Permission matrix. Rate limits. | 30 min |
| 07 | [07_rag_and_memory.md](07_rag_and_memory.md) | Build up from plain RAG → chunking → embeddings → reranking → agentic/Graph RAG, then explain the memory log. | 60 min |
| 08 | [08_llm_providers_and_routing.md](08_llm_providers_and_routing.md) | Why we abstract providers. Model catalog. Provider-specific quirks. LLM gateway. | 30 min |
| 09 | [09_codebase_tour.md](09_codebase_tour.md) | Annotated directory tree. The 10–15 hot files you'll touch 90% of the time. | 30 min |
| 10 | [10_running_and_testing.md](10_running_and_testing.md) | Dev setup, first successful local run, the CLI, the test layout, smoke scripts. | 30 min |
| 11 | [11_first_pr_walkthrough.md](11_first_pr_walkthrough.md) | A worked example: add a new tool end-to-end with tests and PR hygiene. | 45 min |
| 12 | [12_debugging_playbook.md](12_debugging_playbook.md) | Agent loops, tool failures, structured-output errors, checkpoint issues, cost blow-ups. | 30 min |
| 13 | [13_deployment.md](13_deployment.md) | Packaging, Docker, environment configuration, secrets, what production looks like today. | 20 min |
| 14 | [14_future_plans.md](14_future_plans.md) | Three technical and three financial improvements with rationale. The roadmap a new hire could pick from. | 20 min |

**Total**: ~9–10 hours of focused reading. Spread it across a week. Take breaks. Run the project at the end of chapter 10 before reading chapters 11–14.

## Pre-requisites

You should already be comfortable with:

- **Python 3.10+**: classes, async/await, typing, packaging, virtual environments.
- **Git** and basic open-source workflow (PRs, branches, code review).
- **The shell** (bash or zsh on macOS/Linux, or Git Bash / WSL on Windows).

You do **not** need prior experience with:

- Multi-agent orchestration frameworks (LangGraph, CrewAI, AutoGen, etc.).
- Quantitative finance or trading.
- LLM provider SDKs (OpenAI, Anthropic, Google).
- Vector databases or RAG.

The guide teaches what you need.

## How to ask questions

- **Stuck on something inside the codebase?** Open a PR with the question in the description and tag a senior engineer. We'd rather review a half-baked PR than answer the same Slack question twice.
- **Stuck on something inside this guide?** Edit the chapter — every page is a markdown file in [docs/onboarding/](.). If something was unclear to you, it will be unclear to the next hire too. Open a PR.
- **Stuck on finance?** [02_finance_for_devs.md](02_finance_for_devs.md) is the canonical primer. If a concept isn't there and you needed it, add it.

## A note on the "first principles → our choice" style

You will see, repeatedly, this kind of section structure:

> ### Why we use Graph RAG
>
> Plain RAG works like this: …
>
> The next iteration was chunking. The trade-off is …
>
> Then came reranking, which adds …
>
> Agentic RAG generalises this further by …
>
> **Graph RAG** solves the specific problem that …
>
> **Why we chose Graph RAG**: in our case, the dominant retrieval pattern is …

This is intentional. The point of the guide is not just to tell you what we built — it is to show you the decision tree, so that when you face the next decision you can navigate it on your own.

## Conventions used in the guide

- **File and line references** are clickable: [trading_graph.py:50](../../tradingagents/graph/trading_graph.py#L50).
- **Mermaid** for diagrams.
- **LaTeX** for formulas, e.g. $\text{Sharpe} = \dfrac{E[R_p - R_f]}{\sigma_p}$.
- **Tables** for inventories: agent rosters, tool catalogs, permission matrices.
- **"Learn more" checklists** end deep-dive sections with curated external resources.

## When you finish

Two things to do on day one of "actually shipping":

1. **Run the project end-to-end** with your own ticker (chapter 10).
2. **Open one tiny PR** — fix a typo in this guide, tighten a docstring, add a missing test marker. The point is to learn the workflow, not the size of the change.

Now turn to [01_planning.md](01_planning.md) and let's start at the beginning.
