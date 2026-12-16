# Chapter 3 — LLMs and Agents Primer

> **Where we are:** we know the problem (chapter 1) and we have enough finance to know what each agent should be looking at (chapter 2). What we don't yet have is the ability to talk fluently about LLMs, tool use, and multi-agent orchestration.
>
> **Where we're going by the end of this chapter:** you'll be able to (a) explain what an LLM call is, (b) explain how tool use turns an LLM into an agent, (c) compare CrewAI / AutoGen / LangGraph / hand-rolled, and (d) understand why we picked LangGraph. With that, chapter 4 can start designing the actual agents.

## 3.1 What an LLM call actually is

A Large Language Model (LLM) — GPT-4, Claude, Gemini — is a function:

$$f: \text{messages} \rightarrow \text{message}$$

You give it a list of messages (a conversation), it returns one more message (the model's response). At the API level, every "ChatGPT-like" interaction is one HTTP POST to a `/messages` or `/chat/completions` endpoint, with a JSON body that looks roughly like:

```json
{
  "model": "claude-sonnet-4-6",
  "messages": [
    {"role": "system",  "content": "You are a helpful assistant."},
    {"role": "user",    "content": "What's 2+2?"}
  ]
}
```

The response is

```json
{
  "content": "2+2 equals 4."
}
```

**Roles** matter. `system` is the steering message — the persona, rules, output format. `user` and `assistant` alternate. Earlier turns become context for the next turn. The whole conversation is re-sent every call (the LLM is **stateless** — it has no memory between calls; you give it memory by re-sending history).

**Temperature** is a number between 0 and 2 controlling randomness. 0 = deterministic, the same input always returns the same output. >1 = creative / variable. We default to provider defaults (~0.7) for most agents — we want some variation, especially in debate.

**Context window** is the maximum number of tokens (sub-word units, ~4 chars each) the model can see at once. GPT-5.4 has 1M tokens, Claude Sonnet 4.6 has 200k, Gemini 3 Pro has 2M. Stuffing more in is not free — long contexts are slower, more expensive, and degrade recall ("lost in the middle"). One reason for our **multi-agent split**: each agent gets a focused slice of context instead of one giant blob.

**Cost** is per token, billed separately for input and output. Mini/flash models cost cents per million tokens; flagship reasoning models cost dollars. For our pipeline, the cheap-vs-expensive split (`quick_thinking_llm` vs `deep_thinking_llm`) is the dominant cost lever.

**Why LLMs hallucinate.** They are trained to predict plausible next tokens, not true ones. If asked for a fact they don't know, they don't say "I don't know" — they generate something that *sounds* right. Our defence: **tool use** (force them to fetch real data instead of recalling) and **structured output** (force them to commit to a schema the rest of the system can validate).

## 3.2 Tool use: how an LLM becomes an agent

**Without tool use**, an LLM is a chat box. It can summarise, draft, classify — but it can't do anything in the real world.

**With tool use** (also called "function calling"), you tell the model:

> "Here is a list of functions you can call. Each has a name, a description, and a JSON schema for its arguments. If you decide one is needed, return a `tool_call` instead of plain text."

The host application sees the `tool_call`, runs the matching Python function, and feeds the result back as another message. The model continues. Repeat until the model returns plain text (the final answer).

In our codebase the tool definition looks like this ([core_stock_tools.py:6](../../tradingagents/agents/utils/core_stock_tools.py#L6)):

```python
@tool
def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve stock price data (OHLCV) for a given ticker symbol."""
    return route_to_vendor("get_stock_data", symbol, start_date, end_date)
```

The `@tool` decorator (from LangChain) inspects the signature, type hints, and docstring, and turns it into a JSON schema the LLM provider can ingest. When the model emits `tool_call(get_stock_data, {symbol="NVDA", ...})`, the framework invokes the function and sends the return value back.

**An LLM with tool use in a loop is what we call an agent**:

```python
while True:
    response = llm.invoke(messages)
    if not response.tool_calls:
        break
    for call in response.tool_calls:
        result = run_tool(call.name, call.args)
        messages.append(result)
```

That's it. That five-line loop is the conceptual core of every "agentic" framework you've heard of.

## 3.3 Single agent vs. multi-agent

You can solve a lot with one agent. The pattern in §3.2 — LLM + tools + loop — is sufficient for "summarise this PR", "fix this failing test", "extract these fields from this PDF".

**When does one agent break down?**

- **The job needs multiple personas.** A bull case and a bear case are different prompts. If you try to ask one agent to "give me a balanced view", it pulls towards the centre and surfaces neither side strongly.
- **The job has parallelism.** Four analysts (market, social, news, fundamentals) doing independent research could in principle run concurrently. One agent has to serialise.
- **Tool budget gets too big.** When an agent has 25 tools, it picks the wrong one more often. Specialising agents narrows the choice.
- **Context pressure.** Stuffing every fundamentals filing + every news article + every indicator reading into one agent's window blows the budget and triggers "lost in the middle".
- **You want structured handoff.** "The Research Manager produces a typed plan, the Trader consumes it." That's much easier if Research Manager and Trader are separate agents, each with a structured-output schema.

All five of these apply to TradingAgents. So we went multi-agent.

## 3.4 Multi-agent topologies

Once you've decided on multiple agents, the next question is **how do they relate to each other**. The literature has converged on five topologies:

### A. Hierarchical (manager + workers)

A manager agent decomposes the problem and delegates to specialist worker agents. Workers report back; manager synthesises.

**Pro:** clean separation. **Con:** sequential, manager is bottleneck, manager prompt has to know about every worker.

### B. Pipeline (sequential)

Agent A → Agent B → Agent C. Output of one is input of the next. No back-and-forth.

**Pro:** trivial to reason about, easy to checkpoint. **Con:** no debate, no iteration. Errors in early stages cascade.

### C. Debate (two or more agents argue)

Two agents take opposing positions; a third synthesises. Sometimes known as "society of mind" (Minsky) or "multi-agent debate" in the LLM literature.

**Pro:** surfaces both sides, better calibration. **Con:** more LLM calls, potentially infinite loops if not bounded.

### D. Swarm / collaborative

Many peer agents, no hierarchy, message-passing. Used in things like AutoGen GroupChat.

**Pro:** flexible, emergent behaviour. **Con:** hard to reason about, hard to debug, often non-terminating.

### E. Single agent with sub-agents (recursive)

The "main" agent can spawn sub-agents for sub-tasks. Used by Claude Code's `Task` tool, by some Anthropic-published patterns.

**Pro:** elegant recursion. **Con:** complex state, easy to lose context across spawns.

### What we picked: B + A + C

TradingAgents is a hybrid:

1. **Pipeline** for the analysts: Market → Social → News → Fundamentals run in sequence.
2. **Debate** for Bull vs. Bear (and again for Aggressive vs. Conservative vs. Neutral risk).
3. **Hierarchical** synthesis: Research Manager judges the bull/bear debate; Portfolio Manager judges the risk debate.

Why this hybrid rather than a pure topology?

- We need debate to surface both sides (rules out pure pipeline).
- We need hierarchy so a final, structured decision exists (rules out pure swarm).
- We don't want unbounded recursion (rules out pure recursive).

So we picked the combination that the original [TradingAgents paper](https://arxiv.org/abs/2412.20138) proposed and that turned out to work well in practice.

## 3.5 What does an "orchestrator" actually do?

An orchestrator is the framework that runs the agent graph. It handles:

1. **State.** A shared object that flows from agent to agent. (For us, `AgentState` — see [agent_states.py:46](../../tradingagents/agents/utils/agent_states.py#L46).)
2. **Routing.** "After agent A, who runs next?" Sometimes the answer is fixed (A → B). Sometimes it depends on state (if A returned a tool call, run the tool; otherwise advance).
3. **Looping.** "Bull, then Bear, then Bull, then Bear, ... until count >= 2 * max_rounds." The orchestrator manages the counter and the exit condition.
4. **Concurrency.** Optionally, run independent agents in parallel.
5. **Persistence.** Optionally, snapshot state after every node so a crash can resume mid-run.
6. **Streaming.** Stream intermediate state to the UI as the run progresses, instead of returning everything at the end.

In a 200-LoC project you can hand-roll all of this. Past about 5 agents and 3 conditional edges, you don't want to.

## 3.6 The framework landscape

Here is what we evaluated.

### CrewAI

- **Mental model:** a "crew" of agents with roles, goals, and tasks. Tasks are assigned to agents; agents collaborate via message passing.
- **Strength:** very high-level. Demos look great. Easy first-day experience.
- **Weakness:** opinionated. Hard to express the "Bull and Bear loop until N rounds" pattern without fighting the framework. State is implicit, harder to inspect.
- **When you'd pick it:** prototypes, demos, when your agents are interchangeable workers rather than specialists with structured handoff.

### AutoGen

- **Mental model:** Microsoft Research's framework. "GroupChat" of agents that broadcast to each other; a `GroupChatManager` decides who speaks next.
- **Strength:** rich research provenance, supports many patterns including debate.
- **Weakness:** state is hidden in message history, hard to make persistent or resumable. The manager-decides-next-speaker pattern is great for chatbots but awkward for our explicit pipeline.
- **When you'd pick it:** chat-style multi-agent applications where the conversation is the artifact.

### Hand-rolled (a Python loop)

- **Mental model:** write the orchestration yourself.
- **Strength:** total control, no dependency, easy to debug (it's just Python).
- **Weakness:** you re-implement state, routing, looping, checkpointing, retry. Quickly grows past 200 LoC into a worse version of LangGraph.
- **When you'd pick it:** your "graph" has 2 agents and no loops.

### LangGraph (what we picked)

- **Mental model:** a directed graph. **Nodes** are agents (or tools). **Edges** define the routing. Edges can be **conditional** — at runtime, the orchestrator inspects the state and picks the next node. **State** is a typed object (TypedDict / Pydantic) that flows through the graph.
- **Strength:**
  - Explicit graph that you can draw on a whiteboard.
  - Conditional edges trivially express "loop until N rounds" and "if tool_call, go to tools_node".
  - Built-in checkpointers (we use `SqliteSaver`) — a crashed run resumes from the last node.
  - Streaming: `graph.stream()` yields after every node, perfect for the rich-CLI UX.
  - Plays well with LangChain primitives (`@tool`, `bind_tools`, `with_structured_output`) which we already use across providers.
- **Weakness:**
  - The graph DSL has a learning curve (next chapter).
  - "Reducer functions" for state merging are confusing the first time.
  - LangChain's churn — minor versions occasionally break things.

We picked LangGraph because its graph-first model **matches the topology exactly**: our system is a graph with a fixed shape and conditional loops, and that's what LangGraph is designed for.

## 3.7 The minimum LangGraph you need to follow chapter 5

Chapter 5 is the deep-dive. For now, here's the subset.

```python
from langgraph.graph import START, END, StateGraph

# 1. Define a typed state.
class AgentState(TypedDict):
    messages: list
    market_report: str

# 2. Define node functions (each takes state, returns partial update).
def market_analyst_node(state):
    # ... call LLM, fetch tools, etc.
    return {"market_report": "Looks bullish."}

# 3. Build the graph.
workflow = StateGraph(AgentState)
workflow.add_node("Market Analyst", market_analyst_node)
workflow.add_edge(START, "Market Analyst")
workflow.add_edge("Market Analyst", END)

# 4. Compile and run.
graph = workflow.compile()
result = graph.invoke({"messages": [], "market_report": ""})
```

That's a one-agent graph. To add a tool loop:

```python
from langgraph.prebuilt import ToolNode

tools_node = ToolNode([get_stock_data, get_indicators])
workflow.add_node("tools_market", tools_node)

def should_continue(state):
    if state["messages"][-1].tool_calls:
        return "tools_market"
    return END

workflow.add_conditional_edges("Market Analyst", should_continue,
                                ["tools_market", END])
workflow.add_edge("tools_market", "Market Analyst")
```

You're now reading the same shape as our [graph/setup.py](../../tradingagents/graph/setup.py). Chapter 5 will expand on this with the full graph; chapter 4 will design each node first.

## 3.8 Structured output (and why it matters here)

A second LLM capability that turns out to be load-bearing in our design: **structured output**. Instead of the model returning prose, it returns a typed object that conforms to a schema you provide.

```python
from pydantic import BaseModel

class TraderProposal(BaseModel):
    action: str  # "Buy" / "Hold" / "Sell"
    reasoning: str
    entry_price: float | None = None

structured_llm = llm.with_structured_output(TraderProposal)
proposal = structured_llm.invoke("Should I buy NVDA?")
# proposal is a TraderProposal instance, not a string.
```

The provider implements this differently under the hood — OpenAI uses `json_schema` + function-calling, Anthropic uses tool-use, Gemini uses `response_schema`. LangChain hides those differences behind `with_structured_output`.

In our system, the **Research Manager**, the **Trader**, and the **Portfolio Manager** all use structured output. It guarantees:

- Output always has the same fields, regardless of provider or model size.
- Downstream code can `.action` / `.rating` without parsing prose.
- A render helper turns the typed object back into the markdown the rest of the system expects.

The fall-back when a provider doesn't support it is plain `llm.invoke` — see [structured.py](../../tradingagents/agents/utils/structured.py). The pipeline never blocks on a weak provider.

## 3.9 What's next

You now have the conceptual stack:

- LLM = `messages → message`. Stateless. Hallucinates without tools.
- Tool use = LLM + functions + loop. That's an agent.
- Multi-agent = specialised agents + a topology + an orchestrator.
- LangGraph = our orchestrator. Nodes, conditional edges, typed state, checkpoints.
- Structured output = typed responses, validated, provider-agnostic.

Next, in [chapter 4](04_designing_the_agents.md), we walk through designing each of the 11 agents in the order they were added — full prompts, schemas, rationale, failure modes. After that, in chapter 5, we wire them up with LangGraph.

## Learn more

LLM fundamentals (each is a few hours):
- **The Illustrated Transformer** (Jay Alammar) — read once.
- **Attention Is All You Need** (Vaswani et al., 2017) — the original transformer paper.
- **Stanford CS324** (Large Language Models) — lecture notes are free online.
- **Karpathy's "Let's build GPT from scratch"** (YouTube, 2 h) — best single resource.

Agentic patterns:
- **Building Effective Agents** (Anthropic, 2024) — when to use which pattern. Required reading.
- **ReAct: Synergizing Reasoning and Acting in Language Models** (Yao et al., 2022) — the foundational tool-use paper.
- **Reflexion** (Shinn et al., 2023) — the inspiration for our memory/reflection loop.
- **Multi-Agent Debate Improves Reasoning** (Du et al., 2023) — empirical evidence for the bull/bear pattern.

Frameworks:
- **LangGraph docs** ([langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph)) — read the "Quickstart" and "How-tos".
- **CrewAI docs**, **AutoGen docs** — at least skim, so you know what we *didn't* pick and can defend the choice.

This codebase:
- **The TradingAgents paper** (Xiao et al., 2024) — the design we implement.
- **Our [setup.py](../../tradingagents/graph/setup.py)** — the canonical graph wiring we'll dissect in chapter 5.
