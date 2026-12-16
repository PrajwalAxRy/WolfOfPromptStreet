# Chapter 7 — RAG and Memory

> **Where we are:** the agents have data (chapter 6), they synthesise into a decision (chapter 5). Each run is independent. Nothing carries forward.
>
> **Where we're going by the end of this chapter:** you'll know (a) what RAG actually is and the spectrum of approaches, (b) why we *don't* use embedding-based RAG today, (c) how the memory log works, (d) what gets injected into the Portfolio Manager prompt, and (e) when the picture should change.

## 7.1 What RAG actually is

**RAG** — Retrieval-Augmented Generation — is the umbrella name for any system where you fetch relevant context from an external store and inject it into the prompt before generation. The pattern in pseudocode:

```python
def answer(question):
    relevant_chunks = retrieve(question, knowledge_base)   # the R
    prompt = build_prompt(question, relevant_chunks)        # the augment
    return llm.invoke(prompt)                               # the generation
```

Three reasons to do this instead of just stuffing everything into the prompt:

1. **The knowledge base is too big** to fit in the context window.
2. **The knowledge base changes often** — easier to update a vector store than to retrain or refine-tune the model.
3. **You want provenance** — "where did this fact come from?" is a query against the retrieval store.

## 7.2 The retrieval spectrum

Not all RAG looks the same. The progression people typically walk through:

### Tier 0: No retrieval

Stuff the whole knowledge base into the prompt. Works only when "whole knowledge base" fits in 200k tokens. Surprisingly often the right answer.

### Tier 1: Keyword retrieval (BM25, full-text)

Treat the question as a keyword query, return top-k matching chunks. Fast, explainable, no embeddings, decades of library support (Lucene, Whoosh, ripgrep). Bad at synonyms, paraphrase, and questions that don't share vocabulary with the answer.

### Tier 2: Embedding-based retrieval (semantic search)

Convert each chunk to a vector via an embedding model (OpenAI `text-embedding-3-small`, Sentence Transformers, etc.). Convert the question to a vector. Return the chunks whose vectors are closest to the question vector by cosine similarity. Solves the synonym/paraphrase problem.

A short embedding aside — you need this for chapter 14 even if not today:

> An embedding is a function $E: \text{text} \rightarrow \mathbb{R}^d$ (typically $d \in \{384, 768, 1536, 3072\}$) trained so semantically similar texts produce vectors with high cosine similarity. The model has learned this by being trained on (query, document) pairs from a large corpus, with a contrastive objective. The output is a dense vector — every dimension is non-zero, contains a "feature" the model has decided matters. You don't get to interpret the dimensions; you only get to compare.

The retrieval store is a **vector database** (Chroma, Pinecone, pgvector, FAISS) that supports approximate-nearest-neighbour queries in sublinear time.

### Tier 3: Hybrid retrieval

Run BM25 *and* embedding retrieval in parallel; combine results with reciprocal-rank fusion. Strictly better than either alone for most workloads. Slightly more code.

### Tier 4: Reranking

After retrieval, re-score the top-N candidates with a cross-encoder (a smaller LLM that scores `(query, candidate)` pairs directly rather than via independent embeddings). Cheap improvement on relevance at the top of the list.

### Tier 5: Agentic RAG / GraphRAG

The agent decides what to retrieve, in what order, with what query rewrites. The store is a graph rather than a flat chunk list — entities, relationships, paths between them. Microsoft's GraphRAG paper is the canonical reference.

This is a lot of progression, and the temptation when designing a new system is to jump straight to tier 4 or 5. Resist that.

## 7.3 What TradingAgents actually uses

**Tier 0 with curated injection.** No vector store, no embedding model, no chunking. Why?

The "knowledge base" we want to retrieve from is **the system's own past decisions for this ticker**. It's not Wikipedia, it's not a million PDFs. Concretely:

- After 100 runs across 30 tickers, the memory log contains ~100 entries, each ~500 tokens.
- For any new run on ticker T, the relevant entries are: (a) past decisions on T, (b) recent cross-ticker lessons.
- "Past decisions on T" is a deterministic filter on the ticker field. No semantic similarity needed.
- "Recent cross-ticker lessons" is "the most recent N entries, regardless of ticker". Also deterministic.

So the retrieval is **two list slices**:

```python
same  = [e for e in entries if e.ticker == T][-5:]
cross = [e for e in entries if e.ticker != T][-3:]
```

That is RAG tier 0 + curation. It fits the workload exactly. An embedding model would add cost, latency, infrastructure (a vector store), and embedding-drift maintenance — for a corpus that fits in one markdown file and has trivially structured access patterns.

Chapter 14 lists "switch to embedding-based retrieval over reflections" as future work, but **only when the memory log gets big enough that scanning it on every run becomes the bottleneck**. Today it isn't.

## 7.4 The memory log file format

One markdown file at `~/.tradingagents/memory/trading_memory.md` (override with `TRADINGAGENTS_MEMORY_LOG_PATH`). Entries are separated by an HTML-comment delimiter:

```markdown
[2026-04-01 | NVDA | Buy | pending]

DECISION:
**Rating**: Buy
**Confidence**: 0.7
... full PM markdown ...

<!-- ENTRY_END -->

[2026-03-15 | NVDA | Overweight | +12.4% | +5.1% | 17d]

DECISION:
... full PM markdown ...

REFLECTION:
The Buy call was directionally correct (alpha +5.1%). The thesis on data-centre demand held up with hyperscaler capex guidance.  Next time, weight insider-selling signals less strongly when they coincide with a broad-tape rally.

<!-- ENTRY_END -->
```

Tag-line format: `[date | ticker | rating | raw_return | alpha | holding_days]`. For pending entries, slots 4–6 collapse to the literal string `pending`.

Why `<!-- ENTRY_END -->` as the separator? Because:

- It survives accidental prose containing `---`, `===`, or other Markdown fences (LLM output sometimes contains those).
- HTML comments are invisible when the file is rendered in any markdown viewer.
- It's deterministic to split on (`text.split(self._SEPARATOR)`) without regex.

Why one big markdown file rather than one file per entry, or a SQLite table?

- **Greppable.** A human can `grep '| NVDA |'` and read every NVDA decision the system has ever made.
- **Diff-friendly.** If you commit it to a git repo, every run produces a clean append diff.
- **Atomic write is easy.** Write to `.tmp`, `os.replace()` — done. No transaction protocol needed.

The atomicity matters. A crash mid-write to a JSON or SQLite file can corrupt every prior entry. The temp-file-and-rename idiom in `update_with_outcome` ([memory.py:160-163](../../tradingagents/agents/utils/memory.py#L160-L163)) guarantees that the on-disk file is either fully the old content or fully the new content — never partial.

## 7.5 The two-phase lifecycle

Each entry goes through two phases. The split exists because **we don't know whether a decision was right until enough trading days have passed to measure return**.

### Phase A: Pending entry written at end of run

After `propagate(...)` finishes, the orchestrator calls `memory_log.store_decision(...)` ([memory.py:31](../../tradingagents/agents/utils/memory.py#L31)):

```python
def store_decision(self, ticker, trade_date, final_trade_decision):
    # Idempotency: skip if a pending entry for this date already exists
    if pending_entry_for(trade_date, ticker) in file:
        return
    rating = parse_rating(final_trade_decision)
    tag = f"[{trade_date} | {ticker} | {rating} | pending]"
    entry = f"{tag}\n\nDECISION:\n{final_trade_decision}{self._SEPARATOR}"
    open(self._log_path, "a").write(entry)
```

Notice the **idempotency guard** — if you re-run the same `(ticker, date)` pair, no duplicate pending entry is created. Combined with checkpoint resume (chapter 5), this means crashes and re-runs are safe.

### Phase B: Resolution at the start of the *next* run for the same ticker

When `propagate("NVDA", ...)` runs, the very first thing it does is `_resolve_pending_entries("NVDA")` ([trading_graph.py:229](../../tradingagents/graph/trading_graph.py#L229)). For each pending NVDA entry:

1. **Fetch the realised return.** Look up the close price on the trade date and on today (or last available); compute the simple return.
2. **Fetch SPY's return** over the same window. Subtract — this is the **alpha**.
3. **Skip if the price isn't available yet** — the trade date might be too recent (ticker hasn't traded enough days) or the ticker might be delisted. Pending entries that can't be resolved stay pending, retried on the next run.
4. **Generate a reflection.** Pass the original decision + the realised return + the alpha to the `Reflector` ([reflection.py:31](../../tradingagents/graph/reflection.py#L31)), which uses the *quick* LLM (cheap; only 2–4 sentences). Prompt:

   > You are a trading analyst reviewing your own past decision now that the outcome is known. Write exactly 2–4 sentences of plain prose (no bullets, no headers, no markdown). Cover in order: 1. Was the directional call correct? (cite the alpha figure) 2. Which part of the investment thesis held or failed? 3. One concrete lesson to apply to the next similar analysis.

5. **Atomically rewrite.** Replace the pending tag line with the resolved tag (with return figures), append a `REFLECTION:` section, write to a `.tmp` file, `os.replace()` into place.

All resolutions for a single run are batched into one atomic write via `batch_update_with_outcomes` ([memory.py:165](../../tradingagents/agents/utils/memory.py#L165)). One disk write per run, regardless of how many pending entries get resolved.

**Why same-ticker only?** Because we can avoid scanning every ticker's price history every run. Cross-ticker resolution would be cheap *per entry* but quadratic in (tickers × runs). Scoping resolution to the ticker we're actively running keeps the cost bounded.

Trade-off: an entry for AAPL stays pending until AAPL is re-run. If you run 30 different tickers each once, the memory log is 30 pending entries with no reflections. If you re-run NVDA daily, every NVDA entry resolves promptly.

## 7.6 The Reflexion influence

This pattern is straight out of the [Reflexion paper](https://arxiv.org/abs/2303.11366) (Shinn et al., 2023): an agent that, after each task, generates a verbal reflection on what went wrong and stores it for future tasks. The paper shows this dramatically improves performance on multi-trial tasks.

What we adapt:

- **Trigger.** Reflexion triggers reflection on every action; we trigger only on closed trades (where realised outcome is known). Cheaper, more accurate signal.
- **Storage.** Reflexion uses an in-context memory string. We persist to disk so reflections survive across processes and across days.
- **Retrieval.** Reflexion always passes all prior reflections. We pass the most recent N same-ticker plus N cross-ticker — bounded so a year of decisions doesn't blow the prompt.

What we don't take from Reflexion: their multi-trial loop, where the agent *retries the same task* after reflecting. We do single-shot trading decisions; the "retry" would be the next trading day.

## 7.7 What gets injected into the prompt

`get_past_context(ticker, n_same=5, n_cross=3)` ([memory.py:71](../../tradingagents/agents/utils/memory.py#L71)) returns a formatted string that's threaded through `Propagator.create_initial_state` ([propagation.py:18](../../tradingagents/graph/propagation.py#L18)) into `state["past_context"]`, which the Portfolio Manager reads ([portfolio_manager.py:35](../../tradingagents/agents/managers/portfolio_manager.py#L35)):

```python
past_context = state.get("past_context", "")
context_block = (
    f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
    if past_context
    else ""
)
```

The shape of the injected block:

```
Past analyses of NVDA (most recent first):

[2026-03-15 | NVDA | Overweight | +12.4% | +5.1% | 17d]
DECISION: ...full PM markdown...
REFLECTION: The Buy call was directionally correct (alpha +5.1%) ...

[2026-02-08 | NVDA | Hold | -2.1% | -3.4% | 30d]
DECISION: ...
REFLECTION: ...

Recent cross-ticker lessons:

[2026-04-22 | AMD | Underweight | -8.2%]
The earnings-miss thesis played out; data-centre weakness was the mechanism, not gaming. Apply: when chip-cycle bears converge, weight DC capex more heavily than gaming TAM.

[2026-04-10 | INTC | Sell | -15.7%]
...
```

Two things to notice:

- **Same-ticker entries get the full DECISION + REFLECTION** ([memory.py:284-292](../../tradingagents/agents/utils/memory.py#L284-L292)). Maximum signal for the case where the past decision is most directly relevant.
- **Cross-ticker entries get just the REFLECTION line**, or a 300-char preview of the decision if no reflection yet ([memory.py:294-300](../../tradingagents/agents/utils/memory.py#L294-L300)). Cheaper, broader.

This asymmetry is a token-economy decision. Same-ticker context is worth ~3000 tokens. Cross-ticker context is worth ~600 tokens. Together, the past-context block is bounded at ~3600 tokens — well under any context limit, leaves room for the analyst reports, the debate transcript, and the PM's response.

**Why only the Portfolio Manager gets the past context?** Three reasons:

1. **Token efficiency.** Injecting it into every analyst would multiply the cost by ~5x for marginal gain.
2. **Preventing anchor.** The analysts should look at the *current* data without prior conclusions biasing their reads. If the Bull researcher saw "we said Buy last time", the bull case would be subtly more confident than warranted.
3. **PM is the synthesiser.** The Portfolio Manager is the one agent whose job is "given everything, what's the call?" — past outcomes are exactly the kind of input the PM should weigh.

## 7.8 Pruning

When `memory_log_max_entries` is set in the config ([default_config.py:13](../../tradingagents/default_config.py#L13)), `_apply_rotation` ([memory.py:221](../../tradingagents/agents/utils/memory.py#L221)) keeps only the most recent N **resolved** entries. Pending entries are never pruned (they still represent unfinished work). Default is `None` (no rotation).

Set this in long-running deployments where the file would otherwise grow indefinitely.

## 7.9 The decision-rating extractor

The tag line in each entry includes a rating field. That comes from `parse_rating(final_trade_decision)` ([rating.py](../../tradingagents/agents/utils/rating.py)):

```python
_RATING_LABEL_RE = re.compile(r"rating.*?[:\-][\s*]*(\w+)", re.IGNORECASE)
```

It's a regex over the rendered Portfolio Manager output, looking for `**Rating**: Buy`-style lines. Default if not found: `Hold`.

This is the same parser used in `signal_processing.py` (chapter 5). One source of truth for "what did the system actually decide", used by both the memory log and the CLI's return value.

## 7.10 Why no embeddings *yet*

Three things would need to be true before embeddings paid off:

1. **Reflections grow past ~50 per ticker.** Beyond that, "the most recent 5" loses too much. Semantic retrieval would surface the *most relevant* 5, not the most recent 5.
2. **Cross-ticker lessons are queryable by topic.** Today they're "most recent N regardless of topic". Embeddings would let us say "find past lessons about earnings-miss responses" when this run smells like one.
3. **You're willing to take an embedding call per run** as a cost trade-off.

Until then, the deterministic curated injection is the right call. See [chapter 14](14_future_plans.md) for a sketch of the embedding-based version.

## 7.11 What's next

The agents fetch data, debate, decide; the system remembers. We've been hand-waving about "the LLM" — but there are a dozen providers and they all behave differently. How do we keep the rest of the codebase agnostic? That's the next chapter.

Turn to [08_llm_providers_and_routing.md](08_llm_providers_and_routing.md).

## Learn more

- **Reflexion** (Shinn et al., 2023) — the paper behind our pattern.
- **Lost in the Middle** (Liu et al., 2023) — why long contexts degrade and why curated retrieval beats stuffing.
- **Microsoft GraphRAG** — when the knowledge base is a graph rather than a chunk list.
- **The "RAG is dead" / "RAG is fine" debate** — read both sides; the answer is nuanced.
- **`requests-cache`** and **`pgvector`** — the libraries you'd reach for if you wanted to add real embedding RAG.
