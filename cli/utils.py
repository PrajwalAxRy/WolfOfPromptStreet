import questionary
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Tuple, Dict

from rich.console import Console
from rich.table import Table
from rich import box

from cli.models import AnalystType
from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.llm_clients.model_catalog import get_model_options

console = Console()

TICKER_INPUT_EXAMPLES = "Examples: SPY, CNC.TO, 7203.T, 0700.HK"

# Max concurrent yfinance lookups when validating a batch of tickers.
_VALIDATION_MAX_WORKERS = 8

ANALYST_ORDER = [
    ("Market Analyst", AnalystType.MARKET),
    ("Social Media Analyst", AnalystType.SOCIAL),
    ("News Analyst", AnalystType.NEWS),
    ("Fundamentals Analyst", AnalystType.FUNDAMENTALS),
]


def get_ticker() -> str:
    """Prompt the user to enter a ticker symbol."""
    ticker = questionary.text(
        f"Enter the exact ticker symbol to analyze ({TICKER_INPUT_EXAMPLES}):",
        validate=lambda x: len(x.strip()) > 0 or "Please enter a valid ticker symbol.",
        style=questionary.Style(
            [
                ("text", "fg:green"),
                ("highlighted", "noinherit"),
            ]
        ),
    ).ask()

    if not ticker:
        console.print("\n[red]No ticker symbol provided. Exiting...[/red]")
        exit(1)

    return normalize_ticker_symbol(ticker)


def normalize_ticker_symbol(ticker: str) -> str:
    """Normalize ticker input while preserving exchange suffixes."""
    return ticker.strip().upper()


def select_analysis_mode() -> str:
    """Ask whether to run a single ticker or a batch of tickers.

    Returns ``"single"`` or ``"batch"``.
    """
    choice = questionary.select(
        "Select Analysis Mode:",
        choices=[
            questionary.Choice("Single Ticker", value="single"),
            questionary.Choice("Batch Analysis (multiple tickers)", value="batch"),
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:green noinherit"),
                ("highlighted", "fg:green noinherit"),
                ("pointer", "fg:green noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No analysis mode selected. Exiting...[/red]")
        exit(1)

    return choice


def validate_ticker_exists(ticker: str) -> Tuple[bool, Optional[str]]:
    """Check whether ``ticker`` corresponds to a real, fetchable symbol.

    Uses yfinance (the default vendor) as a live existence check: a ticker is
    considered valid when recent price history is available. Returns a tuple of
    ``(is_valid, display_name)`` where ``display_name`` is a best-effort company
    name (may be ``None``). Any error is treated as invalid (strict check).
    """
    import yfinance as yf

    try:
        handle = yf.Ticker(ticker)
        history = handle.history(period="5d")
        is_valid = history is not None and not history.empty

        if not is_valid:
            # Fall back to fast_info for symbols whose history call is flaky.
            try:
                if handle.fast_info.last_price:
                    is_valid = True
            except Exception:
                is_valid = False

        if not is_valid:
            return False, None

        # Best-effort friendly name; never let a slow/failed lookup block.
        name: Optional[str] = None
        try:
            info = handle.info
            name = info.get("longName") or info.get("shortName")
        except Exception:
            name = None

        return True, name
    except Exception:
        return False, None


def validate_tickers(tickers: List[str]) -> Dict[str, Tuple[bool, Optional[str]]]:
    """Validate multiple tickers concurrently via yfinance.

    Returns a mapping ``{ticker: (is_valid, display_name)}``.
    """
    results: Dict[str, Tuple[bool, Optional[str]]] = {}
    if not tickers:
        return results

    # Silence yfinance's own "possibly delisted / 404" logging while we probe
    # symbols; invalid tickers are expected here and reported via the table.
    import logging

    yf_logger = logging.getLogger("yfinance")
    prev_level = yf_logger.level
    yf_logger.setLevel(logging.CRITICAL)

    workers = min(_VALIDATION_MAX_WORKERS, len(tickers))
    try:
        with console.status(
            "[cyan]Validating tickers via yfinance...[/cyan]", spinner="dots"
        ):
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(validate_ticker_exists, ticker): ticker
                    for ticker in tickers
                }
                for future in as_completed(future_map):
                    ticker = future_map[future]
                    try:
                        results[ticker] = future.result()
                    except Exception:
                        results[ticker] = (False, None)
    finally:
        yf_logger.setLevel(prev_level)

    return results


def _render_validation_table(
    ordered_tickers: List[str],
    results: Dict[str, Tuple[bool, Optional[str]]],
    unsafe: List[str],
) -> None:
    """Print a valid/invalid breakdown of the parsed tickers."""
    table = Table(
        title="Ticker Validation",
        show_header=True,
        header_style="bold magenta",
        box=box.SIMPLE_HEAD,
    )
    table.add_column("Ticker", style="cyan", justify="left")
    table.add_column("Status", justify="center")
    table.add_column("Name", style="white", justify="left")

    for ticker in ordered_tickers:
        is_valid, name = results.get(ticker, (False, None))
        status = "[green]valid[/green]" if is_valid else "[red]invalid[/red]"
        table.add_row(ticker, status, name or "")

    for ticker in unsafe:
        table.add_row(ticker, "[red]invalid (unsafe symbol)[/red]", "")

    console.print(table)


def _parse_ticker_list(raw: str) -> Tuple[List[str], List[str]]:
    """Parse comma-separated input into ``(candidates, unsafe)``.

    ``candidates`` is the de-duplicated, normalized list of path-safe symbols
    (order preserved); ``unsafe`` holds symbols rejected by
    ``safe_ticker_component``.
    """
    candidates: List[str] = []
    unsafe: List[str] = []
    seen = set()

    for part in raw.split(","):
        symbol = normalize_ticker_symbol(part)
        if not symbol:
            continue
        try:
            safe_ticker_component(symbol)
        except ValueError:
            if symbol not in unsafe:
                unsafe.append(symbol)
            continue
        if symbol not in seen:
            seen.add(symbol)
            candidates.append(symbol)

    return candidates, unsafe


def get_batch_tickers() -> List[str]:
    """Prompt for comma-separated tickers, validate them, and confirm the list.

    Re-prompts until every entered ticker is valid (and path-safe), then asks
    the user to confirm before returning the de-duplicated, normalized list.
    """
    previous = ""
    while True:
        raw = questionary.text(
            f"Enter ticker symbols separated by commas ({TICKER_INPUT_EXAMPLES}):",
            default=previous,
            validate=lambda x: len(x.strip()) > 0
            or "Please enter at least one ticker symbol.",
            style=questionary.Style(
                [
                    ("text", "fg:green"),
                    ("highlighted", "noinherit"),
                ]
            ),
        ).ask()

        if raw is None:
            console.print("\n[red]No tickers provided. Exiting...[/red]")
            exit(1)

        previous = raw
        candidates, unsafe = _parse_ticker_list(raw)

        if not candidates and not unsafe:
            console.print("[red]No ticker symbols found in input. Please try again.[/red]")
            continue

        results = validate_tickers(candidates)
        valid = [t for t in candidates if results.get(t, (False, None))[0]]
        invalid = [t for t in candidates if not results.get(t, (False, None))[0]]

        _render_validation_table(candidates, results, unsafe)

        if invalid or unsafe or not valid:
            bad = invalid + unsafe
            console.print(
                f"[yellow]{len(bad)} ticker(s) are invalid: "
                f"{', '.join(bad)}. Please edit your list.[/yellow]"
            )
            # Pre-fill the prompt with the symbols that passed to ease editing.
            previous = ", ".join(valid) if valid else raw
            continue

        console.print(
            f"[green]All {len(valid)} ticker(s) are valid:[/green] {', '.join(valid)}"
        )
        proceed = questionary.confirm(
            f"Proceed with batch analysis of these {len(valid)} ticker(s)?",
            default=True,
        ).ask()

        if proceed:
            return valid

        # User declined; let them refine the list rather than exit outright.
        previous = ", ".join(valid)


def get_analysis_date() -> str:
    """Prompt the user to enter a date in YYYY-MM-DD format."""
    import re
    from datetime import datetime

    def validate_date(date_str: str) -> bool:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            return False
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
            return True
        except ValueError:
            return False

    date = questionary.text(
        "Enter the analysis date (YYYY-MM-DD):",
        validate=lambda x: validate_date(x.strip())
        or "Please enter a valid date in YYYY-MM-DD format.",
        style=questionary.Style(
            [
                ("text", "fg:green"),
                ("highlighted", "noinherit"),
            ]
        ),
    ).ask()

    if not date:
        console.print("\n[red]No date provided. Exiting...[/red]")
        exit(1)

    return date.strip()


def select_analysts() -> List[AnalystType]:
    """Select analysts using an interactive checkbox."""
    choices = questionary.checkbox(
        "Select Your [Analysts Team]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in ANALYST_ORDER
        ],
        instruction="\n- Press Space to select/unselect analysts\n- Press 'a' to select/unselect all\n- Press Enter when done",
        validate=lambda x: len(x) > 0 or "You must select at least one analyst.",
        style=questionary.Style(
            [
                ("checkbox-selected", "fg:green"),
                ("selected", "fg:green noinherit"),
                ("highlighted", "noinherit"),
                ("pointer", "noinherit"),
            ]
        ),
    ).ask()

    if not choices:
        console.print("\n[red]No analysts selected. Exiting...[/red]")
        exit(1)

    return choices


def select_research_depth() -> int:
    """Select research depth using an interactive selection."""

    # Define research depth options with their corresponding values
    DEPTH_OPTIONS = [
        ("Shallow - Quick research, few debate and strategy discussion rounds", 1),
        ("Medium - Middle ground, moderate debate rounds and strategy discussion", 3),
        ("Deep - Comprehensive research, in depth debate and strategy discussion", 5),
    ]

    choice = questionary.select(
        "Select Your [Research Depth]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in DEPTH_OPTIONS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:yellow noinherit"),
                ("highlighted", "fg:yellow noinherit"),
                ("pointer", "fg:yellow noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No research depth selected. Exiting...[/red]")
        exit(1)

    return choice


def _fetch_openrouter_models() -> List[Tuple[str, str]]:
    """Fetch available models from the OpenRouter API."""
    import requests
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
        resp.raise_for_status()
        models = resp.json().get("data", [])
        return [(m.get("name") or m["id"], m["id"]) for m in models]
    except Exception as e:
        console.print(f"\n[yellow]Could not fetch OpenRouter models: {e}[/yellow]")
        return []


def select_openrouter_model() -> str:
    """Select an OpenRouter model from the newest available, or enter a custom ID."""
    models = _fetch_openrouter_models()

    choices = [questionary.Choice(name, value=mid) for name, mid in models[:5]]
    choices.append(questionary.Choice("Custom model ID", value="custom"))

    choice = questionary.select(
        "Select OpenRouter Model (latest available):",
        choices=choices,
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style([
            ("selected", "fg:magenta noinherit"),
            ("highlighted", "fg:magenta noinherit"),
            ("pointer", "fg:magenta noinherit"),
        ]),
    ).ask()

    if choice is None or choice == "custom":
        return questionary.text(
            "Enter OpenRouter model ID (e.g. google/gemma-4-26b-a4b-it):",
            validate=lambda x: len(x.strip()) > 0 or "Please enter a model ID.",
        ).ask().strip()

    return choice


def _prompt_custom_model_id() -> str:
    """Prompt user to type a custom model ID."""
    return questionary.text(
        "Enter model ID:",
        validate=lambda x: len(x.strip()) > 0 or "Please enter a model ID.",
    ).ask().strip()


def _select_model(provider: str, mode: str) -> str:
    """Select a model for the given provider and mode (quick/deep)."""
    if provider.lower() == "openrouter":
        return select_openrouter_model()

    if provider.lower() == "azure":
        return questionary.text(
            f"Enter Azure deployment name ({mode}-thinking):",
            validate=lambda x: len(x.strip()) > 0 or "Please enter a deployment name.",
        ).ask().strip()

    choice = questionary.select(
        f"Select Your [{mode.title()}-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in get_model_options(provider, mode)
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print(f"\n[red]No {mode} thinking llm engine selected. Exiting...[/red]")
        exit(1)

    if choice == "custom":
        return _prompt_custom_model_id()

    return choice


def select_shallow_thinking_agent(provider) -> str:
    """Select shallow thinking llm engine using an interactive selection."""
    return _select_model(provider, "quick")


def select_deep_thinking_agent(provider) -> str:
    """Select deep thinking llm engine using an interactive selection."""
    return _select_model(provider, "deep")

def select_llm_provider() -> tuple[str, str | None]:
    """Select the LLM provider and its API endpoint."""
    # (display_name, provider_key, base_url)
    PROVIDERS = [
        ("OpenAI", "openai", "https://api.openai.com/v1"),
        ("Google", "google", None),
        ("Anthropic", "anthropic", "https://api.anthropic.com/"),
        ("Gateway Anthropic (Internal Gateway)", "gateway_anthropic", None),
        ("Gateway OpenAI (Internal Gateway)", "gateway_openai", None),
        ("xAI", "xai", "https://api.x.ai/v1"),
        ("DeepSeek", "deepseek", "https://api.deepseek.com"),
        ("Qwen", "qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        ("GLM", "glm", "https://open.bigmodel.cn/api/paas/v4/"),
        ("OpenRouter", "openrouter", "https://openrouter.ai/api/v1"),
        ("Azure OpenAI", "azure", None),
        ("Ollama", "ollama", "http://localhost:11434/v1"),
    ]

    choice = questionary.select(
        "Select your LLM Provider:",
        choices=[
            questionary.Choice(display, value=(provider_key, url))
            for display, provider_key, url in PROVIDERS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()
    
    if choice is None:
        console.print("\n[red]No LLM provider selected. Exiting...[/red]")
        exit(1)

    provider, url = choice
    return provider, url


def ask_openai_reasoning_effort() -> str:
    """Ask for OpenAI reasoning effort level.

    GPT-5.x supports none/low/medium/high/xhigh; xhigh is the deepest
    reasoning level (highest latency/cost), recommended for complex agentic
    workflows. Older models that don't support a level will reject it at the
    provider, so each user picks one appropriate to their chosen model.
    """
    choices = [
        questionary.Choice("Extra High / xhigh (Deepest reasoning, GPT-5.x)", "xhigh"),
        questionary.Choice("High (More thorough)", "high"),
        questionary.Choice("Medium (Default)", "medium"),
        questionary.Choice("Low (Faster)", "low"),
    ]
    return questionary.select(
        "Select Reasoning Effort:",
        choices=choices,
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()


def ask_anthropic_effort() -> str | None:
    """Ask for Anthropic effort level.

    Controls token usage and response thoroughness on Claude 4.5+ models.
    xhigh and max require Opus 4.7+ (4.8 supports the full ladder).
    """
    return questionary.select(
        "Select Effort Level:",
        choices=[
            questionary.Choice("xhigh - Best for agentic/coding tasks (recommended for TradingAgents)", "xhigh"),
            questionary.Choice("High - Complex reasoning, default API level", "high"),
            questionary.Choice("Medium - Balanced speed and quality", "medium"),
            questionary.Choice("Low - Fastest, cheapest, simple tasks", "low"),
            questionary.Choice("Max - Absolute maximum reasoning (Opus 4.6+ only)", "max"),
        ],
        style=questionary.Style([
            ("selected", "fg:cyan noinherit"),
            ("highlighted", "fg:cyan noinherit"),
            ("pointer", "fg:cyan noinherit"),
        ]),
    ).ask()


def ask_gemini_thinking_config() -> str | None:
    """Ask for Gemini thinking configuration.

    Returns thinking_level: "high" or "minimal".
    Client maps to appropriate API param based on model series.
    """
    return questionary.select(
        "Select Thinking Mode:",
        choices=[
            questionary.Choice("Enable Thinking (recommended)", "high"),
            questionary.Choice("Minimal/Disable Thinking", "minimal"),
        ],
        style=questionary.Style([
            ("selected", "fg:green noinherit"),
            ("highlighted", "fg:green noinherit"),
            ("pointer", "fg:green noinherit"),
        ]),
    ).ask()


def ask_effort_for_provider(provider: str) -> str | None:
    """Ask for the effort/thinking level appropriate to ``provider``.

    Dispatches to the provider-specific effort prompt and returns a single
    effort string (or ``None`` for providers without an effort dial). The
    caller maps this value onto the provider-specific config key for the
    relevant thinking role (quick or deep).
    """
    provider_lower = provider.lower()
    if provider_lower == "google":
        return ask_gemini_thinking_config()
    if provider_lower in ("openai", "gateway_openai"):
        return ask_openai_reasoning_effort()
    if provider_lower in ("anthropic", "gateway_anthropic"):
        return ask_anthropic_effort()
    return None


def ask_output_language() -> str:
    """Ask for report output language."""
    choice = questionary.select(
        "Select Output Language:",
        choices=[
            questionary.Choice("English (default)", "English"),
            questionary.Choice("Chinese (中文)", "Chinese"),
            questionary.Choice("Japanese (日本語)", "Japanese"),
            questionary.Choice("Korean (한국어)", "Korean"),
            questionary.Choice("Hindi (हिन्दी)", "Hindi"),
            questionary.Choice("Spanish (Español)", "Spanish"),
            questionary.Choice("Portuguese (Português)", "Portuguese"),
            questionary.Choice("French (Français)", "French"),
            questionary.Choice("German (Deutsch)", "German"),
            questionary.Choice("Arabic (العربية)", "Arabic"),
            questionary.Choice("Russian (Русский)", "Russian"),
            questionary.Choice("Custom language", "custom"),
        ],
        style=questionary.Style([
            ("selected", "fg:yellow noinherit"),
            ("highlighted", "fg:yellow noinherit"),
            ("pointer", "fg:yellow noinherit"),
        ]),
    ).ask()

    if choice == "custom":
        return questionary.text(
            "Enter language name (e.g. Turkish, Vietnamese, Thai, Indonesian):",
            validate=lambda x: len(x.strip()) > 0 or "Please enter a language name.",
        ).ask().strip()

    return choice
