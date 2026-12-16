from typing import Optional
import datetime
import json
import threading
import typer
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import wraps
from rich.console import Console
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
load_dotenv(".env.enterprise", override=False)
from rich.panel import Panel
from rich.spinner import Spinner
from rich.live import Live
from rich.columns import Columns
from rich.markdown import Markdown
from rich.layout import Layout
from rich.text import Text
from rich.table import Table
from collections import deque
import time
from rich.tree import Tree
from rich import box
from rich.align import Align
from rich.rule import Rule

from tradingagents.graph.trading_graph import (
    AnalysisTimeoutError,
    TradingAgentsGraph,
    derive_decision_label,
)
from tradingagents.default_config import DEFAULT_CONFIG
from cli.models import AnalystType
from cli.utils import *
from cli.announcements import fetch_announcements, display_announcements
from tradingagents.graph.stats import StatsCallbackHandler, format_run_stats_markdown
from tradingagents.reporting import batch_summary as batch_summary_mod

console = Console()

app = typer.Typer(
    name="TradingAgents",
    help="TradingAgents CLI: Multi-Agents LLM Financial Trading Framework",
    add_completion=True,  # Enable shell completion
)


# Create a deque to store recent messages with a maximum length
class MessageBuffer:
    # Fixed teams that always run (not user-selectable)
    FIXED_AGENTS = {
        "Research Team": ["Bull Researcher", "Bear Researcher", "Research Manager"],
        "Trading Team": ["Trader"],
        "Risk Management": ["Aggressive Analyst", "Neutral Analyst", "Conservative Analyst"],
        "Portfolio Management": ["Portfolio Manager"],
    }

    # Analyst name mapping
    ANALYST_MAPPING = {
        "market": "Market Analyst",
        "social": "Social Analyst",
        "news": "News Analyst",
        "fundamentals": "Fundamentals Analyst",
    }

    # Report section mapping: section -> (analyst_key for filtering, finalizing_agent)
    # analyst_key: which analyst selection controls this section (None = always included)
    # finalizing_agent: which agent must be "completed" for this report to count as done
    REPORT_SECTIONS = {
        "market_report": ("market", "Market Analyst"),
        "sentiment_report": ("social", "Social Analyst"),
        "news_report": ("news", "News Analyst"),
        "fundamentals_report": ("fundamentals", "Fundamentals Analyst"),
        "investment_plan": (None, "Research Manager"),
        "trader_investment_plan": (None, "Trader"),
        "final_trade_decision": (None, "Portfolio Manager"),
    }

    def __init__(self, max_length=100):
        self.messages = deque(maxlen=max_length)
        self.tool_calls = deque(maxlen=max_length)
        self.current_report = None
        self.final_report = None  # Store the complete final report
        self.agent_status = {}
        self.current_agent = None
        self.report_sections = {}
        self.selected_analysts = []
        self._processed_message_ids = set()

    def init_for_analysis(self, selected_analysts):
        """Initialize agent status and report sections based on selected analysts.

        Args:
            selected_analysts: List of analyst type strings (e.g., ["market", "news"])
        """
        self.selected_analysts = [a.lower() for a in selected_analysts]

        # Build agent_status dynamically
        self.agent_status = {}

        # Add selected analysts
        for analyst_key in self.selected_analysts:
            if analyst_key in self.ANALYST_MAPPING:
                self.agent_status[self.ANALYST_MAPPING[analyst_key]] = "pending"

        # Add fixed teams
        for team_agents in self.FIXED_AGENTS.values():
            for agent in team_agents:
                self.agent_status[agent] = "pending"

        # Build report_sections dynamically
        self.report_sections = {}
        for section, (analyst_key, _) in self.REPORT_SECTIONS.items():
            if analyst_key is None or analyst_key in self.selected_analysts:
                self.report_sections[section] = None

        # Reset other state
        self.current_report = None
        self.final_report = None
        self.current_agent = None
        self.messages.clear()
        self.tool_calls.clear()
        self._processed_message_ids.clear()

    def get_completed_reports_count(self):
        """Count reports that are finalized (their finalizing agent is completed).

        A report is considered complete when:
        1. The report section has content (not None), AND
        2. The agent responsible for finalizing that report has status "completed"

        This prevents interim updates (like debate rounds) from counting as completed.
        """
        count = 0
        for section in self.report_sections:
            if section not in self.REPORT_SECTIONS:
                continue
            _, finalizing_agent = self.REPORT_SECTIONS[section]
            # Report is complete if it has content AND its finalizing agent is done
            has_content = self.report_sections.get(section) is not None
            agent_done = self.agent_status.get(finalizing_agent) == "completed"
            if has_content and agent_done:
                count += 1
        return count

    def add_message(self, message_type, content):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.messages.append((timestamp, message_type, content))

    def add_tool_call(self, tool_name, args):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.tool_calls.append((timestamp, tool_name, args))

    def update_agent_status(self, agent, status):
        if agent in self.agent_status:
            self.agent_status[agent] = status
            self.current_agent = agent

    def update_report_section(self, section_name, content):
        if section_name in self.report_sections:
            self.report_sections[section_name] = content
            self._update_current_report()

    def _update_current_report(self):
        # For the panel display, only show the most recently updated section
        latest_section = None
        latest_content = None

        # Find the most recently updated section
        for section, content in self.report_sections.items():
            if content is not None:
                latest_section = section
                latest_content = content
               
        if latest_section and latest_content:
            # Format the current section for display
            section_titles = {
                "market_report": "Market Analysis",
                "sentiment_report": "Social Sentiment",
                "news_report": "News Analysis",
                "fundamentals_report": "Fundamentals Analysis",
                "investment_plan": "Research Team Decision",
                "trader_investment_plan": "Trading Team Plan",
                "final_trade_decision": "Portfolio Management Decision",
            }
            self.current_report = (
                f"### {section_titles[latest_section]}\n{latest_content}"
            )

        # Update the final complete report
        self._update_final_report()

    def _update_final_report(self):
        report_parts = []

        # Analyst Team Reports - use .get() to handle missing sections
        analyst_sections = ["market_report", "sentiment_report", "news_report", "fundamentals_report"]
        if any(self.report_sections.get(section) for section in analyst_sections):
            report_parts.append("## Analyst Team Reports")
            if self.report_sections.get("market_report"):
                report_parts.append(
                    f"### Market Analysis\n{self.report_sections['market_report']}"
                )
            if self.report_sections.get("sentiment_report"):
                report_parts.append(
                    f"### Social Sentiment\n{self.report_sections['sentiment_report']}"
                )
            if self.report_sections.get("news_report"):
                report_parts.append(
                    f"### News Analysis\n{self.report_sections['news_report']}"
                )
            if self.report_sections.get("fundamentals_report"):
                report_parts.append(
                    f"### Fundamentals Analysis\n{self.report_sections['fundamentals_report']}"
                )

        # Research Team Reports
        if self.report_sections.get("investment_plan"):
            report_parts.append("## Research Team Decision")
            report_parts.append(f"{self.report_sections['investment_plan']}")

        # Trading Team Reports
        if self.report_sections.get("trader_investment_plan"):
            report_parts.append("## Trading Team Plan")
            report_parts.append(f"{self.report_sections['trader_investment_plan']}")

        # Portfolio Management Decision
        if self.report_sections.get("final_trade_decision"):
            report_parts.append("## Portfolio Management Decision")
            report_parts.append(f"{self.report_sections['final_trade_decision']}")

        self.final_report = "\n\n".join(report_parts) if report_parts else None


def create_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="main"),
        Layout(name="footer", size=3),
    )
    layout["main"].split_column(
        Layout(name="upper", ratio=3), Layout(name="analysis", ratio=5)
    )
    layout["upper"].split_row(
        Layout(name="progress", ratio=2), Layout(name="messages", ratio=3)
    )
    return layout


def format_tokens(n):
    """Format token count for display."""
    if n >= 1000:
        return f"{n/1000:.1f}k"
    return str(n)


def update_display(layout, buffer, spinner_text=None, stats_handler=None, start_time=None):
    # Header with welcome message
    layout["header"].update(
        Panel(
            "[bold green]Welcome to TradingAgents CLI[/bold green]\n"
            "[dim]© [Tauric Research](https://github.com/TauricResearch)[/dim]",
            title="Welcome to TradingAgents",
            border_style="green",
            padding=(1, 2),
            expand=True,
        )
    )

    # Progress panel showing agent status
    progress_table = Table(
        show_header=True,
        header_style="bold magenta",
        show_footer=False,
        box=box.SIMPLE_HEAD,  # Use simple header with horizontal lines
        title=None,  # Remove the redundant Progress title
        padding=(0, 2),  # Add horizontal padding
        expand=True,  # Make table expand to fill available space
    )
    progress_table.add_column("Team", style="cyan", justify="center", width=20)
    progress_table.add_column("Agent", style="green", justify="center", width=20)
    progress_table.add_column("Status", style="yellow", justify="center", width=20)

    # Group agents by team - filter to only include agents in agent_status
    all_teams = {
        "Analyst Team": [
            "Market Analyst",
            "Social Analyst",
            "News Analyst",
            "Fundamentals Analyst",
        ],
        "Research Team": ["Bull Researcher", "Bear Researcher", "Research Manager"],
        "Trading Team": ["Trader"],
        "Risk Management": ["Aggressive Analyst", "Neutral Analyst", "Conservative Analyst"],
        "Portfolio Management": ["Portfolio Manager"],
    }

    # Filter teams to only include agents that are in agent_status
    teams = {}
    for team, agents in all_teams.items():
        active_agents = [a for a in agents if a in buffer.agent_status]
        if active_agents:
            teams[team] = active_agents

    for team, agents in teams.items():
        # Add first agent with team name
        first_agent = agents[0]
        status = buffer.agent_status.get(first_agent, "pending")
        if status == "in_progress":
            spinner = Spinner(
                "dots", text="[blue]in_progress[/blue]", style="bold cyan"
            )
            status_cell = spinner
        else:
            status_color = {
                "pending": "yellow",
                "completed": "green",
                "error": "red",
            }.get(status, "white")
            status_cell = f"[{status_color}]{status}[/{status_color}]"
        progress_table.add_row(team, first_agent, status_cell)

        # Add remaining agents in team
        for agent in agents[1:]:
            status = buffer.agent_status.get(agent, "pending")
            if status == "in_progress":
                spinner = Spinner(
                    "dots", text="[blue]in_progress[/blue]", style="bold cyan"
                )
                status_cell = spinner
            else:
                status_color = {
                    "pending": "yellow",
                    "completed": "green",
                    "error": "red",
                }.get(status, "white")
                status_cell = f"[{status_color}]{status}[/{status_color}]"
            progress_table.add_row("", agent, status_cell)

        # Add horizontal line after each team
        progress_table.add_row("─" * 20, "─" * 20, "─" * 20, style="dim")

    layout["progress"].update(
        Panel(progress_table, title="Progress", border_style="cyan", padding=(1, 2))
    )

    # Messages panel showing recent messages and tool calls
    messages_table = Table(
        show_header=True,
        header_style="bold magenta",
        show_footer=False,
        expand=True,  # Make table expand to fill available space
        box=box.MINIMAL,  # Use minimal box style for a lighter look
        show_lines=True,  # Keep horizontal lines
        padding=(0, 1),  # Add some padding between columns
    )
    messages_table.add_column("Time", style="cyan", width=8, justify="center")
    messages_table.add_column("Type", style="green", width=10, justify="center")
    messages_table.add_column(
        "Content", style="white", no_wrap=False, ratio=1
    )  # Make content column expand

    # Combine tool calls and messages
    all_messages = []

    # Add tool calls
    for timestamp, tool_name, args in buffer.tool_calls:
        formatted_args = format_tool_args(args)
        all_messages.append((timestamp, "Tool", f"{tool_name}: {formatted_args}"))

    # Add regular messages
    for timestamp, msg_type, content in buffer.messages:
        content_str = str(content) if content else ""
        if len(content_str) > 200:
            content_str = content_str[:197] + "..."
        all_messages.append((timestamp, msg_type, content_str))

    # Sort by timestamp descending (newest first)
    all_messages.sort(key=lambda x: x[0], reverse=True)

    # Calculate how many messages we can show based on available space
    max_messages = 12

    # Get the first N messages (newest ones)
    recent_messages = all_messages[:max_messages]

    # Add messages to table (already in newest-first order)
    for timestamp, msg_type, content in recent_messages:
        # Format content with word wrapping
        wrapped_content = Text(content, overflow="fold")
        messages_table.add_row(timestamp, msg_type, wrapped_content)

    layout["messages"].update(
        Panel(
            messages_table,
            title="Messages & Tools",
            border_style="blue",
            padding=(1, 2),
        )
    )

    # Analysis panel showing current report
    if buffer.current_report:
        layout["analysis"].update(
            Panel(
                Markdown(buffer.current_report),
                title="Current Report",
                border_style="green",
                padding=(1, 2),
            )
        )
    else:
        layout["analysis"].update(
            Panel(
                "[italic]Waiting for analysis report...[/italic]",
                title="Current Report",
                border_style="green",
                padding=(1, 2),
            )
        )

    # Footer with statistics
    # Agent progress - derived from agent_status dict
    agents_completed = sum(
        1 for status in buffer.agent_status.values() if status == "completed"
    )
    agents_total = len(buffer.agent_status)

    # Report progress - based on agent completion (not just content existence)
    reports_completed = buffer.get_completed_reports_count()
    reports_total = len(buffer.report_sections)

    # Build stats parts
    stats_parts = [f"Agents: {agents_completed}/{agents_total}"]

    # LLM and tool stats from callback handler
    if stats_handler:
        stats = stats_handler.get_stats()
        stats_parts.append(f"LLM: {stats['llm_calls']}")
        stats_parts.append(f"Tools: {stats['tool_calls']}")

        # Token display with graceful fallback
        if stats["tokens_in"] > 0 or stats["tokens_out"] > 0:
            tokens_str = f"Tokens: {format_tokens(stats['tokens_in'])}\u2191 {format_tokens(stats['tokens_out'])}\u2193"
        else:
            tokens_str = "Tokens: --"
        stats_parts.append(tokens_str)

    stats_parts.append(f"Reports: {reports_completed}/{reports_total}")

    # Elapsed time
    if start_time:
        elapsed = time.time() - start_time
        elapsed_str = f"\u23f1 {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        stats_parts.append(elapsed_str)

    stats_table = Table(show_header=False, box=None, padding=(0, 2), expand=True)
    stats_table.add_column("Stats", justify="center")
    stats_table.add_row(" | ".join(stats_parts))

    layout["footer"].update(Panel(stats_table, border_style="grey50"))


def create_question_box(title, prompt, default=None):
    """Build a boxed questionnaire panel for a single selection step."""
    box_content = f"[bold]{title}[/bold]\n"
    box_content += f"[dim]{prompt}[/dim]"
    if default:
        box_content += f"\n[dim]Default: {default}[/dim]"
    return Panel(box_content, border_style="blue", padding=(1, 2))


# Providers that expose an effort / thinking-level dial in the CLI.
_EFFORT_PROVIDERS = ("google", "openai", "gateway_openai", "anthropic", "gateway_anthropic")


def _announce_and_ask_effort(provider, role_label):
    """Print an effort question box (when applicable) and prompt for it.

    Returns the chosen effort string, or ``None`` for providers without an
    effort dial (in which case nothing is printed).
    """
    if provider.lower() not in _EFFORT_PROVIDERS:
        return None
    console.print(
        create_question_box(
            f"{role_label} Effort",
            f"Configure the effort / thinking level for {provider}",
        )
    )
    return ask_effort_for_provider(provider)


def _effort_config_key(provider):
    """Map a provider to the legacy effort config key it uses, or ``None``."""
    p = (provider or "").lower()
    if p == "google":
        return "google_thinking_level"
    if p in ("openai", "gateway_openai"):
        return "openai_reasoning_effort"
    if p in ("anthropic", "gateway_anthropic"):
        return "anthropic_effort"
    return None


def show_welcome():
    """Render the ASCII welcome banner and any remote announcements (once)."""
    with open(Path(__file__).parent / "static" / "welcome.txt", "r", encoding="utf-8") as f:
        welcome_ascii = f.read()

    welcome_content = f"{welcome_ascii}\n"
    welcome_content += "[bold green]TradingAgents: Multi-Agents LLM Financial Trading Framework - CLI[/bold green]\n\n"
    welcome_content += "[bold]Workflow Steps:[/bold]\n"
    welcome_content += "I. Analyst Team → II. Research Team → III. Trader → IV. Risk Management → V. Portfolio Management\n\n"
    welcome_content += (
        "[dim]Built by [Tauric Research](https://github.com/TauricResearch)[/dim]"
    )

    welcome_box = Panel(
        welcome_content,
        border_style="green",
        padding=(1, 2),
        title="Welcome to TradingAgents",
        subtitle="Multi-Agents LLM Financial Trading Framework",
    )
    console.print(Align.center(welcome_box))
    console.print()
    console.print()  # Add vertical space before announcements

    # Fetch and display announcements (silent on failure)
    announcements = fetch_announcements()
    display_announcements(console, announcements)


def gather_shared_config():
    """Collect the analysis configuration shared by every ticker in a run.

    Covers the analysis date, output language, analysts, research depth, LLM
    provider, and provider-specific thinking settings. The ticker(s) are
    collected separately (see ``run_analysis``).
    """
    # Analysis date
    default_date = datetime.datetime.now().strftime("%Y-%m-%d")
    console.print(
        create_question_box(
            "Analysis Date",
            "Enter the analysis date (YYYY-MM-DD)",
            default_date,
        )
    )
    analysis_date = get_analysis_date()

    # Output language
    console.print(
        create_question_box(
            "Output Language",
            "Select the language for analyst reports and final decision",
        )
    )
    output_language = ask_output_language()

    # Select analysts
    console.print(
        create_question_box(
            "Analysts Team", "Select your LLM analyst agents for the analysis"
        )
    )
    selected_analysts = select_analysts()
    console.print(
        f"[green]Selected analysts:[/green] {', '.join(analyst.value for analyst in selected_analysts)}"
    )

    # Research depth
    console.print(
        create_question_box("Research Depth", "Select your research depth level")
    )
    selected_research_depth = select_research_depth()

    # Quick-thinking LLM: choose provider (family) -> exact model -> effort.
    console.print(
        create_question_box(
            "Quick-Thinking LLM",
            "Select the provider for quick-thinking (fast, high-volume) tasks",
        )
    )
    quick_provider, quick_backend_url = select_llm_provider()
    quick_model = select_shallow_thinking_agent(quick_provider)
    quick_effort = _announce_and_ask_effort(quick_provider, "Quick-Thinking")

    # Deep-thinking LLM: an independent provider (family) -> model -> effort.
    console.print(
        create_question_box(
            "Deep-Thinking LLM",
            "Select the provider for deep-thinking (analysis, debate) tasks",
        )
    )
    deep_provider, deep_backend_url = select_llm_provider()
    deep_model = select_deep_thinking_agent(deep_provider)
    deep_effort = _announce_and_ask_effort(deep_provider, "Deep-Thinking")

    return {
        "analysis_date": analysis_date,
        "analysts": selected_analysts,
        "research_depth": selected_research_depth,
        # Per-role provider / model / effort (quick and deep are independent).
        "quick_think_provider": quick_provider.lower(),
        "quick_think_backend_url": quick_backend_url,
        "shallow_thinker": quick_model,
        "quick_think_effort": quick_effort,
        "deep_think_provider": deep_provider.lower(),
        "deep_think_backend_url": deep_backend_url,
        "deep_thinker": deep_model,
        "deep_think_effort": deep_effort,
        # Legacy single-provider keys (mirror the quick role) so older display
        # / config code keeps working. The graph prefers the per-role keys.
        "llm_provider": quick_provider.lower(),
        "backend_url": quick_backend_url,
        "output_language": output_language,
    }


def get_ticker():
    """Get ticker symbol from user input."""
    return typer.prompt("", default="SPY")


def get_analysis_date():
    """Get the analysis date from user input."""
    while True:
        date_str = typer.prompt(
            "", default=datetime.datetime.now().strftime("%Y-%m-%d")
        )
        try:
            # Validate date format and ensure it's not in the future
            analysis_date = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            if analysis_date.date() > datetime.datetime.now().date():
                console.print("[red]Error: Analysis date cannot be in the future[/red]")
                continue
            return date_str
        except ValueError:
            console.print(
                "[red]Error: Invalid date format. Please use YYYY-MM-DD[/red]"
            )


def save_report_to_disk(final_state, ticker: str, save_path: Path, stats: Optional[dict] = None):
    """Save complete analysis report to disk with organized subfolders.

    When ``stats`` is provided (a dict from ``StatsCallbackHandler.get_stats()``),
    also writes ``run_stats.md`` (human-readable) and ``run_stats.json``
    (machine-readable) at the top level of ``save_path``.
    """
    save_path.mkdir(parents=True, exist_ok=True)
    sections = []

    # 1. Analysts
    analysts_dir = save_path / "1_analysts"
    analyst_parts = []
    if final_state.get("market_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "market.md").write_text(final_state["market_report"], encoding="utf-8")
        analyst_parts.append(("Market Analyst", final_state["market_report"]))
    if final_state.get("sentiment_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "sentiment.md").write_text(final_state["sentiment_report"], encoding="utf-8")
        analyst_parts.append(("Social Analyst", final_state["sentiment_report"]))
    if final_state.get("news_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "news.md").write_text(final_state["news_report"], encoding="utf-8")
        analyst_parts.append(("News Analyst", final_state["news_report"]))
    if final_state.get("fundamentals_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "fundamentals.md").write_text(final_state["fundamentals_report"], encoding="utf-8")
        analyst_parts.append(("Fundamentals Analyst", final_state["fundamentals_report"]))
    if analyst_parts:
        content = "\n\n".join(f"### {name}\n{text}" for name, text in analyst_parts)
        sections.append(f"## I. Analyst Team Reports\n\n{content}")

    # 2. Research
    if final_state.get("investment_debate_state"):
        research_dir = save_path / "2_research"
        debate = final_state["investment_debate_state"]
        research_parts = []
        if debate.get("bull_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bull.md").write_text(debate["bull_history"], encoding="utf-8")
            research_parts.append(("Bull Researcher", debate["bull_history"]))
        if debate.get("bear_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bear.md").write_text(debate["bear_history"], encoding="utf-8")
            research_parts.append(("Bear Researcher", debate["bear_history"]))
        if debate.get("judge_decision"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "manager.md").write_text(debate["judge_decision"], encoding="utf-8")
            research_parts.append(("Research Manager", debate["judge_decision"]))
        if research_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in research_parts)
            sections.append(f"## II. Research Team Decision\n\n{content}")

    # 3. Trading
    if final_state.get("trader_investment_plan"):
        trading_dir = save_path / "3_trading"
        trading_dir.mkdir(exist_ok=True)
        (trading_dir / "trader.md").write_text(final_state["trader_investment_plan"], encoding="utf-8")
        sections.append(f"## III. Trading Team Plan\n\n### Trader\n{final_state['trader_investment_plan']}")

    # 4. Risk Management
    if final_state.get("risk_debate_state"):
        risk_dir = save_path / "4_risk"
        risk = final_state["risk_debate_state"]
        risk_parts = []
        if risk.get("aggressive_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "aggressive.md").write_text(risk["aggressive_history"], encoding="utf-8")
            risk_parts.append(("Aggressive Analyst", risk["aggressive_history"]))
        if risk.get("conservative_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "conservative.md").write_text(risk["conservative_history"], encoding="utf-8")
            risk_parts.append(("Conservative Analyst", risk["conservative_history"]))
        if risk.get("neutral_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "neutral.md").write_text(risk["neutral_history"], encoding="utf-8")
            risk_parts.append(("Neutral Analyst", risk["neutral_history"]))
        if risk_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in risk_parts)
            sections.append(f"## IV. Risk Management Team Decision\n\n{content}")

        # 5. Portfolio Manager
        if risk.get("judge_decision"):
            portfolio_dir = save_path / "5_portfolio"
            portfolio_dir.mkdir(exist_ok=True)
            (portfolio_dir / "decision.md").write_text(risk["judge_decision"], encoding="utf-8")
            sections.append(f"## V. Portfolio Manager Decision\n\n### Portfolio Manager\n{risk['judge_decision']}")

    # Write consolidated report
    header = f"# Trading Analysis Report: {ticker}\n\nGenerated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    (save_path / "complete_report.md").write_text(header + "\n\n".join(sections), encoding="utf-8")

    # Persist run-stats alongside the report. The ``decision`` block (Fix 7)
    # is written UNCONDITIONALLY — Fix 8's batch summary needs the decision
    # metadata even when no stats callback handler was attached. The
    # tokens/cost half of run_stats is optional and only included when the
    # caller passed a stats dict.
    decision_block = _build_run_stats_decision_block(
        final_state, trade_date=final_state.get("trade_date"), ticker=ticker,
    )
    run_stats_payload: dict = dict(stats) if stats is not None else {}
    if decision_block is not None:
        run_stats_payload["decision"] = decision_block

    if stats is not None:
        (save_path / "run_stats.md").write_text(
            format_run_stats_markdown(stats), encoding="utf-8"
        )
    if run_stats_payload:
        (save_path / "run_stats.json").write_text(
            json.dumps(run_stats_payload, indent=2, default=str), encoding="utf-8"
        )

    return save_path / "complete_report.md"


def _build_run_stats_decision_block(
    final_state: dict, trade_date: Optional[str], ticker: str,
) -> Optional[dict]:
    """Translate ``decision_meta`` into the ``run_stats.json`` decision block.

    Field names follow the plan's persistence contract (``price_at_decision``,
    ``price_target_base``, ``target_range``, ``horizon``, …) rather than the
    PM node's internal names so the batch summary formatter and the offline
    target-scoring script can rely on stable keys without knowing where the
    data came from.
    """
    meta = final_state.get("decision_meta") if isinstance(final_state, dict) else None
    if not isinstance(meta, dict) or not meta:
        return None
    return {
        "ticker": ticker,
        "trade_date": trade_date,
        "rating": meta.get("rating"),
        "decision_status": meta.get("decision_status"),
        "price_at_decision": meta.get("current_price"),
        "price_target_base": meta.get("target_base"),
        "target_range": {
            "bear": meta.get("target_bear"),
            "bull": meta.get("target_bull"),
        },
        "target_method": meta.get("target_method"),
        "target_assumptions": meta.get("target_assumptions"),
        "horizon": meta.get("time_horizon"),
        "implied_return": meta.get("implied_return"),
    }


def display_complete_report(final_state):
    """Display the complete analysis report sequentially (avoids truncation)."""
    console.print()
    console.print(Rule("Complete Analysis Report", style="bold green"))

    # I. Analyst Team Reports
    analysts = []
    if final_state.get("market_report"):
        analysts.append(("Market Analyst", final_state["market_report"]))
    if final_state.get("sentiment_report"):
        analysts.append(("Social Analyst", final_state["sentiment_report"]))
    if final_state.get("news_report"):
        analysts.append(("News Analyst", final_state["news_report"]))
    if final_state.get("fundamentals_report"):
        analysts.append(("Fundamentals Analyst", final_state["fundamentals_report"]))
    if analysts:
        console.print(Panel("[bold]I. Analyst Team Reports[/bold]", border_style="cyan"))
        for title, content in analysts:
            console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

    # II. Research Team Reports
    if final_state.get("investment_debate_state"):
        debate = final_state["investment_debate_state"]
        research = []
        if debate.get("bull_history"):
            research.append(("Bull Researcher", debate["bull_history"]))
        if debate.get("bear_history"):
            research.append(("Bear Researcher", debate["bear_history"]))
        if debate.get("judge_decision"):
            research.append(("Research Manager", debate["judge_decision"]))
        if research:
            console.print(Panel("[bold]II. Research Team Decision[/bold]", border_style="magenta"))
            for title, content in research:
                console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

    # III. Trading Team
    if final_state.get("trader_investment_plan"):
        console.print(Panel("[bold]III. Trading Team Plan[/bold]", border_style="yellow"))
        console.print(Panel(Markdown(final_state["trader_investment_plan"]), title="Trader", border_style="blue", padding=(1, 2)))

    # IV. Risk Management Team
    if final_state.get("risk_debate_state"):
        risk = final_state["risk_debate_state"]
        risk_reports = []
        if risk.get("aggressive_history"):
            risk_reports.append(("Aggressive Analyst", risk["aggressive_history"]))
        if risk.get("conservative_history"):
            risk_reports.append(("Conservative Analyst", risk["conservative_history"]))
        if risk.get("neutral_history"):
            risk_reports.append(("Neutral Analyst", risk["neutral_history"]))
        if risk_reports:
            console.print(Panel("[bold]IV. Risk Management Team Decision[/bold]", border_style="red"))
            for title, content in risk_reports:
                console.print(Panel(Markdown(content), title=title, border_style="blue", padding=(1, 2)))

        # V. Portfolio Manager Decision
        if risk.get("judge_decision"):
            console.print(Panel("[bold]V. Portfolio Manager Decision[/bold]", border_style="green"))
            console.print(Panel(Markdown(risk["judge_decision"]), title="Portfolio Manager", border_style="blue", padding=(1, 2)))


def update_research_team_status(buffer, status):
    """Update status for research team members (not Trader)."""
    research_team = ["Bull Researcher", "Bear Researcher", "Research Manager"]
    for agent in research_team:
        buffer.update_agent_status(agent, status)


# Ordered list of analysts for status transitions
ANALYST_ORDER = ["market", "social", "news", "fundamentals"]
ANALYST_AGENT_NAMES = {
    "market": "Market Analyst",
    "social": "Social Analyst",
    "news": "News Analyst",
    "fundamentals": "Fundamentals Analyst",
}
ANALYST_REPORT_MAP = {
    "market": "market_report",
    "social": "sentiment_report",
    "news": "news_report",
    "fundamentals": "fundamentals_report",
}


def update_analyst_statuses(message_buffer, chunk):
    """Update analyst statuses based on accumulated report state.

    Logic:
    - Store new report content from the current chunk if present
    - Check accumulated report_sections (not just current chunk) for status
    - Analysts with reports = completed
    - First analyst without report = in_progress
    - Remaining analysts without reports = pending
    - When all analysts done, set Bull Researcher to in_progress
    """
    selected = message_buffer.selected_analysts
    found_active = False

    for analyst_key in ANALYST_ORDER:
        if analyst_key not in selected:
            continue

        agent_name = ANALYST_AGENT_NAMES[analyst_key]
        report_key = ANALYST_REPORT_MAP[analyst_key]

        # Capture new report content from current chunk
        if chunk.get(report_key):
            message_buffer.update_report_section(report_key, chunk[report_key])

        # Determine status from accumulated sections, not just current chunk
        has_report = bool(message_buffer.report_sections.get(report_key))

        if has_report:
            message_buffer.update_agent_status(agent_name, "completed")
        elif not found_active:
            message_buffer.update_agent_status(agent_name, "in_progress")
            found_active = True
        else:
            message_buffer.update_agent_status(agent_name, "pending")

    # When all analysts complete, transition research team to in_progress
    if not found_active and selected:
        if message_buffer.agent_status.get("Bull Researcher") == "pending":
            message_buffer.update_agent_status("Bull Researcher", "in_progress")

def extract_content_string(content):
    """Extract string content from various message formats.
    Returns None if no meaningful text content is found.
    """
    import ast

    def is_empty(val):
        """Check if value is empty using Python's truthiness."""
        if val is None or val == '':
            return True
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return True
            try:
                return not bool(ast.literal_eval(s))
            except (ValueError, SyntaxError):
                return False  # Can't parse = real text
        return not bool(val)

    if is_empty(content):
        return None

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, dict):
        text = content.get('text', '')
        return text.strip() if not is_empty(text) else None

    if isinstance(content, list):
        text_parts = [
            item.get('text', '').strip() if isinstance(item, dict) and item.get('type') == 'text'
            else (item.strip() if isinstance(item, str) else '')
            for item in content
        ]
        result = ' '.join(t for t in text_parts if t and not is_empty(t))
        return result if result else None

    return str(content).strip() if not is_empty(content) else None


def classify_message_type(message) -> tuple[str, str | None]:
    """Classify LangChain message into display type and extract content.

    Returns:
        (type, content) - type is one of: User, Agent, Data, Control
                        - content is extracted string or None
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    content = extract_content_string(getattr(message, 'content', None))

    if isinstance(message, HumanMessage):
        if content and content.strip() == "Continue":
            return ("Control", content)
        return ("User", content)

    if isinstance(message, ToolMessage):
        return ("Data", content)

    if isinstance(message, AIMessage):
        return ("Agent", content)

    # Fallback for unknown types
    return ("System", content)


def format_tool_args(args, max_length=80) -> str:
    """Format tool arguments for terminal display."""
    result = str(args)
    if len(result) > max_length:
        return result[:max_length - 3] + "..."
    return result

class RunContext:
    """Per-ticker analysis state: config, graph, message buffer, dirs, results."""

    def __init__(
        self, ticker, analysis_date, selected_analyst_keys, config,
        results_dir, report_dir, log_file, stats_handler, graph, buffer,
    ):
        self.ticker = ticker
        self.analysis_date = analysis_date
        self.selected_analyst_keys = selected_analyst_keys
        self.config = config
        self.results_dir = results_dir
        self.report_dir = report_dir
        self.log_file = log_file
        self.stats_handler = stats_handler
        self.graph = graph
        self.buffer = buffer
        # Runtime tracking (updated as the run progresses).
        self.status = "queued"  # queued | running | completed | error | timeout
        self.start_time = None
        self.finish_time = None
        self.final_state = None
        self.decision = None
        self.error = None


def _attach_buffer_persistence(buffer, log_file, report_dir, heartbeat_handler=None):
    """Wrap a MessageBuffer's mutators so updates are mirrored to disk.

    Each ticker gets a fresh MessageBuffer, so the wrappers are applied exactly
    once per buffer (the old module-global buffer would re-wrap on every run).
    """
    def save_message_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, message_type, content = obj.messages[-1]
            content = content.replace("\n", " ")  # Replace newlines with spaces
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} [{message_type}] {content}\n")
        return wrapper

    def save_tool_call_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, tool_name, args = obj.tool_calls[-1]
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} [Tool Call] {tool_name}({args_str})\n")
        return wrapper

    def save_report_section_decorator(obj, func_name):
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(section_name, content):
            func(section_name, content)
            if section_name in obj.report_sections and obj.report_sections[section_name] is not None:
                content = obj.report_sections[section_name]
                if content:
                    file_name = f"{section_name}.md"
                    text = "\n".join(str(item) for item in content) if isinstance(content, list) else content
                    with open(report_dir / file_name, "w", encoding="utf-8") as f:
                        f.write(text)
        return wrapper

    def heartbeat_agent_status_decorator(obj, func_name, handler):
        """Mirror agent status transitions into the heartbeat status file.

        Agent transitions are computed in this CLI loop (outside LangChain's
        callback flow), so we forward them to the handler explicitly.
        """
        func = getattr(obj, func_name)
        @wraps(func)
        def wrapper(agent, status):
            func(agent, status)
            handler.set_agent_status(agent, status)
        return wrapper

    buffer.add_message = save_message_decorator(buffer, "add_message")
    buffer.add_tool_call = save_tool_call_decorator(buffer, "add_tool_call")
    buffer.update_report_section = save_report_section_decorator(
        buffer, "update_report_section"
    )
    if heartbeat_handler is not None:
        buffer.update_agent_status = heartbeat_agent_status_decorator(
            buffer, "update_agent_status", heartbeat_handler
        )


def build_config_from_selections(selections, checkpoint):
    """Build a graph config dict from the shared selections."""
    config = DEFAULT_CONFIG.copy()
    config["max_debate_rounds"] = selections["research_depth"]
    config["max_risk_discuss_rounds"] = selections["research_depth"]
    config["quick_think_llm"] = selections["shallow_thinker"]
    config["deep_think_llm"] = selections["deep_thinker"]

    # Per-role provider / endpoint / effort. Quick and deep thinking can use
    # independent providers (e.g. quick = Anthropic Sonnet, deep = gateway GPT-5.5).
    quick_provider = selections.get("quick_think_provider", selections["llm_provider"]).lower()
    deep_provider = selections.get("deep_think_provider", selections["llm_provider"]).lower()
    config["quick_think_provider"] = quick_provider
    config["deep_think_provider"] = deep_provider
    config["quick_think_backend_url"] = selections.get("quick_think_backend_url", selections.get("backend_url"))
    config["deep_think_backend_url"] = selections.get("deep_think_backend_url", selections.get("backend_url"))
    config["quick_think_effort"] = selections.get("quick_think_effort")
    config["deep_think_effort"] = selections.get("deep_think_effort")

    # Legacy single-provider keys (mirror the quick role) so non-CLI readers
    # keep working. The graph prefers the per-role keys above.
    config["llm_provider"] = quick_provider
    config["backend_url"] = config["quick_think_backend_url"]

    # Mirror per-role efforts onto the legacy provider-specific effort keys so
    # any remaining reader of those keys sees a consistent value.
    for provider, effort in (
        (quick_provider, config["quick_think_effort"]),
        (deep_provider, config["deep_think_effort"]),
    ):
        key = _effort_config_key(provider)
        if key and effort is not None:
            config[key] = effort

    config["output_language"] = selections.get("output_language", "English")
    config["checkpoint_enabled"] = checkpoint

    # Optional CLI override for the wall-clock per-ticker timeout (in minutes).
    # Stored as seconds in the config to match ``DEFAULT_CONFIG``. A value of 0
    # or negative is treated as "disable" (matches the None semantics there).
    timeout_minutes = selections.get("timeout_minutes")
    if timeout_minutes is not None:
        config["analysis_timeout_s"] = (
            int(timeout_minutes) * 60 if timeout_minutes and timeout_minutes > 0 else None
        )
    return config


def build_run_context(ticker, selections, checkpoint=False):
    """Prepare directories, stats handler, graph, and message buffer for one ticker.

    Built in the calling (main) thread so the process-global dataflows config
    written by ``TradingAgentsGraph.__init__`` is set sequentially with the
    shared, identical values used across the batch.
    """
    analysis_date = selections["analysis_date"]
    config = build_config_from_selections(selections, checkpoint)

    # Create result directory (computed before the graph is built so the
    # heartbeat handler can write status.json / activity.log into it).
    results_dir = Path(config["results_dir"]) / ticker / analysis_date
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir = results_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "message_tool.log"
    log_file.touch(exist_ok=True)

    # Per-ticker heartbeat dir so concurrent runs never collide.
    config["heartbeat_dir"] = str(results_dir)

    stats_handler = StatsCallbackHandler()

    # Normalize analyst selection to predefined order (selection is a 'set').
    selected_set = {analyst.value for analyst in selections["analysts"]}
    selected_analyst_keys = [a for a in ANALYST_ORDER if a in selected_set]

    graph = TradingAgentsGraph(
        selected_analyst_keys,
        config=config,
        debug=True,
        callbacks=[stats_handler],
    )

    buffer = MessageBuffer()
    buffer.init_for_analysis(selected_analyst_keys)
    _attach_buffer_persistence(buffer, log_file, report_dir, graph.heartbeat_handler)

    return RunContext(
        ticker, analysis_date, selected_analyst_keys, config,
        results_dir, report_dir, log_file, stats_handler, graph, buffer,
    )


def _build_initial_quant_context_for_cli(ctx) -> dict:
    """Compute the verified-figures snapshot for the CLI worker.

    Mirrors ``_build_initial_quant_context`` in ``trading_graph.py`` for
    the library entry point. We surface progress as a System message in
    the ticker's MessageBuffer so the dashboard isn't blank during the
    handful of synchronous yfinance calls (typically ~1-3s when the
    OHLCV cache is warm, longer on a cold cache).
    """
    try:
        from tradingagents.agents.schemas import QuantContext
        from tradingagents.dataflows.snapshot import build_market_snapshot

        ctx.buffer.add_message("System", "Building verified market snapshot…")
        snapshot = build_market_snapshot(ctx.ticker, ctx.analysis_date)
        return QuantContext(snapshot=snapshot).model_dump()
    except Exception as exc:
        ctx.buffer.add_message(
            "System",
            f"Snapshot build failed ({exc}); continuing without verified figures.",
        )
        return {}


def stream_graph_into_buffer(ctx, on_chunk=None):
    """Run the graph for one ticker, updating its MessageBuffer as it streams.

    Updates only ``ctx.buffer`` (no global state, no Live region of its own) and
    invokes ``on_chunk()`` after each streamed chunk and once at completion so a
    caller can refresh a display. Returns ``(final_state, decision)``.
    """
    graph = ctx.graph
    buffer = ctx.buffer
    stats_handler = ctx.stats_handler

    # Build the verified-figures ledger before the graph starts so every
    # downstream agent sees the same code-computed snapshot. The CLI
    # drives the graph via .stream() directly (it never calls
    # propagate()/_run_graph — see comment near the end of this function),
    # so the snapshot construction has to happen here as well.
    quant_context = _build_initial_quant_context_for_cli(ctx)

    init_agent_state = graph.propagator.create_initial_state(
        ctx.ticker, ctx.analysis_date, quant_context=quant_context,
    )
    args = graph.propagator.get_graph_args(callbacks=[stats_handler])

    # Wall-clock deadline for this ticker. The check runs between graph
    # chunks (i.e. between LangGraph nodes), so an in-flight LLM call is
    # bounded by ``llm_request_timeout`` rather than this deadline — but
    # the run as a whole still aborts at the next chunk boundary once
    # the deadline elapses.
    timeout_s = ctx.config.get("analysis_timeout_s")
    deadline = time.monotonic() + timeout_s if timeout_s else None
    stream_started_at = time.monotonic()

    trace = []
    for chunk in graph.graph.stream(init_agent_state, **args):
        if deadline is not None and time.monotonic() > deadline:
            elapsed = time.monotonic() - stream_started_at
            buffer.add_message(
                "System",
                f"Analysis timed out after {elapsed:.0f}s "
                f"(limit {timeout_s:.0f}s); aborting.",
            )
            if on_chunk is not None:
                on_chunk()
            raise AnalysisTimeoutError(
                ticker=ctx.ticker,
                trade_date=ctx.analysis_date,
                elapsed_s=elapsed,
                timeout_s=timeout_s,
            )
        # Process all messages in chunk, deduplicating by message ID
        for message in chunk.get("messages", []):
            msg_id = getattr(message, "id", None)
            if msg_id is not None:
                if msg_id in buffer._processed_message_ids:
                    continue
                buffer._processed_message_ids.add(msg_id)

            msg_type, content = classify_message_type(message)
            if content and content.strip():
                buffer.add_message(msg_type, content)

            if hasattr(message, "tool_calls") and message.tool_calls:
                for tool_call in message.tool_calls:
                    if isinstance(tool_call, dict):
                        buffer.add_tool_call(tool_call["name"], tool_call["args"])
                    else:
                        buffer.add_tool_call(tool_call.name, tool_call.args)

        # Update analyst statuses based on report state (runs on every chunk)
        update_analyst_statuses(buffer, chunk)

        # Research Team - Handle Investment Debate State
        if chunk.get("investment_debate_state"):
            debate_state = chunk["investment_debate_state"]
            bull_hist = debate_state.get("bull_history", "").strip()
            bear_hist = debate_state.get("bear_history", "").strip()
            judge = debate_state.get("judge_decision", "").strip()

            if bull_hist or bear_hist:
                update_research_team_status(buffer, "in_progress")
            if bull_hist:
                buffer.update_report_section(
                    "investment_plan", f"### Bull Researcher Analysis\n{bull_hist}"
                )
            if bear_hist:
                buffer.update_report_section(
                    "investment_plan", f"### Bear Researcher Analysis\n{bear_hist}"
                )
            if judge:
                buffer.update_report_section(
                    "investment_plan", f"### Research Manager Decision\n{judge}"
                )
                update_research_team_status(buffer, "completed")
                buffer.update_agent_status("Trader", "in_progress")

        # Trading Team
        if chunk.get("trader_investment_plan"):
            buffer.update_report_section(
                "trader_investment_plan", chunk["trader_investment_plan"]
            )
            if buffer.agent_status.get("Trader") != "completed":
                buffer.update_agent_status("Trader", "completed")
                buffer.update_agent_status("Aggressive Analyst", "in_progress")

        # Risk Management Team - Handle Risk Debate State
        if chunk.get("risk_debate_state"):
            risk_state = chunk["risk_debate_state"]
            agg_hist = risk_state.get("aggressive_history", "").strip()
            con_hist = risk_state.get("conservative_history", "").strip()
            neu_hist = risk_state.get("neutral_history", "").strip()
            judge = risk_state.get("judge_decision", "").strip()

            if agg_hist:
                if buffer.agent_status.get("Aggressive Analyst") != "completed":
                    buffer.update_agent_status("Aggressive Analyst", "in_progress")
                buffer.update_report_section(
                    "final_trade_decision", f"### Aggressive Analyst Analysis\n{agg_hist}"
                )
            if con_hist:
                if buffer.agent_status.get("Conservative Analyst") != "completed":
                    buffer.update_agent_status("Conservative Analyst", "in_progress")
                buffer.update_report_section(
                    "final_trade_decision", f"### Conservative Analyst Analysis\n{con_hist}"
                )
            if neu_hist:
                if buffer.agent_status.get("Neutral Analyst") != "completed":
                    buffer.update_agent_status("Neutral Analyst", "in_progress")
                buffer.update_report_section(
                    "final_trade_decision", f"### Neutral Analyst Analysis\n{neu_hist}"
                )
            if judge:
                if buffer.agent_status.get("Portfolio Manager") != "completed":
                    buffer.update_agent_status("Portfolio Manager", "in_progress")
                    buffer.update_report_section(
                        "final_trade_decision", f"### Portfolio Manager Decision\n{judge}"
                    )
                    buffer.update_agent_status("Aggressive Analyst", "completed")
                    buffer.update_agent_status("Conservative Analyst", "completed")
                    buffer.update_agent_status("Neutral Analyst", "completed")
                    buffer.update_agent_status("Portfolio Manager", "completed")

        if on_chunk is not None:
            on_chunk()

        trace.append(chunk)

    # Get final state and decision. Prefer the Portfolio Manager's
    # structured decision_meta over re-parsing the rendered markdown so a
    # Fix 6 / E2 "unresolved" run shows the explicit UNRESOLVED label
    # rather than silently coercing to Hold.
    final_state = trace[-1]
    decision = derive_decision_label(final_state, graph.signal_processor)

    # Update all agent statuses to completed
    for agent in buffer.agent_status:
        buffer.update_agent_status(agent, "completed")

    buffer.add_message("System", f"Completed analysis for {ctx.analysis_date}")

    # Update final report sections
    for section in buffer.report_sections.keys():
        if section in final_state:
            buffer.update_report_section(section, final_state[section])

    if on_chunk is not None:
        on_chunk()

    return final_state, decision


def run_single_analysis(ticker, selections, checkpoint=False):
    """Run a single ticker with the detailed live dashboard (classic UX)."""
    ctx = build_run_context(ticker, selections, checkpoint)
    graph = ctx.graph
    buffer = ctx.buffer
    stats_handler = ctx.stats_handler

    # Let the user know how to monitor the run from another terminal.
    if graph.heartbeat_handler is not None:
        status_path = ctx.results_dir / "status.json"
        activity_path = ctx.results_dir / "activity.log"
        console.print(
            f"[dim]Heartbeat:[/dim] {status_path}\n"
            f"[dim]Activity log:[/dim] {activity_path}\n"
            f"[dim]Tip: in another terminal, run[/dim] "
            f"[cyan]Get-Content -Wait -Tail 0 \"{activity_path}\"[/cyan]"
        )

    start_time = time.time()
    ctx.start_time = start_time
    layout = create_layout()

    with Live(layout, refresh_per_second=4):
        update_display(layout, buffer, stats_handler=stats_handler, start_time=start_time)

        buffer.add_message("System", f"Selected ticker: {ticker}")
        buffer.add_message("System", f"Analysis date: {selections['analysis_date']}")
        buffer.add_message(
            "System",
            f"Selected analysts: {', '.join(analyst.value for analyst in selections['analysts'])}",
        )
        update_display(layout, buffer, stats_handler=stats_handler, start_time=start_time)

        first_analyst = f"{selections['analysts'][0].value.capitalize()} Analyst"
        buffer.update_agent_status(first_analyst, "in_progress")
        update_display(layout, buffer, stats_handler=stats_handler, start_time=start_time)

        spinner_text = f"Analyzing {ticker} on {selections['analysis_date']}..."
        update_display(layout, buffer, spinner_text, stats_handler=stats_handler, start_time=start_time)

        def on_chunk():
            update_display(layout, buffer, stats_handler=stats_handler, start_time=start_time)

        try:
            final_state, decision = stream_graph_into_buffer(ctx, on_chunk=on_chunk)
            ctx.final_state = final_state
            ctx.decision = decision
        except AnalysisTimeoutError as e:
            ctx.status = "timeout"
            ctx.finish_time = time.time()
            ctx.error = str(e)
            # Force a final repaint so the System "timed out" message is
            # visible before we drop out of the Live region.
            on_chunk()

    # Stop the heartbeat ticker now that the run is done (the CLI drives the
    # graph via .stream() directly, so propagate()'s close() never runs here).
    if graph.heartbeat_handler is not None:
        graph.heartbeat_handler.close()

    # Surface a clear message and skip the report/display prompts when the
    # run did not finish — there's no decision and no full state to render.
    if ctx.status == "timeout":
        console.print(
            f"\n[bold magenta]Analysis Timed Out[/bold magenta]: "
            f"{ctx.error}"
        )
        return

    # Post-analysis prompts (outside Live context for clean interaction)
    console.print("\n[bold cyan]Analysis Complete![/bold cyan]\n")

    # Auto-save report to default location
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = Path.cwd() / "reports" / f"{ticker}_{timestamp}"
    try:
        report_file = save_report_to_disk(
            final_state,
            ticker,
            save_path,
            stats=stats_handler.get_stats(),
        )
        console.print(f"[green]✓ Report saved to:[/green] {save_path.resolve()}")
        console.print(f"  [dim]Complete report:[/dim] {report_file.name}")
        console.print(f"  [dim]Run stats:[/dim] run_stats.md, run_stats.json")
    except Exception as e:
        console.print(f"[red]Error saving report: {e}[/red]")

    # Prompt to display full report
    display_choice = typer.prompt("\nDisplay full report on screen?", default="Y").strip().upper()
    if display_choice in ("Y", "YES", ""):
        display_complete_report(final_state)


def create_batch_layout():
    """Build the consolidated layout used while a batch of tickers runs."""
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="main"),
        Layout(name="footer", size=3),
    )
    return layout


def _format_elapsed(seconds):
    """Format a seconds duration as MM:SS."""
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def update_batch_display(layout, contexts, start_time):
    """Render one row per ticker into the consolidated batch dashboard."""
    layout["header"].update(
        Panel(
            "[bold green]TradingAgents - Batch Analysis[/bold green]\n"
            "[dim]Running up to 5 tickers concurrently[/dim]",
            border_style="green",
            padding=(0, 2),
        )
    )

    table = Table(
        show_header=True,
        header_style="bold magenta",
        box=box.SIMPLE_HEAD,
        expand=True,
        padding=(0, 1),
    )
    table.add_column("Ticker", style="cyan", justify="center")
    table.add_column("Status", justify="center")
    table.add_column("Current Agent", style="white", justify="left")
    table.add_column("Agents", justify="center")
    table.add_column("Reports", justify="center")
    table.add_column("Elapsed", justify="center")
    table.add_column("Decision", justify="center")

    now = time.time()
    for ctx in contexts:
        buffer = ctx.buffer
        status = ctx.status

        if status == "running":
            status_cell = Spinner("dots", text="[blue]running[/blue]", style="bold cyan")
            current_agent = buffer.current_agent or "-"
        else:
            color = {
                "queued": "yellow",
                "completed": "green",
                "error": "red",
                "timeout": "magenta",
            }.get(status, "white")
            status_cell = f"[{color}]{status}[/{color}]"
            current_agent = "-"

        completed = sum(1 for s in buffer.agent_status.values() if s == "completed")
        total = len(buffer.agent_status)
        agents_cell = f"{completed}/{total}"
        reports_cell = f"{buffer.get_completed_reports_count()}/{len(buffer.report_sections)}"

        if ctx.start_time is None:
            elapsed_cell = "-"
        else:
            end = ctx.finish_time if ctx.finish_time else now
            elapsed_cell = _format_elapsed(end - ctx.start_time)

        if ctx.decision:
            decision_cell = f"[bold]{ctx.decision}[/bold]"
        elif status == "error":
            decision_cell = "[red]FAILED[/red]"
        elif status == "timeout":
            decision_cell = "[magenta]TIMEOUT[/magenta]"
        else:
            decision_cell = "-"

        table.add_row(
            ctx.ticker, status_cell, current_agent,
            agents_cell, reports_cell, elapsed_cell, decision_cell,
        )

    layout["main"].update(
        Panel(table, title="Batch Progress", border_style="cyan", padding=(1, 2))
    )

    done = sum(1 for c in contexts if c.status in ("completed", "error", "timeout"))
    failures = sum(1 for c in contexts if c.status in ("error", "timeout"))
    footer = (
        f"Completed: {done}/{len(contexts)}  |  "
        f"Failures: {failures}  |  "
        f"Elapsed: {_format_elapsed(now - start_time)}"
    )
    layout["footer"].update(Panel(footer, border_style="grey50"))


_GATEWAY_PROVIDERS = {"gateway_anthropic", "gateway_openai"}
_GATEWAY_BATCH_WORKERS = 3   # LLM gateway has a low concurrent-request limit
_DEFAULT_BATCH_WORKERS = 5


def _batch_worker_count(selections: dict) -> int:
    """Return the max concurrent workers appropriate for the selected providers.

    the LLM gateway rejects requests with HTTP 401 when too many
    concurrent calls share the same subscription key. Cap to 3 workers when
    either the quick- or deep-thinking role targets a gateway provider so we
    stay within the gateway's concurrency limit. All other providers keep
    the default of 5.
    """
    quick = (selections.get("quick_think_provider") or selections.get("llm_provider") or "").lower()
    deep = (selections.get("deep_think_provider") or selections.get("llm_provider") or "").lower()
    if quick in _GATEWAY_PROVIDERS or deep in _GATEWAY_PROVIDERS:
        return _GATEWAY_BATCH_WORKERS
    return _DEFAULT_BATCH_WORKERS


def run_batch_analysis(tickers, selections, checkpoint=False):
    """Run multiple tickers concurrently behind one consolidated view.

    Each ticker streams in its own worker thread with an isolated MessageBuffer
    and graph; the main thread renders the consolidated dashboard. A failing
    ticker is recorded and the batch continues.

    Concurrency is capped per-provider: LLM gateway providers use 3 workers
    (gateway concurrent-request limit); all others use 5.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_root = Path.cwd() / "reports" / f"Batch_{timestamp}"
    batch_root.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold cyan]Preparing {len(tickers)} analysis context(s)...[/bold cyan]"
    )
    # Build contexts sequentially in the main thread (serializes set_config).
    contexts = [build_run_context(ticker, selections, checkpoint) for ticker in tickers]

    status_lock = threading.Lock()
    batch_start = time.time()

    def worker(ctx):
        with status_lock:
            ctx.status = "running"
            ctx.start_time = time.time()
        try:
            final_state, decision = stream_graph_into_buffer(ctx, on_chunk=None)
            ctx.final_state = final_state
            ctx.decision = decision
            save_report_to_disk(
                final_state,
                ctx.ticker,
                batch_root / ctx.ticker,
                stats=ctx.stats_handler.get_stats(),
            )
            with status_lock:
                ctx.status = "completed"
                ctx.finish_time = time.time()
        except AnalysisTimeoutError as e:
            # Tracked separately so the summary table distinguishes "the
            # provider blew up" (error) from "we asked it to stop" (timeout).
            with status_lock:
                ctx.status = "timeout"
                ctx.error = str(e)
                ctx.finish_time = time.time()
        except Exception as e:  # noqa: BLE001 - record and keep batch running
            with status_lock:
                ctx.status = "error"
                ctx.error = str(e)
                ctx.finish_time = time.time()
        finally:
            if ctx.graph.heartbeat_handler is not None:
                ctx.graph.heartbeat_handler.close()

    max_workers = _batch_worker_count(selections)
    layout = create_batch_layout()
    with Live(layout, refresh_per_second=4):
        # Worker pool size is provider-aware; LLM gateway providers use 3,
        # others use 5. Any extra tickers queue and run in later waves.
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(worker, ctx) for ctx in contexts]
            while not all(f.done() for f in futures):
                update_batch_display(layout, contexts, batch_start)
                time.sleep(0.25)
        update_batch_display(layout, contexts, batch_start)

    write_batch_summary(batch_root, contexts, selections)


def write_batch_summary(batch_root, contexts, selections):
    """Print and persist the end-of-batch summary (reports stay on disk).

    The markdown half is delegated to
    :mod:`tradingagents.reporting.batch_summary` so this writer and
    ``scripts/regenerate_batch_summary.py`` produce byte-identical files.
    The Rich-table half stays here (terminal-only display).
    """
    console.print()
    console.print(Rule("Batch Analysis Summary", style="bold green"))

    table = Table(show_header=True, header_style="bold magenta", box=box.SIMPLE_HEAD)
    table.add_column("Ticker", style="cyan")
    table.add_column("Decision", justify="center")
    table.add_column("Upside%", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Elapsed", justify="center")
    table.add_column("Tokens", justify="right")
    table.add_column("Est. Cost", justify="right")

    rows: list[dict] = []
    for ctx in contexts:
        stats = ctx.stats_handler.get_stats()
        tokens = stats.get("tokens_in", 0) + stats.get("tokens_out", 0)
        cost = stats.get("estimated_cost_usd", 0.0)
        if ctx.start_time and ctx.finish_time:
            elapsed_str = _format_elapsed(ctx.finish_time - ctx.start_time)
        else:
            elapsed_str = "-"

        # Decision meta lives on the final_state the worker stashed onto
        # the RunContext; pull verified price + target straight out of it
        # so the summary cannot disagree with decision.md.
        meta = (ctx.final_state or {}).get("decision_meta") if ctx.final_state else None
        price = meta.get("current_price") if isinstance(meta, dict) else None
        target = meta.get("target_base") if isinstance(meta, dict) else None
        horizon = meta.get("time_horizon") if isinstance(meta, dict) else None
        decision_status = meta.get("decision_status") if isinstance(meta, dict) else None
        rating = meta.get("rating") if isinstance(meta, dict) else (ctx.decision or None)

        if ctx.status == "error":
            row_status = batch_summary_mod.STATUS_ERROR
            status_disp = "[red]error[/red]"
            decision_disp = "[red]FAILED[/red]"
            upside_disp = "-"
        elif ctx.status == "timeout":
            row_status = batch_summary_mod.STATUS_TIMEOUT
            status_disp = "[magenta]timeout[/magenta]"
            decision_disp = "[magenta]TIMEOUT[/magenta]"
            upside_disp = "-"
        else:
            row_status = batch_summary_mod.STATUS_COMPLETED
            status_disp = "[green]completed[/green]"
            upside = batch_summary_mod.compute_upside(price, target)
            flag = batch_summary_mod.consistency_flag(rating, upside)
            decision_label = (rating or ctx.decision or "-") + (f" {flag}" if flag else "")
            decision_disp = f"[bold]{decision_label}[/bold]"
            upside_disp = (
                f"{upside * 100:+.1f}%" if upside is not None else "-"
            )

        table.add_row(
            ctx.ticker, decision_disp, upside_disp, status_disp,
            elapsed_str, f"{tokens:,}", f"${cost:,.4f}",
        )

        rows.append({
            "ticker": ctx.ticker,
            "rating": rating if ctx.status not in ("error", "timeout") else None,
            "decision_status": decision_status,
            "price": price,
            "target": target,
            "horizon": horizon,
            "status": row_status,
            "elapsed_str": elapsed_str,
            "tokens": tokens,
            "cost": cost,
            "cost_partial": not stats.get("cost_complete", True),
            "error": ctx.error if ctx.status in ("error", "timeout") else None,
        })

    console.print(table)

    summary_md = batch_summary_mod.format_batch_summary(
        rows,
        analysis_date=selections["analysis_date"],
        generated_at=datetime.datetime.now(),
    )
    summary_path = batch_root / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    console.print(f"\n[green]✓ Reports saved under:[/green] {batch_root.resolve()}")
    console.print(f"  [dim]Batch summary:[/dim] {summary_path.name}")


def run_analysis(checkpoint: bool = False, timeout_minutes: Optional[int] = None):
    """Entry point: pick mode, collect ticker(s) + shared config, then run."""
    show_welcome()

    mode = select_analysis_mode()

    if mode == "batch":
        tickers = get_batch_tickers()
    else:
        console.print(
            create_question_box(
                "Ticker Symbol",
                "Enter the exact ticker symbol to analyze, including exchange suffix "
                "when needed (examples: SPY, CNC.TO, 7203.T, 0700.HK)",
                "SPY",
            )
        )
        tickers = [get_ticker()]

    # All tickers in a run share one configuration.
    selections = gather_shared_config()
    # CLI override (None = keep the DEFAULT_CONFIG value of 180 min).
    if timeout_minutes is not None:
        selections["timeout_minutes"] = timeout_minutes

    if mode == "batch":
        run_batch_analysis(tickers, selections, checkpoint=checkpoint)
    else:
        run_single_analysis(tickers[0], selections, checkpoint=checkpoint)


@app.command()
def analyze(
    checkpoint: bool = typer.Option(
        False,
        "--checkpoint",
        help="Enable checkpoint/resume: save state after each node so a crashed run can resume.",
    ),
    clear_checkpoints: bool = typer.Option(
        False,
        "--clear-checkpoints",
        help="Delete all saved checkpoints before running (force fresh start).",
    ),
    timeout_minutes: Optional[int] = typer.Option(
        None,
        "--timeout-minutes",
        help=(
            "Per-ticker wall-clock cap in minutes. Overrides "
            "config['analysis_timeout_s'] (default 180). "
            "Use 0 to disable."
        ),
    ),
):
    if clear_checkpoints:
        from tradingagents.graph.checkpointer import clear_all_checkpoints
        n = clear_all_checkpoints(DEFAULT_CONFIG["data_cache_dir"])
        console.print(f"[yellow]Cleared {n} checkpoint(s).[/yellow]")
    run_analysis(checkpoint=checkpoint, timeout_minutes=timeout_minutes)


if __name__ == "__main__":
    app()
