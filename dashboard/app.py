"""
AlphaEngine Hedge Fund Dashboard
Tabs: Overview | Agent Topology | Portfolio | Risk | Backtest | Signals
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

REGISTRY_PATH = Path(__file__).parent.parent / "agent_status.json"

import dash
import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Input, Output, State, callback, dcc, html

cyto.load_extra_layouts()

# ─── Kleurenschema (professioneel dark theme) ─────────────────────
COLORS = {
    "bg":        "#0a0e1a",
    "card":      "#111827",
    "border":    "#1f2937",
    "accent":    "#3b82f6",
    "green":     "#10b981",
    "red":       "#ef4444",
    "yellow":    "#f59e0b",
    "purple":    "#8b5cf6",
    "text":      "#f9fafb",
    "muted":     "#6b7280",
    "llm":       "#8b5cf6",   # paars voor LLM agents
    "quant":     "#3b82f6",   # blauw voor quant agents
    "hybrid":    "#10b981",   # groen voor hybrid agents
    "bus":       "#f59e0b",   # geel voor message bus
}

# ─── Agent definities voor topology ──────────────────────────────
AGENTS = {
    # LLM agents
    "cio":                 {"label": "CIO",           "name": "Jordan Belfort",     "type": "llm",    "emoji": "🐺", "desc": "Strategische allocaties + investment thesis"},
    "compliance":          {"label": "Compliance",    "name": "Patrick Denham",     "type": "llm",    "emoji": "🔍", "desc": "Order review + regelgeving — FBI op de loer"},
    "macro":               {"label": "Macro",         "name": "Mark Hanna",         "type": "llm",    "emoji": "🥃", "desc": "FRED data → sector themes — fugayzi, fugazi"},
    "research":            {"label": "Research",      "name": "Donnie Azoff",       "type": "llm",    "emoji": "📋", "desc": "Piotroski + Beneish + LLM — de rechterhand"},
    "narrative_sentiment": {"label": "Sentiment LLM", "name": "Chester Ming",       "type": "llm",    "emoji": "📰", "desc": "Narratieve analyse Claude — excentriek nieuwsspotter"},
    # Quant agents
    "regime_detector":     {"label": "Regime",        "name": "Brad Bodnick",       "type": "quant",  "emoji": "🔄", "desc": "HMM → 4 marktregimes — ruikt de sfeer"},
    "factor_model":        {"label": "Factors",       "name": "Rugrat",             "type": "quant",  "emoji": "📊", "desc": "FF5 + Momentum + Quality — Nicky Koskoff"},
    "risk_manager":        {"label": "Risk",          "name": "Naomi Lapaglia",     "type": "quant",  "emoji": "🛡️", "desc": "VaR + GARCH + Drawdown — zet de rem erop"},
    "portfolio_optimizer": {"label": "Optimizer",     "name": "Jean-Jacques",       "type": "quant",  "emoji": "🇨🇭", "desc": "MVO/BL/RP/HRP — de Zwitserse bankier"},
    "technical_analysis":  {"label": "Technical",     "name": "Sea Otter",          "type": "quant",  "emoji": "📈", "desc": "RSI/MACD/Bollinger — leest de charts"},
    "execution":           {"label": "Execution",     "name": "Pinhead",            "type": "quant",  "emoji": "🚀", "desc": "VWAP/TWAP + Alpaca — Robbie Feinberg"},
    "earnings_event":      {"label": "Earnings",      "name": "Steve Madden",       "type": "quant",  "emoji": "📅", "desc": "Pre/post earnings flow — de deal guy"},
    "options_flow":        {"label": "Options",       "name": "Kimmie Belzer",      "type": "quant",  "emoji": "📉", "desc": "P/C ratio + unusual vol — spot de sweeps"},
    "portfolio_attribution":{"label": "Attribution",  "name": "Alden Kupferberg",   "type": "quant",  "emoji": "📋", "desc": "P&L breakdown BHB — de boekhouder"},
    # Hybrid agents
    "alpha_generator":     {"label": "Alpha",         "name": "Stratton Oakmont",   "type": "hybrid", "emoji": "⚡", "desc": "Quant fusion + Claude review — het floor"},
    "sentiment_aggregator":{"label": "Sentiment",     "name": "Danny Porush",       "type": "hybrid", "emoji": "🧠", "desc": "FinBERT + Claude synthesis — co-founder"},
    "pairs_trading":       {"label": "Pairs",         "name": "Dwayne",             "type": "hybrid", "emoji": "🔗", "desc": "Cointegration + OU z-score — de muscle"},
    "position_sizer":      {"label": "Sizer",         "name": "Wigwam",             "type": "hybrid", "emoji": "💰", "desc": "Kelly + LLM haircuts — bepaalt de inzet"},
}

# Message flows (van → naar)
MESSAGE_FLOWS = [
    ("regime_detector",     "cio",                 "REGIME"),
    ("regime_detector",     "portfolio_optimizer", "REGIME"),
    ("regime_detector",     "alpha_generator",     "REGIME"),
    ("macro",               "cio",                 "MACRO"),
    ("macro",               "alpha_generator",     "MACRO"),
    ("factor_model",        "alpha_generator",     "FACTORS"),
    ("technical_analysis",  "alpha_generator",     "SIGNALS"),
    ("sentiment_aggregator","alpha_generator",     "SENTIMENT"),
    ("research",            "alpha_generator",     "FUNDAMENTALS"),
    ("earnings_event",      "alpha_generator",     "EARNINGS"),
    ("options_flow",        "alpha_generator",     "OPTIONS"),
    ("pairs_trading",       "alpha_generator",     "PAIRS"),
    ("alpha_generator",     "position_sizer",      "ALPHA"),
    ("position_sizer",      "portfolio_optimizer", "SIZES"),
    ("portfolio_optimizer", "risk_manager",        "WEIGHTS"),
    ("portfolio_optimizer", "compliance",          "WEIGHTS"),
    ("risk_manager",        "compliance",          "RISK"),
    ("cio",                 "compliance",          "DIRECTIVE"),
    ("compliance",          "execution",           "ORDERS"),
    ("execution",           "portfolio_attribution","FILLS"),
    ("narrative_sentiment", "sentiment_aggregator","NARRATIVE"),
]


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="AlphaEngine Fund",
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)


# ─── Layout ───────────────────────────────────────────────────────

def make_header() -> dbc.Navbar:
    return dbc.Navbar(
        dbc.Container([
            html.Span("⚡ AlphaEngine Fund", style={"color": COLORS["accent"], "fontWeight": "bold", "fontSize": "1.2rem"}),
            html.Span(id="live-clock", style={"color": COLORS["muted"], "fontSize": "0.85rem"}),
            dbc.Badge("PAPER TRADING", color="warning", className="ms-2"),
        ], fluid=True, className="d-flex justify-content-between align-items-center"),
        color=COLORS["card"],
        dark=True,
        style={"borderBottom": f"1px solid {COLORS['border']}"},
    )


def make_tabs() -> dcc.Tabs:
    tab_style = {"backgroundColor": COLORS["card"], "color": COLORS["muted"], "border": "none", "padding": "10px 20px"}
    selected_style = {**tab_style, "color": COLORS["accent"], "borderBottom": f"2px solid {COLORS['accent']}"}

    return dcc.Tabs(
        id="main-tabs",
        value="topology",
        children=[
            dcc.Tab(label="🕸️ Agent Topology", value="topology", style=tab_style, selected_style=selected_style),
            dcc.Tab(label="📊 Overview",        value="overview",  style=tab_style, selected_style=selected_style),
            dcc.Tab(label="💼 Portfolio",       value="portfolio", style=tab_style, selected_style=selected_style),
            dcc.Tab(label="🛡️ Risk",            value="risk",      style=tab_style, selected_style=selected_style),
            dcc.Tab(label="📋 Trades",          value="trades",    style=tab_style, selected_style=selected_style),
            dcc.Tab(label="🔬 Backtest",        value="backtest",  style=tab_style, selected_style=selected_style),
        ],
        style={"backgroundColor": COLORS["card"], "borderBottom": f"1px solid {COLORS['border']}"},
    )


app.layout = html.Div([
    make_header(),
    make_tabs(),
    html.Div(id="tab-content", style={"backgroundColor": COLORS["bg"], "minHeight": "100vh", "padding": "20px"}),
    dcc.Interval(id="interval-slow", interval=5000, n_intervals=0),
    dcc.Interval(id="interval-fast", interval=1000, n_intervals=0),
    dcc.Store(id="backtest-results", data=None),
    dcc.Store(id="agent-states", data={a: "idle" for a in AGENTS}),
], style={"backgroundColor": COLORS["bg"], "fontFamily": "'Inter', sans-serif"})


# ─── Tab routing ──────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab: str):
    if tab == "topology":
        return make_topology_tab()
    elif tab == "overview":
        return make_overview_tab()
    elif tab == "portfolio":
        return make_portfolio_tab()
    elif tab == "risk":
        return make_risk_tab()
    elif tab == "trades":
        return make_trades_tab()
    elif tab == "backtest":
        return make_backtest_tab()
    return html.Div("Coming soon", style={"color": COLORS["muted"]})


# ─── Tab 1: Agent Topology ────────────────────────────────────────

def make_topology_tab():
    nodes, edges = build_cytoscape_elements()

    legend = dbc.Row([
        dbc.Col(html.Div([
            html.Span("●", style={"color": COLORS["llm"], "fontSize": "1.4rem"}),
            html.Span(" LLM Agent", style={"color": COLORS["text"], "marginLeft": "6px"}),
        ]), width="auto"),
        dbc.Col(html.Div([
            html.Span("●", style={"color": COLORS["quant"], "fontSize": "1.4rem"}),
            html.Span(" Quant Agent", style={"color": COLORS["text"], "marginLeft": "6px"}),
        ]), width="auto"),
        dbc.Col(html.Div([
            html.Span("●", style={"color": COLORS["hybrid"], "fontSize": "1.4rem"}),
            html.Span(" Hybrid Agent", style={"color": COLORS["text"], "marginLeft": "6px"}),
        ]), width="auto"),
        dbc.Col(html.Div([
            html.Span("●", style={"color": COLORS["bus"], "fontSize": "1.4rem"}),
            html.Span(" Message Bus", style={"color": COLORS["text"], "marginLeft": "6px"}),
        ]), width="auto"),
    ], className="mb-3 g-4")

    return html.Div([
        html.H4("Agent Interaction Topology", style={"color": COLORS["text"], "marginBottom": "4px"}),
        html.P("Live weergave van alle agents en hun datastromen. Klik op een agent voor details.",
               style={"color": COLORS["muted"], "fontSize": "0.85rem"}),
        legend,
        dbc.Row([
            dbc.Col([
                cyto.Cytoscape(
                    id="agent-topology",
                    elements=nodes + edges,
                    layout={"name": "cose-bilkent", "animate": True, "randomize": False,
                            "nodeRepulsion": 8000, "idealEdgeLength": 120,
                            "edgeElasticity": 0.45, "nestingFactor": 0.1,
                            "gravity": 0.25, "numIter": 2500, "tile": True,
                            "tilingPaddingVertical": 10, "tilingPaddingHorizontal": 10},
                    style={"width": "100%", "height": "620px",
                           "backgroundColor": COLORS["card"],
                           "borderRadius": "12px",
                           "border": f"1px solid {COLORS['border']}"},
                    stylesheet=make_cytoscape_stylesheet(),
                    userZoomingEnabled=True,
                    userPanningEnabled=True,
                    boxSelectionEnabled=False,
                ),
            ], width=8),
            dbc.Col([
                html.Div(id="agent-detail-panel", children=make_agent_detail_placeholder()),
                html.Div(className="mt-3", children=[
                    html.H6("18 Agents", style={"color": COLORS["text"]}),
                    html.Div(id="agent-status-list", children=[
                        make_agent_status_row(aid, info) for aid, info in AGENTS.items()
                    ]),
                ]),
            ], width=4),
        ]),
    ])


def build_cytoscape_elements():
    nodes = []
    edges = []

    # Posities per type (handmatig voor betere layout)
    positions = {
        # Data/input laag (links)
        "regime_detector":      {"x": 80,  "y": 200},
        "factor_model":         {"x": 80,  "y": 340},
        "technical_analysis":   {"x": 80,  "y": 480},
        "earnings_event":       {"x": 80,  "y": 620},
        "options_flow":         {"x": 80,  "y": 760},
        # Sentiment
        "narrative_sentiment":  {"x": 260, "y": 760},
        "sentiment_aggregator": {"x": 260, "y": 620},
        # Research
        "research":             {"x": 260, "y": 480},
        "macro":                {"x": 260, "y": 340},
        # Core (midden)
        "alpha_generator":      {"x": 460, "y": 500},
        "pairs_trading":        {"x": 460, "y": 700},
        "position_sizer":       {"x": 460, "y": 300},
        # Optimalisatie
        "portfolio_optimizer":  {"x": 660, "y": 400},
        "risk_manager":         {"x": 660, "y": 600},
        # Bestuur
        "cio":                  {"x": 660, "y": 150},
        # Output
        "compliance":           {"x": 860, "y": 300},
        "execution":            {"x": 1060, "y": 300},
        "portfolio_attribution":{"x": 1060, "y": 500},
    }

    for agent_id, info in AGENTS.items():
        pos = positions.get(agent_id, {"x": 500, "y": 400})
        color = COLORS.get(info["type"], COLORS["quant"])
        nodes.append({
            "data": {
                "id": agent_id,
                "label": f"{info['emoji']} {info['name']}\n{info['label']}",
                "type": info["type"],
                "desc": info["desc"],
                "color": color,
                "name": info["name"],
            },
            "position": pos,
        })

    for src, dst, label in MESSAGE_FLOWS:
        edges.append({
            "data": {
                "source": src,
                "target": dst,
                "label": label,
            }
        })

    return nodes, edges


def make_cytoscape_stylesheet():
    return [
        # Nodes
        {
            "selector": "node",
            "style": {
                "label": "data(label)",
                "width": 95,
                "height": 95,
                "backgroundColor": "data(color)",
                "color": "#ffffff",
                "fontSize": "9px",
                "fontWeight": "bold",
                "textValign": "center",
                "textHalign": "center",
                "textWrap": "wrap",
                "textMaxWidth": "90px",
                "borderWidth": 2,
                "borderColor": "#1f2937",
                "shape": "ellipse",
                "textOutlineColor": "#000000",
                "textOutlineWidth": 1,
            }
        },
        # Hover effect
        {
            "selector": "node:selected",
            "style": {
                "borderWidth": 4,
                "borderColor": "#ffffff",
                "width": 80,
                "height": 80,
                "zIndex": 999,
            }
        },
        # Edges
        {
            "selector": "edge",
            "style": {
                "width": 1.5,
                "lineColor": "#374151",
                "targetArrowShape": "triangle",
                "targetArrowColor": "#374151",
                "curveStyle": "bezier",
                "label": "data(label)",
                "fontSize": "7px",
                "color": "#6b7280",
                "textBackgroundColor": "#111827",
                "textBackgroundOpacity": 0.8,
                "textBackgroundPadding": "2px",
                "textRotation": "autorotate",
            }
        },
        # Edge hover
        {
            "selector": "edge:selected",
            "style": {
                "lineColor": COLORS["accent"],
                "targetArrowColor": COLORS["accent"],
                "width": 2.5,
            }
        },
        # LLM nodes — diamond, iets groter
        {"selector": "node[type='llm']",    "style": {"shape": "diamond",  "width": 105, "height": 105}},
        # Quant nodes
        {"selector": "node[type='quant']",  "style": {"shape": "ellipse",  "width": 95,  "height": 95}},
        # Hybrid nodes
        {"selector": "node[type='hybrid']", "style": {"shape": "hexagon",  "width": 100, "height": 100}},
    ]


def make_agent_detail_placeholder():
    return dbc.Card([
        dbc.CardBody([
            html.H6("Agent Details", style={"color": COLORS["muted"]}),
            html.P("Klik op een agent in de topology om details te zien.",
                   style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
        ])
    ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})


def make_agent_status_row(agent_id: str, info: dict, live_status: str = "offline"):
    color_map = {"llm": COLORS["llm"], "quant": COLORS["quant"], "hybrid": COLORS["hybrid"]}
    color = color_map.get(info["type"], COLORS["muted"])
    status_colors = {
        "running": COLORS["green"], "idle": COLORS["yellow"],
        "error": COLORS["red"],     "offline": COLORS["muted"],
        "stopped": COLORS["muted"],
    }
    dot_color = status_colors.get(live_status, COLORS["muted"])
    return html.Div([
        html.Span("●", style={"color": dot_color, "fontSize": "0.7rem"}),
        html.Span(info["emoji"], style={"fontSize": "0.9rem", "marginLeft": "4px"}),
        html.Span(f" {info['name']}", style={"color": COLORS["text"], "fontSize": "0.8rem", "marginLeft": "4px", "fontWeight": "bold"}),
        html.Span(f" · {info['label']}", style={"color": COLORS["muted"], "fontSize": "0.72rem"}),
        dbc.Badge(live_status.upper(), color="secondary", className="float-end",
                  style={"fontSize": "0.62rem", "backgroundColor": dot_color + "33", "color": dot_color}),
    ], id=f"agent-row-{agent_id}", style={"padding": "3px 0", "borderBottom": f"1px solid {COLORS['border']}22"})


@app.callback(
    Output("agent-status-list", "children"),
    Input("interval-slow", "n_intervals"),
)
def update_agent_status_list(n):
    live = {}
    if REGISTRY_PATH.exists():
        try:
            live = json.loads(REGISTRY_PATH.read_text())
        except Exception:
            pass
    return [
        make_agent_status_row(aid, info, live.get(aid, {}).get("status", "offline"))
        for aid, info in AGENTS.items()
    ]


@app.callback(
    Output("agent-detail-panel", "children"),
    Input("agent-topology", "tapNodeData"),
    prevent_initial_call=True,
)
def show_agent_detail(node_data):
    if not node_data:
        return make_agent_detail_placeholder()

    agent_id = node_data.get("id")
    info = AGENTS.get(agent_id, {})
    type_colors = {"llm": COLORS["llm"], "quant": COLORS["quant"], "hybrid": COLORS["hybrid"]}
    atype = info.get("type", "quant")
    color = type_colors.get(atype, COLORS["quant"])

    # Verbindingen ophalen
    outbound = [f"→ {AGENTS.get(dst, {}).get('label', dst)} ({lbl})" for src, dst, lbl in MESSAGE_FLOWS if src == agent_id]
    inbound  = [f"← {AGENTS.get(src, {}).get('label', src)} ({lbl})" for src, dst, lbl in MESSAGE_FLOWS if dst == agent_id]

    return dbc.Card([
        dbc.CardHeader([
            html.Span(info.get("emoji", ""), style={"fontSize": "1.5rem"}),
            html.Span(f" {info.get('label', agent_id)}", style={"color": COLORS["text"], "fontWeight": "bold", "marginLeft": "8px"}),
            dbc.Badge(atype.upper(), className="float-end ms-2",
                      style={"backgroundColor": color + "33", "color": color}),
        ], style={"backgroundColor": COLORS["card"]}),
        dbc.CardBody([
            html.P(info.get("desc", ""), style={"color": COLORS["muted"], "fontSize": "0.82rem"}),
            html.Hr(style={"borderColor": COLORS["border"]}),
            html.Div([
                html.Small("ONTVANGT VAN:", style={"color": COLORS["muted"]}),
                html.Ul([html.Li(i, style={"color": COLORS["text"], "fontSize": "0.78rem"}) for i in inbound] or
                        [html.Li("— geen inputs", style={"color": COLORS["muted"], "fontSize": "0.78rem"})]),
            ]) if inbound else html.Div(),
            html.Div([
                html.Small("STUURT NAAR:", style={"color": COLORS["muted"]}),
                html.Ul([html.Li(o, style={"color": COLORS["text"], "fontSize": "0.78rem"}) for o in outbound] or
                        [html.Li("— geen outputs", style={"color": COLORS["muted"], "fontSize": "0.78rem"})]),
            ]) if outbound else html.Div(),
            html.Hr(style={"borderColor": COLORS["border"]}),
            dbc.Badge("● IDLE", color="secondary", style={"backgroundColor": COLORS["yellow"] + "33", "color": COLORS["yellow"]}),
            html.Small(" Wacht op live verbinding", style={"color": COLORS["muted"], "marginLeft": "8px", "fontSize": "0.75rem"}),
        ])
    ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {color}55"})


# ─── Tab 2: Overview ──────────────────────────────────────────────

def make_overview_tab():
    return html.Div([
        html.H4("Fund Overview - LIVE", style={"color": COLORS["text"]}),
        html.P("Alpaca Paper Trading | Real-time data",
               style={"color": COLORS["muted"], "fontSize": "0.85rem"}),
        html.Div(id="live-kpis"),
        dbc.Row([
            dbc.Col(html.Div(id="live-positions-chart"), width=8),
            dbc.Col(make_regime_explanation(), width=4),
        ]),
        html.Div(id="live-positions-table-overview", className="mt-3"),
    ])


@app.callback(
    Output("live-kpis", "children"),
    Output("live-positions-chart", "children"),
    Output("live-positions-table-overview", "children"),
    Input("interval-fast", "n_intervals"),
)
def update_overview_live(n):
    import os
    from dotenv import load_dotenv
    load_dotenv()
    ak = os.getenv("ALPACA_API_KEY", "")
    sk = os.getenv("ALPACA_API_SECRET", "")
    if not ak or ak.startswith("your_"):
        return html.P("Alpaca keys niet geconfigureerd", style={"color": COLORS["red"]}), "", ""

    import requests
    headers = {"APCA-API-KEY-ID": ak, "APCA-API-SECRET-KEY": sk}
    base = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    try:
        acct = requests.get(f"{base}/v2/account", headers=headers, timeout=5).json()
        positions = requests.get(f"{base}/v2/positions", headers=headers, timeout=5).json()
        orders = requests.get(f"{base}/v2/orders?status=all&limit=50", headers=headers, timeout=5).json()
    except Exception as e:
        return html.P(f"Alpaca API error: {e}", style={"color": COLORS["red"]}), "", ""

    equity = float(acct.get("equity", 100000))
    cash = float(acct.get("cash", 0))
    buying_power = float(acct.get("buying_power", 0))
    pnl = equity - 100000
    pnl_pct = (equity / 100000 - 1) * 100
    invested = equity - cash
    invested_pct = (invested / equity * 100) if equity > 0 else 0

    total_unrealized = sum(float(p.get("unrealized_pl", 0)) for p in positions) if isinstance(positions, list) else 0
    winners = sum(1 for p in positions if float(p.get("unrealized_pl", 0)) > 0) if isinstance(positions, list) else 0
    losers = len(positions) - winners if isinstance(positions, list) else 0

    kpis = [
        ("Equity",      f"${equity:,.0f}",           COLORS["text"]),
        ("Cash",        f"${cash:,.0f}",             COLORS["accent"]),
        ("Invested",    f"${invested:,.0f} ({invested_pct:.0f}%)", COLORS["purple"]),
        ("Total P/L",   f"${pnl:+,.0f} ({pnl_pct:+.2f}%)", COLORS["green"] if pnl >= 0 else COLORS["red"]),
        ("Unrealized",  f"${total_unrealized:+,.0f}", COLORS["green"] if total_unrealized >= 0 else COLORS["red"]),
        ("W/L",         f"{winners}W / {losers}L",   COLORS["yellow"]),
    ]

    kpi_cards = dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P(label, style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                html.H4(value, style={"color": color, "margin": 0, "fontWeight": "bold"}),
            ])
        ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}), width=2)
        for label, value, color in kpis
    ], className="mb-4")

    # Positions pie chart
    if isinstance(positions, list) and positions:
        tickers = [p["symbol"] for p in positions]
        values = [abs(float(p.get("market_value", 0))) for p in positions]
        colors_list = [COLORS["green"] if float(p.get("unrealized_pl", 0)) >= 0 else COLORS["red"] for p in positions]
        fig = go.Figure(go.Pie(
            labels=tickers, values=values,
            marker={"colors": colors_list},
            textinfo="label+percent",
            hole=0.4,
        ))
        if cash > 0:
            fig.add_trace(go.Pie(
                labels=tickers + ["CASH"], values=values + [cash],
                marker={"colors": colors_list + [COLORS["muted"]]},
                textinfo="label+percent", hole=0.4,
            ))
            fig.data = [fig.data[-1]]  # keep only second trace with cash
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
            title={"text": "Portfolio Allocatie", "font": {"color": COLORS["text"]}},
            margin={"l": 20, "r": 20, "t": 40, "b": 20}, height=350,
            showlegend=True, legend={"font": {"color": COLORS["muted"]}},
        )
        chart = dbc.Card(dcc.Graph(figure=fig, config={"displayModeBar": False}),
                         style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})
    else:
        chart = dbc.Card(dbc.CardBody(html.P("Geen posities", style={"color": COLORS["muted"]})),
                         style={"backgroundColor": COLORS["card"]})

    # Positions table
    if isinstance(positions, list) and positions:
        sorted_pos = sorted(positions, key=lambda p: float(p.get("unrealized_pl", 0)), reverse=True)
        rows = []
        for p in sorted_pos:
            pnl_val = float(p.get("unrealized_pl", 0))
            pnl_color = COLORS["green"] if pnl_val >= 0 else COLORS["red"]
            rows.append(html.Tr([
                html.Td(p["symbol"], style={"color": COLORS["text"], "fontWeight": "bold"}),
                html.Td(f"{float(p.get('qty', 0)):.0f}", style={"color": COLORS["muted"]}),
                html.Td(f"${float(p.get('current_price', 0)):,.2f}", style={"color": COLORS["text"]}),
                html.Td(f"${float(p.get('market_value', 0)):,.0f}", style={"color": COLORS["text"]}),
                html.Td(f"${float(p.get('avg_entry_price', 0)):,.2f}", style={"color": COLORS["muted"]}),
                html.Td(f"${pnl_val:+,.2f}", style={"color": pnl_color, "fontWeight": "bold"}),
                html.Td(f"{float(p.get('unrealized_plpc', 0))*100:+.2f}%", style={"color": pnl_color}),
            ]))
        table = dbc.Card(dbc.CardBody([
            html.H6(f"Open Posities ({len(positions)})", style={"color": COLORS["text"]}),
            dbc.Table([
                html.Thead(html.Tr([
                    html.Th(c, style={"color": COLORS["muted"], "fontSize": "0.75rem"})
                    for c in ["Ticker", "Qty", "Price", "Value", "Avg Entry", "P/L ($)", "P/L (%)"]
                ])),
                html.Tbody(rows),
            ], bordered=False, hover=True, size="sm",
               style={"backgroundColor": COLORS["card"]}),
        ]), style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})
    else:
        table = ""

    return kpi_cards, chart, table


def make_nav_chart(data: dict):
    """Fallback voor backtest data."""
    return dbc.Card(dbc.CardBody(html.P("Zie Overview tab voor live data")),
                    style={"backgroundColor": COLORS["card"]})


def make_regime_explanation():
    regimes = [
        ("BULL TRENDING",     COLORS["green"],  "Black-Litterman optimizer"),
        ("BEAR TRENDING",     COLORS["red"],    "Risk Parity optimizer"),
        ("HIGH VOL REVERT",   COLORS["yellow"], "HRP optimizer"),
        ("LOW VOL RANGE",     COLORS["accent"], "MVO optimizer"),
    ]
    return dbc.Card([
        dbc.CardHeader("HMM Regime → Optimizer", style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
        dbc.CardBody([
            html.Div([
                html.Div([
                    html.Span("●", style={"color": c, "fontSize": "1.2rem"}),
                    html.Div([
                        html.Strong(r, style={"color": COLORS["text"], "fontSize": "0.78rem", "display": "block"}),
                        html.Small(opt, style={"color": COLORS["muted"], "fontSize": "0.72rem"}),
                    ], style={"marginLeft": "8px"}),
                ], style={"display": "flex", "alignItems": "center", "marginBottom": "10px"})
                for r, c, opt in regimes
            ])
        ])
    ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}", "height": "320px"})


# ─── Tab 3: Portfolio ─────────────────────────────────────────────

def make_portfolio_tab():
    return html.Div([
        html.H4("Portfolio - LIVE", style={"color": COLORS["text"]}),
        dbc.Row([
            dbc.Col(html.Div(id="live-portfolio-pie"), width=6),
            dbc.Col(html.Div(id="live-portfolio-bar"), width=6),
        ], className="mb-4"),
        html.Div(id="live-portfolio-positions"),
    ])


@app.callback(
    Output("live-portfolio-pie", "children"),
    Output("live-portfolio-bar", "children"),
    Output("live-portfolio-positions", "children"),
    Input("interval-fast", "n_intervals"),
)
def update_portfolio_live(n):
    import os, requests
    from dotenv import load_dotenv
    load_dotenv()
    ak = os.getenv("ALPACA_API_KEY", "")
    sk = os.getenv("ALPACA_API_SECRET", "")
    if not ak or ak.startswith("your_"):
        return "", "", ""
    headers = {"APCA-API-KEY-ID": ak, "APCA-API-SECRET-KEY": sk}
    base = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    try:
        acct = requests.get(f"{base}/v2/account", headers=headers, timeout=5).json()
        positions = requests.get(f"{base}/v2/positions", headers=headers, timeout=5).json()
    except Exception:
        return "", "", ""

    if not isinstance(positions, list) or not positions:
        return (
            dbc.Card(dbc.CardBody("Geen posities"), style={"backgroundColor": COLORS["card"]}),
            "", ""
        )

    equity = float(acct.get("equity", 100000))
    cash = float(acct.get("cash", 0))

    # Pie chart met gewichten
    tickers = [p["symbol"] for p in positions]
    values = [abs(float(p.get("market_value", 0))) for p in positions]
    if cash > 100:
        tickers.append("CASH")
        values.append(cash)
    fig_pie = go.Figure(go.Pie(
        labels=tickers, values=values, hole=0.5,
        textinfo="label+percent", textfont={"color": "white", "size": 10},
    ))
    fig_pie.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        showlegend=False, margin={"l": 10, "r": 10, "t": 30, "b": 10}, height=350,
        title={"text": "Portfolio Gewichten", "font": {"color": COLORS["text"]}},
    )

    # P&L bar chart
    sorted_pos = sorted(positions, key=lambda p: float(p.get("unrealized_pl", 0)), reverse=True)
    bar_tickers = [p["symbol"] for p in sorted_pos]
    bar_pnl = [float(p.get("unrealized_pl", 0)) for p in sorted_pos]
    bar_colors = [COLORS["green"] if v >= 0 else COLORS["red"] for v in bar_pnl]
    fig_bar = go.Figure(go.Bar(
        x=bar_pnl, y=bar_tickers, orientation="h",
        marker_color=bar_colors,
        text=[f"${v:+,.0f}" for v in bar_pnl], textposition="outside",
        textfont={"color": COLORS["text"]},
    ))
    fig_bar.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        margin={"l": 10, "r": 60, "t": 30, "b": 10}, height=350,
        title={"text": "P&L per Positie", "font": {"color": COLORS["text"]}},
        xaxis={"gridcolor": COLORS["border"], "color": COLORS["muted"], "tickprefix": "$"},
        yaxis={"color": COLORS["text"], "autorange": "reversed"},
    )

    pie_card = dbc.Card(dcc.Graph(figure=fig_pie, config={"displayModeBar": False}),
                        style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})
    bar_card = dbc.Card(dcc.Graph(figure=fig_bar, config={"displayModeBar": False}),
                        style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})

    # Positions table
    rows = []
    for p in sorted_pos:
        pnl_val = float(p.get("unrealized_pl", 0))
        pnl_pct = float(p.get("unrealized_plpc", 0)) * 100
        mkt_val = float(p.get("market_value", 0))
        weight = (mkt_val / equity * 100) if equity > 0 else 0
        color = COLORS["green"] if pnl_val >= 0 else COLORS["red"]
        side = "LONG" if float(p.get("qty", 0)) > 0 else "SHORT"
        badge_color = "success" if side == "LONG" else "danger"
        rows.append(html.Tr([
            html.Td(html.Strong(p["symbol"], style={"color": COLORS["accent"]})),
            html.Td(f"{abs(float(p.get('qty', 0))):.0f}", style={"color": COLORS["muted"]}),
            html.Td(f"${float(p.get('current_price', 0)):,.2f}", style={"color": COLORS["text"]}),
            html.Td(f"{weight:.1f}%", style={"color": COLORS["text"]}),
            html.Td(f"${float(p.get('market_value', 0)):,.0f}", style={"color": COLORS["text"]}),
            html.Td(f"${pnl_val:+,.2f}", style={"color": color, "fontWeight": "bold"}),
            html.Td(f"{pnl_pct:+.2f}%", style={"color": color}),
            html.Td(dbc.Badge(side, color=badge_color)),
        ]))
    pos_table = dbc.Card([
        dbc.CardHeader(f"Alle Posities ({len(positions)})",
                       style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
        dbc.CardBody(dbc.Table([
            html.Thead(html.Tr([
                html.Th(c, style={"color": COLORS["muted"], "fontSize": "0.75rem"})
                for c in ["Ticker", "Qty", "Prijs", "Gewicht", "Waarde", "P&L ($)", "P&L (%)", "Side"]
            ])),
            html.Tbody(rows),
        ], bordered=False, hover=True, size="sm")),
    ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"})

    return pie_card, bar_card, pos_table


# ─── Tab 4: Risk ──────────────────────────────────────────────────

def make_risk_tab():
    metrics = [
        ("VaR (95%)", "-1.45%",  COLORS["yellow"]),
        ("CVaR (95%)", "-2.63%", COLORS["red"]),
        ("Max Drawdown", "-29.2%", COLORS["red"]),
        ("Ann. Vol", "17.6%",    COLORS["yellow"]),
        ("Sharpe", "0.540",      COLORS["accent"]),
        ("Calmar", "0.454",      COLORS["green"]),
    ]
    metric_cards = dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P(label, style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                html.H4(value, style={"color": color, "margin": 0}),
            ])
        ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}), width=2)
        for label, value, color in metrics
    ], className="mb-4")

    # Drawdown chart
    days = pd.date_range("2020-01-01", "2024-12-31", freq="B")
    np.random.seed(42)
    returns_sim = np.random.normal(0.0004, 0.012, len(days))
    returns_sim[50:80] = np.random.normal(-0.025, 0.02, 30)  # COVID
    returns_sim[600:700] = np.random.normal(-0.008, 0.015, 100)  # 2022 bear
    cumret = np.cumprod(1 + returns_sim)
    rolling_max = np.maximum.accumulate(cumret)
    drawdown = (cumret - rolling_max) / rolling_max * 100

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=days, y=drawdown,
        fill="tozeroy",
        fillcolor=COLORS["red"] + "33",
        line={"color": COLORS["red"], "width": 1.5},
        name="Drawdown",
    ))
    fig_dd.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        title={"text": "Drawdown Historie", "font": {"color": COLORS["text"]}},
        xaxis={"gridcolor": COLORS["border"], "color": COLORS["muted"]},
        yaxis={"gridcolor": COLORS["border"], "color": COLORS["muted"], "ticksuffix": "%"},
        margin={"l": 40, "r": 20, "t": 40, "b": 30}, height=280, showlegend=False,
    )

    # Limit utilization
    limits = {"Max Position (5%)" : 72, "Sector (25%)": 58, "Leverage (100%)": 45, "VaR Budget": 61, "Drawdown (-20%)": 34}
    fig_limits = go.Figure(go.Bar(
        x=list(limits.values()),
        y=list(limits.keys()),
        orientation="h",
        marker_color=[COLORS["red"] if v > 80 else COLORS["yellow"] if v > 60 else COLORS["green"] for v in limits.values()],
        text=[f"{v}%" for v in limits.values()],
        textposition="outside",
        textfont={"color": COLORS["text"]},
    ))
    fig_limits.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        title={"text": "Limiet Benutting", "font": {"color": COLORS["text"]}},
        xaxis={"gridcolor": COLORS["border"], "range": [0, 110], "ticksuffix": "%"},
        yaxis={"color": COLORS["text"]},
        margin={"l": 10, "r": 50, "t": 40, "b": 10}, height=280,
    )

    return html.Div([
        html.H4("Risk Dashboard", style={"color": COLORS["text"]}),
        metric_cards,
        dbc.Row([
            dbc.Col(dbc.Card(dcc.Graph(figure=fig_dd, config={"displayModeBar": False}),
                             style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}), width=7),
            dbc.Col(dbc.Card(dcc.Graph(figure=fig_limits, config={"displayModeBar": False}),
                             style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}), width=5),
        ]),
    ])


# ─── Tab 5: Trades ───────────────────────────────────────────────

def make_trades_tab():
    return html.Div([
        html.H4("Orders & Trades", style={"color": COLORS["text"], "marginBottom": "20px"}),

        # ── Sectie 1: Open Posities ──────────────────────────────
        dbc.Card([
            dbc.CardHeader(
                dbc.Row([
                    dbc.Col(html.Span("Open Posities", style={"color": COLORS["text"], "fontWeight": "bold"})),
                    dbc.Col(html.Span(id="positions-count", style={"color": COLORS["muted"], "fontSize": "0.8rem"}), width="auto"),
                ]),
                style={"backgroundColor": COLORS["card"]},
            ),
            dbc.CardBody(
                html.Div(id="open-positions-table", children=_positions_placeholder()),
            ),
        ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}", "marginBottom": "20px"}),

        # ── Sectie 2: Open Orders ────────────────────────────────
        dbc.Card([
            dbc.CardHeader(
                dbc.Row([
                    dbc.Col(html.Span("Open Orders", style={"color": COLORS["text"], "fontWeight": "bold"})),
                    dbc.Col(html.Span(id="orders-count", style={"color": COLORS["muted"], "fontSize": "0.8rem"}), width="auto"),
                ]),
                style={"backgroundColor": COLORS["card"]},
            ),
            dbc.CardBody(
                html.Div(id="open-orders-table", children=_orders_placeholder()),
            ),
        ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}", "marginBottom": "20px"}),

        # ── Sectie 3: Voltooide Trades ───────────────────────────
        dbc.Card([
            dbc.CardHeader(
                dbc.Row([
                    dbc.Col(html.Span("Voltooide Trades", style={"color": COLORS["text"], "fontWeight": "bold"})),
                    dbc.Col(
                        dcc.Dropdown(
                            id="trades-period",
                            options=[
                                {"label": "Vandaag", "value": "1"},
                                {"label": "7 dagen",  "value": "7"},
                                {"label": "30 dagen", "value": "30"},
                                {"label": "Alles",    "value": "999"},
                            ],
                            value="7",
                            clearable=False,
                            style={"backgroundColor": COLORS["border"], "color": COLORS["text"],
                                   "border": "none", "width": "130px", "fontSize": "0.8rem"},
                        ), width="auto"
                    ),
                ]),
                style={"backgroundColor": COLORS["card"]},
            ),
            dbc.CardBody([
                html.Div(id="completed-trades-table", children=_trades_placeholder()),
                dbc.Row([
                    dbc.Col(dbc.Card(dbc.CardBody([
                        html.P("Totaal TOB Betaald", style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                        html.H5(id="total-tob", children="$0.00", style={"color": COLORS["yellow"], "margin": 0}),
                    ]), style={"backgroundColor": COLORS["bg"], "border": f"1px solid {COLORS['border']}"}), width=3),
                    dbc.Col(dbc.Card(dbc.CardBody([
                        html.P("Totaal Commissie", style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                        html.H5(id="total-commission", children="$0.00", style={"color": COLORS["muted"], "margin": 0}),
                    ]), style={"backgroundColor": COLORS["bg"], "border": f"1px solid {COLORS['border']}"}), width=3),
                    dbc.Col(dbc.Card(dbc.CardBody([
                        html.P("Gerealiseerde P&L", style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                        html.H5(id="realized-pnl", children="$0.00", style={"color": COLORS["green"], "margin": 0}),
                    ]), style={"backgroundColor": COLORS["bg"], "border": f"1px solid {COLORS['border']}"}), width=3),
                    dbc.Col(dbc.Card(dbc.CardBody([
                        html.P("Aantal Trades", style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": 0}),
                        html.H5(id="trade-count", children="0", style={"color": COLORS["text"], "margin": 0}),
                    ]), style={"backgroundColor": COLORS["bg"], "border": f"1px solid {COLORS['border']}"}), width=3),
                ], className="mt-3"),
            ]),
        ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}),

        dcc.Interval(id="trades-refresh", interval=10000, n_intervals=0),
    ])


def _positions_placeholder():
    return html.P("Geen open posities — systeem nog niet gestart of paper account leeg.",
                  style={"color": COLORS["muted"], "fontSize": "0.85rem"})

def _orders_placeholder():
    return html.P("Geen open orders.",
                  style={"color": COLORS["muted"], "fontSize": "0.85rem"})

def _trades_placeholder():
    return html.P("Geen voltooide trades in geselecteerde periode.",
                  style={"color": COLORS["muted"], "fontSize": "0.85rem"})


def _make_positions_table(positions: list) -> dbc.Table:
    header = html.Tr([
        html.Th(h, style={"color": COLORS["muted"], "fontSize": "0.75rem", "borderColor": COLORS["border"]})
        for h in ["Ticker", "Qty", "Gem. Kostprijs", "Huidige Prijs", "Marktwaarde", "Unreal. P&L", "Return", "Gewicht"]
    ])
    rows = []
    for p in positions:
        pnl = p.get("unrealized_pnl", 0) or 0
        ret = p.get("return_pct", 0) or 0
        color = COLORS["green"] if pnl >= 0 else COLORS["red"]
        rows.append(html.Tr([
            html.Td(html.Strong(p.get("symbol", ""), style={"color": COLORS["accent"]})),
            html.Td(f"{float(p.get('qty', 0)):.0f}", style={"color": COLORS["text"]}),
            html.Td(f"${float(p.get('avg_entry_price', 0) or 0):,.2f}", style={"color": COLORS["muted"]}),
            html.Td(f"${float(p.get('current_price', 0) or 0):,.2f}", style={"color": COLORS["text"]}),
            html.Td(f"${float(p.get('market_value', 0) or 0):,.0f}", style={"color": COLORS["text"]}),
            html.Td(f"${pnl:+,.0f}", style={"color": color}),
            html.Td(f"{ret:+.2f}%", style={"color": color}),
            html.Td(f"{float(p.get('asset_marginable', False) and 0 or 0):.1f}%", style={"color": COLORS["muted"]}),
        ], style={"borderColor": COLORS["border"]}))
    return dbc.Table([html.Thead(header), html.Tbody(rows)],
                     bordered=False, hover=True, responsive=True, size="sm",
                     style={"color": COLORS["text"]})


def _make_orders_table(orders: list) -> dbc.Table:
    header = html.Tr([
        html.Th(h, style={"color": COLORS["muted"], "fontSize": "0.75rem", "borderColor": COLORS["border"]})
        for h in ["ID", "Ticker", "Side", "Qty", "Type", "Limiet", "Status", "Ingediend"]
    ])
    rows = []
    for o in orders:
        side = o.get("side", "")
        color = COLORS["green"] if side == "buy" else COLORS["red"]
        rows.append(html.Tr([
            html.Td(str(o.get("id", ""))[:8] + "…", style={"color": COLORS["muted"], "fontSize": "0.75rem"}),
            html.Td(html.Strong(o.get("symbol", ""), style={"color": COLORS["accent"]})),
            html.Td(dbc.Badge(side.upper(), color="success" if side == "buy" else "danger")),
            html.Td(str(o.get("qty", "")), style={"color": COLORS["text"]}),
            html.Td(o.get("type", "").upper(), style={"color": COLORS["muted"]}),
            html.Td(f"${float(o.get('limit_price', 0) or 0):,.2f}" if o.get("limit_price") else "Market",
                    style={"color": COLORS["text"]}),
            html.Td(dbc.Badge(o.get("status", ""), color="warning")),
            html.Td(str(o.get("submitted_at", ""))[:16], style={"color": COLORS["muted"], "fontSize": "0.75rem"}),
        ], style={"borderColor": COLORS["border"]}))
    return dbc.Table([html.Thead(header), html.Tbody(rows)],
                     bordered=False, hover=True, responsive=True, size="sm",
                     style={"color": COLORS["text"]})


def _make_trades_table(trades: list) -> dbc.Table:
    header = html.Tr([
        html.Th(h, style={"color": COLORS["muted"], "fontSize": "0.75rem", "borderColor": COLORS["border"]})
        for h in ["Ticker", "Side", "Qty", "Fill Prijs", "Waarde", "TOB", "Commissie", "Tijdstip"]
    ])
    rows = []
    for t in trades:
        side = t.get("side", "")
        color = COLORS["green"] if side == "buy" else COLORS["red"]
        qty = float(t.get("qty", 0) or 0)
        price = float(t.get("filled_avg_price", 0) or 0)
        value = qty * price
        tob = value * 0.0035
        comm = max(qty * 0.005, 1.0)
        rows.append(html.Tr([
            html.Td(html.Strong(t.get("symbol", ""), style={"color": COLORS["accent"]})),
            html.Td(dbc.Badge(side.upper(), color="success" if side == "buy" else "danger")),
            html.Td(f"{qty:.0f}", style={"color": COLORS["text"]}),
            html.Td(f"${price:,.2f}", style={"color": COLORS["text"]}),
            html.Td(f"${value:,.0f}", style={"color": COLORS["text"]}),
            html.Td(f"${tob:,.2f}", style={"color": COLORS["yellow"]}),
            html.Td(f"${comm:,.2f}", style={"color": COLORS["muted"]}),
            html.Td(str(t.get("filled_at", "") or t.get("updated_at", ""))[:16],
                    style={"color": COLORS["muted"], "fontSize": "0.75rem"}),
        ], style={"borderColor": COLORS["border"]}))
    return dbc.Table([html.Thead(header), html.Tbody(rows)],
                     bordered=False, hover=True, responsive=True, size="sm",
                     style={"color": COLORS["text"]})


@app.callback(
    Output("open-positions-table", "children"),
    Output("positions-count", "children"),
    Output("open-orders-table", "children"),
    Output("orders-count", "children"),
    Output("completed-trades-table", "children"),
    Output("total-tob", "children"),
    Output("total-commission", "children"),
    Output("realized-pnl", "children"),
    Output("trade-count", "children"),
    Input("trades-refresh", "n_intervals"),
    Input("trades-period", "value"),
    prevent_initial_call=False,
)
def update_trades_tab(n, period_days):
    import os
    from dotenv import load_dotenv
    load_dotenv()

    alpaca_key    = os.getenv("ALPACA_API_KEY", "")
    alpaca_secret = os.getenv("ALPACA_API_SECRET", "")
    base_url      = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    positions_table = _positions_placeholder()
    positions_label = ""
    orders_table    = _orders_placeholder()
    orders_label    = ""
    trades_table    = _trades_placeholder()
    total_tob       = "$0.00"
    total_comm      = "$0.00"
    realized_pnl    = "$0.00"
    trade_count     = "0"

    if not alpaca_key or alpaca_key.startswith("your_"):
        return positions_table, positions_label, orders_table, orders_label, \
               trades_table, total_tob, total_comm, realized_pnl, trade_count

    headers = {"APCA-API-KEY-ID": alpaca_key, "APCA-API-SECRET-KEY": alpaca_secret}

    try:
        import requests as req

        # ── Open posities ──────────────────────────────────────
        r = req.get(f"{base_url}/v2/positions", headers=headers, timeout=5)
        if r.status_code == 200:
            positions = r.json()
            if positions:
                positions_table = _make_positions_table(positions)
                positions_label = f"{len(positions)} posities"
            else:
                positions_label = "0 posities"

        # ── Open orders ────────────────────────────────────────
        r = req.get(f"{base_url}/v2/orders", headers=headers,
                    params={"status": "open", "limit": 50}, timeout=5)
        if r.status_code == 200:
            orders = r.json()
            if orders:
                orders_table = _make_orders_table(orders)
                orders_label = f"{len(orders)} orders"
            else:
                orders_label = "0 orders"

        # ── Voltooide trades ───────────────────────────────────
        from datetime import datetime, timedelta, timezone
        days = int(period_days or 7)
        after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        r = req.get(f"{base_url}/v2/orders", headers=headers,
                    params={"status": "closed", "limit": 200, "after": after,
                            "direction": "desc"}, timeout=5)
        if r.status_code == 200:
            all_orders = r.json()
            filled = [o for o in all_orders if o.get("status") == "filled"]
            if filled:
                trades_table = _make_trades_table(filled)
                tob_sum  = sum(float(o.get("qty", 0) or 0) * float(o.get("filled_avg_price", 0) or 0) * 0.0035 for o in filled)
                comm_sum = sum(max(float(o.get("qty", 0) or 0) * 0.005, 1.0) for o in filled)
                pnl_sum  = 0.0  # alleen via portfolio endpoint beschikbaar
                total_tob  = f"${tob_sum:,.2f}"
                total_comm = f"${comm_sum:,.2f}"
                realized_pnl = f"${pnl_sum:+,.2f}"
                trade_count  = str(len(filled))

    except Exception as e:
        positions_table = html.P(f"Fout bij ophalen: {str(e)[:80]}",
                                 style={"color": COLORS["red"], "fontSize": "0.8rem"})

    return positions_table, positions_label, orders_table, orders_label, \
           trades_table, total_tob, total_comm, realized_pnl, trade_count


# ─── Tab 6: Backtest ──────────────────────────────────────────────


# ─── Backtest: verloopgrafieken ───────────────────────────────────

ROOT = Path(__file__).parent.parent
EQUITY_CURVE_PATH = ROOT / "backtest_results_equity_curve.csv"
PROGRESS_PATH = ROOT / "backtest_progress.json"


def _load_equity_curve() -> pd.DataFrame:
    """Het per-dag verloop van de laatste backtest, of leeg als er geen is."""
    if not EQUITY_CURVE_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(EQUITY_CURVE_PATH, parse_dates=["date"], index_col="date")
        return df
    except Exception:
        return pd.DataFrame()


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False,
                       font={"color": COLORS["muted"], "size": 13})
    fig.update_layout(
        paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        xaxis={"visible": False}, yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 20, "b": 20}, height=260,
    )
    return fig


def _style_axes(fig: go.Figure, height: int, ytitle: str = "") -> go.Figure:
    fig.update_layout(
        paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        font={"color": COLORS["text"], "size": 11},
        margin={"l": 55, "r": 20, "t": 30, "b": 35},
        height=height, hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
    )
    grid = {"gridcolor": COLORS["border"], "zerolinecolor": COLORS["border"]}
    fig.update_layout(
        xaxis={**grid},
        yaxis={"title": {"text": ytitle}, **grid},
    )
    return fig


def make_equity_figure(df: pd.DataFrame) -> go.Figure:
    """Portefeuillewaarde tegen de benchmark, beide geïndexeerd op 100."""
    if df.empty or "nav" not in df:
        return _empty_figure("Nog geen backtest gedraaid")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["nav"] / df["nav"].iloc[0] * 100,
        name="Portefeuille", line={"color": COLORS["accent"], "width": 2},
    ))
    if "benchmark" in df and df["benchmark"].notna().any():
        bench = df["benchmark"].ffill()
        fig.add_trace(go.Scatter(
            x=df.index, y=bench / bench.iloc[0] * 100,
            name="Benchmark", line={"color": COLORS["muted"], "width": 1.5, "dash": "dot"},
        ))
    fig.update_yaxes(type="log")
    return _style_axes(fig, 320, "Geïndexeerd (start = 100, log)")


def make_drawdown_figure(df: pd.DataFrame) -> go.Figure:
    """Hoe ver onder de vorige top de portefeuille stond."""
    if df.empty or "drawdown" not in df:
        return _empty_figure("Nog geen backtest gedraaid")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["drawdown"] * 100, name="Drawdown",
        fill="tozeroy", line={"color": COLORS["red"], "width": 1},
        fillcolor="rgba(239,68,68,0.25)",
    ))
    return _style_axes(fig, 220, "Onder de top (%)")


def make_exposure_figure(df: pd.DataFrame) -> go.Figure:
    """Het Azië-signaal en hoeveel van de portefeuille daardoor belegd stond."""
    if df.empty or "gross_exposure" not in df:
        return _empty_figure("Geen sessie-overlay in deze run")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["gross_exposure"] * 100, name="Belegd deel",
        line={"color": COLORS["green"], "width": 1.5}, fill="tozeroy",
        fillcolor="rgba(16,185,129,0.15)",
    ))
    has_risk_on = "risk_on" in df and df["risk_on"].notna().any()
    if has_risk_on:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["risk_on"], name="Azië/Europa risk-on",
            line={"color": COLORS["purple"], "width": 1}, yaxis="y2", opacity=0.75,
        ))

    fig = _style_axes(fig, 260, "Belegd (% van portefeuille)")
    fig.update_layout(yaxis={"range": [0, 105]})

    # De tweede as pas na _style_axes: die stuurt alleen de primaire aan.
    if has_risk_on:
        fig.update_layout(yaxis2={
            "overlaying": "y", "side": "right", "range": [-1, 1],
            "title": {"text": "risk-on (−1 = risk-off)",
                      "font": {"color": COLORS["purple"]}},
            "tickfont": {"color": COLORS["purple"]},
            "zeroline": True, "zerolinecolor": COLORS["purple"],
            "showgrid": False,
        })
    return fig


def make_progress_display() -> html.Div:
    """Leest het voortgangsbestand dat een lopende backtest wegschrijft."""
    import time as _time

    if not PROGRESS_PATH.exists():
        return html.Div()
    try:
        with open(PROGRESS_PATH) as f:
            p = json.load(f)
    except Exception:
        return html.Div()

    stale = _time.time() - p.get("updated_at", 0) > 120
    if p.get("done"):
        return html.Div([
            html.Span("✓ Klaar", style={"color": COLORS["green"], "fontWeight": "bold"}),
            html.Span(f"  ·  {p.get('elapsed_s', 0):.0f}s  ·  {p.get('trades', 0):,} trades",
                      style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
        ])
    if stale:
        return html.Div(
            f"Laatste voortgang {p.get('pct', 0):.0f}% (geen update meer — run gestopt?)",
            style={"color": COLORS["yellow"], "fontSize": "0.8rem"},
        )

    pct = p.get("pct", 0)
    return html.Div([
        dbc.Progress(value=pct, label=f"{pct:.0f}%", striped=True, animated=True,
                     color="info", style={"height": "20px"}),
        html.Div(
            f"{p.get('date', '')}  ·  NAV ${p.get('nav', 0):,.0f} "
            f"({p.get('return_pct', 0) * 100:+.1f}%)  ·  {p.get('regime', '')}  ·  "
            f"{p.get('trades', 0):,} trades  ·  {p.get('elapsed_s', 0):.0f}s",
            style={"color": COLORS["muted"], "fontSize": "0.75rem", "marginTop": "6px"},
        ),
    ])


def make_backtest_tab():
    results_path = Path(__file__).parent.parent / "backtest_results.json"
    data = {}
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)

    curve = _load_equity_curve()

    result_display = html.Div()
    if data:
        rows = [
            ("Periode",                f"{data.get('start_date')} → {data.get('end_date')}"),
            ("Startkapitaal",          f"$100,000"),
            ("Eindwaarde (NAV)",       f"${data.get('final_nav', 0):,.0f}"),
            ("Total Return",           f"{data.get('total_return', 0)*100:+.2f}%"),
            ("Jaarlijks rendement",    f"{data.get('annualized_return', 0)*100:+.2f}%"),
            ("Alpha vs benchmark",     f"{data.get('alpha', 0)*100:+.2f}%"),
            ("Beta",                   f"{data.get('beta', 0):.3f}"),
            ("Sharpe Ratio",           f"{data.get('sharpe', 0):.3f}"),
            ("Sortino Ratio",          f"{data.get('sortino', 0):.3f}"),
            ("Calmar Ratio",           f"{data.get('calmar', 0):.3f}"),
            ("Max Drawdown",           f"{data.get('max_drawdown', 0)*100:.2f}%"),
            ("Ann. Volatiliteit",      f"{data.get('annualized_vol', 0)*100:.2f}%"),
            ("VaR (95%)",              f"{data.get('var_95', 0)*100:.2f}%"),
            ("Aantal trades",          f"{data.get('total_trades', 0):,}"),
            ("Commissie betaald",      f"${data.get('total_commission', 0):,.2f}"),
            ("TOB Belgie betaald",     f"${data.get('total_tob', 0):,.2f}"),
            ("Kosten drag p.j.",       f"{data.get('cost_drag_annualized', 0)*100:.2f}%"),
        ]
        result_display = dbc.Table([
            html.Tbody([
                html.Tr([
                    html.Td(label, style={"color": COLORS["muted"], "fontSize": "0.85rem", "width": "50%"}),
                    html.Td(value, style={"color": COLORS["text"], "fontWeight": "bold"}),
                ])
                for label, value in rows
            ])
        ], bordered=False, size="sm", style={"color": COLORS["text"]})

    return html.Div([
        html.H4("Backtest Engine", style={"color": COLORS["text"]}),
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Instellingen", style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
                    dbc.CardBody([
                        dbc.Label("Start datum", style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
                        dcc.Input(id="bt-start", value="2019-01-01", type="text",
                                  style={"backgroundColor": COLORS["border"], "color": COLORS["text"],
                                         "border": "none", "borderRadius": "6px", "padding": "6px 10px",
                                         "width": "100%", "marginBottom": "10px"}),
                        dbc.Label("Eind datum", style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
                        dcc.Input(id="bt-end", value="2024-12-31", type="text",
                                  style={"backgroundColor": COLORS["border"], "color": COLORS["text"],
                                         "border": "none", "borderRadius": "6px", "padding": "6px 10px",
                                         "width": "100%", "marginBottom": "10px"}),
                        dbc.Label("Startkapitaal ($)", style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
                        dcc.Input(id="bt-capital", value="100000", type="number",
                                  style={"backgroundColor": COLORS["border"], "color": COLORS["text"],
                                         "border": "none", "borderRadius": "6px", "padding": "6px 10px",
                                         "width": "100%", "marginBottom": "16px"}),
                        html.Div([
                            dbc.Checklist(
                                id="bt-options",
                                options=[
                                    {"label": " Walk-Forward validatie", "value": "wf"},
                                    {"label": " TOB taks meenemen", "value": "tob"},
                                ],
                                value=["tob"],
                                style={"color": COLORS["text"], "fontSize": "0.85rem"},
                            ),
                        ], className="mb-3"),
                        dbc.Button("▶  Backtest Starten", id="bt-run-btn", color="primary",
                                   style={"width": "100%", "fontWeight": "bold"}),
                        html.Div(id="bt-status", className="mt-2",
                                 style={"color": COLORS["muted"], "fontSize": "0.8rem", "textAlign": "center"}),
                        html.Hr(style={"borderColor": COLORS["border"]}),
                        dbc.Label("Voortgang", style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
                        html.Div(id="bt-progress"),
                    ])
                ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}),
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Verloop van de portefeuille",
                                   style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
                    dbc.CardBody([
                        dcc.Graph(figure=make_equity_figure(curve), config={"displayModeBar": False}),
                        dcc.Graph(figure=make_drawdown_figure(curve), config={"displayModeBar": False}),
                    ]),
                ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                          "marginBottom": "16px"}),

                dbc.Card([
                    dbc.CardHeader("Azië/Europa-signaal en belegd deel",
                                   style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
                    dbc.CardBody([
                        html.P(
                            "De paarse lijn is het risk-on signaal uit de Aziatische en Europese "
                            "sessies van dezelfde dag; de groene vlak eronder is hoeveel procent "
                            "van de portefeuille daardoor belegd stond in plaats van in cash.",
                            style={"color": COLORS["muted"], "fontSize": "0.8rem"},
                        ),
                        dcc.Graph(figure=make_exposure_figure(curve), config={"displayModeBar": False}),
                    ]),
                ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                          "marginBottom": "16px"}),

                dbc.Card([
                    dbc.CardHeader("Cijfers van de laatste run",
                                   style={"color": COLORS["text"], "backgroundColor": COLORS["card"]}),
                    dbc.CardBody([
                        result_display if data else html.P(
                            "Nog geen backtest uitgevoerd. Klik 'Backtest Starten'.",
                            style={"color": COLORS["muted"]}
                        )
                    ]),
                ], style={"backgroundColor": COLORS["card"], "border": f"1px solid {COLORS['border']}"}),
            ], width=9),
        ]),
    ])


@app.callback(
    Output("bt-status", "children"),
    Input("bt-run-btn", "n_clicks"),
    State("bt-start", "value"),
    State("bt-end", "value"),
    State("bt-capital", "value"),
    prevent_initial_call=True,
    running=[(Output("bt-run-btn", "disabled"), True, False)],
)
def run_backtest_callback(n_clicks, start, end, capital):
    if not n_clicks:
        return ""
    try:
        import warnings
        warnings.filterwarnings("ignore")
        from backtest.runner import run_single, save_results

        from config.settings import settings

        report, engine = run_single(
            tickers=list(settings.universe),
            start=start,
            end=end,
            initial_capital=float(capital or 100000),
            warmup_bars=252,
            verbose=False,
            return_engine=True,
            progress_path=str(PROGRESS_PATH),
        )
        save_results(report, str(ROOT / "backtest_results.json"))

        curve = engine.equity_curve()
        if not curve.empty:
            curve.to_csv(EQUITY_CURVE_PATH)

        return (
            f"Klaar! Sharpe={report.sharpe:.3f} | "
            f"Return={report.total_return * 100:+.1f}% | "
            "Herlaad de pagina voor de grafieken."
        )
    except Exception as e:
        return f"Fout: {str(e)[:120]}"


@app.callback(
    Output("bt-progress", "children"),
    Input("interval-slow", "n_intervals"),
    prevent_initial_call=False,
)
def update_backtest_progress(n):
    return make_progress_display()


# ─── Clock callback ───────────────────────────────────────────────

@app.callback(Output("live-clock", "children"), Input("interval-fast", "n_intervals"))
def update_clock(n):
    from datetime import datetime
    import pytz
    now = datetime.now(pytz.timezone("Europe/Brussels"))
    return now.strftime("Brussels %H:%M:%S  |  %a %d %b %Y")


if __name__ == "__main__":
    print("AlphaEngine Dashboard starten op http://127.0.0.1:8050")
    app.run(debug=False, host="127.0.0.1", port=8050)
