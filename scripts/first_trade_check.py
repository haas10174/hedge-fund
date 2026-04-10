"""
First Trade Readiness Check
Controleert of alle APIs, accounts en systemen klaar zijn voor de eerste trade.
Run: python scripts/first_trade_check.py
"""
from __future__ import annotations

import os
import sys
import socket
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  {GREEN}[OK]{RESET}    {msg}")
def fail(msg):  print(f"  {RED}[MISSING]{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}[WARN]{RESET}  {msg}")
def info(msg):  print(f"  {BLUE}[INFO]{RESET}  {msg}")


def check_env():
    print(f"\n{BOLD}1. API KEYS (.env){RESET}")
    env_path = Path(".env")
    if not env_path.exists():
        fail(".env bestand niet gevonden — kopieer .env.example naar .env")
        return

    from dotenv import load_dotenv
    load_dotenv()

    checks = [
        ("ANTHROPIC_API_KEY",  True,  "Claude LLM agents (CIO, Compliance, Research...)"),
        ("FMP_API_KEY",        True,  "Fundamentals, earnings, insider data (financialmodelingprep.com)"),
        ("FRED_API_KEY",       False, "Macro data — gratis zonder key, hogere limieten met key"),
        ("NEWS_API_KEY",       False, "Nieuws sentiment — gratis tier beschikbaar"),
        ("ALPACA_API_KEY",     False, "Paper trading broker — gratis account"),
        ("ALPACA_API_SECRET",  False, "Paper trading broker"),
        ("IBKR_HOST",          False, "Interactive Brokers — voor live trading later"),
    ]

    all_required_ok = True
    for key, required, description in checks:
        val = os.getenv(key, "")
        is_set = val and not val.startswith("your_")
        if is_set:
            ok(f"{key} — {description}")
        elif required:
            fail(f"{key} — VEREIST — {description}")
            all_required_ok = False
        else:
            warn(f"{key} — optioneel — {description}")

    return all_required_ok


def check_database():
    print(f"\n{BOLD}2. DATABASE{RESET}")
    db_path = Path("hedge_fund.db")
    if db_path.exists():
        size_kb = db_path.stat().st_size / 1024
        ok(f"hedge_fund.db aanwezig ({size_kb:.1f} KB) — {db_path.absolute()}")
    else:
        fail("hedge_fund.db niet gevonden — run: python scripts/init_db.py")


def check_ibkr():
    print(f"\n{BOLD}3. INTERACTIVE BROKERS (voor live trading){RESET}")

    # Check of TWS/Gateway bereikbaar is
    ports = {"TWS Paper": 7497, "TWS Live": 7496, "Gateway Paper": 4002, "Gateway Live": 4001}
    tws_running = False
    for name, port in ports.items():
        try:
            s = socket.socket()
            s.settimeout(1)
            s.connect(("127.0.0.1", port))
            s.close()
            ok(f"{name} bereikbaar op poort {port}")
            tws_running = True
        except Exception:
            info(f"{name} niet actief op poort {port}")

    if not tws_running:
        warn("TWS/IB Gateway niet actief — start dit voor live data en trading")
        print(f"         Download: https://www.interactivebrokers.com/en/trading/tws.php")
        print(f"         Belgische rekening: via IBKR Ireland (EU entiteit)")

    # Account tips
    print()
    info("IBKR account openen:")
    info("  1. Ga naar ibkr.ie (IBKR Ireland — EU entiteit voor Belgische residents)")
    info("  2. Individual account, 'Cash' account type")
    info("  3. W-8BEN formulier invullen (US tax treaty — capital gains belastingvrij)")
    info("  4. Minimum deposit: $2,000 (of equivalent EUR)")
    info("  5. API toegang inschakelen: TWS > Edit > Global Configuration > API")
    info("  6. 'Enable ActiveX and Socket Clients' aanvinken")


def check_broker_paper():
    print(f"\n{BOLD}4. ALPACA PAPER TRADING (gratis, nu al starten){RESET}")

    alpaca_key = os.getenv("ALPACA_API_KEY", "")
    if alpaca_key and not alpaca_key.startswith("your_"):
        ok("Alpaca API key aanwezig")
        try:
            import requests
            resp = requests.get(
                "https://paper-api.alpaca.markets/v2/account",
                headers={"APCA-API-KEY-ID": alpaca_key, "APCA-API-SECRET-KEY": os.getenv("ALPACA_API_SECRET", "")},
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                ok(f"Alpaca paper account actief — equity: ${float(data.get('equity', 0)):,.0f}")
            else:
                warn(f"Alpaca API fout: {resp.status_code}")
        except Exception as e:
            warn(f"Alpaca check mislukt: {e}")
    else:
        warn("Alpaca key niet ingesteld")
        info("  Account aanmaken (gratis): https://alpaca.markets")
        info("  Paper trading = gratis, geen echt geld, zelfde API als live")


def check_data_providers():
    print(f"\n{BOLD}5. DATA PROVIDERS{RESET}")

    # yfinance altijd beschikbaar
    try:
        import yfinance as yf
        data = yf.download("SPY", period="2d", progress=False)
        if not data.empty:
            ok("yfinance — SPY prijs opgehaald (gratis fallback)")
        else:
            warn("yfinance — geen data teruggekomen")
    except Exception as e:
        fail(f"yfinance — {e}")

    # FMP
    fmp_key = os.getenv("FMP_API_KEY", "")
    if fmp_key and not fmp_key.startswith("your_"):
        try:
            import requests
            resp = requests.get(
                f"https://financialmodelingprep.com/api/v3/profile/AAPL?apikey={fmp_key}",
                timeout=5,
            )
            if resp.status_code == 200 and resp.json():
                ok("FMP API — AAPL profiel opgehaald")
            else:
                warn(f"FMP API fout: {resp.status_code}")
        except Exception as e:
            warn(f"FMP check mislukt: {e}")
    else:
        warn("FMP key niet ingesteld — gratis tier: 250 calls/dag")
        info("  Aanmelden: https://financialmodelingprep.com/developer/docs")

    # FRED
    try:
        import requests
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations?series_id=VIXCLS&limit=1&api_key=anonymous&file_type=json",
            timeout=5,
        )
        if resp.status_code == 200:
            ok("FRED API — bereikbaar (gratis, geen key nodig voor basis)")
        else:
            warn(f"FRED niet bereikbaar: {resp.status_code}")
    except Exception as e:
        warn(f"FRED check mislukt: {e}")


def check_system():
    print(f"\n{BOLD}6. SYSTEEM{RESET}")

    modules = [
        ("numpy",         "numerieke berekeningen"),
        ("pandas",        "data verwerking"),
        ("scipy",         "statistiek"),
        ("sklearn",       "machine learning"),
        ("hmmlearn",      "regime detectie"),
        ("arch",          "GARCH volatiliteit"),
        ("pypfopt",       "portfolio optimalisatie"),
        ("riskfolio",     "HRP/Risk Parity"),
        ("cvxpy",         "convex optimalisatie"),
        ("dash",          "dashboard"),
        ("sqlalchemy",    "database"),
        ("anthropic",     "LLM agents"),
        ("plotly",        "grafieken"),
    ]

    all_ok = True
    for module, desc in modules:
        try:
            __import__(module)
            ok(f"{module} — {desc}")
        except ImportError:
            fail(f"{module} — {desc} — run: pip install {module}")
            all_ok = False

    return all_ok


def print_roadmap():
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}EERSTE TRADE ROADMAP{RESET}")
    print(f"{'='*60}")
    print(f"""
{BOLD}FASE 1 — PAPER TRADING (nu mogelijk){RESET}
  1. Maak Alpaca account aan (gratis): alpaca.markets
  2. Voeg ALPACA_API_KEY en SECRET toe aan .env
  3. Voeg ANTHROPIC_API_KEY toe aan .env (voor LLM agents)
  4. python main.py  =>  systeem start in paper trading modus
  5. Dashboard: http://127.0.0.1:8050
  6. Observeer 4-8 weken live paper trading
  7. Valideer: zijn de agent signalen coherent?

{BOLD}FASE 2 — LIVE TRADING VIA IBKR (2-4 weken setup){RESET}
  1. Open IBKR Ireland account (ibkr.ie)
     - Individual account, Cash type
     - W-8BEN formulier (US tax treaty)
     - Minimum $2,000 deposit
     - Verwachte doorlooptijd: 2-5 werkdagen
  2. Download TWS (Trader Workstation)
  3. API inschakelen in TWS settings
  4. .env updaten: PAPER_TRADING=false + IBKR settings
  5. Eerste live trade via systeem

{BOLD}BELGISCHE BELASTING — WAT JE MOET WETEN{RESET}
  TOB (Taks op Beursverrichtingen):
    - 0.35% per transactie op buitenlandse aandelen
    - AUTOMATISCH ingehouden via IBKR bij Belgisch account
    - Al meegenomen in ons systeem (TOB-aware rebalancer)
    - Tip: rebalanceer max 2x per week (systeem doet dit al)

  Capital Gains:
    - Voor particulieren: BELASTINGVRIJ in België
    - Geldt ook voor professionele traders via BVBA/BV structuur
    - Dividenden: 30% roerende voorheffing (IBKR houdt in)

{BOLD}KOSTEN OVERZICHT (live trading IBKR){RESET}
  IBKR commissie:        ~$0.005/aandeel (min $1/order)
  TOB:                   0.35% per transactie
  Data subscriptions:    ~$10-30/maand (US stocks)
  FMP data:              $14/maand (Starter plan)
  Anthropic API:         ~$5-10/dag (LLM agents)
  Totaal maandelijks:    ~$50-80 fixed costs

{BOLD}MINIMAAL STARTKAPITAAL AANBEVOLEN{RESET}
  Paper trading:         $0 (gratis)
  Live trading:          $10,000+ (IBKR minimum $2k, maar voor
                         significante returns en kosten dekken)
  Serieus fund:          $50,000+
""")


def main():
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  ALPHAENGINE FUND — FIRST TRADE READINESS CHECK{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    from dotenv import load_dotenv
    load_dotenv()

    env_ok = check_env()
    check_database()
    check_ibkr()
    check_broker_paper()
    check_data_providers()
    sys_ok = check_system()

    print(f"\n{BOLD}SAMENVATTING{RESET}")
    if env_ok and sys_ok:
        print(f"  {GREEN}Systeem klaar voor paper trading!{RESET}")
        print(f"  {YELLOW}Voeg Alpaca keys toe in .env en run: python main.py{RESET}")
    else:
        print(f"  {RED}Nog actie vereist — zie items hierboven{RESET}")

    print_roadmap()


if __name__ == "__main__":
    main()
