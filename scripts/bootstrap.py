"""Bootstrap: copy .env.example to .env and verify API keys are set."""
from __future__ import annotations

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    env_path = os.path.join(ROOT, ".env")
    example_path = os.path.join(ROOT, ".env.example")

    if not os.path.exists(env_path):
        shutil.copy(example_path, env_path)
        print(f"Created {env_path} from example.")
        print("→ Fill in your API keys in .env before running main.py")
    else:
        print(f".env already exists at {env_path}")

    # Check required keys
    from dotenv import load_dotenv
    load_dotenv(env_path)

    required = ["ANTHROPIC_API_KEY", "FMP_API_KEY"]
    optional = ["ALPACA_API_KEY", "ALPACA_API_SECRET", "FRED_API_KEY", "NEWS_API_KEY"]

    print("\n--- API Key Status ---")
    for key in required:
        val = os.getenv(key, "")
        status = "✓ SET" if val and not val.startswith("your_") else "✗ MISSING (required)"
        print(f"  {key}: {status}")

    for key in optional:
        val = os.getenv(key, "")
        status = "✓ SET" if val and not val.startswith("your_") else "○ not set (optional)"
        print(f"  {key}: {status}")

    print("\nTo start in paper trading mode:")
    print("  python main.py")
    print("\nNote: Without API keys, system uses yfinance (free) + PaperSimulator")


if __name__ == "__main__":
    main()
