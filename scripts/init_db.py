"""Database initialisatie — run dit eenmalig voor eerste gebruik."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


async def main():
    from db.session import init_db
    print("Database aanmaken...")
    await init_db()
    print("Klaar. Tabellen aangemaakt in hedge_fund.db")


if __name__ == "__main__":
    asyncio.run(main())
