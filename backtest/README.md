# Backtest: strategie over twee decennia met Azië/Europa-sessiesignaal

## Snel starten

```bash
# Let op: NIET requirements.txt — dat installeert het volledige
# live-tradingsysteem (PyTorch, transformers, redis, fastapi), ruim 2 GB
# die de backtest niet gebruikt.
pip install -r requirements-backtest.txt

# Twee decennia, volledig universum, met de sessie-overlay
python backtest/runner.py --two-decades

# Met en zonder overlay, om te zien wat het signaal bijdraagt
python backtest/runner.py --two-decades --compare-sessions

# Vaste periode
python backtest/runner.py --start 2005-01-01 --end 2025-01-01
```

De eerste run downloadt de data en schrijft die naar `data/cache/ohlcv/`.
Elke volgende run leest uit die cache en heeft geen netwerk meer nodig.

## Benodigde pakketten

`requirements-backtest.txt` bevat precies wat de backtest importeert. Eén
afhankelijkheid verdient toelichting: **PyPortfolioOpt is niet optioneel.**
Zonder dat pakket falen de MVO- en Black-Litterman-optimizers, en vangt
`BacktestEngine._optimize_portfolio` die fout stil af met gelijke gewichten.
De backtest draait dan gewoon door, maar meet een andere strategie dan je
denkt te testen — en niets in de uitvoer verraadt dat.

`riskfolio-lib` is wél optioneel: HRP en risk parity hebben een ingebouwde
pandas-fallback.

## Waar de data vandaan komt

`data/providers/market_history.py` probeert bronnen op volgorde:

1. **cache** — `data/cache/ohlcv/<symbool>.csv`
2. **stooq** — gratis, geen API-key, ~30 jaar dagelijkse OHLCV
3. **yfinance** — fallback

Met `--sources cache` draait alles offline. De cachemap is te verplaatsen met
de omgevingsvariabele `HEDGEFUND_CACHE_DIR`.

Eigen data toevoegen kan door een CSV in de cachemap te zetten met de kolommen
`date,open,high,low,close,volume`.

## Het Azië/Europa-signaal

De handelsdag loopt de klok rond. Op kalenderdag *t*, in Belgische tijd:

| Sessie | Sluit |
|---|---|
| Tokio, Hongkong, Shanghai, Seoel, Sydney, Taipei | 06:00 – 09:00 |
| Frankfurt, Londen, Parijs, Amsterdam | 17:30 |
| New York | 22:00 (opent 15:30) |

De strategie berekent haar signalen op de Amerikaanse slotkoers van dag *t* en
laat de broker uitvoeren op de opening van dag *t+1*. Op dat beslismoment zijn
de Aziatische én de Europese sessie van dag *t* allang gesloten. Hun dagbereik
is dus bruikbare informatie, zonder in de toekomst te kijken.

Per index wordt gemeten:

| Feature | Betekenis |
|---|---|
| `range_pos` | `(close − low) / (high − low)` — 0 = gesloten op de dagbodem, 1 = op de top |
| `breakout` | +1 als de close boven de high van gisteren ligt, −1 als eronder |
| `ret`, `gap` | dagrendement en openingsgat |
| `range_pct` | `(high − low) / vorige close` — intraday-volatiliteit |
| `trend` | close ten opzichte van het 20-daags gemiddelde |

Die worden per regio gemiddeld, aangevuld met *breadth* (welk deel van de
regio in de bovenste helft van zijn dagbereik sloot), en samengevat in één
`risk_on`-score tussen −1 en +1. Azië weegt zwaarder dan Europa: het sluit het
verst vóór de Amerikaanse opening en bevat dus de meeste nog niet verwerkte
informatie. Een abnormaal breed Aziatisch dagbereik trekt de score omlaag,
ongeacht de richting — brede ranges zijn stress.

Alle normalisaties gebruiken een achterwaarts rollend venster van 252 dagen.
Er wordt nergens over de volledige steekproef geschaald.

## Hoe het signaal de portefeuille stuurt

`SessionOverlay` vertaalt de score naar twee ingrepen:

1. **Bruto-exposure.** Bij aanhoudend risk-off schuift een deel naar cash, tot
   minimaal 35% belegd. Het plafond is 100%: de overlay kan risico wegnemen,
   nooit toevoegen met geleend geld. De exposure beweegt in stappen van 10%,
   anders herweegt de engine dagelijks de hele portefeuille en eet het
   kostendrag — vooral de Belgische TOB van 0,35% per transactie — het
   voordeel op.
2. **Factorweging.** Bij risk-off verschuift gewicht van momentum naar low-vol
   en quality.

De score wordt over 3 dagen gladgestreken: één zwakke Aziatische sessie is
ruis, drie op rij is een signaal.

Na afloop schrijft de runner `*_session_diagnostics.csv` weg met per
handelsdag de score, de gekozen exposure en de onderliggende features.

## Testen zonder netwerk

```bash
python scripts/synthetic_market_data.py --out /tmp/cache --tickers 100
HEDGEFUND_CACHE_DIR=/tmp/cache python backtest/runner.py \
    --start 2005-01-01 --end 2025-08-01 --sources cache --compare-sessions
```

Dat genereert een random-walk met volatiliteitsregimes en een gemeenschappelijke
wereldfactor. **Het is geen echte marktdata** — het valideert alleen of de
pipeline werkt, en zegt niets over de strategie.
