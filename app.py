# app.py
import os
import io
import time
import random
import pandas as pd
import numpy as np
import requests
from zoneinfo import ZoneInfo
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

# Matplotlib w trybie headless (Docker)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================== KONFIG ==================
WEBHOOK = os.environ["DISCORD_WEBHOOK_URL"]
TZ = ZoneInfo(os.environ.get("TZ", "Europe/Warsaw"))
START = os.environ.get("GEM_START", "2014-01-01")
RUN_ON_START = os.environ.get("RUN_ON_START", "false").lower() in ("1", "true", "yes")
CACHE_CSV = os.environ.get("GEM_CACHE_FILE", "monthly_cache.csv")
PLOT_START = os.environ.get("PLOT_START", START)
FX_FEE = float(os.environ.get("FX_FEE", "0.005"))  # 0.5%

# Nasze „logiczne” tickery i kandydaci symboli w stooq (pierwszy, który działa, wygrywa)
TICKER_MAP = {
    "CSPX.L":  ["cspx.uk", "cspx.l", "spy.us", "ivv.us"],
    "IMEU.L":  ["imeu.uk", "imeu.l", "imea.l", "sxrt.de", "imeu.de"],
    "EUNA.DE": ["euna.de", "aggh.de", "bnd.us"],
}
LOGICAL_ORDER = ["CSPX.L", "IMEU.L", "EUNA.DE"]

STOOQ_HOST = os.environ.get("STOOQ_HOST", "https://stooq.com")
USER_AGENT = os.environ.get(
    "HTTP_USER_AGENT",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# ================== DISCORD ==================
def send_discord(text: str):
    r = requests.post(WEBHOOK, json={"content": text}, timeout=20)
    r.raise_for_status()

def send_discord_with_file(text: str, filepath: str):
    if not filepath or not os.path.exists(filepath):
        send_discord(text)
        return
    with open(filepath, "rb") as f:
        r = requests.post(
            WEBHOOK,
            data={"content": text},
            files={"file": f},
            timeout=30
        )
        r.raise_for_status()

# ================== FORMATKI ==================
def status_emoji(x: float) -> str:
    if pd.isna(x):
        return "⚪"
    return "🟢" if x > 0 else "🔴"

def codeblock_table(headers, rows, colw):
    sep = " "
    line = sep.join(h.ljust(w) for h, w in zip(headers, colw))
    underline = sep.join(("─" * w) for w in colw)
    body = "\n".join(sep.join(str(cell).ljust(w) for cell, w in zip(r, colw)) for r in rows)
    return f"```\n{line}\n{underline}\n{body}\n```"

def pick_signal_row(row: pd.Series) -> str:
    c, e = row.get("CSPX.L"), row.get("IMEU.L")
    if pd.notna(c) and pd.notna(e) and (c > 0 or e > 0):
        return "CSPX.L" if c > e else "IMEU.L"
    return "EUNA.DE"

# ================== HTTP SESJA ==================
def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
    })
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.5,            # 0, 0.5, 1.0, 1.5, 2.0 s
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

# ================== POBIERANIE DANYCH ==================
def _stooq_csv(symbol: str, sess: requests.Session) -> pd.DataFrame:
    # stooq dzienny CSV: https://stooq.com/q/d/l/?s=spy.us&i=d
    url = f"{STOOQ_HOST}/q/d/l/"
    r = sess.get(url, params={"s": symbol, "i": "d"}, timeout=20)
    if r.status_code != 200 or not r.text or "Date,Open,High,Low,Close,Volume" not in r.text:
        raise RuntimeError(f"stooq {symbol} HTTP {r.status_code}")
    df = pd.read_csv(io.StringIO(r.text))
    need = {"Date", "Close"}
    if not need.issubset(set(df.columns)):
        raise RuntimeError(f"stooq {symbol} brak kolumn {need}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    return df[["Close"]].rename(columns={"Close": symbol})

def _fetch_one_logical(logical: str, sess: requests.Session) -> pd.Series:
    last_err = None
    for candidate in TICKER_MAP[logical]:
        try:
            df = _stooq_csv(candidate, sess)
            s = df.iloc[:, 0].copy()
            s.name = logical
            return s
        except Exception as e:
            last_err = e
            time.sleep(0.6 + random.random() * 0.8)  # lekki jitter
    raise RuntimeError(f"Stooq: brak danych dla {logical}. Ostatni błąd: {last_err}")

def _fetch_all_stooq(start: str) -> pd.DataFrame:
    sess = _session()
    series = []
    for logical in LOGICAL_ORDER:
        s = _fetch_one_logical(logical, sess)
        s = s[s.index >= pd.to_datetime(start)]
        series.append(s)
    daily = pd.concat(series, axis=1).dropna(how="all").sort_index()
    return daily

def _try_yahoo_fallback(start: str) -> pd.DataFrame:
    # Fallback tylko gdy stooq padnie – jedno zbiorcze zapytanie.
    import yfinance as yf
    sess = _session()
    df = yf.download(
        tickers=LOGICAL_ORDER,
        start=start,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
        session=sess,
        timeout=45,
    )
    if df is None or df.empty:
        raise RuntimeError("Yahoo fallback: pusty wynik (limit/429?).")
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df
    close = close.dropna(how="all")[LOGICAL_ORDER].sort_index()
    return close

def fetch_monthly_adj(start=START) -> pd.DataFrame:
    # 1) Stooq (główne źródło)
    try:
        daily = _fetch_all_stooq(start)
    except Exception as stq_err:
        # 2) Fallback: Yahoo (jedno pobranie)
        try:
            daily = _try_yahoo_fallback(start)
        except Exception as yf_err:
            # 3) Cache awaryjny
            if os.path.exists(CACHE_CSV):
                cached = pd.read_csv(CACHE_CSV, parse_dates=["Date"]).set_index("Date")
                if not cached.empty:
                    return cached
            raise RuntimeError(f"Brak danych (stooq: {stq_err}; yahoo: {yf_err})")

    monthly = daily.resample("ME").last().dropna(how="all")  # "ME" = month end (nowe api)
    monthly.assign(Date=monthly.index).to_csv(CACHE_CSV, index=False)
    return monthly[LOGICAL_ORDER]

# ================== SYGNAŁY / SYMULACJA / WYKRES ==================
def compute_signals(monthly: pd.DataFrame) -> pd.Series:
    """Sygnał na miesiąc t to wybór na podstawie momentum z (t-1)."""
    mom12 = monthly.pct_change(12)
    sig_next = mom12.apply(pick_signal_row, axis=1)
    return sig_next.shift(1)

def simulate_gem_equity_with_fx(monthly: pd.DataFrame, fx_fee: float = FX_FEE) -> pd.Series:
    """
    Krzywa kapitału GEM z kosztami FX:
    - pierwsze wejście: 1× FX,
    - zmiana ETF: 2× FX (sprzedaż->PLN, potem PLN->nowy ETF),
    - brak zmiany: 0×.
    """
    rets = monthly.pct_change()
    signal = compute_signals(monthly).dropna()
    idx = monthly.index.intersection(signal.index)

    equity = []
    val = 1.0
    prev = None
    for d in idx:
        s = signal.loc[d]
        r = rets.loc[d, s] if s in rets.columns and pd.notna(rets.loc[d, s]) else 0.0

        if prev is None:
            val *= (1 - fx_fee)          # pierwsze wejście
        elif s != prev:
            val *= (1 - fx_fee) ** 2     # zmiana ETF = 2 przewalutowania

        val *= (1 + r)
        equity.append((d, val))
        prev = s

    return pd.Series(dict(equity), name="GEM_FX")

def plot_indexed_with_gem(monthly: pd.DataFrame, path="gem_chart.png", start_date=PLOT_START):
    """
    Wykres: ETF-y (start=1) + GEM z kosztami FX od start_date.
    """
    if start_date is not None:
        monthly = monthly[monthly.index >= pd.to_datetime(start_date)]
    monthly = monthly.dropna(how="any")
    if monthly.empty:
        return None

    # ETF-y znormalizowane (start = 1)
    base = monthly.iloc[0]
    indexed = monthly / base

    # GEM z kosztami FX (skalowany do 1 w pierwszym punkcie)
    gem = simulate_gem_equity_with_fx(monthly)
    if not gem.empty:
        gem = gem / gem.iloc[0]

    plt.figure(figsize=(10, 6))
    for col in indexed.columns:
        plt.plot(indexed.index, indexed[col], label=col)
    if not gem.empty:
        plt.plot(gem.index, gem.values, label="GEM (z kosztami FX)", linewidth=2)
    title_from = monthly.index[0].date()
    plt.title(f"ETF (start=1) + GEM z kosztami FX (od {title_from})")
    plt.ylabel("Kapitał (start = 1)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

# ================== RAPORT ==================
def build_monthly_report(monthly: pd.DataFrame) -> str:
    if monthly.empty or any(t not in monthly.columns for t in LOGICAL_ORDER):
        raise RuntimeError("Brak danych (stooq/yahoo/cache) – sprawdź sieć.")

    mom12 = monthly.pct_change(12)
    mom_ok = mom12.dropna()
    if mom_ok.empty:
        raise RuntimeError("Za mało danych do obliczenia momentum 12m.")

    last_date = mom_ok.index[-1]
    last_row = mom12.loc[last_date]
    next_pick = pick_signal_row(last_row)
    next_month = (last_date + pd.offsets.MonthEnd(1)).strftime("%Y-%m")

    signals_for_next = mom12.apply(pick_signal_row, axis=1)
    signal_for_month = signals_for_next.shift(1)
    rets = monthly.pct_change()

    last6_idx = mom_ok.index[-6:]
    hist_rows = []
    for d in last6_idx:
        sig = signal_for_month.loc[d]
        usa = mom12.loc[d, "CSPX.L"]
        eu  = mom12.loc[d, "IMEU.L"]
        mtd = rets.loc[d, sig] if (sig in rets.columns and not pd.isna(rets.loc[d, sig])) else np.nan
        hist_rows.append([
            d.strftime("%Y-%m"),
            sig,
            f"{usa*100:+.1f}%",
            f"{eu*100:+.1f}%",
            f"{mtd*100:+.1f}%" if pd.notna(mtd) else "  n/a "
        ])

    mom_headers = ["ETF", "12m zmiana", "Status"]
    mom_rows = [
        ["CSPX.L",  f"{last_row['CSPX.L']*100:+.1f}%",  f"{status_emoji(last_row['CSPX.L'])}"],
        ["IMEU.L",  f"{last_row['IMEU.L']*100:+.1f}%",  f"{status_emoji(last_row['IMEU.L'])}"],
        ["EUNA.DE", f"{last_row['EUNA.DE']*100:+.1f}%", f"{status_emoji(last_row['EUNA.DE'])}"],
    ]
    mom_block = codeblock_table(mom_headers, mom_rows, colw=[8, 11, 8])

    hist_headers = ["Miesiąc", "Sygnał", "USA", "EU", "MTD"]
    hist_block = codeblock_table(hist_headers, hist_rows, colw=[8, 8, 7, 7, 7])

    title = f"📅 **GEM – raport miesięczny ({last_date.date()})**"
    decision = f"➡️ **Na miesiąc {next_month}: TRZYMAJ/KUP → {next_pick}**"
    footer = (
        f"_Kolejny raport po zamknięciu następnego miesiąca. "
        f"Założony koszt FX: {FX_FEE*100:.2f}%/przewalutowanie (zmiana ETF = 2×)._"
    )

    return f"{title}\n\n**Momentum 12m**\n{mom_block}\n{decision}\n\n**📈 Ostatnie 6 miesięcy**\n{hist_block}\n{footer}"

# ================== ZADANIA ==================
def job_monthly_signal():
    try:
        monthly = fetch_monthly_adj(START)
        chart_path = plot_indexed_with_gem(monthly, path="gem_chart.png", start_date=PLOT_START)
        report = build_monthly_report(monthly)
        send_discord_with_file(report, chart_path)
    except Exception as e:
        send_discord(f":warning: GEM bot – błąd raportu: `{e}`")

def job_eom_reminder():
    send_discord("⏰ **Przypomnienie**: dziś zamknięcie miesiąca. "
                 "O 23:55 wyślemy oficjalny raport GEM.")

# ================== MAIN ==================
if __name__ == "__main__":
    print(f"⏳ Start GEM bota… RUN_ON_START={RUN_ON_START}, PLOT_START={PLOT_START}, FX_FEE={FX_FEE:.3f}")
    if RUN_ON_START:
        try:
            job_monthly_signal()
        except Exception as e:
            send_discord(f":warning: GEM bot (start) – błąd: `{e}`")

    sched = BlockingScheduler(timezone=TZ)
    # przypomnienie w ostatni dzień miesiąca o 21:00
    sched.add_job(job_eom_reminder,   CronTrigger(day="last", hour=21, minute=0,  timezone=TZ))
    # raport 23:55 w ostatni dzień
    sched.add_job(job_monthly_signal, CronTrigger(day="last", hour=23, minute=55, timezone=TZ))
    # zapasowa próba 00:10 pierwszego dnia (gdyby internet/serwer padł)
    sched.add_job(job_monthly_signal, CronTrigger(day="1",    hour=0,  minute=10, timezone=TZ))

    print("GEM Discord bot – harmonogram aktywny (przypomnienie 21:00, raport 23:55 w ostatni dzień miesiąca).")
    sched.start()
