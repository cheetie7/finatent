import akshare as ak


def normalize_ticker(ticker: str) -> str:
    ticker = ticker.upper()
    if ticker[:2] in {"SH", "SZ", "BJ"}:
        ticker = ticker[2:]
    if "." in ticker:
        return ticker
    if ticker.startswith("6"):
        return f"{ticker}.SH"
    if ticker.startswith(("4", "8", "9")):
        return f"{ticker}.BJ"
    return f"{ticker}.SZ"


def plain_ticker(ticker: str) -> str:
    return normalize_ticker(ticker).split(".")[0]


def prefixed_ticker(ticker: str) -> str:
    code, exchange = normalize_ticker(ticker).split(".")
    return f"{exchange}{code}"


def resolve_ticker(company_name: str = "", ticker: str = "") -> str:
    if ticker:
        return normalize_ticker(ticker)

    stocks = ak.stock_info_a_code_name()
    stock = stocks[stocks["name"] == company_name].iloc[0]
    return normalize_ticker(str(stock["code"]).zfill(6))


def exchange_name(ticker: str) -> str:
    return {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}[
        normalize_ticker(ticker).split(".")[1]
    ]
