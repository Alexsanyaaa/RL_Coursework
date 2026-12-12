import logging
import time
from datetime import date

import pandas as pd
import requests

log = logging.getLogger(__name__)

ISS = "https://iss.moex.com/iss"
CANDLE_PAGE = 500
HISTORY_PAGE = 100


class MoexClient:
    def __init__(self, timeout: int = 20, retries: int = 3, pause: float = 0.2):
        self.session = requests.Session()
        self.timeout = timeout
        self.retries = retries
        self.pause = pause  # пауза между страницами — ISS не любит очереди из 500 запросов

    def _get(self, path: str, params: dict) -> dict:
        url = f"{ISS}/{path}.json"
        params = {"iss.meta": "off", **params}
        last_err = None
        for attempt in range(1, self.retries + 1):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                r.raise_for_status()
                return r.json()
            except (requests.RequestException, ValueError) as e:
                last_err = e
                log.warning("ISS %s attempt %d failed: %s", path, attempt, e)
                time.sleep(self.pause * attempt * 5)
        raise RuntimeError(f"ISS request failed after {self.retries} attempts: {path}") from last_err

    @staticmethod
    def _block_to_df(payload: dict, block: str) -> pd.DataFrame:
        b = payload.get(block, {})
        return pd.DataFrame(b.get("data", []), columns=b.get("columns", []))

    def _paginate(self, path: str, params: dict, block: str, page: int) -> pd.DataFrame:
        frames, start = [], 0
        while True:
            df = self._block_to_df(self._get(path, {**params, "start": start}), block)
            if df.empty:
                break
            frames.append(df)
            if len(df) < page:
                break
            start += page
            time.sleep(self.pause)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def daily_candles(self, ticker: str, start: str, end: str | None = None,
                      board: str = "TQBR") -> pd.DataFrame:
        """Дневные свечи OHLCV. Возвращает пустой DataFrame, если данных нет."""
        end = end or date.today().isoformat()
        path = f"engines/stock/markets/shares/boards/{board}/securities/{ticker}/candles"
        df = self._paginate(path, {"from": start, "till": end, "interval": 24},
                            "candles", CANDLE_PAGE)
        if df.empty:
            return df
        df = df.rename(columns={"begin": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["ticker"] = ticker
        cols = ["ticker", "date", "open", "high", "low", "close", "volume", "value"]
        return df[cols].drop_duplicates(["ticker", "date"]).sort_values("date")

    def index_history(self, index: str, start: str, end: str | None = None) -> pd.DataFrame:
        """История индекса (IMOEX, RTSI...)."""
        end = end or date.today().isoformat()
        path = f"history/engines/stock/markets/index/securities/{index}"
        df = self._paginate(path, {"from": start, "till": end}, "history", HISTORY_PAGE)
        if df.empty:
            return df
        df = df.rename(columns={"TRADEDATE": "date", "OPEN": "open", "HIGH": "high",
                                "LOW": "low", "CLOSE": "close", "VALUE": "value"})
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["index_name"] = index
        return df[["index_name", "date", "open", "high", "low", "close", "value"]]

    def security_info(self, ticker: str) -> dict:
        """Краткое имя, уровень листинга, размер лота."""
        df = self._block_to_df(self._get(f"securities/{ticker}", {}), "description")
        if df.empty:
            return {}
        d = dict(zip(df["name"], df["value"]))
        return {"shortname": d.get("SHORTNAME"), "lotsize": d.get("LOTSIZE"),
                "listlevel": d.get("LISTLEVEL")}
