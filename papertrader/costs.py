"""Indian equity transaction charges (brokerage, STT, exchange, SEBI, stamp, GST, DP)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Charges:
    brokerage: float = 0.0
    stt: float = 0.0
    exchange: float = 0.0
    sebi: float = 0.0
    stamp: float = 0.0
    gst: float = 0.0
    dp: float = 0.0

    @property
    def total(self) -> float:
        return self.brokerage + self.stt + self.exchange + self.sebi + self.stamp + self.gst + self.dp

    def as_dict(self) -> dict:
        d = {k: round(v, 2) for k, v in self.__dict__.items()}
        d["total"] = round(self.total, 2)
        return d


class CostModel:
    def __init__(self, cfg: dict):
        self.c = cfg

    def order_charges(self, product: str, side: str, exchange: str, qty: int, price: float,
                      dp_applicable: bool = True) -> Charges:
        """Charges for one executed order. product: MIS (intraday) or CNC (delivery)."""
        c = self.c
        value = abs(qty) * price
        ch = Charges()
        if product == "MIS":
            ch.brokerage = min(c["intraday_brokerage_pct"] * value, c["intraday_brokerage_cap"])
            if side == "SELL":
                ch.stt = c["stt_intraday_sell"] * value
            else:
                ch.stamp = c["stamp_intraday_buy"] * value
        else:
            ch.brokerage = c["delivery_brokerage"]
            ch.stt = c["stt_delivery"] * value
            if side == "BUY":
                ch.stamp = c["stamp_delivery_buy"] * value
            elif dp_applicable:
                ch.dp = c["dp_charge_per_sell"]
        ch.exchange = value * (c["exchange_txn_bse"] if exchange == "BSE" else c["exchange_txn_nse"])
        ch.sebi = value * c["sebi_per_crore"] / 1e7
        ch.gst = c["gst"] * (ch.brokerage + ch.exchange + ch.sebi)
        return ch

    def round_trip_pct(self, product: str, price: float, qty: int, exchange: str = "NSE") -> float:
        b = self.order_charges(product, "BUY", exchange, qty, price).total
        s = self.order_charges(product, "SELL", exchange, qty, price).total
        return (b + s) / max(qty * price, 1e-9)
