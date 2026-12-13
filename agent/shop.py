"""The VoltCart tools. Plain functions with typed inputs; the agent knows nothing else
about the shop. Every function receives `ctx`, which holds the logged-in customer id
from the session (never from the model) and a clock that tests can fix."""
from __future__ import annotations

import json
import secrets
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from .rag import Index, load_chunks
from .tools import Registry, Tool

DATA = Path(__file__).resolve().parent.parent / "data"
RETURN_DAYS = {"NV-14": 7, "LM-27": 7}  # laptops, monitors; everything else 10
NON_RETURNABLE_OPENED = {"AB-PRO"}      # earbuds: hygiene


class OrderId(BaseModel):
    order_id: Annotated[str, Field(pattern=r"^VC-\d{4}$", description="Order number like VC-1002")]


class StockQuery(BaseModel):
    query: Annotated[str, Field(min_length=2, max_length=80, description="Product name or SKU, e.g. 'charger'")]


class KbQuery(BaseModel):
    query: Annotated[str, Field(min_length=2, max_length=300, description="What to look up in VoltCart policies")]


class ReturnReq(BaseModel):
    order_id: Annotated[str, Field(pattern=r"^VC-\d{4}$")]
    reason: Annotated[str, Field(min_length=3, max_length=200)]


class Fact(BaseModel):
    fact: Annotated[str, Field(min_length=3, max_length=200,
                               description="Something the customer said about themselves, in their words")]


def build_registry(memory=None) -> Registry:
    orders = json.loads((DATA / "orders.json").read_text())
    products = json.loads((DATA / "products.json").read_text())
    index = Index(load_chunks(DATA / "policies"))
    returns: dict[str, dict] = {}

    def today(ctx) -> date:
        return ctx.get("today") or date.today()

    def own_order(oid, ctx):
        o = orders.get(oid)
        if not o or o["customer"] != ctx["customer"]:  # never reveal whether another customer's order exists
            return None
        return o

    def lookup_order(a: OrderId, ctx):
        o = own_order(a.order_id, ctx)
        if not o:
            return {"error": f"No order {a.order_id} on this customer's account."}
        out = {k: v for k, v in o.items() if k != "customer"}
        if o["status"] == "delivered":
            days = RETURN_DAYS.get(o["sku"], 10)
            by = date.fromisoformat(o["delivered"]) + timedelta(days=days)
            if o["sku"] in NON_RETURNABLE_OPENED:
                out.update(return_eligible=False, return_reason="opened earbuds can't be returned unless faulty")
            elif today(ctx) > by:
                out.update(return_eligible=False, return_reason=f"the {days}-day return window ended on {by}")
            else:
                out.update(return_eligible=True, return_by=str(by))
        else:
            out.update(return_eligible=False, return_reason=f"the order is {o['status']}, not delivered")
        if a.order_id in returns:
            out["existing_return"] = returns[a.order_id]["return_id"]
        return out

    def check_stock(a: StockQuery, ctx):
        q = a.query.lower()
        for sku, p in products.items():
            if q == sku.lower() or all(w in p["name"].lower() for w in q.split() if len(w) > 2):
                return {"sku": sku, **p}
        return {"error": f"No product matching '{a.query}'."}

    def search_knowledge(a: KbQuery, ctx):
        return {"results": [{"source": h["source"], "title": h["title"], "text": h["text"]}
                            for h in index.search(a.query, k=3)]}

    def create_return(a: ReturnReq, ctx):
        info = lookup_order(OrderId(order_id=a.order_id), ctx)
        if info.get("error") or not info.get("return_eligible"):  # the tool enforces policy, not the prompt
            raise ValueError(info.get("error") or f"not eligible: {info.get('return_reason')}")
        rid = "RT-" + secrets.token_hex(3).upper()
        returns[a.order_id] = {"return_id": rid, "reason": a.reason}
        return {"return_id": rid, "order_id": a.order_id,
                "next_step": "We'll email a pickup slot within 24 hours. Pack the item with all accessories."}

    reg = Registry()
    reg.add(Tool("lookup_order", "Look up one of the customer's own orders: status, dates, tracking and whether "
                 "it can be returned.", OrderId, lookup_order))
    reg.add(Tool("check_stock", "Check stock, price and restock date for a product.", StockQuery, check_stock))
    reg.add(Tool("search_knowledge", "Search VoltCart's policies (returns, warranty, shipping, payments, support). "
                 "Cite the 'source' of what you use, like [returns#return-window].", KbQuery, search_knowledge))
    reg.add(Tool("create_return", "Start a return for a delivered, eligible order. The customer is asked to "
                 "confirm before this runs.", ReturnReq, create_return, permission="confirm", idempotent=False))
    if memory is not None:
        def remember(a: Fact, ctx):
            memory.add(ctx["customer"], a.fact)
            return {"saved": a.fact}
        reg.add(Tool("remember", "Save a preference or fact the customer stated about themselves, for future "
                     "conversations. Never save payment details.", Fact, remember, idempotent=False))
    reg.index = index  # for retrieval evals
    return reg
