"""Synthetic Ethereum world + mock Etherscan API (tests and offline demo ONLY).

Nothing here is real blockchain data.  It lets the real crawler, normalizer,
trackers, SPD-GNN, scoring, dense subgraph and max-flow code run end-to-end
without an API key.  Results produced from it are NOT experimental results.

Structure of one synthetic case (addresses are random per case):
  seed S ──EOA──▶ G1..G6 (laundering gang, dense internal transfers in a burst)
  S ──EOA──▶ contract X ──internal──▶ D1, D2         (fan-out inside one tx)
  D1 ──▶ E1 ──▶ F1                                     (depth 2, depth 3)
  G1 ──EOA──▶ DEX router R ──internal──▶ WETH W; pair P ──token──▶ G1
  G2..G4 ──▶ CEX deposit C (labeled, terminal)
  G5 ──▶ B1 (unlabeled service: many normal users → SPD-GNN candidate)
  G6 ──▶ H  (high-activity address: probe saturates)
  S ──0.005 ETH──▶ dust address (below the 0.01 ETH threshold)
  normal users N* transact with each other, with B1 and H, a few with the gang
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

T0 = 1_640_000_000
B0 = 13_800_000
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


def block_of(ts: int) -> int:
    return B0 + (ts - T0) // 12


@dataclass
class World:
    eoa: list[dict] = field(default_factory=list)
    internal: list[dict] = field(default_factory=list)
    token: list[dict] = field(default_factory=list)
    contracts: set[str] = field(default_factory=set)
    tokens: dict[str, tuple[int, str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)       # address -> raw SP category
    seeds: dict[str, str] = field(default_factory=dict)         # case -> seed
    start_ts: dict[str, int] = field(default_factory=dict)
    truth: dict[str, set[str]] = field(default_factory=dict)
    fanout: dict[str, set[str]] = field(default_factory=dict)
    _h: int = 0

    def addr(self, rng: random.Random) -> str:
        return "0x" + "".join(rng.choice("0123456789abcdef") for _ in range(40))

    def new_hash(self) -> str:
        self._h += 1
        return "0x" + f"{self._h:064x}"

    def tx(self, frm: str, to: str, eth: float, ts: int, internals=(), tokens=(), failed=False) -> str:
        h = self.new_hash()
        self.eoa.append({"blockNumber": str(block_of(ts)), "timeStamp": str(ts), "hash": h, "from": frm, "to": to,
                         "value": str(int(round(eth * 1e18))), "gas": "21000", "gasPrice": "1000000000",
                         "gasUsed": "21000", "isError": "1" if failed else "0", "txreceipt_status": "0" if failed else "1",
                         "contractAddress": ""})
        for i, (a, b, v) in enumerate(internals):
            self.internal.append({"blockNumber": str(block_of(ts)), "timeStamp": str(ts), "hash": h, "from": a, "to": b,
                                  "value": str(int(round(v * 1e18))), "type": "call", "traceId": f"0_{i}",
                                  "isError": "0", "errCode": "", "gas": "0", "gasUsed": "0", "contractAddress": ""})
        for i, (a, b, tok, amt) in enumerate(tokens):
            dec, sym = self.tokens[tok]
            self.token.append({"blockNumber": str(block_of(ts)), "timeStamp": str(ts), "hash": h, "from": a, "to": b,
                               "contractAddress": tok, "value": str(int(amt * 10 ** dec)), "tokenName": sym,
                               "tokenSymbol": sym, "tokenDecimal": str(dec), "gas": "0", "gasPrice": "0", "gasUsed": "0",
                               "logIndex": str(i)})
        return h


def build_world(cases: list[str], seed: int = 7, scale: int = 1) -> World:
    rng = random.Random(seed)
    w = World()
    usdt = "0xdac17f958d2ee523a2206206994597c13d831ec7"
    w.tokens[usdt] = (6, "USDT")
    w.contracts.add(usdt)
    for ci, case in enumerate(cases):
        t = T0 + ci * 40 * 86400
        S = w.addr(rng)
        G = [w.addr(rng) for _ in range(6)]
        X, D1, D2, E1, F1 = (w.addr(rng) for _ in range(5))
        R, W, P, C, B1, H = (w.addr(rng) for _ in range(6))
        tok = w.addr(rng)
        w.tokens[tok] = (18, f"TK{ci}")
        w.contracts |= {X, R, W, P, tok}
        w.labels.update({R: "DEX", P: "DEX", W: "Token", C: "CEX"})
        N = [w.addr(rng) for _ in range(30 * scale)]
        w.seeds[case] = S
        w.start_ts[case] = t
        w.truth[case] = set(G) | {D1, D2, E1, F1}
        # normal background activity before the hack
        for k in range(60 * scale):
            a, b = rng.sample(N, 2)
            w.tx(a, b, rng.uniform(0.02, 3), t - 20 * 86400 + k * 3000)
        # the hack: seed distributes to the gang
        for i, g in enumerate(G):
            w.tx(S, g, 20 + i, t + 600 * i)
        w.tx(S, X, 6.0, t + 5000, internals=[(X, D1, 3.0), (X, D2, 3.0)])
        w.tx(S, w.addr(rng), 0.005, t + 5100)  # dust, filtered
        # airdrop-style fan-out (Bug 2): one multi-send of ETH dust + an equal-amount token airdrop
        M = w.addr(rng)
        w.contracts.add(M)
        dust = [w.addr(rng) for _ in range(40 * scale)]
        w.fanout[case] = set(dust)
        w.tx(S, M, 0.02 * len(dust), t + 5200, internals=[(M, d, 0.02) for d in dust])
        w.tx(S, tok, 0.0, t + 5300, tokens=[(S, d, tok, 1) for d in dust])
        # dense gang burst (layering)
        for k in range(50):
            a, b = rng.sample(G, 2)
            w.tx(a, b, rng.uniform(0.5, 4), t + 7200 + k * 900)
        # depth 2/3 chain
        w.tx(D1, E1, 2.0, t + 9000)
        w.tx(E1, F1, 1.5, t + 12000)
        # DEX swap with internal + token transfers in one hash
        w.tx(G[0], R, 5.0, t + 60000, internals=[(R, W, 5.0)], tokens=[(P, G[0], tok, 1000)])
        w.tx(G[0], usdt, 0.0, t + 61000, tokens=[(G[0], C, usdt, 5000)])
        # integration at a CEX
        for g in G[1:4]:
            w.tx(g, C, 15.0, t + 80000)
        # unlabeled service B1 with many users (SPD-GNN candidate)
        w.tx(G[4], B1, 8.0, t + 70000)
        for k, n in enumerate(N[:20 * scale]):
            w.tx(n, B1, rng.uniform(0.1, 2), t + 70000 + 500 * k)
            w.tx(B1, n, rng.uniform(0.05, 1), t + 90000 + 500 * k)
        # high-activity address H
        w.tx(G[5], H, 9.0, t + 75000)
        for k in range(70):
            w.tx(rng.choice(N), H, rng.uniform(0.01, 1), t + 100000 + 300 * k)
        # camouflage: a few normal users pay the gang
        for k in range(5):
            w.tx(rng.choice(N), rng.choice(G), rng.uniform(0.1, 1), t + 3000 + 700 * k)
        w.tx(G[5], G[5], 0.3, t + 99000, failed=True)
    return w


class MockEtherscan:
    """httpx.MockTransport handler emulating the Etherscan V2 endpoints used by LaunderNet."""

    def __init__(self, world: World, rate_limit_every: int = 0, window: int = 10000):
        self.w = world
        self.calls = 0
        self.rate_limit_every = rate_limit_every
        self.window = window
        self.by_addr: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for kind, recs in (("txlist", world.eoa), ("txlistinternal", world.internal), ("tokentx", world.token)):
            for r in recs:
                self.by_addr[r["from"]][kind].append(r)
                if r["to"] != r["from"]:
                    self.by_addr[r["to"]][kind].append(r)
        self.by_hash: dict[str, dict[str, Any]] = defaultdict(lambda: {"eoa": None, "internal": [], "token": []})
        for r in world.eoa:
            self.by_hash[r["hash"]]["eoa"] = r
        for r in world.internal:
            self.by_hash[r["hash"]]["internal"].append(r)
        for r in world.token:
            self.by_hash[r["hash"]]["token"].append(r)
        self.latest = max(int(r["blockNumber"]) for r in world.eoa) + 100

    @staticmethod
    def ok(result: Any) -> httpx.Response:
        return httpx.Response(200, json={"status": "1", "message": "OK", "result": result})

    @staticmethod
    def rpc(result: Any) -> httpx.Response:
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        q = {k: v[0] for k, v in parse_qs(urlparse(str(request.url)).query).items()}
        if q.get("apikey") in (None, "", "bad"):
            return httpx.Response(200, json={"status": "0", "message": "NOTOK", "result": "Invalid API Key"})
        if self.rate_limit_every and self.calls % self.rate_limit_every == 0:
            return httpx.Response(200, json={"status": "0", "message": "NOTOK",
                                             "result": "Max rate limit reached, please use API Key for higher rate limit"})
        mod, act = q.get("module"), q.get("action")
        if mod == "block" and act == "getblocknobytime":
            return self.ok(str(block_of(int(q["timestamp"])) - 1))
        if mod == "proxy":
            if act == "eth_blockNumber":
                return self.rpc(hex(self.latest))
            if act == "eth_getCode":
                return self.rpc("0x6080" if q["address"] in self.w.contracts else "0x")
            if act == "eth_call":
                dec, sym = self.w.tokens.get(q["to"], (None, ""))
                if dec is None:
                    return self.rpc("0x")
                if q["data"] == "0x313ce567":
                    return self.rpc("0x" + f"{dec:064x}")
                b = sym.encode()
                return self.rpc("0x" + f"{32:064x}" + f"{len(b):064x}" + b.hex().ljust(64, "0"))
            if act == "eth_getTransactionReceipt":
                h = self.by_hash.get(q["txhash"])
                if not h or not h["eoa"]:
                    return self.rpc(None)
                e = h["eoa"]
                logs = []
                for i, tr in enumerate(h["token"]):
                    logs.append({"address": tr["contractAddress"], "logIndex": hex(i),
                                 "topics": [TRANSFER, "0x" + "0" * 24 + tr["from"][2:], "0x" + "0" * 24 + tr["to"][2:]],
                                 "data": "0x" + f"{int(tr['value']):064x}"})
                return self.rpc({"transactionHash": e["hash"], "blockNumber": hex(int(e["blockNumber"])),
                                 "from": e["from"], "to": e["to"], "status": "0x0" if e["isError"] == "1" else "0x1",
                                 "gasUsed": "0x5208", "logs": logs})
        if mod == "account":
            if "txhash" in q and act == "txlistinternal":
                res = self.by_hash.get(q["txhash"], {}).get("internal", [])
                res = [{k: v for k, v in r.items() if k != "hash"} for r in res]
                return self.ok(res) if res else httpx.Response(200, json={"status": "0", "message": "No transactions found", "result": []})
            if act in ("txlist", "txlistinternal", "tokentx"):
                recs = self.by_addr.get(q["address"], {}).get(act, [])
                sb, eb = int(q.get("startblock", 0)), int(q.get("endblock", 10**12))
                page, off = int(q.get("page", 1)), int(q.get("offset", 10000))
                if page * off > self.window:
                    return httpx.Response(200, json={"status": "0", "message": "NOTOK",
                                                     "result": "Result window is too large, PageNo x Offset size must be less than or equal to 10000"})
                sel = sorted((r for r in recs if sb <= int(r["blockNumber"]) <= eb), key=lambda r: (int(r["blockNumber"]), r["hash"]))
                sel = sel[(page - 1) * off: page * off]
                if not sel:
                    return httpx.Response(200, json={"status": "0", "message": "No transactions found", "result": []})
                return self.ok(sel)
        return httpx.Response(200, json={"status": "0", "message": "NOTOK", "result": f"unsupported {mod}/{act}"})


def write_label_files(world: World, labels_dir) -> None:
    """Synthetic SP table + per-case ground truth for the demo root."""
    import pandas as pd

    from laundernet.sp.sp_dataset import map_category

    labels_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([(a, map_category(c) or "", c, f"synthetic {c}", "synthetic") for a, c in world.labels.items()],
                      columns=["address", "category", "raw_category", "name", "provenance"])
    df.to_csv(labels_dir / "sp_dataset.csv.gz", index=False, compression="gzip")
    for case, truth in world.truth.items():
        d = labels_dir / case
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"address": sorted(truth), "label": "ml"}).to_csv(d / "ground_truth_user.csv", index=False)
    (labels_dir / "SYNTHETIC_DATA_WARNING.txt").write_text("Synthetic test data. Not experimental results.\n")


def setup_demo_root(root, project_root, epochs: int = 40):
    """Create a self-contained project root with synthetic seeds and scaled-down thresholds.

    Returns (world, MockEtherscan).  Thresholds are scaled because the synthetic
    world has tens, not thousands, of transfers per address.
    """
    import shutil
    from pathlib import Path

    import yaml

    root, project_root = Path(root), Path(project_root)
    from laundernet.utils.config import REQUIRED_CASES

    cases = list(REQUIRED_CASES)
    world = build_world(cases)
    if (root / "configs").exists():
        shutil.rmtree(root / "configs")
    shutil.copytree(project_root / "configs", root / "configs")

    def edit(name, fn):
        p = root / "configs" / name
        cfg = yaml.safe_load(p.read_text())
        fn(cfg)
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))

    def cases_fn(cfg):
        for c in cases:
            cfg["cases"][c].update({"seeds": [world.seeds[c]], "start_timestamp": world.start_ts[c],
                                    "seed_source": "SYNTHETIC"})
    edit("cases.yaml", cases_fn)
    edit("crawler.yaml", lambda c: (c["etherscan"].update({"requests_per_second": 1000, "max_concurrency": 8,
                                                            "backoff_base_seconds": 0.01, "backoff_max_seconds": 0.05}),
                                    c["crawl"].update({"probe_cap": 50, "progress_interval_seconds": 3600,
                                                       "max_depth": 2})))
    edit("graphx.yaml", lambda c: c["trackability"].update({"low_activity_max": 5, "spd_candidate_max": 60,
                                                             "heuristic_sp_min": 30}))
    edit("spd_gnn.yaml", lambda c: c["train"].update({"epochs": epochs, "early_stopping_patience": 15}))
    edit("graphx.yaml", lambda c: c["fanout_sensitivity"].update({"max_recipients_per_hash": [20],
                                                                  "max_recipients_per_source": [200],
                                                                  "min_leaf_eth": [0.1], "min_leaf_token_share": [0.001]}))
    edit("suspicion.yaml", lambda c: c.update({"strict": True}))
    write_label_files(world, root / "data" / "labels")
    (root / ".env").write_text("ETHERSCAN_API_KEY=synthetic-demo-key\n")
    return world, MockEtherscan(world, rate_limit_every=37)
