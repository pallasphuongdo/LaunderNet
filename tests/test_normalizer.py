"""Etherscan response parsing, normalization and deduplication."""
from laundernet.data.normalizer import CaseNormalizer, TRANSFER_TOPIC, norm_eoa, norm_internal, norm_token

A, B, C, TOK = "0x" + "a" * 40, "0x" + "b" * 40, "0x" + "c" * 40, "0x" + "d" * 40
H = "0x" + "1" * 64


def eoa(h=H, v="1000000000000000000", err="0"):
    return {"hash": h, "blockNumber": "10", "timeStamp": "100", "from": A.upper().replace("0X", "0x"), "to": B,
            "value": v, "gas": "21000", "gasPrice": "5", "gasUsed": "21000", "isError": err, "txreceipt_status": "1"}


def test_eoa_parsing_lowercases_and_scales():
    n = norm_eoa(eoa())
    assert n["from"] == A and n["value"] == 1.0 and n["tx_type"] == "EOA" and n["value_raw"] == "1000000000000000000"
    assert norm_eoa(eoa(err="1"))["is_error"] == 1


def test_token_uses_decimals_and_keeps_metadata():
    n = norm_token({"hash": H, "blockNumber": "10", "timeStamp": "100", "from": A, "to": B, "contractAddress": TOK,
                    "value": "2500000", "tokenDecimal": "6", "tokenSymbol": "USDT"})
    assert n["value"] == 2.5 and n["asset"] == TOK and n["token_symbol"] == "USDT" and n["token_decimals"] == 6


def test_dedup_across_address_lists_and_hash_authority():
    norm = CaseNormalizer()
    norm.add_txlist([eoa(), eoa()])                      # same tx seen twice
    i = {"hash": H, "blockNumber": "10", "timeStamp": "100", "from": B, "to": C, "value": "5", "traceId": "0_1", "isError": "0"}
    norm.add_internal_list([i])                         # from B's list
    norm.add_internal_list([dict(i)])                   # from C's list -> same record
    tok = {"hash": H, "blockNumber": "10", "timeStamp": "100", "from": B, "to": C, "contractAddress": TOK,
           "value": "7", "tokenDecimal": "0", "tokenSymbol": "T"}
    norm.add_token_list([tok, dict(tok)])               # two IDENTICAL transfers in one list (multiset)
    norm.add_token_list([tok])                          # seen once in another list
    df = norm.build()
    assert (df.tx_type == "EOA").sum() == 1
    assert (df.tx_type == "INTERNAL").sum() == 1
    assert (df.tx_type == "TOKEN").sum() == 2            # max multiplicity kept, not collapsed to 1
    # receipt is authoritative for the hash's token transfers
    norm.add_hash_enrichment(H, internal=[], receipt={"transactionHash": H, "blockNumber": "0xa", "status": "0x1", "logs": [
        {"address": TOK, "logIndex": "0x3", "topics": [TRANSFER_TOPIC, "0x" + "0" * 24 + B[2:], "0x" + "0" * 24 + C[2:]],
         "data": hex(7)}]}, timestamp=100)
    df = norm.build()
    tok_rows = df[df.tx_type == "TOKEN"]
    assert len(tok_rows) == 1 and tok_rows.iloc[0]["log_index"] == 3 and tok_rows.iloc[0]["source"] == "receipt"
    assert (df.tx_type == "INTERNAL").sum() == 0        # by-hash internal list (empty) is authoritative
    assert set(df.columns) >= {"tx_hash", "block_number", "timestamp", "tx_type", "asset", "token_decimals"}


def test_internal_by_hash_inherits_parent_hash():
    n = norm_internal({"blockNumber": "10", "timeStamp": "100", "from": A, "to": B, "value": "3"}, "txlistinternal_hash", H)
    assert n["tx_hash"] == H and n["value"] == 3e-18
