from datetime import date

import pandas as pd

from projects.insiders import clusters, data

FORM4 = """<?xml version="1.0"?>
<ownershipDocument>
  <issuer><issuerCik>0000123456</issuerCik><issuerName>Acme Corp</issuerName><issuerTradingSymbol>acme</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0001111111</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isDirector>0</isDirector><isOfficer>1</isOfficer><officerTitle>Chief Executive Officer</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-11-20</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>10000</value></transactionShares><transactionPricePerShare><value>12.50</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
      <postTransactionAmounts><sharesOwnedFollowingTransaction><value>50000</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-11-20</value></transactionDate>
      <transactionCoding><transactionCode>M</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>5</value></transactionShares><transactionPricePerShare><value>1</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>"""


def test_parse_form4_keeps_only_open_market():
    rows = data.parse_form4(FORM4, "0000123456-26-000001", date(2026, 11, 21))
    assert len(rows) == 1
    r = rows[0]
    assert r["ticker"] == "ACME" and r["code"] == "P" and r["shares"] == 10000 and r["price"] == 12.5
    assert r["is_officer"] and not r["is_director"] and r["title"] == "Chief Executive Officer"


def _t(issuer, owner, d, value=100_000, code="P", title="Director", officer=False):
    return {"accession": f"{issuer}-{owner}-{d}", "filing_date": pd.Timestamp(d) + pd.Timedelta(days=2), "trade_date": pd.Timestamp(d),
            "issuer_cik": issuer, "issuer_name": f"Co{issuer}", "ticker": f"T{issuer}", "owner_cik": owner, "owner_name": f"P{owner}",
            "relationship": "Officer" if officer else "Director", "title": title, "is_officer": officer, "is_director": not officer,
            "is_ten_pct": False, "code": code, "shares": value / 10, "price": 10.0, "acq_disp": "A" if code == "P" else "D",
            "owned_after": value, "direct": "D", "source": "test"}


def test_cluster_needs_three_distinct_insiders_within_window():
    rows = [_t(1, 1, "2026-01-05"), _t(1, 2, "2026-01-09"), _t(1, 3, "2026-01-15", title="CEO", officer=True),  # cluster
            _t(2, 1, "2026-01-05"), _t(2, 1, "2026-01-06"), _t(2, 2, "2026-01-07"),                             # only 2 people
            _t(3, 1, "2026-01-01"), _t(3, 2, "2026-02-20"), _t(3, 3, "2026-04-15"),                             # too spread out
            _t(4, 1, "2026-03-01", code="S"), _t(4, 2, "2026-03-02", code="S"), _t(4, 3, "2026-03-03", code="S")]  # sells
    cl = clusters.find(pd.DataFrame(rows), clusters.Params(window_days=14, min_insiders=3, min_value=25_000))
    assert list(cl["issuer_cik"]) == [1]
    r = cl.iloc[0]
    assert r["insiders"] == 3 and r["c_suite"] and r["total_value"] == 300_000
    assert str(r["signal_date"]) == "2026-01-17"  # last filing, not last trade: no look-ahead


def test_min_value_filters_token_buys():
    rows = [_t(1, 1, "2026-01-05", 5_000), _t(1, 2, "2026-01-06"), _t(1, 3, "2026-01-07")]
    assert clusters.find(pd.DataFrame(rows), clusters.Params(min_value=25_000)).empty
