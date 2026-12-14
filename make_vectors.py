"""Build HW4 shared embeddings from the supplied data, without outside files.

Run from this folder with Python + NumPy:
    python make_vectors.py

The first 8 coordinates encode a transparent 8-group company-profile taxonomy.
The last 8 encode collaborative factors from Dec-2025 co-holdings. Companies
with no pre-IPO holdings receive profile coordinates and zero collaborative
coordinates, solving cold start. All transforms use only cutoff-eligible data.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
N_GROUPS = 8
N_COLLAB = 8
DIM = N_GROUPS + N_COLLAB
LATEST_PUBLIC_QUARTER = "2025-12-31"
CONTENT_SHARE = 0.20  # selected by the 2025 forward holdout described in design.md

# First-match rules use only the company name and ticker supplied in companies.csv.
# These 16 fine labels are collapsed into 8 broader, more stable groups below.
SECTORS = [
    ("software_cloud", ("software", "cloud", "saas", "autodesk", "servicenow", "workday", "adobe", "salesforce", "figma", "netskope", "liftoff", "navan", "niq global", "mccraw hill", "mcgraw hill", "education", "wealthfront", "pattern group", "exzeo", "verisk", "palantir", "intuit", "synopsys", "applovin")),
    ("internet_marketplaces_media", ("internet", "platform", "e-commerce", "mercadolibre", "shopify", "booking", "uber", "spotify", "stubhub", "via transportation", "klarna", "paypay", "bally", "black rock coffee", "yesway", "suja", "comcast", "meta", "alphabet", "amazon", "figr", "bullish", "gemini", "bgin", "telecom", "communications", "media", "verizon", "at&t", "gloo", "ctw")),
    ("semiconductors_hardware", ("semiconductor", "nvidia", "advanced micro", "amd", "broadcom", "analog devices", "lam research", "micron", "intel", "kla corp", "asml", "arista", "ambiq", "cerebras", "quantinuum", "micware", "whitefiber", "white fiber")),
    ("biopharma", ("pharma", "therapeutic", "therapeutics", "biomedical", "biopharma", "biotechnology", "biotech", "pharmaceutical", "lilly", "abbvie", "merck", "pfizer", "amgen", "gilead", "bristol", "zoetis", "evommune", "billiontoone", "nasus", "turn therapeutics", "kailera", "avalyn", "parabilis", "kardigan", "hemab", "odyssey", "minimed", "medline", "lb pharmaceuticals", "optimi health", "seaport therapeutics", "figure technology")),
    ("medical_devices_services", ("medical", "health", "surgical", "imaging", "diagnostic", "heartflow", "shoulder innovations", "carlsmed", "capsovision", "capso vision", "boston scientific", "medtronic", "johnson & johnson", "intuitive surgical", "becton", "mckesson", "cvs", "park dental", "alamar biosciences", "mobia medical", "lumexa", "odyssey")),
    ("banks_lenders", ("bank", "bancshares", "bancgroup", "financial services", "financial corp", "financial corporation", "citigroup", "jpmorgan", "cincinnati financial", "avidbank", "central bancompany", "coastalsouth", "first carolina", "forbright", "pershing square", "lincoln international")),
    ("capital_markets_asset_managers", ("capital markets", "investment", "asset management", "blackrock", "black rock", "berkshire", "morgan stanley", "goldman", "schwab", "cme group", "s&p global", "msci", "miami international holdings", "miax", "bullish", "gemini space", "figure technology", "wealthfront", "kkr", "blackstone")),
    ("insurance", ("insurance", "chubb", "aon", "accelerant", "neptune insurance", "exzeo", "verisk")),
    ("consumer_retail_apparel", ("retail", "home depot", "walmart", "nike", "mcdonald", "booking", "bally", "coffee", "yesway", "stubhub", "shopify", "mercadolibre", "pattern group", "one & one", "wealthfront")),
    ("food_beverage_household", ("food", "beverage", "coca-cola", "coca cola", "pepsico", "colgate", "suja", "black rock coffee", "laundry", "alliance laundry", "procter", "billiontoone")),
    ("industrials_machinery", ("industrial", "machinery", "caterpillar", "deere", "parker-hannifin", "eaton", "rockwell", "trane", "honeywell", "legence", "arxis", "madison air", "innio", "alliance laundry", "cardinal infrastructure", "waterbridge", "smart logistics", "slgb", "gmr solutions", "texxon", "andersen group", "elmet", "dsc holdings", "dpc holdings", "sinda")),
    ("aerospace_defense", ("aerospace", "defense", "defence", "firefly aerospace", "beta technologies", "aevex", "hawkeye", "hawkeye 360", "space exploration", "spacex", "swarmer", "applied aerospace", "guardian metal", "gran de", "grande group", "gran")),
    ("energy_utilities", ("energy", "electric", "utility", "utilities", "oil", "gas", "solar", "ge vernova", "nextera", "chevron", "conocophillips", "slb", "constellation energy", "fervo", "waterbridge", "x-energy", "xe")),
    ("materials_mining_chemicals", ("materials", "chemical", "mining", "mineral", "metal", "silver", "rare earth", "copper", "freeport", "linde", "sherwin", "ecolab", "guardian metal", "silver bow", "sunshine silver", "elmet", "ping an biomedical", "coastal south")),
    ("transport_travel_logistics", ("transport", "travel", "airline", "rail", "railroad", "booking", "uber", "csx", "navan", "via transportation", "smart logistics", "micware", "liftoff mobile", "seaport", "eaglerock", "erock")),
    ("real_estate_business_services", ("real estate", "reit", "prologis", "commercial", "consulting", "business services", "data", "analytics", "intelligence", "cintas", "aon", "niq", "figure technology", "eagle rock", "eaglerock land", "gloo", "texxon")),
]

# fine-label index -> broad-group index (tech, internet, chips, health,
# finance, consumer, industrial/aerospace, other infrastructure/services)
FINE_TO_GROUP = (0, 0, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def group_for(company: dict[str, str]) -> int:
    text = (company["company_name"] + " " + company["ticker"]).lower()
    for fine, (_, terms) in enumerate(SECTORS):
        if any(term in text for term in terms):
            return FINE_TO_GROUP[fine]
    return 7


def normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm > 0:
        return v / norm
    if fallback is not None and np.linalg.norm(fallback) > 0:
        return fallback / np.linalg.norm(fallback)
    out = np.zeros_like(v)
    out[0] = 1.0
    return out


def main() -> None:
    companies = read_csv(DATA / "companies.csv")
    managers = read_csv(DATA / "manager_info.csv")
    holdings = read_csv(DATA / "holdings.csv")
    stock_group = {c["stock_id"]: group_for(c) for c in companies}
    stock_ids = [c["stock_id"] for c in companies]
    manager_ids = [m["manager_id"] for m in managers]

    # Form the collaborative matrix only from stocks trading by Dec-2025.
    # The 2026 IPOs are intentionally absent and receive a content-only vector.
    train_ids = [c["stock_id"] for c in companies if c["status"] != "ipo_2026"]
    si = {sid: j for j, sid in enumerate(train_ids)}
    mi = {mid: j for j, mid in enumerate(manager_ids)}
    matrix = np.zeros((len(manager_ids), len(train_ids)), dtype=np.float64)
    content = np.zeros((len(manager_ids), N_GROUPS), dtype=np.float64)
    q = LATEST_PUBLIC_QUARTER
    for row in holdings:
        if row["quarter_end"] != q:
            continue
        value = max(0.0, float(row["value_usd"]))
        if not value:
            continue
        weight = math.log1p(value)
        mid, sid = row["manager_id"], row["stock_id"]
        content[mi[mid], stock_group[sid]] += weight
        if sid in si:
            matrix[mi[mid], si[sid]] = weight

    # Collaborative factors from the observed manager-stock matrix.
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    k = min(N_COLLAB, len(singular))
    manager_cf = u[:, :k] * np.sqrt(singular[:k])[None, :]
    stock_cf = vt[:k, :].T * np.sqrt(singular[:k])[None, :]
    for j in range(k):
        pivot = int(np.argmax(np.abs(stock_cf[:, j])))
        if stock_cf[pivot, j] < 0:
            stock_cf[:, j] *= -1.0
            manager_cf[:, j] *= -1.0
    if k < N_COLLAB:
        manager_cf = np.pad(manager_cf, ((0, 0), (0, N_COLLAB-k)))
        stock_cf = np.pad(stock_cf, ((0, 0), (0, N_COLLAB-k)))

    pooled_content = np.sum(content, axis=0)
    pooled_cf = np.sum(manager_cf, axis=0)
    manager_vectors: dict[str, np.ndarray] = {}
    for mid, row in mi.items():
        c = normalize(content[row], pooled_content)
        cf = normalize(manager_cf[row], pooled_cf)
        v = np.r_[math.sqrt(CONTENT_SHARE) * c,
                  math.sqrt(1.0 - CONTENT_SHARE) * cf]
        manager_vectors[mid] = normalize(v)

    cf_by_stock = {}
    for sid, j in si.items():
        norm = float(np.linalg.norm(stock_cf[j]))
        # A trading stock with no observed co-holders has no CF signal; retain
        # its group profile alone instead of inventing an arbitrary factor.
        cf_by_stock[sid] = stock_cf[j] / norm if norm else np.zeros(N_COLLAB)
    stock_vectors: dict[str, np.ndarray] = {}
    for sid in stock_ids:
        c = np.zeros(N_GROUPS)
        c[stock_group[sid]] = 1.0
        cf = cf_by_stock.get(sid, np.zeros(N_COLLAB))
        if sid not in cf_by_stock:
            v = np.r_[c, np.zeros(N_COLLAB)]
        else:
            v = np.r_[math.sqrt(CONTENT_SHARE) * c,
                      math.sqrt(1.0 - CONTENT_SHARE) * cf]
        stock_vectors[sid] = normalize(v)

    dims = [f"d{i}" for i in range(1, DIM + 1)]
    with (ROOT / "stocks.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["stock_id", *dims])
        for sid in stock_ids:
            w.writerow([sid, *(f"{x:.12g}" for x in stock_vectors[sid])])
    with (ROOT / "managers.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["manager_id", *dims])
        for mid in manager_ids:
            w.writerow([mid, *(f"{x:.12g}" for x in manager_vectors[mid])])

    print(f"Wrote {len(stock_ids)} stock and {len(manager_ids)} manager vectors.")
    print(f"Collaborative training stocks: {len(train_ids)}; dimensions: {DIM}.")


if __name__ == "__main__":
    main()
