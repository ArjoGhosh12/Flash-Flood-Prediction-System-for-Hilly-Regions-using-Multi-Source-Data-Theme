"""Seed data/raw/flood_history/chamoli_flood_inventory.csv from the IMD-based India Flood Inventory v3.

Run from project root:
    python src/build_chamoli_seed.py
Only district-level facts are filled. Village, coordinates, river, source_url are left
blank for manual/verified enrichment. Nothing here is invented.
"""
import re
from pathlib import Path
import pandas as pd

SRC = Path("data/raw/flood_history/source/India_Flood_Inventory_v3.csv")
OUT = Path("data/raw/flood_history/chamoli_flood_inventory.csv")
REVIEW = Path("data/raw/flood_history/chamoli_multidistrict_review.csv")

COLUMNS = ["event_id","event_start_date","event_end_date","primary_hazard","event_description",
           "affected_village","village_lgd_code","river_name","latitude","longitude",
           "location_precision","severity","source_name","source_url","source_publication_date",
           "evidence_summary","confidence","verification_status"]

def clean(t):
    if pd.isna(t): return ""
    t = re.sub(r"[^\x20-\x7E]", "", str(t))          # drop garbled bytes
    return re.sub(r"\s+", " ", t).strip()

def hazard(cause):
    c = cause.lower()
    if "glacier" in c or "glof" in c: return "glacial_flood"
    if "cloud" in c: return "cloudburst_flash_flood"
    if "landslide" in c and "flood" not in c: return "landslide"
    if "flash" in c: return "flash_flood"
    return "heavy_rain_flood"

def iso(d):
    return pd.to_datetime(d, format="%d-%m-%Y %H:%M", errors="coerce").strftime("%Y-%m-%d")

df = pd.read_csv(SRC, encoding="utf-8-sig")
is_chamoli = df["Districts"].fillna("").str.contains("Chamoli", case=False)
ch = df[is_chamoli].copy()
ch["n_dist"] = ch["Districts"].str.split(",").apply(lambda x: len([i for i in x if i.strip()]))

# Explicit village names stated in the source text (extend manually after verifying)
KNOWN_VILLAGE = {"UEI-IMD-FL-1982-0052": "Admala (Karanprayag tehsil)"}

rows = []
for i, r in ch[ch.n_dist <= 4].assign(_d=lambda x: pd.to_datetime(x["Start Date"], format="%d-%m-%Y %H:%M")).sort_values("_d").reset_index(drop=True).iterrows():
    cas = clean(r["Description of Casualties/injured"]); dmg = clean(r["Extent of damage "])
    fat = "" if pd.isna(r["Human fatality"]) else f"Fatalities (district-level record): {int(r['Human fatality'])}. "
    s = iso(r["Start Date"])
    rows.append({
        "event_id": f"CHM-{s.replace('-','')}-{i+1:02d}",
        "event_start_date": s, "event_end_date": iso(r["End Date"]),
        "primary_hazard": hazard(clean(r["Main Cause"])),
        "event_description": clean(r["Main Cause"]),
        "affected_village": KNOWN_VILLAGE.get(r["UEI"], ""),
        "village_lgd_code": "", "river_name": "", "latitude": "", "longitude": "",
        "location_precision": "village_named_no_coords" if r["UEI"] in KNOWN_VILLAGE else "district",
        "severity": "", "source_name": f"IMD via India Flood Inventory v3 ({r['UEI']})",
        "source_url": "", "source_publication_date": "",
        "evidence_summary": (fat + cas + (" | " if cas and dmg else "") + dmg).strip(),
        "confidence": "low", "verification_status": "unverified_seed"})

pd.DataFrame(rows, columns=COLUMNS).to_csv(OUT, index=False)
ch[ch.n_dist > 4][["UEI","Start Date","End Date","Main Cause","Districts","State","Human fatality"]].to_csv(REVIEW, index=False)
print(len(rows), "seed events ->", OUT, "|", (ch.n_dist > 4).sum(), "multi-district rows ->", REVIEW)
