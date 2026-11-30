import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

os.makedirs("data/raw", exist_ok=True)

WIKI_HEADERS = {
    "User-Agent": "UFAR-FlightDelayMLProject/1.0 (https://github.com/arrmmirr; student-research) requests/2.32"
}
WEB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

HUBS = [
    {"iata": "JFK", "icao": "KJFK", "wiki": "John_F._Kennedy_International_Airport"},
    {"iata": "ORD", "icao": "KORD", "wiki": "O%27Hare_International_Airport"},
    {"iata": "DEN", "icao": "KDEN", "wiki": "Denver_International_Airport"},
    {"iata": "ATL", "icao": "KATL", "wiki": "Hartsfield%E2%80%93Jackson_Atlanta_International_Airport"},
    {"iata": "LAX", "icao": "KLAX", "wiki": "Los_Angeles_International_Airport"},
    {"iata": "SFO", "icao": "KSFO", "wiki": "San_Francisco_International_Airport"},
    {"iata": "EWR", "icao": "KEWR", "wiki": "Newark_Liberty_International_Airport"},
    {"iata": "BOS", "icao": "KBOS", "wiki": "Logan_International_Airport"},
    {"iata": "DFW", "icao": "KDFW", "wiki": "Dallas_Fort_Worth_International_Airport"},
    {"iata": "CLT", "icao": "KCLT", "wiki": "Charlotte_Douglas_International_Airport"},
    {"iata": "SEA", "icao": "KSEA", "wiki": "Seattle%E2%80%93Tacoma_International_Airport"},
    {"iata": "MIA", "icao": "KMIA", "wiki": "Miami_International_Airport"},
]

def scrape_wikipedia_airports(hubs, save_path="data/raw/raw_airports.csv"):
    rows = []
    for h in hubs:
        url = f"https://en.wikipedia.org/wiki/{h['wiki']}"
        r = requests.get(url, headers=WIKI_HEADERS, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        infobox = soup.find("table", {"class": "infobox"})
        elevation_ft, runway_count = None, 0

        if infobox:
            for tr in infobox.find_all("tr"):
                th, td = tr.find("th"), tr.find("td")
                if th and td and "Elevation" in th.get_text():
                    m = re.search(r"([\d,]+)\s*ft", td.get_text())
                    if m:
                        elevation_ft = int(m.group(1).replace(",", ""))
                cells = [c.get_text(strip=True) for c in tr.find_all("td")]
                if len(cells) >= 2 and re.match(r"^\d{2}[LCR]?/\d{2}[LCR]?$", cells[0]):
                    runway_count += 1

        rows.append({
            "iata": h["iata"],
            "icao": h["icao"],
            "elevation_ft": elevation_ft,
            "runway_count": runway_count if runway_count > 0 else None,
        })
        time.sleep(0.8)
    df_a = pd.DataFrame(rows)
    df_a.to_csv(save_path, index=False)
    return df_a

def scrape_noaa_metar(hubs, hours=24, save_path="data/raw/raw_weather.csv"):
    icaos = ",".join([h["icao"] for h in hubs])
    url = f"https://aviationweather.gov/api/data/metar?ids={icaos}&hours={hours}"
    r = requests.get(url, headers=WEB_HEADERS, timeout=20)
    records = []
    for line in r.text.strip().splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        icao = parts[1] if parts[0] in ("METAR", "SPECI") else parts[0]
        obs_time = parts[2] if parts[0] in ("METAR", "SPECI") else parts[1]

        wind_m = re.search(r"\b(?:\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b", line)
        temp_m = re.search(r"\b(M?\d{2})/(M?\d{2})\b", line)

        wind_kt = int(wind_m.group(1)) if wind_m else None
        gust_kt = int(wind_m.group(2)) if (wind_m and wind_m.group(2)) else wind_kt
        temp_c = int(temp_m.group(1).replace("M", "-")) if temp_m else None
        dew_c = int(temp_m.group(2).replace("M", "-")) if temp_m else None
        has_precip = int(bool(re.search(r"\b[-+]?(RA|SN|DZ|TS|SH|GR|FZ)\b", line)))

        records.append({
            "icao": icao,
            "obs_day_hour": obs_time[:4],
            "wind_kt": wind_kt,
            "gust_kt": gust_kt,
            "temp_c": temp_c,
            "dewpoint_c": dew_c,
            "has_precip": has_precip,
            "raw_metar": line,
        })
    df_new = pd.DataFrame(records)
    if os.path.exists(save_path) and not df_new.empty:
        try:
            df_old = pd.read_csv(save_path, dtype={"obs_day_hour": str})
            df_combined = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                subset=["icao", "obs_day_hour"], keep="last"
            )
        except pd.errors.EmptyDataError:
            df_combined = df_new
    else:
        df_combined = df_new
    df_combined.to_csv(save_path, index=False)
    return df_combined

def scrape_flightaware_boards(hubs, save_path="data/raw/raw_flights.csv"):
    flight_rows = []
    scrape_ts = pd.Timestamp.now("UTC")
    scrape_date = scrape_ts.strftime("%Y-%m-%d")
    obs_day_hour = scrape_ts.strftime("%d%H")

    for h in hubs:
        url = f"https://www.flightaware.com/live/airport/{h['icao']}"
        r = requests.get(url, headers=WEB_HEADERS, timeout=20)
        soup = BeautifulSoup(r.text, "html.parser")
        tables = soup.find_all("table")[:4]

        for tbl in tables:
            rows = tbl.find_all("tr")
            if len(rows) < 3:
                continue
            board_type = rows[0].get_text(" ", strip=True).split("(")[0].strip()
            for tr in rows[2:]:
                cols = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
                if len(cols) >= 4:
                    ident = cols[0]
                    airline_code = re.match(r"^[A-Z]{2,3}", ident)
                    flight_rows.append({
                        "scrape_date": scrape_date,
                        "obs_day_hour": obs_day_hour,
                        "hub_iata": h["iata"],
                        "hub_icao": h["icao"],
                        "board_type": board_type,
                        "ident": ident,
                        "airline_code": airline_code.group(0) if airline_code else "OTHER",
                        "aircraft_type": cols[1],
                        "other_airport": cols[2],
                        "col_3": cols[3],
                        "col_4": cols[4] if len(cols) > 4 else "",
                        "col_5": cols[5] if len(cols) > 5 else "",
                        "raw_row_text": " | ".join(cols),
                    })
        time.sleep(1.2)

    df_new = pd.DataFrame(flight_rows)
    if os.path.exists(save_path) and not df_new.empty:
        try:
            df_old = pd.read_csv(save_path, dtype={"obs_day_hour": str})
            df_combined = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                subset=["scrape_date", "hub_icao", "board_type", "ident", "col_3"]
            )
        except pd.errors.EmptyDataError:
            df_combined = df_new
    else:
        df_combined = df_new

    df_combined.to_csv(save_path, index=False)
    return df_combined

if __name__ == "__main__":
    df_a = scrape_wikipedia_airports(HUBS)
    df_w = scrape_noaa_metar(HUBS, hours=24)
    df_f = scrape_flightaware_boards(HUBS)
    print(f"[{pd.Timestamp.now('UTC')}] Airports: {len(df_a)} | Weather rows: {len(df_w)} | Total unique flights: {len(df_f)}")
