import argparse
import csv
import fcntl
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

API_BASE = "https://www.googleapis.com/youtube/v3"
COST = {"search": 100, "videos": 1, "channels": 1, "playlistItems": 1}
QUOTA_TZ = ZoneInfo("America/Los_Angeles")
EXHAUSTED_REASONS = {"quotaExceeded", "dailyLimitExceeded"}
RATE_REASONS = {"rateLimitExceeded", "userRateLimitExceeded"}
DAILY_LIMIT_MARKER = "per day"
MAX_RATE_RETRIES = 5
CHEAP_FOLLOWUP_RESERVE = 10
VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")

SESSION_CARGO = "VEREADOR"
SESSION_WORDS = {"sessao", "sessoes", "ordinaria", "extraordinaria", "plenaria", "plenario"}
SESSION_POOL_SIZE = 50
LEGISLATIVE_WORDS = ["camara", "legislativ"]
CAMPAIGN_PHRASES = ["candidato", "candidata", "eleicoes 2026", "eleicao 2026"]
NAME_STOPWORDS = {"da", "de", "do", "das", "dos", "e"}
CONTEXT_CARGO_WORDS = {
    "VEREADOR": ["vereador", "vereadora", "camara"],
    "PREFEITO": ["prefeito", "prefeita", "prefeitura"],
    "VICE-PREFEITO": ["prefeito", "prefeita", "prefeitura"],
    "DEPUTADO ESTADUAL": ["deputado", "deputada", "estadual", "assembleia"],
    "DEPUTADO FEDERAL": ["deputado", "deputada", "federal"],
    "DEPUTADO DISTRITAL": ["deputado", "deputada", "distrital"],
    "SENADOR": ["senador", "senadora", "senado"],
    "GOVERNADOR": ["governador", "governadora"],
    "VICE-GOVERNADOR": ["governador", "governadora"],
    "PRESIDENTE": ["presidente"],
    "VICE-PRESIDENTE": ["presidente"],
}
INSTITUTIONAL_TOKENS = [
    "camara", "assembleia", "senado", "prefeitura", "tv ", "radio",
    "legislativ", "municipal", "alesp", "alerj", "agencia",
]


class QuotaExhausted(Exception):
    pass


def normalize(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def name_tokens(text):
    return [t for t in normalize(text).split() if len(t) > 2 and t not in NAME_STOPWORDS]


def civil_short(full_name):
    toks = [t for t in normalize(full_name).split() if t not in NAME_STOPWORDS]
    if len(toks) < 2:
        return ""
    return f"{toks[0]} {toks[-1]}"


def name_variants(cand):
    variants = []
    urna = name_tokens(cand.get("NM_URNA_CANDIDATO", ""))
    if urna:
        variants.append(urna)
    short = name_tokens(civil_short(cand.get("NM_CANDIDATO", "")))
    if len(short) >= 2 and short not in variants:
        variants.append(short)
    return variants


def city_matches(text, city):
    toks = name_tokens(city)
    words = set(normalize(text).split())
    return bool(toks) and all(t in words for t in toks)


def is_legislative(text):
    norm = normalize(text)
    return any(w in norm for w in LEGISLATIVE_WORDS)


def parse_iso_duration(iso):
    m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return 0
    d, h, mi, s = (int(g) if g else 0 for g in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, data):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


class QuotaManager:
    def __init__(self, keys_file, daily_budget=9500, state_file=None):
        with open(keys_file) as f:
            self.keys = [k.strip() for k in f if k.strip() and not k.startswith("#")]
        if not self.keys:
            raise SystemExit("no API keys in " + keys_file)
        self.budget = daily_budget
        self.used = {k: 0 for k in self.keys}
        self.dead = set()
        self.state_file = state_file
        self._load_state()

    @staticmethod
    def _today():
        return datetime.now(QUOTA_TZ).strftime("%Y-%m-%d")

    def _load_state(self):
        if not self.state_file:
            return
        state = load_json(self.state_file, None)
        if not state or state.get("date") != self._today():
            return
        for k, v in state.get("used", {}).items():
            if k in self.used:
                self.used[k] = v
        self.dead = {k for k in state.get("dead", []) if k in self.used}
        if self.dead or any(self.used.values()):
            print(f"Quota state for today restored: {len(self.dead)} dead keys, "
                  f"{sum(self.used.values())} units already spent")

    def _save_state(self):
        if not self.state_file:
            return
        save_json(self.state_file, {
            "date": self._today(),
            "used": self.used,
            "dead": sorted(self.dead),
        })

    def _available(self, key, cost):
        reserve = CHEAP_FOLLOWUP_RESERVE if cost >= 100 else 0
        return key not in self.dead and self.used[key] + cost + reserve <= self.budget

    def current(self, cost):
        options = [k for k in self.keys if self._available(k, cost)]
        if not options:
            raise QuotaExhausted("all keys exhausted for today")
        return min(options, key=lambda k: self.used[k])

    def charge(self, key, cost):
        self.used[key] += cost
        self._save_state()

    def kill(self, key):
        self.dead.add(key)
        self._save_state()

    def report(self):
        can_search = [k for k in self.keys if self._available(k, COST["search"])]
        short = [k for k in self.keys if k not in self.dead and k not in can_search]
        return (f"{len(can_search)}/{len(self.keys)} keys can pay a search, "
                f"{len(short)} with insufficient balance, {len(self.dead)} dead, "
                f"{sum(self.used.values())} units spent")


def yt_call(qm, endpoint, params, max_rate_retries=MAX_RATE_RETRIES):
    cost = COST[endpoint]
    rate_retries = {}
    while True:
        key = qm.current(cost)
        params["key"] = key
        try:
            r = requests.get(f"{API_BASE}/{endpoint}", params=params, timeout=30)
        except requests.RequestException:
            time.sleep(5)
            continue
        if r.status_code == 200:
            qm.charge(key, cost)
            return r.json()
        if r.status_code in (403, 429):
            reason = ""
            try:
                reason = r.json()["error"]["errors"][0]["reason"]
            except (KeyError, IndexError, ValueError):
                pass
            body = r.text[:500]
            if reason in EXHAUSTED_REASONS or (reason in RATE_REASONS and DAILY_LIMIT_MARKER in body):
                print(f"    key ...{key[-6:]} exhausted ({reason or 'no reason'}), rotating")
                qm.kill(key)
                continue
            if reason in RATE_REASONS:
                n = rate_retries.get(key, 0) + 1
                rate_retries[key] = n
                if n <= max_rate_retries:
                    wait = min(2 ** n, 60)
                    print(f"    key ...{key[-6:]} transient rate limit ({n}/{max_rate_retries}), waiting {wait}s")
                    time.sleep(wait)
                    continue
                print(f"    key ...{key[-6:]} still rate limited after {max_rate_retries} retries, rotating")
                qm.kill(key)
                continue
            raise RuntimeError(f"{r.status_code} {reason}: {body[:200]}")
        if r.status_code == 404:
            qm.charge(key, cost)
            return {"items": [], "not_found": True}
        if r.status_code in (500, 503):
            time.sleep(10)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")


def extract_id(item, field):
    ident = item.get("id")
    if isinstance(ident, dict):
        return ident.get(field)
    return None


def fetch_durations(qm, video_ids):
    durations = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i + 50]
        data = yt_call(qm, "videos", {"part": "contentDetails", "id": ",".join(batch), "maxResults": 50})
        for item in data.get("items", []):
            dur = (item.get("contentDetails") or {}).get("duration")
            if item.get("id") and dur:
                durations[item["id"]] = parse_iso_duration(dur)
    return durations


def journal_path(path):
    return os.path.splitext(path)[0] + ".jsonl"


def apply_journal(fh, data):
    n = 0
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        data[rec["k"]] = rec["v"]
        n += 1
    return n


def load_checkpoint(path):
    data = load_json(path, {})
    journal = journal_path(path)
    if not os.path.exists(journal):
        return data
    with open(journal) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        apply_journal(f, data)
    return data


def append_checkpoint(path, key, entry):
    line = json.dumps({"k": key, "v": entry}, ensure_ascii=False)
    with open(journal_path(path), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def compact_checkpoint(path):
    journal = journal_path(path)
    if not os.path.exists(journal) or os.path.getsize(journal) == 0:
        return 0
    with open(journal, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        data = load_json(path, {})
        n = apply_journal(f, data)
        if n:
            save_json(path, data)
            f.truncate(0)
    return n


def load_candidates(csv_path):
    cands = []
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            row = {k: (v or "").strip() for k, v in row.items()}
            if row.get("PID") and row.get("NM_URNA_CANDIDATO"):
                cands.append(row)
    return cands


def scan_known_dirs(dirs):
    pids, videos = set(), set()
    for d in dirs:
        root = Path(d).expanduser()
        if not root.is_dir():
            raise SystemExit(f"not a directory: {root}")
        for pid_dir in os.scandir(root):
            if not pid_dir.is_dir() or pid_dir.name.startswith("."):
                continue
            pids.add(pid_dir.name)
            for entry in os.scandir(pid_dir.path):
                m = VIDEO_ID_RE.match(entry.name)
                if m:
                    videos.add(m.group(0))
    return pids, videos


def load_exclude(path):
    if not path:
        return set()
    with open(Path(path).expanduser()) as f:
        return {line.strip() for line in f if VIDEO_ID_RE.fullmatch(line.strip())}


def score_result(cand, title, description, channel_title):
    text = normalize(f"{title} {description}")
    words = set(text.split())
    variants = name_variants(cand)
    if not variants or not any(all(t in words for t in v) for v in variants):
        return None
    signals = 0
    party = normalize(cand.get("SG_PARTIDO", ""))
    if party and party in words:
        signals += 1
    city_toks = name_tokens(cand.get("NM_UE", ""))
    if city_toks and all(t in words for t in city_toks):
        signals += 1
    if any(w in words for w in CONTEXT_CARGO_WORDS.get(cand.get("DS_CARGO", "").upper(), [])):
        signals += 1
    if cand.get("ANO_ELEICAO") and cand["ANO_ELEICAO"] in words:
        signals += 1
    if any(p in text for p in CAMPAIGN_PHRASES):
        signals += 1
    chan = normalize(channel_title) + " "
    institutional = any(tok in chan for tok in INSTITUTIONAL_TOKENS)
    if signals == 0 and not institutional:
        return None
    return signals + (2 if institutional else 0)


def channel_info(qm, channel_id):
    data = yt_call(qm, "channels", {"part": "snippet,contentDetails", "id": channel_id})
    items = data.get("items", [])
    if not items:
        return None
    sn = items[0].get("snippet") or {}
    related = (items[0].get("contentDetails") or {}).get("relatedPlaylists") or {}
    if not related.get("uploads"):
        return None
    return {
        "channel_id": channel_id,
        "channel_title": sn.get("title", ""),
        "description": sn.get("description", ""),
        "uploads_playlist": related["uploads"],
    }


def slim_channel(info):
    return {k: info[k] for k in ("channel_id", "channel_title", "uploads_playlist")}


def search_city_channels(qm, city, uf, exclude_ids, max_channels):
    found = []
    queries = [f"tv camara {city} {uf}", f"camara de vereadores {city} {uf}", f"camara municipal {city} {uf}"]
    for q in queries:
        data = yt_call(qm, "search", {
            "part": "snippet", "q": q, "type": "channel",
            "regionCode": "BR", "relevanceLanguage": "pt", "maxResults": 5,
        })
        for item in data.get("items", []):
            cid = extract_id(item, "channelId")
            sn = item.get("snippet") or {}
            if not cid or cid in exclude_ids or any(c["channel_id"] == cid for c in found):
                continue
            text = f"{sn.get('title', '')} {sn.get('description', '')}"
            if is_legislative(text) and city_matches(text, city):
                info = channel_info(qm, cid)
                if info:
                    found.append(slim_channel(info))
            if len(found) >= max_channels:
                return found
    return found


def walk_uploads(qm, playlist_id, since, max_pages):
    uploads = []
    token = None
    for _ in range(max_pages):
        params = {"part": "snippet,contentDetails", "playlistId": playlist_id, "maxResults": 50}
        if token:
            params["pageToken"] = token
        data = yt_call(qm, "playlistItems", params)
        if data.get("not_found"):
            break
        reached_old = False
        for item in data.get("items", []):
            sn = item.get("snippet") or {}
            cd = item.get("contentDetails") or {}
            vid = cd.get("videoId") or (sn.get("resourceId") or {}).get("videoId")
            published = cd.get("videoPublishedAt") or sn.get("publishedAt") or ""
            if not vid:
                continue
            if published and published[:10] < since:
                reached_old = True
                continue
            uploads.append({
                "video_id": vid,
                "title": sn.get("title", ""),
                "description": sn.get("description", ""),
                "channel": sn.get("channelTitle", ""),
                "published": published,
            })
        token = data.get("nextPageToken")
        if not token or reached_old:
            break
    return uploads


def walk_channels(qm, channels, args):
    uploads = []
    for ch in channels:
        try:
            uploads += walk_uploads(qm, ch["uploads_playlist"], args.since, args.max_channel_pages)
        except RuntimeError as exc:
            print(f"    channel {ch['channel_id']} skipped: {exc}")
    return uploads


def city_video_search(qm, city, uf, since):
    data = yt_call(qm, "search", {
        "part": "snippet", "q": f"sessao camara municipal {city} {uf}", "type": "video",
        "regionCode": "BR", "relevanceLanguage": "pt", "maxResults": 25,
        "publishedAfter": f"{since}T00:00:00Z",
    })
    uploads = []
    for item in data.get("items", []):
        vid = extract_id(item, "videoId")
        sn = item.get("snippet") or {}
        if not vid:
            continue
        text = f"{sn.get('title', '')} {sn.get('description', '')} {sn.get('channelTitle', '')}"
        if is_legislative(text) and city_matches(text, city):
            uploads.append({
                "video_id": vid,
                "title": sn.get("title", ""),
                "description": sn.get("description", ""),
                "channel": sn.get("channelTitle", ""),
                "published": sn.get("publishedAt", ""),
            })
    return uploads


def pick_sessions(qm, uploads, known_videos, args):
    pool, seen = [], set()
    for up in sorted(uploads, key=lambda u: u.get("published", ""), reverse=True):
        vid = up["video_id"]
        if vid in seen or vid in known_videos:
            continue
        if SESSION_WORDS & set(normalize(up["title"]).split()):
            pool.append(up)
            seen.add(vid)
        if len(pool) >= SESSION_POOL_SIZE:
            break
    if not pool:
        return []
    durations = fetch_durations(qm, [u["video_id"] for u in pool])
    sessions = []
    for up in pool:
        d = durations.get(up["video_id"], 0)
        if args.session_min_duration <= d <= args.session_max_duration:
            sessions.append({
                "video_id": up["video_id"],
                "score": 0,
                "title": up["title"],
                "channel": up["channel"],
                "published": up.get("published", ""),
                "duration": d,
                "name_matched": False,
            })
        if len(sessions) >= args.sessions_per_city:
            break
    return sessions


def match_names(city_cands, uploads, known_videos):
    results = {c["PID"]: {} for c in city_cands}
    for up in uploads:
        vid = up["video_id"]
        if vid in known_videos:
            continue
        for cand in city_cands:
            s = score_result(cand, up["title"], up["description"], up["channel"])
            if s is None:
                continue
            entries = results[cand["PID"]]
            if vid not in entries or s + 2 > entries[vid]["score"]:
                entries[vid] = {
                    "video_id": vid,
                    "score": s + 2,
                    "title": up["title"],
                    "channel": up["channel"],
                    "name_matched": True,
                }
    return results


def resolve_r1_channel(qm, r1_entry, city):
    if not r1_entry or not r1_entry.get("channel_id"):
        return None, None
    cid = r1_entry["channel_id"]
    if r1_entry.get("uploads_playlist") and city_matches(r1_entry.get("channel_title", ""), city):
        return slim_channel(r1_entry), None
    info = channel_info(qm, cid)
    if info and city_matches(f"{info['channel_title']} {info['description']}", city):
        return slim_channel(info), None
    return None, cid


def process_city(qm, city_cands, cache, r1_cache, known_videos, args):
    city = city_cands[0]["NM_UE"]
    uf = city_cands[0]["SG_UF"]
    key = f"{normalize(city)}|{uf}"
    state = cache.get(key)
    if state and state.get("done"):
        return {c["PID"]: {} for c in city_cands}, state.get("sessions", []), state

    state = {"channels": [], "rejected": [], "sessions": [], "source": None}
    channel, rejected = resolve_r1_channel(qm, r1_cache.get(key), city)
    if channel:
        state["channels"].append(channel)
    if rejected:
        state["rejected"].append(rejected)

    uploads = walk_channels(qm, state["channels"], args)
    sessions = pick_sessions(qm, uploads, known_videos, args)
    if sessions:
        state["source"] = "r1-channel"

    if not sessions and args.city_fallback:
        tried = {c["channel_id"] for c in state["channels"]} | set(state["rejected"])
        extra = search_city_channels(qm, city, uf, tried, args.max_channels)
        state["channels"] += extra
        uploads += walk_channels(qm, extra, args)
        sessions = pick_sessions(qm, uploads, known_videos, args)
        if sessions:
            state["source"] = "alt-channel"

    if not sessions and args.city_fallback:
        uploads += city_video_search(qm, city, uf, args.since)
        sessions = pick_sessions(qm, uploads, known_videos, args)
        if sessions:
            state["source"] = "city-search"

    results = match_names(city_cands, uploads, known_videos)
    state["sessions"] = sessions
    state["uploads_seen"] = len(uploads)
    state["done"] = True
    state["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cache[key] = state
    return results, sessions, state


def build_queries_r2(cand):
    urna = cand["NM_URNA_CANDIDATO"]
    cargo = cand.get("DS_CARGO", "").lower()
    city = cand.get("NM_UE", "")
    full = cand.get("NM_CANDIDATO", "")
    short = civil_short(full)
    queries = [f'"{urna}" {cargo} {city}']
    if short and normalize(short) != normalize(urna):
        queries.append(f'"{short}" {cargo} {city}')
    if full and normalize(full) not in {normalize(urna), normalize(short)}:
        queries.append(f'"{full}"')
    return queries


def via_a_r2(qm, cand, known_videos, args):
    found, used, raw = {}, [], 0
    for q in build_queries_r2(cand):
        used.append(q)
        params = {
            "part": "snippet", "q": q, "type": "video",
            "regionCode": "BR", "relevanceLanguage": "pt",
            "maxResults": args.max_results, "order": args.order,
            "publishedAfter": f"{args.since}T00:00:00Z",
        }
        data = yt_call(qm, "search", params)
        items = data.get("items", [])
        raw += len(items)
        for item in items:
            vid = extract_id(item, "videoId")
            sn = item.get("snippet")
            if not vid or not sn or vid in known_videos:
                continue
            s = score_result(cand, sn.get("title", ""), sn.get("description", ""), sn.get("channelTitle", ""))
            if s is not None and (vid not in found or s > found[vid]["score"]):
                found[vid] = {
                    "video_id": vid,
                    "score": s,
                    "title": sn.get("title", ""),
                    "channel": sn.get("channelTitle", ""),
                    "name_matched": True,
                }
        strong = sum(1 for e in found.values() if e["score"] >= args.early_stop_score)
        if strong >= args.early_stop_count:
            break
    return found, used, raw


def finalize(qm, found, via, queries, raw, args, sessions=None):
    named = sorted(found.values(), key=lambda e: e["score"], reverse=True)[:args.top_k * 3]
    if named:
        durations = fetch_durations(qm, [e["video_id"] for e in named])
        kept = []
        for e in named:
            d = durations.get(e["video_id"], 0)
            if args.min_duration <= d <= args.max_duration:
                kept.append({**e, "duration": d})
        named = kept[:args.top_k]
    seen = {e["video_id"] for e in named}
    extra = [dict(s) for s in (sessions or []) if s["video_id"] not in seen]
    return {
        "via": via,
        "round": 2,
        "queries": queries,
        "raw_results": raw,
        "scored_results": len(found),
        "top": named + extra,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def select_targets(cands, target, r1_hit_pids, downloaded_pids):
    has_video = r1_hit_pids | downloaded_pids
    if target == "no-video":
        return [c for c in cands if c["PID"] not in has_video]
    return [c for c in cands if c["PID"] in has_video]


def run_report(cands, r1, r1_hit_pids, downloaded_pids, known_dirs_given, args):
    catalog_pids = {c["PID"] for c in cands}
    print(f"Catalog candidates:              {len(cands)}")
    print(f"Round-1 checkpoint entries:      {len(r1)}")
    print(f"Round-1 entries with >=1 video:  {len(r1_hit_pids)}")
    if known_dirs_given:
        pending_dl = sorted(p for p in r1_hit_pids if p in catalog_pids and p not in downloaded_pids)
        print(f"PIDs with downloads (dirs):      {len(downloaded_pids)}")
        print(f"Round-1 hits not downloaded yet: {len(pending_dl)}")
        with open(args.report_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["PID"])
            w.writerows([p] for p in pending_dl)
        print(f"  list written to {args.report_out}")
    else:
        print("WARNING: --known-dirs not given, download status unknown")
    targets = select_targets(cands, "no-video", r1_hit_pids, downloaded_pids)
    by_cargo = Counter(c.get("DS_CARGO", "").upper() for c in targets)
    cities = {(c["NM_UE"], c["SG_UF"]) for c in targets if c.get("DS_CARGO", "").upper() == SESSION_CARGO}
    print(f"No-video targets:                {len(targets)}")
    for cargo, n in by_cargo.most_common():
        print(f"  {cargo:22s} {n}")
    print(f"  vereadores spread over {len(cities)} cities")
    if not any(c.get("NM_CANDIDATO") for c in cands):
        print("WARNING: column NM_CANDIDATO missing or empty, civil-name queries disabled")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/csv/politicos_PID_final.csv")
    p.add_argument("--keys", default="../infra/api_keys.txt")
    p.add_argument("--checkpoint-r1", default="../checkpoints/checkpoint_fase1_busca.json")
    p.add_argument("--checkpoint", default="../checkpoints/checkpoint_fase1_busca_r2.json")
    p.add_argument("--channel-cache-r1", default="../channels_cache.json")
    p.add_argument("--channel-cache", default="../channels_cache_r2.json")
    p.add_argument("--quota-state", default="../checkpoints/quota_state.json")
    p.add_argument("--known-dirs", nargs="*", default=[])
    p.add_argument("--exclude-file")
    p.add_argument("--target", choices=["no-video", "with-video"], default="no-video")
    p.add_argument("--since", default="2025-01-01")
    p.add_argument("--order", choices=["relevance", "date"], default="relevance")
    p.add_argument("--min-duration", type=int, default=60)
    p.add_argument("--max-duration", type=int, default=10800)
    p.add_argument("--session-min-duration", type=int, default=1200)
    p.add_argument("--session-max-duration", type=int, default=21600)
    p.add_argument("--sessions-per-city", type=int, default=3)
    p.add_argument("--max-channels", type=int, default=1)
    p.add_argument("--max-channel-pages", type=int, default=40)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-results", type=int, default=10)
    p.add_argument("--early-stop-score", type=int, default=3)
    p.add_argument("--early-stop-count", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--limit-cities", type=int, default=0)
    p.add_argument("--skip-direct", action="store_true")
    p.add_argument("--no-sessions", action="store_true")
    p.add_argument("--no-city-fallback", dest="city_fallback", action="store_false")
    p.add_argument("--report", action="store_true")
    p.add_argument("--report-out", default="pending_download_from_r1.csv")
    args = p.parse_args()

    if os.path.abspath(args.checkpoint) == os.path.abspath(args.checkpoint_r1):
        raise SystemExit("--checkpoint must differ from --checkpoint-r1 (round 1 is read-only)")
    if os.path.abspath(args.channel_cache) == os.path.abspath(args.channel_cache_r1):
        raise SystemExit("--channel-cache must differ from --channel-cache-r1 (round 1 is read-only)")

    cands = load_candidates(args.csv)
    r1 = load_checkpoint(args.checkpoint_r1)
    if not r1:
        print(f"WARNING: round-1 checkpoint empty or not found: {args.checkpoint_r1}")
    r1_hit_pids = {pid for pid, v in r1.items() if v.get("top")}
    known_videos = {e["video_id"] for v in r1.values() for e in v.get("top", []) if e.get("video_id")}
    downloaded_pids, dir_videos = scan_known_dirs(args.known_dirs)
    known_videos |= dir_videos | load_exclude(args.exclude_file)

    if args.report:
        run_report(cands, r1, r1_hit_pids, downloaded_pids, bool(args.known_dirs), args)
        return
    if not args.known_dirs:
        print("WARNING: --known-dirs not given, downloaded PIDs and videos are not excluded")

    qm = QuotaManager(args.keys, state_file=args.quota_state)
    compact_checkpoint(args.checkpoint)
    ckpt = load_checkpoint(args.checkpoint)
    r1_cache = load_json(args.channel_cache_r1, {})
    cache = load_json(args.channel_cache, {})

    targets = select_targets(cands, args.target, r1_hit_pids, downloaded_pids)
    pending = [c for c in targets if c["PID"] not in ckpt]
    print(f"Known videos excluded: {len(known_videos)}")
    print(f"Targets ({args.target}): {len(targets)}, {len(targets) - len(pending)} already in round 2, {len(pending)} pending")

    municipal, direct = {}, []
    for c in pending:
        if not args.no_sessions and c.get("DS_CARGO", "").upper() == SESSION_CARGO:
            municipal.setdefault((c["NM_UE"], c["SG_UF"]), []).append(c)
        else:
            direct.append(c)
    cities = sorted(municipal.items(), key=lambda kv: len(kv[1]), reverse=True)
    if args.limit_cities:
        cities = cities[:args.limit_cities]
    if args.limit:
        direct = direct[:args.limit]
    print(f"Sessions: {sum(len(v) for _, v in cities)} vereadores in {len(cities)} cities | "
          f"Direct search: {0 if args.skip_direct else len(direct)}")

    def record(pid, entry):
        ckpt[pid] = entry
        append_checkpoint(args.checkpoint, pid, entry)

    sources = Counter()
    failure = None
    try:
        for i, ((city, uf), city_cands) in enumerate(cities, 1):
            print(f"[S] [{i}/{len(cities)}] {city}/{uf} - {len(city_cands)} vereadores")
            results, sessions, state = process_city(qm, city_cands, cache, r1_cache, known_videos, args)
            save_json(args.channel_cache, cache)
            sources[state.get("source") or "none"] += 1
            print(f"    {len(sessions)} sessions ({state.get('source') or 'none'}), "
                  f"{sum(1 for r in results.values() if r)} vereadores with name matches")
            for cand in city_cands:
                found = results.get(cand["PID"], {})
                if found or sessions:
                    record(cand["PID"], finalize(qm, found, "session-r2", [], len(found), args, sessions))
                else:
                    direct.append(cand)

        if not args.skip_direct:
            for i, cand in enumerate(direct, 1):
                if cand["PID"] in ckpt:
                    continue
                print(f"[A] [{i}/{len(direct)}] {cand['NM_URNA_CANDIDATO']} ({cand.get('DS_CARGO', '')}/{cand.get('SG_UF', '')})")
                found, queries, raw = via_a_r2(qm, cand, known_videos, args)
                record(cand["PID"], finalize(qm, found, "search-r2", queries, raw, args))
                print(f"    {len(ckpt[cand['PID']]['top'])} valid videos")
    except QuotaExhausted:
        print("\nDaily quota exhausted on all keys. Resume tomorrow with the same command.")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        failure = exc
        print(f"\nStopped by unexpected error: {type(exc).__name__}: {exc}")

    save_json(args.channel_cache, cache)
    compact_checkpoint(args.checkpoint)
    with_video = sum(1 for v in ckpt.values() if v["top"])
    print(f"\n{qm.report()}")
    if sources:
        print("City session sources: " + ", ".join(f"{k}={v}" for k, v in sources.most_common()))
    print(f"Round-2 checkpoint: {len(ckpt)} candidates processed, {with_video} with at least 1 video")
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()