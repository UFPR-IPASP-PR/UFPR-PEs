import argparse
import csv
import json
import os
import re
import time
import unicodedata

import requests

API_BASE = "https://www.googleapis.com/youtube/v3"
COST = {"search": 100, "videos": 1, "channels": 1, "playlistItems": 1}
CARGOS_CHANNEL_FIRST = {"VEREADOR"}
CONTEXT_CARGO_WORDS = {
    "VEREADOR": ["vereador", "vereadora", "camara"],
    "PREFEITO": ["prefeito", "prefeita", "prefeitura"],
    "VICE-PREFEITO": ["prefeito", "prefeitura"],
    "DEPUTADO ESTADUAL": ["deputado", "deputada", "estadual", "assembleia"],
    "DEPUTADO FEDERAL": ["deputado", "deputada", "federal"],
    "DEPUTADO DISTRITAL": ["deputado", "deputada", "distrital"],
    "SENADOR": ["senador", "senadora", "senado"],
    "GOVERNADOR": ["governador", "governadora"],
    "VICE-GOVERNADOR": ["governador"],
    "PRESIDENTE": ["presidente"],
    "VICE-PRESIDENTE": ["presidente"],
}
INSTITUTIONAL_TOKENS = [
    "camara", "assembleia", "senado", "prefeitura", "tv ", "radio",
    "legislativ", "municipal", "alesp", "alerj", "agencia",
]


def normalize(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.lower()).strip()


def name_tokens(urna_name):
    return [t for t in normalize(urna_name).split() if len(t) > 2]


def parse_iso_duration(iso):
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return 0
    h, mi, s = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + s


class QuotaExhausted(Exception):
    pass


class QuotaManager:
    def __init__(self, keys_file, daily_budget=9500):
        with open(keys_file) as f:
            self.keys = [k.strip() for k in f if k.strip() and not k.startswith("#")]
        if not self.keys:
            raise SystemExit("nenhuma API key em " + keys_file)
        self.budget = daily_budget
        self.used = {k: 0 for k in self.keys}
        self.dead = set()
        self.idx = 0

    def current(self, cost):
        candidatas = [k for k in self.keys
                      if k not in self.dead and self.used[k] + cost <= self.budget]
        if not candidatas:
            raise QuotaExhausted("todas as keys esgotadas por hoje")
        return min(candidatas, key=lambda k: self.used[k])

    def charge(self, key, cost):
        self.used[key] += cost

    def kill(self, key):
        self.dead.add(key)

    def report(self):
        com_quota = [k for k in self.keys
                     if k not in self.dead and self.used[k] < self.budget]
        total = sum(self.used.values())
        return (f"{len(com_quota)}/{len(self.keys)} keys com quota restante, "
                f"{len(self.dead)} mortas, {total} unidades gastas")


def yt_call(qm, endpoint, params):
    cost = COST[endpoint]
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
        if r.status_code == 403:
            reason = ""
            try:
                reason = r.json()["error"]["errors"][0]["reason"]
            except (KeyError, IndexError, ValueError):
                pass
            if reason in ("quotaExceeded", "dailyLimitExceeded"):
                print(f"    key ...{key[-6:]} esgotada, rotacionando")
                qm.kill(key)
                continue
            raise RuntimeError(f"403 {reason}: {r.text[:200]}")
        if r.status_code == 404:
            qm.charge(key, cost)
            return {"items": [], "not_found": True}
        if r.status_code in (500, 503):
            time.sleep(10)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")


def fetch_durations(qm, video_ids):
    durations = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i + 50]
        data = yt_call(qm, "videos", {
            "part": "contentDetails",
            "id": ",".join(batch),
            "maxResults": 50,
        })
        for item in data.get("items", []):
            durations[item["id"]] = parse_iso_duration(
                item["contentDetails"]["duration"])
    return durations


def build_queries(cand):
    urna = cand["NM_URNA_CANDIDATO"]
    return [
        f'"{urna}" {cand["SG_PARTIDO"]}',
        f'"{urna}" {cand["DS_CARGO"]} {cand["SG_UF"]}',
        f'"{urna}" {cand["NM_UE"]}',
        f'"{urna}" {cand["NR_CANDIDATO"]}',
    ]


def score_result(cand, title, description, channel_title):
    text = normalize(title + " " + description)
    tokens = name_tokens(cand["NM_URNA_CANDIDATO"])
    if not tokens or not all(t in text for t in tokens):
        return None
    score = 0
    signals = 0
    if normalize(cand["SG_PARTIDO"]) in text:
        signals += 1
    city_toks = name_tokens(cand["NM_UE"])
    if city_toks and all(t in text for t in city_toks):
        signals += 1
    cargo_words = CONTEXT_CARGO_WORDS.get(cand["DS_CARGO"].upper(), [])
    if any(w in text for w in cargo_words):
        signals += 1
    if str(cand["ANO_ELEICAO"]) in text:
        signals += 1
    chan = normalize(channel_title)
    institutional = any(tok in chan for tok in INSTITUTIONAL_TOKENS)
    if signals == 0 and not institutional:
        return None
    score = signals + (2 if institutional else 0)
    return score


def via_a(qm, cand, max_results, early_stop_score=3, early_stop_count=3):
    found = {}
    queries = build_queries(cand)
    usadas = []
    for qi, q in enumerate(queries):
        usadas.append(q)
        data = yt_call(qm, "search", {
            "part": "snippet",
            "q": q,
            "type": "video",
            "regionCode": "BR",
            "relevanceLanguage": "pt",
            "maxResults": max_results,
        })
        items = data.get("items", [])
        if qi == 0 and not items:
            return {}, [q], 0
        for item in items:
            vid = item["id"]["videoId"]
            sn = item["snippet"]
            s = score_result(cand, sn["title"], sn.get("description", ""),
                             sn.get("channelTitle", ""))
            if s is not None and (vid not in found or s > found[vid]["score"]):
                found[vid] = {
                    "video_id": vid,
                    "score": s,
                    "title": sn["title"],
                    "channel": sn.get("channelTitle", ""),
                }
        fortes = sum(1 for e in found.values() if e["score"] >= early_stop_score)
        if fortes >= early_stop_count:
            break
    raw = sum(1 for _ in found)
    return found, usadas, raw


def resolve_city_channel(qm, city, uf, channel_cache):
    key = f"{normalize(city)}|{uf}"
    if key in channel_cache:
        return channel_cache[key]
    data = yt_call(qm, "search", {
        "part": "snippet",
        "q": f"camara municipal {city} {uf}",
        "type": "channel",
        "regionCode": "BR",
        "relevanceLanguage": "pt",
        "maxResults": 3,
    })
    entry = None
    for item in data.get("items", []):
        title = normalize(item["snippet"]["title"])
        if "camara" in title or "legislativ" in title:
            entry = {"channel_id": item["id"]["channelId"],
                     "channel_title": item["snippet"]["title"]}
            break
    if entry:
        ch = yt_call(qm, "channels", {
            "part": "contentDetails", "id": entry["channel_id"]})
        items = ch.get("items", [])
        uploads_pl = None
        if items:
            related = items[0].get("contentDetails", {}).get(
                "relatedPlaylists", {})
            uploads_pl = related.get("uploads")
        if uploads_pl:
            entry["uploads_playlist"] = uploads_pl
        else:
            entry = None
    channel_cache[key] = entry
    return entry


def list_channel_uploads(qm, playlist_id, max_pages):
    uploads = []
    page_token = None
    for _ in range(max_pages):
        params = {"part": "snippet", "playlistId": playlist_id,
                  "maxResults": 50}
        if page_token:
            params["pageToken"] = page_token
        data = yt_call(qm, "playlistItems", params)
        for item in data.get("items", []):
            sn = item["snippet"]
            uploads.append({
                "video_id": sn["resourceId"]["videoId"],
                "title": sn["title"],
                "description": sn.get("description", ""),
                "channel": sn.get("channelTitle", ""),
            })
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return uploads


def via_b_city(qm, city_cands, channel_cache, max_pages):
    city = city_cands[0]["NM_UE"]
    uf = city_cands[0]["SG_UF"]
    channel = resolve_city_channel(qm, city, uf, channel_cache)
    results = {c["PID"]: {} for c in city_cands}
    if not channel or "uploads_playlist" not in channel:
        return results, None
    uploads = list_channel_uploads(qm, channel["uploads_playlist"], max_pages)
    for up in uploads:
        for cand in city_cands:
            s = score_result(cand, up["title"], up["description"], up["channel"])
            if s is not None:
                pid = cand["PID"]
                vid = up["video_id"]
                if vid not in results[pid] or s > results[pid][vid]["score"]:
                    results[pid][vid] = {
                        "video_id": vid,
                        "score": s + 2,
                        "title": up["title"],
                        "channel": up["channel"],
                    }
    return results, channel


def finalize_candidate(qm, cand, found, via, queries, raw_count, min_dur,
                       max_dur, top_k):
    entries = sorted(found.values(), key=lambda e: e["score"], reverse=True)
    entries = entries[:top_k * 3]
    if entries:
        durations = fetch_durations(qm, [e["video_id"] for e in entries])
        kept = []
        for e in entries:
            d = durations.get(e["video_id"], 0)
            if min_dur <= d <= max_dur:
                e["duration"] = d
                kept.append(e)
        entries = kept[:top_k]
    return {
        "via": via,
        "queries": queries,
        "raw_results": raw_count,
        "scored_results": len(found),
        "top": entries,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def import_legacy(legacy_path, checkpoint, qm, min_dur, max_dur, top_k):
    legacy = load_json(legacy_path, None)
    if not legacy or "results" not in legacy:
        return 0
    imported = 0
    for pid, videos in legacy["results"].items():
        if pid in checkpoint or not videos:
            continue
        found = {}
        for v in videos:
            found[v["id"]] = {
                "video_id": v["id"],
                "score": 1,
                "title": v.get("title", ""),
                "channel": v.get("channel", ""),
            }
        cand = {"PID": pid}
        checkpoint[pid] = finalize_candidate(
            qm, cand, found, "legacy", [], len(found), min_dur, max_dur, top_k)
        imported += 1
    return imported


def load_candidates(csv_path):
    cands = []
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            row = {k: (v or "").strip() for k, v in row.items()}
            if row.get("PID") and row.get("NM_URNA_CANDIDATO"):
                cands.append(row)
    return cands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="/nobackup3/face_rec_pep/UFPR_PEs/politicos_PID_completo.csv")
    parser.add_argument("--keys", default="infra/api_keys.txt")
    parser.add_argument("--checkpoint", default="checkpoints/checkpoint_fase1_busca.json")
    parser.add_argument("--channel-cache", default="channels_cache.json")
    parser.add_argument("--min-duration", type=int, default=60)
    parser.add_argument("--max-duration", type=int, default=10800)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--max-channel-pages", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    qm = QuotaManager(args.keys)
    checkpoint = load_json(args.checkpoint, {})
    channel_cache = load_json(args.channel_cache, {})
    candidates = load_candidates(args.csv)

    if not checkpoint:
        print("AVISO: checkpoint vazio. Rode migrate_legacy.py antes, "
              "ou confirme o caminho --checkpoint.")

    pending = [c for c in candidates if c["PID"] not in checkpoint]
    if args.limit:
        pending = pending[:args.limit]
    print(f"Candidatos: {len(candidates)} total, "
          f"{len(checkpoint)} ja no checkpoint, {len(pending)} pendentes")

    municipal = {}
    direct = []
    for c in pending:
        if c["DS_CARGO"].upper() in CARGOS_CHANNEL_FIRST:
            municipal.setdefault((c["NM_UE"], c["SG_UF"]), []).append(c)
        else:
            direct.append(c)
    print(f"Via A (direta): {len(direct)} | Via B (channel-first): "
          f"{sum(len(v) for v in municipal.values())} em {len(municipal)} municipios")

    try:
        for (city, uf), city_cands in municipal.items():
            print(f"[B] {city}/{uf} — {len(city_cands)} candidatos")
            results, channel = via_b_city(qm, city_cands, channel_cache,
                                          args.max_channel_pages)
            save_json(args.channel_cache, channel_cache)
            for cand in city_cands:
                pid = cand["PID"]
                found = results.get(pid, {})
                if found:
                    checkpoint[pid] = finalize_candidate(
                        qm, cand, found, "channel-first",
                        [channel["channel_title"]] if channel else [],
                        len(found), args.min_duration, args.max_duration,
                        args.top_k)
                    print(f"    {cand['NM_URNA_CANDIDATO']}: "
                          f"{len(checkpoint[pid]['top'])} videos")
                else:
                    direct.append(cand)
            save_json(args.checkpoint, checkpoint)

        for i, cand in enumerate(direct):
            if cand["PID"] in checkpoint:
                continue
            print(f"[A] [{i + 1}/{len(direct)}] {cand['NM_URNA_CANDIDATO']} "
                  f"({cand['DS_CARGO']}/{cand['SG_UF']})")
            found, queries, raw = via_a(qm, cand, args.max_results)
            checkpoint[cand["PID"]] = finalize_candidate(
                qm, cand, found, "search", queries, raw,
                args.min_duration, args.max_duration, args.top_k)
            print(f"    {len(checkpoint[cand['PID']]['top'])} videos validos")
            save_json(args.checkpoint, checkpoint)
    except QuotaExhausted:
        print("\nQuota diaria esgotada em todas as keys. "
              "Retome amanha com o mesmo comando.")

    save_json(args.checkpoint, checkpoint)
    total_found = sum(1 for v in checkpoint.values() if v["top"])
    print(f"\n{qm.report()}")
    print(f"Checkpoint: {len(checkpoint)} candidatos processados, "
          f"{total_found} com pelo menos 1 video")


if __name__ == "__main__":
    main()