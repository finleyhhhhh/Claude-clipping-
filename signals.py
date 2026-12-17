"""
Clip scoring: find the moments most likely to perform, and describe them.

Signals (each 0..1 for a time window, measured against the whole video):
  replay       YouTube "Most replayed" heatmap (only when yt-dlp can get it)
  loudness     loudest audio (ffmpeg RMS per second)
  interaction  live-chat message density (YouTube chat replay, when available)
               + the streamer talking to the audience ("chat", "guys", "thanks"...)
  pace         energetic, fast speech
  clip phrase  the streamer saying "clip it / clip that / that's a clip" (a bonus)

The score is the weighted average of the signals that have data (so a video
without a heatmap or chat is not penalised), plus the clip-phrase bonus.
It is a heuristic estimate relative to the rest of THIS video, not a prediction
of views. Standard library only.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
from collections import Counter

WEIGHTS = {"replay": 30, "loudness": 20, "interaction": 20, "pace": 10}
BONUS_FIRST, BONUS_EXTRA, BONUS_CAP = 15, 5, 25

CLIP_PATTERNS = [re.compile(p) for p in (
    r"\bclip (it|that|this|him|her|them|chat)\b",
    r"\b(someone|somebody|chat|you guys|y'all|please|gotta|got to|need to|better|can you|go ahead and) clip\b",
    r"\bclipped (it|that|this)\b",
    r"\b(that's|that is|this is|what a|make that a|make this a|thats) (a )?clip\b",
    r"\bclip of the (day|year|week|stream)\b",
)]
AUDIENCE = {"chat", "guys", "everyone", "y'all", "viewers", "subs", "sub", "thanks",
            "thank", "donation", "donated", "raid", "raided", "followers", "gifted",
            "gifting", "stream", "poll", "vote", "comments"}
HOOK = {"crazy", "insane", "unbelievable", "never", "worst", "best", "first", "last", "wait",
        "no", "what", "how", "why", "oh", "wow", "literally", "impossible", "secret", "biggest",
        "scary", "dead", "died", "win", "won", "lost", "clutch", "shocked"}
STOP = set("""a about above after again all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its just like me more most my no nor not now of off
on once only or other our out over own really same she should so some such than that the their them then
there these they this those through to too under until up very was we were what when where which while who
whom why will with would you your yeah okay know going gonna got get got right thing think want one""".split())


# ------------------------------------------------------------------ small helpers
def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def smooth(vals: list[float], n: int) -> list[float]:
    out, run = [], 0.0
    for i, v in enumerate(vals):
        run += v
        if i >= n:
            run -= vals[i - n]
        out.append(run / min(i + 1, n))
    return out


# ------------------------------------------------------------------ signal loaders
def audio_loudness(path: str) -> list[float]:
    """RMS level in dB for each second of audio (index = second). [] on failure."""
    cmd = ["ffmpeg", "-nostats", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
           "-af", "aresample=16000,asetnsamples=n=16000:p=0,astats=metadata=1:reset=1,"
                  "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
           "-f", "null", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
    except OSError:
        return []
    vals = []
    for line in out.splitlines():
        if "RMS_level=" in line:
            v = line.split("=", 1)[1].strip()
            try:
                vals.append(max(-90.0, float(v)))  # "-inf" for digital silence
            except ValueError:
                vals.append(-90.0)
    return vals


def chat_times(path: str | None) -> list[float]:
    """Timestamps (s) of chat messages from a yt-dlp live_chat replay file."""
    if not path:
        return []
    times = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "ChatItemAction" not in line and "videoOffsetTimeMsec" not in line:
                    continue
                if "TextMessageRenderer" not in line and "PaidMessageRenderer" not in line:
                    continue
                m = re.search(r'"videoOffsetTimeMsec":\s*"?(-?\d+)', line)
                if m:
                    times.append(max(0, int(m.group(1))) / 1000.0)
    except OSError:
        return []
    return times


# ------------------------------------------------------------------ the scorer
class Analyzer:
    def __init__(self, duration: float, words: list[dict], sentences: list[dict],
                 heatmap: list[dict] | None, loud_db: list[float], chat: list[float]):
        self.duration = duration
        self.words = [w for w in words if w.get("start_time") is not None]
        self.sentences = [s for s in sentences
                          if s.get("start_time") is not None and s.get("end_time") is not None]
        self.heat = heatmap or []
        self.db = loud_db
        n = int(duration) + 1
        self.chat_rate: list[float] = []
        if chat:
            counts = [0.0] * n
            for t in chat:
                if 0 <= t < n:
                    counts[int(t)] += 1
            self.chat_rate = smooth(counts, 10)
            self.chat_norm = percentile(self.chat_rate, 0.95)
        if self.db:
            self.lo, self.hi = percentile(self.db, 0.10), percentile(self.db, 0.99)
        # speaking pace baseline: words/sec over 30 s blocks
        blocks = Counter(int(w["start_time"] // 30) for w in self.words)
        rates = [c / 30 for c in blocks.values()]
        self.med_wps = statistics.median(rates) if rates else 0.0
        self.phrases = self._find_phrases()

    # --- transcript helpers
    def _find_phrases(self) -> list[dict]:
        toks = [(re.sub(r"[^a-z0-9']", "", w["word"].lower()), w) for w in self.words]
        toks = [(t, w) for t, w in toks if t]
        text, starts, pos = "", [], 0
        for t, w in toks:
            starts.append((pos, w["start_time"]))
            text += t + " "
            pos += len(t) + 1
        hits, last = [], -99.0
        for pat in CLIP_PATTERNS:
            for m in pat.finditer(text):
                t = next((st for p, st in reversed(starts) if p <= m.start()), 0.0)
                if abs(t - last) > 8:  # one hit per utterance
                    hits.append({"t": t, "text": m.group(0)})
                    last = t
        return sorted(hits, key=lambda h: h["t"])

    def words_in(self, a: float, b: float) -> list[dict]:
        return [w for w in self.words if a <= w["start_time"] < b]

    # --- window features, each 0..1 or None when there is no data
    def replay(self, a, b):
        if not self.heat:
            return None
        tot = wsum = mx = 0.0
        for h in self.heat:
            ov = min(b, h["end_time"]) - max(a, h["start_time"])
            if ov > 0:
                tot += ov * h["value"]; wsum += ov; mx = max(mx, h["value"])
        return None if wsum == 0 else clip01(0.5 * tot / wsum + 0.5 * mx)

    def loudness(self, a, b):
        seg = self.db[int(a):int(b) + 1]
        if not seg or self.hi - self.lo < 1:
            return None
        return clip01((percentile(seg, 0.9) - self.lo) / (self.hi - self.lo))

    def interaction(self, a, b):
        ws = self.words_in(a, b)
        mins = max((b - a) / 60, 1e-6)
        aud = sum(1 for w in ws if re.sub(r"[^a-z']", "", w["word"].lower()) in AUDIENCE)
        words_v = clip01(aud / mins / 6)
        if self.chat_rate and self.chat_norm > 0:
            seg = self.chat_rate[int(a):int(b) + 1]
            chat_v = clip01((sum(seg) / max(len(seg), 1)) / self.chat_norm)
            return 0.6 * chat_v + 0.4 * words_v
        return words_v

    def pace(self, a, b):
        if self.med_wps <= 0:
            return None
        return clip01(len(self.words_in(a, b)) / max(b - a, 1) / (1.8 * self.med_wps))

    def phrases_in(self, a, b):
        return [h for h in self.phrases if a - 2 <= h["t"] <= b + 10]  # said just after the moment

    def score(self, a: float, b: float) -> dict:
        feats = {"replay": self.replay(a, b), "loudness": self.loudness(a, b),
                 "interaction": self.interaction(a, b), "pace": self.pace(a, b)}
        used = {k: v for k, v in feats.items() if v is not None}
        wsum = sum(WEIGHTS[k] for k in used)
        base = 100 * sum(WEIGHTS[k] * v for k, v in used.items()) / wsum if wsum else 0.0
        ph = self.phrases_in(a, b)
        bonus = min(BONUS_CAP, BONUS_FIRST + BONUS_EXTRA * (len(ph) - 1)) if ph else 0
        reasons = []
        if (feats["replay"] or 0) >= 0.7: reasons.append("Most-replayed section")
        if (feats["loudness"] or 0) >= 0.7: reasons.append("One of the loudest moments")
        if (feats["interaction"] or 0) >= 0.5: reasons.append("High chat / audience interaction")
        if ph: reasons.append(f"Streamer said \"{ph[0]['text']}\"")
        if (feats["pace"] or 0) >= 0.7: reasons.append("Fast, energetic speech")
        return {"score": int(round(min(100, base + bonus))),
                "signals": {k: int(round(v * 100)) for k, v in used.items()},
                "bonus": bonus, "reasons": reasons or ["Solid all-round moment"]}

    # --- candidate windows
    def _peaks(self, series: list[float], k: int, gap: float) -> list[float]:
        order = sorted(range(len(series)), key=lambda i: -series[i])
        out: list[float] = []
        for i in order:
            if series[i] <= 0:
                break
            if all(abs(i - p) >= gap for p in out):
                out.append(i)
            if len(out) >= k:
                break
        return [float(p) for p in out]

    def peak_centres(self, max_len: float, k: int = 6) -> list[float]:
        pts: list[float] = []
        if self.heat:
            series = [0.0] * (int(self.duration) + 1)
            for h in self.heat:
                for s in range(int(h["start_time"]), min(int(h["end_time"]) + 1, len(series))):
                    series[s] = h["value"]
            pts += self._peaks(series, k, max_len)
        if self.db:
            pts += self._peaks([v + 90 for v in smooth(self.db, 5)], k, max_len)
        if self.chat_rate:
            pts += self._peaks(self.chat_rate, k, max_len)
        return pts

    def snap(self, a: float, b: float, lo: float, hi: float) -> tuple[float, float]:
        """Move edges to sentence boundaries when that keeps the length in range."""
        sa, sb = a, b
        for s in self.sentences:
            if s["start_time"] <= a < s["end_time"]:
                sa = s["start_time"]
            if s["start_time"] < b <= s["end_time"] + 0.01:
                sb = s["end_time"]
        return (sa, sb) if lo <= sb - sa <= hi else (a, b)

    def candidates(self, finder: list[tuple[float, float]], lo: float, hi: float) -> list[tuple[float, float]]:
        out = [(a, b) for a, b in finder if lo <= b - a <= hi]
        lengths = sorted({min(hi, max(lo, 30.0)), min(hi, max(lo, 60.0))})
        for L in lengths:  # short and long versions around each peak / phrase
            for c in self.peak_centres(hi):
                a = max(0.0, c - 0.65 * L)
                out.append((a, min(self.duration, a + L)))
            for h in self.phrases:
                b = min(self.duration, h["t"] + 4)
                out.append((max(0.0, b - L), b))
        res = []
        for a, b in out:
            a, b = self.snap(a, b, lo, hi)
            if lo <= b - a <= hi + 1:
                res.append((a, b))
        return res

    def pick(self, finder, lo, hi, n, source_title="", uploader="") -> list[dict]:
        scored = []
        for a, b in self.candidates(finder, lo, hi):
            r = self.score(a, b)
            r.update(start=a, end=b)
            scored.append(r)
        scored.sort(key=lambda r: -r["score"])
        chosen: list[dict] = []
        for r in scored:  # best first, skipping near-duplicates
            ok = True
            for c in chosen:
                ov = min(r["end"], c["end"]) - max(r["start"], c["start"])
                if ov > 0.3 * min(r["end"] - r["start"], c["end"] - c["start"]):
                    ok = False; break
            if ok:
                chosen.append(r)
            if len(chosen) >= n:
                break
        for r in chosen:
            r["title"], r["hashtags"] = self.describe(r["start"], r["end"], source_title, uploader)
            r["transcript"] = " ".join(w["word"] for w in self.words_in(r["start"], r["end"])).strip()
        return chosen

    # --- title and hashtags (heuristic: reads the clip's own words)
    def describe(self, a, b, source_title, uploader) -> tuple[str, list[str]]:
        sents = [s for s in self.sentences if s["start_time"] >= a - 0.5 and s["end_time"] <= b + 0.5]

        def hook_score(s):
            toks = re.findall(r"[a-z']+", s["sentence"].lower())
            n = len(s["sentence"].strip())
            return (sum(t in HOOK for t in toks) + 2 * s["sentence"].count("!")
                    + (1 if 25 <= n <= 75 else 0) - (1 if n < 15 else 0))
        title = ""
        if sents:
            best = max(sents, key=hook_score)["sentence"].strip()
            title = re.sub(r"\s+", " ", best).strip(" .,-")
            if len(title) > 70:
                title = title[:70].rsplit(" ", 1)[0] + "…"
            title = title[:1].upper() + title[1:]
        title = title or (source_title[:70] or "Stream moment")

        words = [re.sub(r"[^a-z]", "", w["word"].lower()) for w in self.words_in(a, b)]
        freq = Counter(w for w in words if len(w) >= 4 and w not in STOP)
        tags = ["#fyp", "#viral", "#clips"]
        who = re.sub(r"[^A-Za-z0-9]", "", uploader or "")
        if who:
            tags.append("#" + who.lower())
        for t in re.findall(r"[A-Za-z]{4,}", source_title or ""):
            if t.lower() not in STOP and len(tags) < 8 and "#" + t.lower() not in tags:
                tags.append("#" + t.lower())
                if len(tags) >= 6:
                    break
        for w, _ in freq.most_common(5):
            if len(tags) < 8 and "#" + w not in tags:
                tags.append("#" + w)
        return title, tags[:8]
