"""Resolve simultaneous actions without assigning them a false causal order.
Only the recorded question, observations and actions are inputs. No labels or other logs.
"""

from itertools import groupby
import re, unicodedata
import hashlib, json


def sha(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def blocks(v):
    if set(v) != {"question", "images", "steps"} or not v["steps"]:
        raise ValueError("expected one nonempty public record")
    for step in v["steps"]:
        if set(step) != {"pre", "post", "images", "agent", "coord", "phase"}:
            raise ValueError("unexpected field")
    seq = range(1, len(v["steps"]) + 1)
    out = []
    for t, ids in groupby(seq, key=lambda k: v["steps"][k - 1]["phase"]):
        if t is None:
            out.extend((i,) for i in ids)
        else:
            out.append(tuple(ids))
    return out


def concurrent(v):
    return any(len(batch) > 1 for batch in blocks(v))


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).split())


def contains(step, q):
    if not isinstance(q, str):
        return False
    q = norm(q)
    body = norm(step["pre"] + "\n" + step["post"])
    return (
        len(q) >= 6
        and q in body
        and bool(re.search(r"\w", q))
        and q not in ("[output]", "[/output]", "[choice]")
    )


def remove_verdict(s):
    # Keep calculations and named conclusions, hide stand-alone multiple-choice votes.
    s = re.sub(
        r"\\boxed\s*\{\s*(?:\\(?:mathrm|text|mathbf)\s*\{)?[A-Z]\s*\}?\s*\}",
        "[choice]",
        s,
    )
    s = re.sub(
        r"\b(?i:option|choice|answer|select(?:ed)?)\s*(?i:is|of|:|=)?\s*[\(\[\*\\$]*[A-Z]\b[\]\)\*\$]*",
        "[choice]",
        s,
    )
    s = re.sub(r"(?m)^[ \t]*[A-Z][.)]?[ \t]*$", "[choice]", s)
    return s


def numbered(actor):
    match = re.fullmatch(r"(?i:agent)[ _#-]*(\d+)", actor.strip())
    return int(match[1]) if match else None


def scrub(text, aliases):
    def sub(m):
        who = int(m[1])
        return aliases.get(who, "a participant")

    return re.sub(r"\b(?i:agent)[ _#-]*(\d+)\b", sub, text)


class Information:
    """Times, an opaque within-time ordering for rendering, and a map back to this record."""

    def __init__(self, v):
        self.v = v
        self.mask_choices = bool(re.search(r"(?m)^\s*[A-Z][.)]\s+", v["question"]))
        self.times = blocks(v)
        self.raw = {i: s for i, s in enumerate(v["steps"], 1)}
        self.when = {i: t for t, part in enumerate(self.times) for i in part}
        self.keys = {i: self.key(s) for i, s in self.raw.items()}
        self.order = [i for part in self.times for i in sorted(part, key=self.keys.get)]
        self.id = {i: j for j, i in enumerate(self.order, 1)}
        self.duplicates = [
            list(group)
            for part in self.times
            for _, seq in groupby(sorted(part, key=self.keys.get), key=self.keys.get)
            if len(group := list(seq)) > 1
        ]

    def clean(self, text):
        return remove_verdict(text) if self.mask_choices else text

    def key(self, s):
        return sha(
            compact(
                [
                    scrub(self.clean(s["pre"]), {}),
                    scrub(self.clean(s["post"]), {}),
                    s["images"],
                ]
            )
        )

    def visible(self, i, j):
        return self.when[i] < self.when[j]

    def parts(self, i, future=False, images=True):
        before = [j for j in self.order if self.visible(j, i)]
        after = [j for j in self.order if self.visible(i, j)] if future else []
        # Anonymous numeric actor names. Earlier references are assigned from the visible
        # prefix only. A concurrent speaker is never evidence available to the focal action.
        aliases = {}
        current = numbered(self.raw[i]["agent"])
        if current is not None:
            aliases[current] = "the focal participant"
        for j in before + [i] + after:
            a = numbered(self.raw[j]["agent"])
            if a is not None and a not in aliases:
                aliases[a] = "peer " + str(len(aliases))
        parts = []
        seen = {}

        def put(text):
            if text.strip():
                parts.append(dict(type="text", text=text))

        def attach(hs):
            if not images:
                return
            for h in hs:
                if h in seen:
                    put("[image " + str(seen[h]) + " again]")
                else:
                    seen[h] = len(seen) + 1
                    put("[image " + str(seen[h]) + "]")
                    parts.append(dict(type="image_url", image_url=dict(url=h)))

        put("Recorded request\n" + self.v["question"])
        attach(self.v["images"])
        rendered = {}
        for j in before + [i] + after:
            s = self.raw[j]
            name = s["agent"]
            role = aliases.get(numbered(name), name)
            mark = (
                ("EARLIER " if j in before else "LATER ") + str(self.id[j])
                if i != j
                else "FOCUS"
            )
            # Do not print a position for the focal action.
            pre, post = (scrub(self.clean(s[k]), aliases) for k in ["pre", "post"])
            stamp = " | time group " + str(self.when[j] + 1) if j != i else ""
            put("\n" + mark + stamp + " | " + role + "\n" + pre)
            attach(s["images"])
            put(post)
            rendered[j] = dict(pre=pre, post=post)
        return parts, rendered

    def canonical_digest(self, images=True):
        return sha(
            compact(
                [
                    [self.parts(i, future, images)[0] for future in (False, True)]
                    for i in self.order
                ]
            )
        )
