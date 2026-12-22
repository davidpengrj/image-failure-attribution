"""Run with python diagnose.py record.json using an authorized vision-capable endpoint.

Set DEEPSEEK_API_KEY and DEEPSEEK_BASE_URL (HTTPS API root, including /v1 if needed).
DEEPSEEK_MODEL optionally overrides the experiment model identifier.
Input is {"trace": {"question": str, "images": [digest], "steps": [action]}, "media": {digest: data_uri}}.
Each action contains agent, coord, phase, pre, post, images. Adjacent simultaneous
actions share an integer phase. Sequential actions use null. Images are identified
by the SHA-256 hex digest of the complete data URI encoded as UTF-8.
"""

import argparse
import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from information import sha
from timing import inference


def transport(media):
    url = urlsplit(os.environ["DEEPSEEK_BASE_URL"])
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise ValueError("Expected an HTTPS API base URL")
    token = os.environ["DEEPSEEK_API_KEY"]
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-1-flash-1214")

    def send(system, parts, limit):
        content = []
        for part in parts:
            if part["type"] == "text":
                content.append(part)
            else:
                uri = media[part["image_url"]["url"]]
                content.append(dict(type="image_url", image_url=dict(url=uri)))
        payload = dict(
            model=model,
            temperature=0,
            max_tokens=limit,
            response_format={"type": "json_object"},
            messages=[
                dict(role="system", content=system),
                dict(role="user", content=content),
            ],
        )
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        conn = http.client.HTTPSConnection(url.hostname, url.port, timeout=300)
        try:
            conn.request(
                "POST",
                url.path.rstrip("/") + "/chat/completions",
                body.encode("utf-8"),
                {
                    "Authorization": "Bearer " + token,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"API returned HTTP {response.status}")
            data = json.load(response)
            if data.get("model") != model:
                raise ValueError("Unexpected response model")
            return dict(
                request=sha(body), text=data["choices"][0]["message"]["content"]
            )
        finally:
            conn.close()

    return send


def diagnose(payload):
    if set(payload) != {"trace", "media"}:
        raise ValueError("Expected one trace and its media")
    trace, media = payload["trace"], payload["media"]
    images = set(trace["images"]).union(*(s["images"] for s in trace["steps"]))
    if images != set(media) or any(
        not u.startswith("data:image/") or sha(u) != h for h, u in media.items()
    ):
        raise ValueError("Invalid image set")
    return inference(trace, transport(media))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    result = diagnose(json.loads(args.record.read_bytes()))
    print(json.dumps(result, ensure_ascii=False, indent=2))
