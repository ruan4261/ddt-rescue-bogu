"""Check public release metadata, falling back to the repository version."""

from dataclasses import dataclass
from http.client import HTTPException
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from . import __version__

REPOSITORY = "ruan4261/ddt-rescue-bogu"
REPO_URL = f"https://github.com/{REPOSITORY}"
LATEST_URL = f"{REPO_URL}/releases/latest"
TAGS_URL = f"https://api.github.com/repos/{REPOSITORY}/tags?per_page=100"
VERSION_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/main/rescue_bogu/__init__.py"
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"
USER_AGENT = f"ddt-rescue-bogu/{__version__}"
TIMEOUT = 6


@dataclass(frozen=True)
class UpdateStatus:
    message: str
    release_url: str | None = None


def _latest_release():
    # urlopen follows the redirect. Only the final URL is needed, not the HTML.
    request = Request(LATEST_URL, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=TIMEOUT) as response:
        url = urlsplit(response.geturl())
    if url.scheme != "https" or url.netloc.lower() != "github.com":
        raise ValueError("Unexpected release host")
    match = re.fullmatch(rf"/{re.escape(REPOSITORY)}/releases/tag/(v?({VERSION}))/?", url.path)
    if not match:
        raise ValueError("Missing stable release redirect")
    return tuple(map(int, match[2].split("."))), match[1]


def _latest_tag():
    latest = None
    page = 1
    while True:
        request = Request(f"{TAGS_URL}&page={page}", headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        })
        with urlopen(request, timeout=TIMEOUT) as response:
            tags = json.load(response)
            more = 'rel="next"' in response.headers.get("Link", "")
        if not isinstance(tags, list):
            raise ValueError("Invalid tag response")
        for item in tags:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ValueError("Invalid tag")
            name = item["name"]
            match = re.fullmatch(rf"v?({VERSION})", name)
            if match:
                version = tuple(map(int, match[1].split(".")))
                if latest is None or version > latest[0]:
                    latest = version, name
        if not more:
            return latest
        page += 1


def _repository_version():
    # Read only a literal assignment. Never import or execute downloaded code.
    request = Request(VERSION_URL, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=TIMEOUT) as response:
        source = response.read(16384).decode("utf-8-sig")
    match = re.search(rf"""^__version__[ \t]*=[ \t]*(["'])({VERSION})\1[ \t]*\r?$""", source, re.M)
    if not match:
        raise ValueError("Missing repository version")
    return tuple(map(int, match[2].split("."))), None


def check_update(current=__version__) -> UpdateStatus:
    installed = tuple(map(int, current.split(".")))
    for lookup in (_latest_release, _latest_tag, _repository_version):
        try:
            latest = lookup()
        except (OSError, HTTPException, ValueError):
            continue
        if latest is None:
            continue
        version, tag = latest
        if installed == version:
            return UpdateStatus("已为最新版本")
        if installed > version:
            return UpdateStatus("当前版本高于已发布版本" if tag else "当前版本高于仓库版本")
        if tag:
            return UpdateStatus(f"有更新可用 · {tag}", f"{REPO_URL}/releases/tag/{tag}")
        # main can advance while the Windows release is still being built.
        number = ".".join(map(str, version))
        return UpdateStatus(f"仓库有新版 · v{number}", f"{REPO_URL}/releases")
    return UpdateStatus("检查更新失败")
