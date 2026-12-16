"""Read public version tags without sending local game or account data."""

from dataclasses import dataclass
from http.client import HTTPException
import json
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import __version__

REPOSITORY = "ruan4261/ddt-rescue-bogu"
REPO_URL = f"https://github.com/{REPOSITORY}"
TAGS_URL = f"https://api.github.com/repos/{REPOSITORY}/tags?per_page=100"


@dataclass(frozen=True)
class UpdateStatus:
    message: str
    release_url: str | None = None


def _latest_tag():
    latest = None
    page = 1
    while True:
        request = Request(f"{TAGS_URL}&page={page}", headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"ddt-rescue-bogu/{__version__}",
        })
        with urlopen(request, timeout=6) as response:
            tags = json.load(response)
            more = 'rel="next"' in response.headers.get("Link", "")
        if not isinstance(tags, list):
            raise ValueError("Invalid tag response")
        for item in tags:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ValueError("Invalid tag")
            name = item["name"]
            match = re.fullmatch(r"v?([0-9]+\.[0-9]+\.[0-9]+)", name)
            if match:
                version = tuple(map(int, match[1].split(".")))
                if latest is None or version > latest[0]:
                    latest = version, name
        if not more:
            return latest
        page += 1


def check_update(current=__version__) -> UpdateStatus:
    try:
        latest = _latest_tag()
    except HTTPError as error:
        if error.code in (403, 429):
            return UpdateStatus("GitHub 限制访问，请稍后重试")
        return UpdateStatus(f"检查更新失败 · HTTP {error.code}")
    except (URLError, OSError, HTTPException) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return UpdateStatus("检查更新超时，请稍后重试")
        return UpdateStatus("无法连接 GitHub，请检查网络")
    except ValueError:
        return UpdateStatus("检查更新失败 · 返回数据异常")
    if latest is None:
        return UpdateStatus("GitHub 暂无正式版本")
    version, tag = latest
    installed = tuple(map(int, current.split(".")))
    if installed == version:
        return UpdateStatus("已为最新版本")
    if installed > version:
        return UpdateStatus("当前版本高于已发布版本")
    return UpdateStatus(f"有更新可用 · {tag}", f"{REPO_URL}/releases/tag/{tag}")
