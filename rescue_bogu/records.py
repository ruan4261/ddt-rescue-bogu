"""One self-contained, atomically updated replay per controlled round."""
from __future__ import annotations

import base64
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

from . import __version__
from .line_planner import FAST_SEARCH_SECONDS
from .model import TargetType, WINNING_LINES, WINNING_LINE_MASKS, legal_moves, move_effect, has_won
from .planner import ALGORITHMS, EARLY_DISCOUNT, FIFTH_STEP_SECONDS, STRATEGIES, SearchCancelled, early_score
from .vision import ASSET_DIR


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def layout_hash(board):
    return hashlib.sha256(bytes(board.cells)).hexdigest()


def directories():
    root = (Path(sys.executable).parent if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[1])
    return root / "records", Path.home() / "Documents" / "解救啵咕" / "records"


def preferences_path():
    base = os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    return Path(base) / "解救啵咕" / "replay.json"


@dataclass(frozen=True)
class ReplaySettings:
    enabled: bool = True
    folder: Path | None = None

    @property
    def location(self):
        return self.folder or directories()[0]

    @classmethod
    def load(cls):
        try:
            data = json.loads(preferences_path().read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("enabled"), bool):
                return cls()
            folder = Path(data["folder"]) if data.get("folder") else None
            return cls(data["enabled"], folder if folder and folder.is_absolute() else None)
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self):
        path = preferences_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        content = dict(enabled=self.enabled, folder=str(self.folder) if self.folder else None)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(content, f, ensure_ascii=False)
        try:
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def reserve(folder, digest):
    folder.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects parallel runs started in the same second.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for n in range(10000):
        suffix = f"_{n+1:02d}" if n else ""
        path = folder / f"{stamp}_{digest[:8]}{suffix}.html"
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise OSError("无法分配复盘文件名")


def _replace_record(tmp, destination):
    # A browser or file indexer can briefly hold the destination open on Windows.
    for delay in (0.04, 0.10, 0.20):
        try:
            os.replace(tmp, destination)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(tmp, destination)


def encode(content):
    return base64.b64encode(content).decode("ascii")


@lru_cache(maxsize=1)
def template():
    text = (ASSET_DIR / "replay" / "viewer.html").read_text(encoding="utf-8")
    sprites = [[encode(path.read_bytes()) for path in group] for group in (
        [ASSET_DIR / f"{t.asset_key}.png" for t in TargetType],
        [ASSET_DIR / "replay" / f"{int(t)}.png" for t in TargetType],
    )]
    return text.replace("@@SPRITES@@", json.dumps(sprites))


def cells(mask):
    return [i for i in range(49) if mask & (1 << i)]


def lines(mask):
    return [i for i, line in enumerate(WINNING_LINE_MASKS) if mask & line == line]


def snapshot(vision, frame, state, hint):
    """Keep puzzle crops only, excluding the title bar and account information."""
    import cv2
    cfg = vision.config
    h, w = frame.shape[:2]

    def crop(box):
        x, y, right, bottom = box
        sx, sy = w / cfg.reference_width, h / cfg.reference_height
        region = frame[round(y*sy):round(bottom*sy), round(x*sx):round(right*sx)]
        return encode(cv2.imencode(".jpg", region, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])

    x, y = cfg.first_cell_center_x, cfg.first_cell_center_y
    read = vision.last_board_read
    return dict(board=state.board.cells, rescued=cells(state.rescued_mask),
                board_jpg=crop((x-30, y-30, x+6*cfg.cell_pitch_x+30, y+6*cfg.cell_pitch_y+30)),
                hint_jpg=crop(cfg.hint_box), hint=asdict(hint) if hint else None,
                confidence=read.target_confidences, ice=read.ice_edge_densities, size=[w, h])


def analyze(state, clue, plan, planner):
    """Explain the actual search. Never run a second simulation for the log."""
    config = getattr(getattr(planner, "rollout_planner", None), "config", None)
    means, routes, costs = map(dict, (plan.candidate_estimates, plan.route_scores, plan.costs))
    early = dict(plan.early_scores)
    discount = config.discount if config else EARLY_DISCOUNT
    short_wins = dict(plan.short_wins)
    screening_means = dict(plan.screening_means)
    aggressive = config and config.strategy == "aggressive"
    leader = None
    if plan.finalists:
        leader = max(plan.finalists, key=early.get) if aggressive else min(plan.finalists, key=means.get)
    objective = "早胜分最高" if aggressive else "平均步数最低"
    policy = getattr(getattr(planner, "line_planner", None), "policy", None)
    frozen = ((1 << 49) - 1) ^ state.rescued_mask
    blocked = policy.finishing_cells(frozen) if policy else 0
    rows = []
    for m in legal_moves(state, clue):
        effect = move_effect(state.board, m.index, clue) & frozen
        after = state.rescued_mask | effect
        advanced = [i for i, line in enumerate(WINNING_LINE_MASKS) if line & effect]
        live = [i for i in advanced if not WINNING_LINE_MASKS[i] & blocked]
        samples = costs.get(m, ())
        n = len(samples)
        paired = None
        if n and leader and (not plan.deepened or m in plan.finalists):
            diff = [(early_score(b, discount) - early_score(a, discount) if aggressive else a - b)
                    for a, b in zip(samples, costs[leader])]
            paired = dict(n=len(diff), gap=statistics.fmean(diff),
                          error=statistics.stdev(diff)/len(diff)**.5 if len(diff)>1 else None)
        if m == plan.move:
            status = "选中"
        elif m in plan.dominated:
            status = "有效路线被覆盖"
        elif has_won(after):
            status = "同样可通关"
        elif m in plan.close:
            status = "误差内备选"
        elif m in plan.finalists:
            status = "进入终选"
        elif samples:
            status = "首轮筛除"
        elif m in means:
            status = "连线估值"
        else:
            status = "未单独估值"
        rows.append(dict(cell=m.index, target=state.board.cells[m.index], status=status,
                         effect=cells(effect), advanced=advanced, live=live, wins=lines(after),
                         gaps=[(mask & ~after).bit_count() for mask in WINNING_LINE_MASKS],
                         early=early.get(m), estimate=means.get(m), route=routes.get(m), count=n, paired=paired,
                         short_win=short_wins.get(m),
                         first_mean=screening_means.get(m),
                         distribution=dict(Counter(samples)), samples=samples,
                         stddev=statistics.stdev(samples) if n>1 else None,
                         finalist=m in plan.finalists, close=m in plan.close))
    rows.sort(key=lambda row: -row["early"] if aggressive and row["count"] else
              row["estimate"] if row["estimate"] is not None else float("inf"))
    chosen = next(r for r in rows if r["cell"] == plan.move.index)
    if chosen["wins"]:
        reason = "本步即可完成七连线，直接选择首个必胜落点。"
    elif not config:
        reason = "按精确求解结果选择剩余期望次数最少的落点。"
    elif not costs:
        reason = "时间预算内未完成首批模拟，采用连线估值。"
    elif len(plan.close) > 1:
        reason = f"{len(plan.close)} 个落点与终选中{objective}的落点相差不超过一个配对标准误。优先多去冰，再按连线估值排序。"
    else:
        reason = f"该落点在终选中{objective}，其他落点差距均超过一个配对标准误。"
    return dict(chosen=plan.move.index, reason=reason, estimate=plan.expected_moves,
                strategy=STRATEGIES[config.strategy] if config else "全局精确",
                algorithm=ALGORITHMS[config.algorithm] if config else "全局精确",
                deepened=plan.deepened, depth_limited=plan.depth_limited,
                depth=plan.depth, depth_summary=plan.depth_summary,
                early_discount=discount, prompt_model="frozen_counts",
                leader=leader.index if leader else None, candidates=rows,
                blocked=cells(blocked), time_limited=plan.time_limited,
                config=asdict(config) if config else None, planner=type(planner).__name__,
                budget_s=(FAST_SEARCH_SECONDS + FIFTH_STEP_SECONDS if plan.depth == 5 or
                          (plan.deepened and plan.depth_limited) else FAST_SEARCH_SECONDS) if config else None)


class Recorder:
    def __init__(self, log, on_progress=None, settings=None):
        self.log = log
        self.on_progress = on_progress
        self.settings = settings or ReplaySettings()
        self.data = self.path = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if self.data is not None:
            result = "手动停止" if isinstance(error, SearchCancelled) else "异常停止" if error else "已停止"
            self.finish(result, str(error or ""))

    def event(self, message):
        if self.data is not None:
            self.data["events"].append([now(), message])
        self.log(message)

    def start(self, state, vision, frame, hint, labels, number, rounds, multiplier, ten):
        if not self.settings.enabled:
            return
        digest = layout_hash(state.board)
        self.path = None
        self.data = dict(schema=1, version=__version__, started=now(), result="记录中",
                         cell_index="0..48 row-major", line_index="0..6 rows, 7..13 columns, 14 main, 15 anti",
                         layout_hash=digest, board=state.board.cells, lines=WINNING_LINES,
                         labels=[(labels or {}).get(int(t), t.label) for t in TargetType],
                         types=[t.name for t in TargetType], round=number, rounds=rounds,
                         ten_requested=ten, multiplier=multiplier, midgame=bool(state.rescued_mask),
                         initial=snapshot(vision, frame, state, hint), steps=[], events=[])
        self.save()

    def decision(self, state, hint, plan, planner, elapsed, frame, vision):
        if self.data is None:
            return
        step = analyze(state, hint.clue, plan, planner)
        step.update(at=now(), status="待复核", number=state.moves+1, ms=round(elapsed*1000, 2),
                    before=snapshot(vision, frame, state, hint))
        self.data["strategy"] = step["strategy"]
        self.data["steps"].append(step)
        self.save()

    def mark(self, status, persist=False, **fields):
        if self.data is not None:
            self.data["steps"][-1].update(status=status, **fields)
            if persist:
                self.save()

    def finish(self, result, detail="", **fields):
        if self.data is not None:
            done = [s for s in self.data["steps"] if "after" in s]
            self.data["summary"] = dict(successes=len(done), newly_rescued=sum(len(s["changed"]) for s in done),
                                        wins=done[-1]["wins"] if done else [],
                                        solve_ms=sum(s["ms"] for s in self.data["steps"]),
                                        simulations=sum(c["count"] for s in self.data["steps"] for c in s["candidates"]))
            self.data.update(result=result, detail=detail, ended=now(), **fields)
            self.save()
            self.data = None

    def save(self):
        self.data["updated"] = now()
        raw = json.dumps(self.data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        html = template().replace("@@JSON@@", raw.replace("<", r"\u003c"))
        # Select a directory only on the first successful write. All later
        # snapshots must replace exactly that file, even after a sharing error.
        new = self.path is None
        if new:
            folders = (self.settings.folder,) if self.settings.folder else dict.fromkeys(directories())
        else:
            folders = (self.path.parent,)
        for folder in folders:
            tmp = destination = None
            try:
                destination = reserve(folder, self.data["layout_hash"]) if new else self.path
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=folder, delete=False) as out:
                    tmp = Path(out.name)
                    out.write(html)
                _replace_record(tmp, destination)
            except OSError as exc:
                reason = str(exc)
                for path in (tmp, destination if new else None):
                    if path:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass
                continue
            self.path = destination
            if new:
                self.log(f"复盘文件已保存到 {destination}")
                if self.on_progress:
                    self.on_progress({"record_dir": folder})
            return
        if self.path:
            self.log(f"复盘更新失败，已保留上次记录，未切换目录。{self.path}（{reason}）")
        else:
            self.log(f"复盘保存失败，游戏将继续。{reason}")
