"""Small Win32 window capture and click adapter (Windows only)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import time

from .vision import InputConflict, PanelNotFound
from .planner import SearchCancelled


if not hasattr(ctypes, "WinDLL"):
    raise RuntimeError("desktop control is available only on Windows")


user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

HWND = wintypes.HWND
HDC = wintypes.HDC
HBITMAP = wintypes.HBITMAP
HGDIOBJ = wintypes.HGDIOBJ
SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
PW_RENDERFULLCONTENT = 0x00000002
DIB_RGB_COLORS = 0
BI_RGB = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
SW_RESTORE = 9
ULONG_PTR = ctypes.c_size_t


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    pid: int
    process_path: str
    left: int
    top: int
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.title}  |  PID {self.pid}  |  HWND 0x{self.hwnd:X}"


user32.GetWindowRect.argtypes = [HWND, ctypes.POINTER(RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetClientRect.argtypes = [HWND, ctypes.POINTER(RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [HWND, ctypes.POINTER(POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowThreadProcessId.argtypes = [HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.IsWindowVisible.argtypes = [HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsWindow.argtypes = [HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsIconic.argtypes = [HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = HWND
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.WindowFromPoint.argtypes = [POINT]
user32.WindowFromPoint.restype = HWND
user32.GetAncestor.argtypes = [HWND, wintypes.UINT]
user32.GetAncestor.restype = HWND
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.SetProcessDPIAware.argtypes = []
user32.SetProcessDPIAware.restype = wintypes.BOOL
user32.mouse_event.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ULONG_PTR]
user32.GetDC.argtypes = [HWND]
user32.GetDC.restype = HDC
user32.GetWindowDC.argtypes = [HWND]
user32.GetWindowDC.restype = HDC
user32.ReleaseDC.argtypes = [HWND, HDC]
gdi32.CreateCompatibleDC.argtypes = [HDC]
gdi32.CreateCompatibleDC.restype = HDC
gdi32.DeleteDC.argtypes = [HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.DeleteObject.argtypes = [HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.SelectObject.argtypes = [HDC, HGDIOBJ]
gdi32.SelectObject.restype = HGDIOBJ
gdi32.CreateDIBSection.argtypes = [HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
gdi32.CreateDIBSection.restype = HBITMAP
gdi32.BitBlt.argtypes = [HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
gdi32.BitBlt.restype = wintypes.BOOL
user32.PrintWindow.argtypes = [HWND, HDC, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
user32.SetProcessDPIAware()


def _title_for(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, len(buffer))
    return buffer.value.strip()


def _process_for(hwnd: int) -> tuple[int, str]:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process_path = ""
    process = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if process:
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buffer))
            if kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size)):
                process_path = buffer.value
        finally:
            kernel32.CloseHandle(process)
    return int(pid.value), process_path


def _rect_for(hwnd: int, title: str) -> WindowInfo:
    rect = RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise ctypes.WinError(ctypes.get_last_error())
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise RuntimeError("target window has an empty rectangle")
    pid, process_path = _process_for(hwnd)
    return WindowInfo(int(hwnd), title, pid, process_path, rect.left, rect.top, width, height)


def list_visible_windows(process_filter: str | None = None) -> list[WindowInfo]:
    """Enumerate visible windows with their PID/HWND identity."""

    matches: list[WindowInfo] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    @callback_type
    def callback(hwnd: int, _lparam: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            window_title = _title_for(hwnd)
            if window_title:
                try:
                    info = _rect_for(hwnd, window_title)
                except (OSError, RuntimeError):
                    return True
                if process_filter is None or process_filter.casefold() in info.process_path.casefold() or process_filter.casefold() in window_title.casefold():
                    matches.append(info)
        return True

    if not user32.EnumWindows(callback, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return sorted(matches, key=lambda window: (window.title.casefold(), window.pid, window.hwnd))


def find_game_window(
    title: str | None = None,
    pid: int | None = None,
    hwnd: int | None = None,
) -> WindowInfo:
    """Resolve an exact window handle, optionally validating title and PID."""

    windows = list_visible_windows()
    matches = windows
    if hwnd is not None:
        matches = [window for window in matches if window.hwnd == int(hwnd)]
    if pid is not None:
        matches = [window for window in matches if window.pid == int(pid)]
    if title:
        titles = {title}
        if title == "萨摩亚超白":
            titles.add("萨摩耶超白")
        elif title == "萨摩耶超白":
            titles.add("萨摩亚超白")
        matches = [window for window in matches if window.title in titles]
    if len(matches) != 1:
        candidates = "; ".join(window.label for window in matches)
        raise RuntimeError(
            f"expected one selected window, found {len(matches)}. "
            f"Refresh the window list and select the intended game window. {candidates}"
        )
    return matches[0]


class DesktopWindow:
    """Capture and click the selected game window, using window-relative pixels."""

    def __init__(self, info: WindowInfo) -> None:
        self.info = info
        self.stop_event = None
        self._captured_size = None
        self.locator = None
        self._use_screen = False

    @staticmethod
    def _client_geometry(info: WindowInfo) -> tuple[int, int, int, int]:
        client_rect = RECT()
        origin = POINT(0, 0)
        if not user32.GetClientRect(info.hwnd, ctypes.byref(client_rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not user32.ClientToScreen(info.hwnd, ctypes.byref(origin)):
            raise ctypes.WinError(ctypes.get_last_error())
        offset_x = origin.x - info.left
        offset_y = origin.y - info.top
        width = client_rect.right - client_rect.left
        height = client_rect.bottom - client_rect.top
        if width <= 0 or height <= 0:
            raise RuntimeError("the selected window has an empty client area")
        return offset_x, offset_y, width, height

    def refresh_rect(self) -> WindowInfo:
        if not user32.IsWindow(self.info.hwnd):
            raise RuntimeError("the selected game window has closed")
        current_pid, _ = _process_for(self.info.hwnd)
        if current_pid != self.info.pid:
            raise RuntimeError("the selected HWND now belongs to a different process; refresh the window list")
        self.info = _rect_for(self.info.hwnd, self.info.title)
        return self.info

    def activate(self) -> WindowInfo:
        """Restore and foreground the selected game before capture or input."""

        info = self.refresh_rect()
        if user32.IsIconic(info.hwnd):
            user32.ShowWindow(info.hwnd, SW_RESTORE)
        if user32.GetForegroundWindow() != info.hwnd:
            user32.BringWindowToTop(info.hwnd)
            user32.SetForegroundWindow(info.hwnd)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if user32.GetForegroundWindow() == info.hwnd:
                    break
                time.sleep(0.025)
            else:
                raise InputConflict(
                    "无法激活所选游戏窗口；请先手动点击游戏窗口，再重新读取或开始游玩。"
                )
            # Let Flash receive its activation/focus event and remove its
            # inactive-window shade before taking a state snapshot.
            time.sleep(0.12)
        return self.refresh_rect()

    def capture(self):
        info = self.activate()
        self._captured_size = None
        frame = self._capture_client(info)
        frame.setflags(write=False)
        if self.locator is not None:
            try:
                self.locator.locate(frame)
            except PanelNotFound:
                # PrintWindow may render a browser's toolbar but omit the game.
                # Try the visible window on the next poll, never on ambiguity.
                self._use_screen = not self._use_screen
                raise
        self._captured_size = frame.shape[1], frame.shape[0]
        return frame

    def _capture_client(self, info):
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("install the image dependencies with: python -m pip install -r requirements.txt") from exc

        width, height = info.width, info.height
        window_dc = user32.GetWindowDC(info.hwnd)
        if not window_dc:
            raise ctypes.WinError(ctypes.get_last_error())
        memory_dc = gdi32.CreateCompatibleDC(window_dc)
        bitmap_info = BITMAPINFO()
        bitmap_info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bitmap_info.bmiHeader.biWidth = width
        bitmap_info.bmiHeader.biHeight = -height  # top-down image
        bitmap_info.bmiHeader.biPlanes = 1
        bitmap_info.bmiHeader.biBitCount = 32
        bitmap_info.bmiHeader.biCompression = BI_RGB
        bits = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(window_dc, ctypes.byref(bitmap_info), DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
        if not memory_dc or not bitmap or not bits.value:
            user32.ReleaseDC(info.hwnd, window_dc)
            raise ctypes.WinError(ctypes.get_last_error())
        old_object = gdi32.SelectObject(memory_dc, bitmap)
        try:
            rendered = not self._use_screen and bool(user32.PrintWindow(info.hwnd, memory_dc, PW_RENDERFULLCONTENT))
            raw = ctypes.string_at(bits.value, width * height * 4) if rendered else b""
            if rendered:
                sample = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))[::8, ::8, :3]
                rendered = float(sample.mean()) >= 8.0 and float(sample.std()) >= 3.0
            if not rendered:
                if user32.GetForegroundWindow() != info.hwnd:
                    raise InputConflict("窗口失焦，等待重新截图。")
                screen_dc = user32.GetDC(None)
                try:
                    rendered = bool(gdi32.BitBlt(memory_dc, 0, 0, width, height, screen_dc, info.left, info.top, SRCCOPY | CAPTUREBLT))
                finally:
                    user32.ReleaseDC(None, screen_dc)
                raw = b""
            if not rendered:
                raise RuntimeError("Windows could not capture the game window")
            if not raw:
                raw = ctypes.string_at(bits.value, width * height * 4)
        finally:
            gdi32.SelectObject(memory_dc, old_object)
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(memory_dc)
            user32.ReleaseDC(info.hwnd, window_dc)
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        offset_x, offset_y, client_width, client_height = self._client_geometry(info)
        right, bottom = offset_x + client_width, offset_y + client_height
        if offset_x < 0 or offset_y < 0 or right > width or bottom > height:
            raise RuntimeError("the selected window client area falls outside the captured frame")
        return bgr[offset_y:bottom, offset_x:right].copy()

    def _check_pointer(self, info, point):
        if self.stop_event is not None and self.stop_event.is_set():
            raise SearchCancelled("已停止操作。")
        hit = user32.WindowFromPoint(point)
        if (user32.GetForegroundWindow() != info.hwnd or not hit
                or user32.GetAncestor(hit, 2) != info.hwnd  # GA_ROOT
                or any(user32.GetAsyncKeyState(key) & 0x8000 for key in (1, 2, 4))):
            raise InputConflict("窗口被遮挡、失焦或鼠标正在操作，等待重新核对。")

    def click(self, x: int, y: int) -> None:
        info = self.refresh_rect()
        offset_x, offset_y, client_width, client_height = self._client_geometry(info)
        if self._captured_size != (client_width, client_height):
            raise InputConflict("窗口尺寸变化，等待重新读取画面。")
        if not (0 <= x < client_width and 0 <= y < client_height):
            raise ValueError(f"click ({x}, {y}) is outside the selected window client area")
        old_cursor = POINT()
        target = POINT(info.left + offset_x + x, info.top + offset_y + y)
        self._check_pointer(info, target)
        current = POINT()
        if not user32.GetCursorPos(ctypes.byref(old_cursor)):
            raise ctypes.WinError(ctypes.get_last_error())
        time.sleep(0.04)
        if not user32.GetCursorPos(ctypes.byref(current)) or (current.x, current.y) != (old_cursor.x, old_cursor.y):
            raise InputConflict("鼠标正在移动，等待重新核对。")
        self._check_pointer(info, target)
        if not user32.SetCursorPos(target.x, target.y):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not user32.GetCursorPos(ctypes.byref(current)) or (current.x, current.y) != (target.x, target.y):
                raise InputConflict("鼠标位置变化，未点击。")
            self._check_pointer(info, target)
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            try:
                time.sleep(0.04)
            finally:
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        finally:
            if user32.GetCursorPos(ctypes.byref(current)) and (current.x, current.y) == (target.x, target.y):
                user32.SetCursorPos(old_cursor.x, old_cursor.y)
