# 弹弹堂 3 · 解救啵咕助手

[![Windows Release](https://github.com/ruan4261/ddt-rescue-bogu/actions/workflows/release.yml/badge.svg)](https://github.com/ruan4261/ddt-rescue-bogu/actions/workflows/release.yml)
[![GitHub Release](https://img.shields.io/github/v/release/ruan4261/ddt-rescue-bogu?label=Release)](https://github.com/ruan4261/ddt-rescue-bogu/releases/latest)

适用于 Windows x64 的「解救啵咕」桌面助手。通过截图识别 7×7 棋盘和当前目标，模拟不同落点的通关步数。你可以只看下一步建议，也可以让助手自动游玩并保存每局复盘。

**[下载最新版](https://github.com/ruan4261/ddt-rescue-bogu/releases/latest)** · [历史版本](https://github.com/ruan4261/ddt-rescue-bogu/releases) · [技术文档](README_AI.md) · [反馈问题](https://github.com/ruan4261/ddt-rescue-bogu/issues)

## 快速上手

1. 在 [Releases](https://github.com/ruan4261/ddt-rescue-bogu/releases/latest) 的 **Assets** 中下载 `.exe` 文件，双击运行。免安装，无需 Python。
2. 在登录器或浏览器中打开「解救啵咕」，让棋盘和右侧操作区完整可见。网页版建议使用 100% 缩放。
3. 在控制台选择游戏窗口，点击 **预览下一步**，核对目标和建议落点。预览不会点击棋盘、领取次数或扣费。
4. 如需自动操作，设置目标通关局数、十倍解救和求解策略，点击 **自动游玩**。需要接管时先点 **停止**。

> [!WARNING]
> **自动游玩可能消耗绑定点券。** 接手已通关的棋盘或连续开局时，如果没有免费重置机会，每次重置可能自动花费 **3,000 绑定点券**。即使只设置 1 局也可能触发重置。开启十倍解救还会额外花费 **27,000 绑定点券**，每步消耗 10 次解救机会。只想查看建议时，请使用预览。

## 如何选择策略

| 策略 | 选择依据 | 适合场景 |
| --- | --- | --- |
| **偏激进**（默认） | 更看重较少步数通关的机会 | 希望尽早连成一线，尤其是十倍解救时 |
| **偏保守** | 更看重平均通关步数，尽量减少耗时较长的对局 | 希望控制多局平均消耗 |

两种策略都结合三步前瞻和随机模拟。模拟假设每类提示出现的概率与该类未解救目标的数量成正比。实际提示由游戏决定，单局结果可能与估计不同。

## 复盘与更新

- **离线复盘** 默认每局保存一个 HTML 文件。点击控制台的「打开」进入保存目录，用浏览器打开文件即可逐步回放，查看候选落点和模拟结果。也可以在开局前选择「不保存」。
- **版本更新** 启动时自动检查 GitHub 上的正式版本。底栏显示当前版本、检查结果和仓库链接。点击「有更新可用」可前往下载新版。网络异常不会影响求解。

## 常见问题

### 支持哪些窗口？可以最小化吗？

助手根据游戏内的文字和图案定位，登录器边栏和浏览器工具栏的大小可以不同。请保持游戏内容原始大小，每个窗口只显示一个活动面板。自动游玩需要前台操作，最小化的窗口会被恢复。

### 可以从中途接手吗？

可以。进入已开始的对局时，请将「十倍解救」设置为与当前游戏倍率一致。目标局数按实际棋盘数填写，例如十倍模式填 5 局会玩 5 盘，进度按 50 局显示。

### 为什么会暂停或停止？

画面被遮挡、棋盘发生变化或鼠标操作冲突时，助手会重新读取画面。持续无法确认或解救次数归零时会停止。若出现二级密码弹窗，请先在游戏中手动解锁，再启动脚本。

仍有问题时，请在 [Issues](https://github.com/ruan4261/ddt-rescue-bogu/issues) 附上软件版本、登录器或浏览器名称、异常日志和打码截图。请遮住账号、角色名等个人信息。

## 从源码运行

在 Windows x64 上安装 Python 3.13 后，在项目根目录运行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rescue_bogu.gui
```

更多内容见[技术说明与维护指南](README_AI.md)，包括[求解方式](README_AI.md#求解方式)、[复盘数据格式](README_AI.md#给分析程序的说明)、[测试](README_AI.md#单元测试)和[自动发布](README_AI.md#自动发布)。
