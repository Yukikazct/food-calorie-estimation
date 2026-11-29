"""Start the local food app, reusing only an identical running service."""
import argparse
import errno
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foodcal.data import load_config
from foodcal.runtime import file_sha256, identity_differences, instance_identity

INFO_LIMIT = 256 * 1024
# Winsock can take about two seconds to refuse an unused loopback port.
PROBE_TIMEOUT = 3 if os.name == "nt" else 1
DIFFERENCE_NAMES = {
    "missing_identity": "现有服务未提供配置和版本指纹",
    "identity_version": "服务身份协议版本不同",
    "resolved_checkpoint": "分类模型路径不同",
    "requested_device": "请求的推理设备不同",
    "requested_detector_device": "请求的多食物检测设备不同",
    "config_sha256": "项目配置内容不同",
    "implementation_sha256": "服务端代码已变化，旧进程仍持有启动时的实现",
    "checkpoint_sha256": "分类模型权重已变化，旧进程仍持有已加载的权重",
    "auxiliary_assets": "中餐或重量模型文件已变化，需要重新启动服务加载对应版本",
}


class ExistingServiceError(RuntimeError):
    """An occupied local port cannot safely serve this launch request."""


def probe_service(port, *, timeout=PROBE_TIMEOUT):
    """Read only the requested loopback endpoint; never stop another process."""
    if not port:
        return None
    url = f"http://127.0.0.1:{port}/api/info"
    # Loopback lifecycle checks must not be sent through a configured proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            raw = response.read(INFO_LIMIT + 1)
            if len(raw) > INFO_LIMIT:
                raise ExistingServiceError("端口上的服务返回了过大的状态响应")
    except urllib.error.HTTPError as exc:
        raise ExistingServiceError(f"端口已被服务占用，状态接口返回HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError) or getattr(reason, "errno", None) == errno.ECONNREFUSED:
            return None
        raise ExistingServiceError("端口上的服务无法及时响应，不能确认它是否与本次请求一致") from exc
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        raise ExistingServiceError("端口上的服务连接异常，不能确认它是否与本次请求一致") from exc
    try:
        info = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ExistingServiceError("端口已被其他服务占用，未返回有效的菜品应用状态") from exc
    if not isinstance(info, dict) or info.get("app") != "food-calorie":
        raise ExistingServiceError("端口已被其他服务占用")
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--checkpoint", default="models/food10/best.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--detector-device", choices=("cpu", "mps", "auto"), default="cpu",
                        help="多食物检测设备，默认cpu；mps/auto可在支持的Mac上加速后续检测")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if not 0 <= args.port <= 65535:
        parser.error("端口必须在0至65535之间；0表示自动分配空闲端口")
    url = f"http://127.0.0.1:{args.port}/"
    advice = "请关闭该端口上的旧服务后重新启动，或加 --port 0 使用新的空闲端口。未停止任何现有进程。"
    try:
        expected = instance_identity(load_config(ROOT / "configs/default.json"), args.checkpoint, args.device,
                                     checkpoint_sha256=file_sha256(args.checkpoint),
                                     requested_detector_device=args.detector_device)
        running = probe_service(args.port)
        if running is not None:
            differences = identity_differences(expected, running.get("instance"))
            if differences:
                reason = "；".join(DIFFERENCE_NAMES[key] for key in differences)
                raise ExistingServiceError(f"现有菜品服务不能复用：{reason}")
            print("Food app already running with matching configuration and code: " + url, flush=True)
            if args.open_browser:
                webbrowser.open(url)
            return 0
    except ExistingServiceError as exc:
        parser.error(f"{exc}。{advice}")
    except (ValueError, OSError) as exc:
        parser.error(f"无法读取本次启动配置：{exc}")
    from foodcal.web import FoodApp, create_server
    try:
        app = FoodApp(checkpoint=args.checkpoint, device=args.device, detector_device=args.detector_device)
        server = create_server(app, args.port)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            parser.error(f"端口{args.port}已被占用（可能在检查后被其他进程抢先使用）。{advice}")
        parser.error(f"无法启动本机服务：{exc}")
    except (ValueError, RuntimeError) as exc:
        parser.error(f"模型或运行环境未能初始化：{exc}")
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Food calorie app: " + url, flush=True)
    browser_timer = None
    if args.open_browser:
        browser_timer = threading.Timer(.3, webbrowser.open, args=(url,))
        browser_timer.daemon = True
        browser_timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if browser_timer is not None:
            browser_timer.cancel()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
