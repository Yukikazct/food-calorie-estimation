"""Launcher lifecycle checks on temporary loopback ports, never the user's app."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.request

from foodcal.data import load_config
from foodcal.runtime import file_sha256, identity_differences, implementation_hash, instance_identity
from scripts import start_food_app as launcher


@contextmanager
def local_info_server(value=None, *, raw=None, status=200, release=None):
    body = json.dumps(value).encode() if raw is None else raw

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if release is not None:
                release.wait(timeout=2)
            try:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                if release is None:
                    raise

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        if release is not None:
            release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class RuntimeIdentityTests(unittest.TestCase):
    def test_source_snapshot_ignores_live_static_but_detects_backend_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "web.py").write_text("VERSION = 1\n")
            (root / "static").mkdir()
            (root / "static/app.js").write_text("const version = 1;\n")
            initial = implementation_hash(root)
            (root / "static/app.js").write_text("const version = 2;\n")
            self.assertEqual(initial, implementation_hash(root))
            (root / "web.py").write_text("VERSION = 2\n")
            self.assertNotEqual(initial, implementation_hash(root))
            second = implementation_hash(root)
            (root / "annotations.py").write_text("ENABLED = True\n")
            self.assertNotEqual(second, implementation_hash(root))

    def test_configuration_is_canonical_and_device_request_is_not_ignored(self):
        first = instance_identity({"a": 1, "b": 2}, "missing.pt", "auto", implementation_sha256="source")
        second = instance_identity({"b": 2, "a": 1}, "missing.pt", "auto", implementation_sha256="source", effective_device="mps")
        self.assertEqual(identity_differences(first, second), [])
        second["requested_device"] = "cpu"
        self.assertEqual(identity_differences(first, second), ["requested_device"])
        self.assertEqual(identity_differences(first, None), ["missing_identity"])
        self.assertEqual(identity_differences(first, {}), ["missing_identity"])
        self.assertEqual(identity_differences(first, {**first, "identity_version": True}), ["identity_version"])

    def test_detector_request_is_checked_but_effective_device_is_status_only(self):
        first = instance_identity({}, "missing.pt", "cpu", implementation_sha256="source",
                                  requested_detector_device="auto")
        second = instance_identity({}, "missing.pt", "cpu", implementation_sha256="source",
                                   requested_detector_device="auto", effective_detector_device="mps")
        self.assertEqual(first["identity_version"], 3)
        self.assertIsNone(first["effective_detector_device"])
        self.assertEqual(second["effective_detector_device"], "mps")
        self.assertEqual(identity_differences(first, second), [])
        for requested in ("cpu", "mps"):
            with self.subTest(requested=requested):
                self.assertEqual(identity_differences(first, {**second, "requested_detector_device": requested}),
                                 ["requested_detector_device"])
        legacy = {**second, "identity_version": 1}
        self.assertEqual(identity_differences(first, legacy), ["identity_version"])
        del legacy["requested_detector_device"]
        self.assertEqual(identity_differences(first, legacy), ["missing_identity"])

    def test_new_auxiliary_weights_require_the_matching_service(self):
        before = instance_identity({}, "missing.pt", "cpu", implementation_sha256="source",
                                   auxiliary_assets={"chinese_weights": "a", "mass_weights": None})
        after = instance_identity({}, "missing.pt", "cpu", implementation_sha256="source",
                                  auxiliary_assets={"chinese_weights": "a", "mass_weights": "new-trained-weight"})
        self.assertEqual(identity_differences(before, after), ["auxiliary_assets"])
        legacy = dict(after); del legacy["auxiliary_assets"]
        self.assertEqual(identity_differences(after, legacy), ["missing_identity"])


class FoodStartupTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "missing-classifier.pt"
        self.config = load_config(launcher.ROOT / "configs/default.json")

    def identity(self, device="cpu", detector_device="cpu"):
        return instance_identity(self.config, self.checkpoint, device, checkpoint_sha256=file_sha256(self.checkpoint),
                                 requested_detector_device=detector_device)

    def invoke(self, port, *, device="cpu", detector_device=None, open_browser=False):
        args = ["--port", str(port), "--checkpoint", str(self.checkpoint), "--device", device]
        if detector_device is not None:
            args += ["--detector-device", detector_device]
        return launcher.main(args + (["--open-browser"] if open_browser else []))

    def assert_conflict(self, port, phrase, *, detector_device=None):
        errors = io.StringIO()
        with redirect_stderr(errors), patch("foodcal.web.FoodApp") as constructor, patch.object(launcher.webbrowser, "open") as browser:
            with self.assertRaises(SystemExit) as caught:
                self.invoke(port, detector_device=detector_device, open_browser=True)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(phrase, errors.getvalue())
        self.assertIn("--port 0", errors.getvalue())
        constructor.assert_not_called()
        browser.assert_not_called()

    def test_matching_service_reused_without_loading_or_restarting(self):
        with local_info_server({"app": "food-calorie", "instance": self.identity()}) as port:
            with redirect_stdout(io.StringIO()) as output, patch("foodcal.web.FoodApp") as constructor, patch.object(launcher.webbrowser, "open") as browser:
                self.assertEqual(self.invoke(port, open_browser=True), 0)
            self.assertIn("matching configuration and code", output.getvalue())
            constructor.assert_not_called()
            browser.assert_called_once_with(f"http://127.0.0.1:{port}/")
            self.assertEqual(launcher.probe_service(port)["app"], "food-calorie")

    def test_checkpoint_device_config_and_code_conflicts_do_not_stop_server(self):
        replacements = {"resolved_checkpoint": "/another/model.pt", "requested_device": "auto",
                        "requested_detector_device": "mps",
                        "config_sha256": "different-config", "implementation_sha256": "old-code",
                        "identity_version": 0}
        for field, value in replacements.items():
            with self.subTest(field=field):
                identity = {**self.identity(), field: value}
                with local_info_server({"app": "food-calorie", "instance": identity}) as port:
                    self.assert_conflict(port, launcher.DIFFERENCE_NAMES[field])
                    self.assertEqual(launcher.probe_service(port)["instance"][field], value)

    def test_detector_device_requests_reuse_only_identical_service(self):
        for requested in ("cpu", "mps", "auto"):
            with self.subTest(requested=requested), \
                    local_info_server({"app": "food-calorie", "instance": self.identity(detector_device=requested)}) as port:
                with redirect_stdout(io.StringIO()), patch("foodcal.web.FoodApp") as constructor:
                    self.assertEqual(self.invoke(port, detector_device=requested), 0)
                    constructor.assert_not_called()
                different = "mps" if requested == "cpu" else "cpu"
                self.assert_conflict(port, "请求的多食物检测设备不同", detector_device=different)
                self.assertEqual(launcher.probe_service(port)["instance"]["requested_detector_device"], requested)

    def test_detector_device_argument_is_forwarded_and_defaults_to_cpu(self):
        for requested in (None, "cpu", "mps", "auto"):
            with self.subTest(requested=requested), patch("foodcal.web.FoodApp") as constructor, \
                    patch("foodcal.web.create_server") as create_server, redirect_stdout(io.StringIO()):
                self.assertEqual(self.invoke(0, detector_device=requested), 0)
                constructor.assert_called_once_with(checkpoint=str(self.checkpoint), device="cpu",
                                                    detector_device=requested or "cpu")
                create_server.return_value.server_close.assert_called_once_with()

    def test_replaced_checkpoint_is_not_mistaken_for_already_loaded_weights(self):
        self.checkpoint.write_bytes(b"old protocol fixture, not a trained model")
        running = self.identity()
        self.checkpoint.write_bytes(b"new protocol fixture, not a trained model")
        with local_info_server({"app": "food-calorie", "instance": running}) as port:
            self.assert_conflict(port, "分类模型权重已变化")

    def test_legacy_food_service_is_not_reused_without_identity(self):
        with local_info_server({"app": "food-calorie", "model_ready": True}) as port:
            self.assert_conflict(port, "未提供配置和版本指纹")

    def test_other_http_service_and_invalid_status_response_are_conflicts(self):
        for arguments, phrase in (({"value": {"app": "another-service"}}, "其他服务"),
                                  ({"raw": b"<html>other app</html>"}, "其他服务"),
                                  ({"value": {}, "status": 404}, "HTTP 404"),
                                  ({"raw": b"x" * (launcher.INFO_LIMIT + 1)}, "过大的状态响应")):
            with self.subTest(arguments=list(arguments)), local_info_server(**arguments) as port:
                self.assert_conflict(port, phrase)

    def test_live_but_unresponsive_service_is_not_treated_as_missing(self):
        release = threading.Event()
        with local_info_server({"app": "food-calorie"}, release=release) as port:
            with self.assertRaises(launcher.ExistingServiceError):
                launcher.probe_service(port, timeout=.03)

    def test_non_http_listener_returns_clear_conflict_instead_of_traceback(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(2)

            def reply():
                connection, _ = listener.accept()
                with connection:
                    connection.recv(4096)
                    connection.sendall(b"Not an HTTP application\r\n")

            thread = threading.Thread(target=reply, daemon=True)
            thread.start()
            with self.assertRaisesRegex(launcher.ExistingServiceError, "连接异常"):
                launcher.probe_service(listener.getsockname()[1])
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())

    def test_absent_port_and_port_zero_allow_normal_start(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            unused = sock.getsockname()[1]
        self.assertIsNone(launcher.probe_service(unused))
        self.assertIsNone(launcher.probe_service(0))

        from foodcal import web
        real_create_server = web.create_server
        started, created, errors, results = threading.Event(), [], [], []

        def capture_server(app, port):
            server = real_create_server(app, port)
            created.append(server)
            started.set()
            return server

        def launch():
            try:
                results.append(self.invoke(0))
            except BaseException as exc:
                errors.append(exc)
                started.set()

        with patch("foodcal.web.create_server", side_effect=capture_server), redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=launch, daemon=True)
            thread.start()
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertEqual(errors, [])
                server = created[0]
                with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/info", timeout=2) as response:
                    info = json.load(response)
                self.assertEqual(info["app"], "food-calorie")
                self.assertFalse(info["model_ready"])
                self.assertEqual(info["instance"]["requested_device"], "cpu")
                self.assertEqual(info["instance"]["requested_detector_device"], "cpu")
                self.assertEqual(info["instance"]["resolved_checkpoint"], str(self.checkpoint.resolve()))
            finally:
                if created:
                    created[0].shutdown()
                thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, [0])

    def test_bind_race_is_reported_without_stopping_any_existing_process(self):
        import errno
        errors = io.StringIO()
        with patch.object(launcher, "probe_service", return_value=None), patch("foodcal.web.FoodApp"), \
                patch("foodcal.web.create_server", side_effect=OSError(errno.EADDRINUSE, "busy")), redirect_stderr(errors):
            with self.assertRaises(SystemExit) as caught:
                self.invoke(12345)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("抢先使用", errors.getvalue())
        self.assertIn("--port 0", errors.getvalue())
