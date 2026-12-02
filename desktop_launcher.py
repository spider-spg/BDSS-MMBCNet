import asyncio
import base64
import ctypes
import html
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import webview

from local_auth import default_user_store_path


API_HOST = "127.0.0.1"
API_PORT = 47361
API_URL = f"http://{API_HOST}:{API_PORT}"
SERVICE_MUTEX = "Local\\MMBCNetInferenceService-v1"
SERVICE_IDLE_SECONDS = 15 * 60


def _log_uncaught_exception(exception_type, exception, error_traceback):
    log_path = default_user_store_path().parent / "app.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=str(log_path),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )
        logging.critical(
            "Unhandled MMBCNet startup error.",
            exc_info=(exception_type, exception, error_traceback),
        )
    except OSError:
        traceback.print_exception(exception_type, exception, error_traceback)


sys.excepthook = _log_uncaught_exception


def _configure_logging() -> Path:
    log_path = default_user_store_path().parent / "app.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return log_path


def _resource_path(name: str) -> Path:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return root / name


def _open_service_mutex():
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    kernel32.ReleaseMutex.argtypes = [ctypes.c_void_p]
    kernel32.ReleaseMutex.restype = ctypes.c_bool
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, True, SERVICE_MUTEX)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    return (kernel32, handle)


def _service_is_running() -> bool:
    if os.name != "nt":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenMutexW.argtypes = [
        ctypes.c_ulong,
        ctypes.c_bool,
        ctypes.c_wchar_p,
    ]
    kernel32.OpenMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    handle = kernel32.OpenMutexW(0x00100000, False, SERVICE_MUTEX)
    if not handle:
        return False
    kernel32.CloseHandle(handle)
    return True


def run_inference_service() -> None:
    _configure_logging()
    mutex = _open_service_mutex()
    if mutex is False:
        logging.info("Another MMBCNet inference service is already running.")
        return

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((API_HOST, API_PORT))
        listener.listen(2048)
        listener.setblocking(False)

        import main
        import uvicorn

        server = uvicorn.Server(
            uvicorn.Config(
                main.app,
                host=API_HOST,
                port=API_PORT,
                log_level="info",
            )
        )

        async def serve_until_idle() -> None:
            server_task = asyncio.create_task(server.serve(sockets=[listener]))
            while not server.started and not server_task.done():
                await asyncio.sleep(1)
            if server_task.done():
                await server_task
                return

            main.LAST_REQUEST_AT = time.monotonic()
            logging.info("MMBCNet inference service is ready.")
            while not server_task.done():
                await asyncio.sleep(10)
                if time.monotonic() - main.LAST_REQUEST_AT >= SERVICE_IDLE_SECONDS:
                    logging.info("Stopping the idle MMBCNet inference service.")
                    server.should_exit = True
                    break
            await server_task

        asyncio.run(serve_until_idle())
    except Exception:
        logging.exception("The MMBCNet inference service failed.")
        raise
    finally:
        listener.close()
        if mutex:
            kernel32, handle = mutex
            kernel32.ReleaseMutex(handle)
            kernel32.CloseHandle(handle)


def _start_service() -> None:
    if _service_is_running():
        return

    if getattr(sys, "frozen", False):
        command = [sys.executable, "--service"]
        working_directory = str(Path(sys.executable).resolve().parent)
    else:
        command = [sys.executable, str(Path(__file__).resolve()), "--service"]
        working_directory = str(Path(__file__).resolve().parent)

    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    subprocess.Popen(
        command,
        cwd=working_directory,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
    )


def _wait_for_service(window: webview.Window, closing: threading.Event) -> None:
    started_at = time.monotonic()
    service_started = _service_is_running()
    service_start_attempts = 0
    last_start_attempt = 0.0
    while not closing.is_set():
        try:
            with urlopen(f"{API_URL}/health", timeout=1) as response:
                status = json.load(response)
            if status.get("mammo_model") and status.get("sono_model"):
                window.load_url(f"{API_URL}/")
                return
        except (URLError, TimeoutError, OSError, json.JSONDecodeError):
            pass

        now = time.monotonic()
        if (
            not _service_is_running()
            and service_start_attempts < 2
            and now - last_start_attempt >= 15
        ):
            try:
                _start_service()
                service_start_attempts += 1
                service_started = True
                last_start_attempt = now
            except Exception:
                logging.exception("Unable to start the local inference service.")

        if service_started and not _service_is_running() and now - last_start_attempt > 15:
            window.load_html(
                "<html><body style='font-family:Segoe UI,sans-serif;background:#f7f9fd;"
                "color:#1a1b23;padding:48px'><h2 style='color:#123f75'>"
                "MMBCNet could not start</h2><p>The local analysis service stopped "
                "during startup.</p><p>See %LOCALAPPDATA%\\MMBCNet\\app.log for details.</p>"
                "</body></html>"
            )
            return

        if time.monotonic() - started_at > 20 * 60:
            window.load_html(
                "<html><body style='font-family:Segoe UI,sans-serif;background:#f7f9fd;"
                "color:#1a1b23;padding:48px'><h2 style='color:#123f75'>"
                "MMBCNet is taking longer than expected</h2><p>The models are still "
                "initializing. Keep this window open or restart the app.</p>"
                "</body></html>"
            )
            return
        time.sleep(1)


def run_desktop_app() -> None:
    _configure_logging()
    logo = base64.b64encode(
        _resource_path("assets/bidss-logo.png").read_bytes()
    ).decode("ascii")
    splash = _resource_path("desktop_splash.html").read_text(encoding="utf-8")
    splash = splash.replace("{{BIDSS_LOGO_BASE64}}", logo)

    window = webview.create_window(
        "MMBCNet",
        html=splash,
        width=1100,
        height=760,
        min_size=(820, 620),
        background_color="#f7f9fd",
    )
    closing = threading.Event()
    window.events.closed += lambda: closing.set()
    threading.Thread(
        target=_wait_for_service,
        args=(window, closing),
        name="mmbcnet-service-startup",
        daemon=True,
    ).start()

    try:
        webview.start(gui="qt")
    except Exception:
        logging.exception("The desktop application window failed to start.")
        if os.name == "nt":
            ctypes.windll.user32.MessageBoxW(
                None,
                "MMBCNet could not open its desktop window. See the local application log for details.",
                "MMBCNet startup error",
                0x10,
            )
        raise


if __name__ == "__main__":
    if "--service" in sys.argv[1:]:
        run_inference_service()
    else:
        run_desktop_app()
