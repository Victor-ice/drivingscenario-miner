"""An in-process TCP forwarder that a test can pause: a real network fault without toxiproxy.

While paused, the listening socket is closed, so new connections are refused by the OS
(ECONNREFUSED, exactly what a downed proxy gives), and every open connection is dropped.
resume() listens again on the same port. It implements the pipeline's Outage protocol:
disable() = pause(), enable() = resume().
"""

import socket
import threading


class TcpForwarder:
    def __init__(self, target_host: str, target_port: int):
        self.target = (target_host, target_port)
        self.port = 0
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._lock = threading.Lock()  # guards _listener and _open
        self._toggle = threading.RLock()  # serialises start/pause/resume
        self._open: set[socket.socket] = set()
        self.paused = False

    # --- lifecycle --------------------------------------------------------------------------

    def start(self) -> int:
        """Listen on 127.0.0.1 (a free port the first time, the same port after a pause)."""
        with self._toggle:
            return self._start()

    def _start(self) -> int:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", self.port))
        listener.listen(64)
        self.port = listener.getsockname()[1]
        self._listener = listener
        self._accept_thread = threading.Thread(
            target=self._accept_loop, args=(listener,), daemon=True
        )
        self._accept_thread.start()
        self.paused = False
        return self.port

    def pause(self) -> None:
        """Refuse new connections and drop the open ones."""
        with self._toggle:
            self._pause()

    def _pause(self) -> None:
        with self._lock:
            listener, self._listener = self._listener, None
            open_socks, self._open = self._open, set()
        if listener is not None:
            listener.close()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2)
            self._accept_thread = None
        for sock in open_socks:
            _close(sock)
        self.paused = True

    def resume(self) -> None:
        """Accept connections again on the same port (no-op when already listening)."""
        with self._toggle:
            if self._listener is None:
                self._start()

    def stop(self) -> None:
        self.pause()

    # Outage protocol
    def disable(self) -> None:
        self.pause()

    def enable(self) -> None:
        self.resume()

    # --- forwarding -------------------------------------------------------------------------

    def _accept_loop(self, listener: socket.socket) -> None:
        listener.settimeout(0.05)  # so a closed listener is noticed promptly
        while True:
            try:
                client, _ = listener.accept()
            except TimeoutError:
                if listener.fileno() == -1:
                    return
                continue
            except OSError:  # listener closed by pause()
                return
            try:
                upstream = socket.create_connection(self.target, timeout=5)
            except OSError:
                _close(client)
                continue
            upstream.settimeout(None)
            client.settimeout(None)
            with self._lock:
                if self._listener is not listener:  # paused meanwhile
                    _close(client)
                    _close(upstream)
                    return
                self._open.update((client, upstream))
            for src, dst in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pump, args=(src, dst), daemon=True).start()

    def _pump(self, src: socket.socket, dst: socket.socket) -> None:
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            _close(src)
            _close(dst)
            with self._lock:
                self._open.discard(src)
                self._open.discard(dst)


def _close(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()
