"""Day 127: the download carries on after a power cut, on a small server on this laptop
(no internet). It asks only for the missing bytes, and a server that ignores that is
handled too."""

import http.server
import threading
from typing import ClassVar

import pytest

from cricketmind_v3.infrastructure.download import download

BODY = bytes(range(256)) * 40  # 10,240 bytes


class Server(http.server.BaseHTTPRequestHandler):
    honours_range = True
    asked: ClassVar[list[str]] = []  # the Range header of each request ("" if none)

    def do_GET(self) -> None:
        header = self.headers.get("Range") or ""
        Server.asked.append(header)
        start = 0
        if header and Server.honours_range:
            start = int(header.split("=")[1].split("-")[0])
            if start >= len(BODY):
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{len(BODY) - 1}/{len(BODY)}"
            )
        else:
            self.send_response(200)
        rest = BODY[start:]
        self.send_header("Content-Length", str(len(rest)))
        self.end_headers()
        self.wfile.write(rest)

    def log_message(self, *arguments) -> None:
        pass  # quiet


@pytest.fixture
def url():
    Server.honours_range = True
    Server.asked = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/all_json.zip"
    server.shutdown()
    server.server_close()


def quiet(line: str) -> None:
    pass


def test_a_download(tmp_path, url):
    path = tmp_path / "all_json.zip"
    assert download(url, path, say=quiet) == len(BODY)
    assert path.read_bytes() == BODY
    assert not (tmp_path / "all_json.zip.part").exists()


def test_a_cut_download_carries_on_from_where_it_stopped(tmp_path, url):
    path = tmp_path / "all_json.zip"
    (tmp_path / "all_json.zip.part").write_bytes(BODY[:4000])  # the power went here
    download(url, path, say=quiet)
    assert Server.asked == ["bytes=4000-"]  # only the rest was asked for
    assert path.read_bytes() == BODY


def test_a_server_that_ignores_the_range_gives_the_whole_file_once(tmp_path, url):
    Server.honours_range = False
    path = tmp_path / "all_json.zip"
    (tmp_path / "all_json.zip.part").write_bytes(BODY[:4000])
    download(url, path, say=quiet)
    assert path.read_bytes() == BODY  # started again, not glued twice


def test_a_part_that_was_whole_is_finished(tmp_path, url):
    path = tmp_path / "all_json.zip"
    (tmp_path / "all_json.zip.part").write_bytes(BODY)  # cut after the last byte
    download(url, path, say=quiet)
    assert path.read_bytes() == BODY


def test_a_finished_file_is_not_fetched_again(tmp_path, url):
    path = tmp_path / "all_json.zip"
    path.write_bytes(BODY)
    download(url, path, say=quiet)
    assert Server.asked == []
