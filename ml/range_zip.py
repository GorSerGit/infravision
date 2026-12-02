"""Seekable reader for ZIP archives served via HTTP byte ranges."""
import io
import os

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RangeFile(io.RawIOBase):
    def __init__(self, url, chunk_size=32 * 1024 * 1024):
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.chunk_size = chunk_size
        try:
            with self.session.get(url, headers={"Range": "bytes=-65536"},
                                  timeout=(15, 45), stream=True) as response:
                if not response.ok:
                    raise OSError(f'Dataset range request returned HTTP {response.status_code}.')
                start, end, length = self.parse_range(response)
                self.size = length
                self.url = url
                self.buffer = response.content
                self.start = start
                if end + 1 != length or len(self.buffer) != end - start + 1:
                    raise OSError("Incomplete ZIP directory response.")
        except BaseException:
            self.session.close()
            raise
        self.position = 0

    @staticmethod
    def parse_range(response):
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith("bytes "):
            raise OSError("Dataset host did not honor the ZIP byte-range request.")
        bounds, length = response.headers["Content-Range"][6:].split("/")
        start, end = bounds.split("-")
        return int(start), int(end), int(length)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        position = base + offset
        if position < 0:
            raise OSError("Negative ZIP offset.")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        result = bytearray()
        while len(result) < size:
            offset = self.position - self.start
            if not 0 <= offset < len(self.buffer):
                self.start = self.position
                end = min(self.size, self.start + self.chunk_size) - 1
                headers = {"Range": f"bytes={self.start}-{end}"}
                with self.session.get(self.url, headers=headers, timeout=(15, 60), stream=True) as response:
                    if not response.ok:
                        raise OSError(f'Dataset range request returned HTTP {response.status_code}.')
                    if self.parse_range(response) != (self.start, end, self.size):
                        raise OSError("Received a different byte range for the dataset ZIP.")
                    self.buffer = response.content
                    if len(self.buffer) != end - self.start + 1:
                        raise OSError("Incomplete ZIP byte-range response.")
                offset = 0
            count = min(size - len(result), len(self.buffer) - offset)
            result.extend(self.buffer[offset:offset + count])
            self.position += count
        return bytes(result)

    def close(self):
        self.session.close()
        super().close()
