"""Use a phone as the camera: the phone opens a page of this program in its browser.

The phone only takes the pictures and shows the answers. The five modules run on this PC, so a phone
photo is read by exactly the same program as any other photo. Nothing is installed on the phone.

phone -> live picture or photo over the Wi-Fi -> this PC reads it -> border, number, percentages -> phone

A phone gives its camera only to a page with a secure address (https), and that needs a certificate.
Windows makes a new one at every start. It is kept in memory only. Every start also has a new secret code
in the address, so other people on the same Wi-Fi cannot open the page.
"""
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import ssl
import subprocess
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from . import camera, checks
from .evaluation import clean_plate
from .imaging import load_image
from .live import SAME_READINGS, Watch

PORT = 8443
EVERYWHERE = "0.0.0.0"      # listen in every network this PC is in
PAGE = Path(__file__).with_name("phone.html")
MOST_BYTES = 40_000_000     # the largest photo that is accepted
FULL_SIZE = 20_000          # longest side: a saved photo keeps its own size
MOST_PHONES = 20
LATEST_VISITS = 20


class PhoneError(Exception):
    """A problem, worded for the person who holds the phone."""

    def __init__(self, text, status=400):
        super().__init__(text)
        self.status = status


# ---------- the address of this PC ----------

def main_address():
    """The address of this PC in the network it uses now. Nothing is sent to find it. "" without a network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return ""


def addresses():
    """Addresses a phone could reach, the most likely one first."""
    try:
        others = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        others = []
    usable = [a for a in (main_address(), *others) if a and not a.startswith(("127.", "169.254."))]
    return list(dict.fromkeys(usable))


def qr_code(text):
    """The QR code as a small grey picture, one pixel per square. None without OpenCV."""
    try:
        import cv2
    except ImportError:
        return None
    return cv2.QRCodeEncoder.create().encode(text)


# ---------- the certificate ----------

MAKE_CERTIFICATE = """
$ErrorActionPreference = 'Stop'
$key = [Security.Cryptography.RSA]::Create(2048)
$request = New-Object Security.Cryptography.X509Certificates.CertificateRequest('CN=GateLog on this laptop', $key,
    [Security.Cryptography.HashAlgorithmName]::SHA256, [Security.Cryptography.RSASignaturePadding]::Pkcs1)
$names = New-Object Security.Cryptography.X509Certificates.SubjectAlternativeNameBuilder
foreach ($address in '%s'.Split(' ')) { $names.AddIpAddress([Net.IPAddress]::Parse($address)) }
$request.CertificateExtensions.Add($names.Build())
$uses = New-Object Security.Cryptography.OidCollection
[void]$uses.Add((New-Object Security.Cryptography.Oid('1.3.6.1.5.5.7.3.1')))
$request.CertificateExtensions.Add((New-Object Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension($uses, $false)))
$made = $request.CreateSelfSigned([DateTimeOffset]::Now.AddDays(-1), [DateTimeOffset]::Now.AddDays(30))
$p = $key.ExportParameters($true)
foreach ($part in $made.RawData, $p.Modulus, $p.Exponent, $p.D, $p.P, $p.Q, $p.DP, $p.DQ, $p.InverseQ) { [Convert]::ToBase64String($part) }
"""


def make_certificate(hosts):
    """(certificate, key) as text, made by Windows for these addresses. Raises OSError when that is not possible."""
    hosts = " ".join(str(ipaddress.ip_address(host)) for host in hosts)
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", MAKE_CERTIFICATE % hosts], capture_output=True,
                              text=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        certificate, *numbers = [base64.b64decode(line) for line in done.stdout.split()]
        if len(numbers) != 8:
            raise ValueError("Windows gave no key")
    except (ValueError, subprocess.SubprocessError) as problem:
        raise OSError(f"no certificate: {problem}") from problem
    return ssl.DER_cert_to_PEM_cert(certificate), key_file(numbers)


def key_file(numbers):
    """The numbers of an RSA key written the way the ssl module reads them (PKCS #1)."""
    def part(kind, content):
        size = len(content)
        length = bytes([size]) if size < 128 else bytes([0x82]) + size.to_bytes(2, "big")
        return bytes([kind]) + length + content
    whole = b"".join(part(2, b"\0" + n.lstrip(b"\0") if n.lstrip(b"\0")[0] > 127 else n.lstrip(b"\0")) for n in numbers)
    text = base64.encodebytes(part(0x30, part(2, b"\0") + whole)).decode()
    return f"-----BEGIN RSA PRIVATE KEY-----\n{text}-----END RSA PRIVATE KEY-----\n"


def secure_context(certificate, key):
    """The ssl module reads keys only from a file, so there is one for a moment."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    handle, name = tempfile.mkstemp(suffix=".pem")
    try:
        with os.fdopen(handle, "w") as file:
            file.write(key + certificate)
        context.load_cert_chain(name)
    finally:
        os.unlink(name)
    return context


# ---------- what the phone gets back ----------

def describe(result):
    """One reading, ready to be sent. Places in the picture go from 0 to 1, because the phone shows its own copy."""
    height, width = result.rgb.shape[:2]
    places = lambda corners: [[min(1, max(0, round(float(x) / width, 4))), min(1, max(0, round(float(y) / height, 4)))] for x, y in corners]
    answer = {"text": result.text, "spaced": "", "sure": checks.sure(result), "valid": False, "certainty": round(float(result.confidence), 2),
              "seconds": round(result.seconds, 2), "border": [], "characters": [], "cut": None}
    picture, boxes = checks.cut_picture(result)
    if picture is not None:
        file = io.BytesIO()
        Image.fromarray(np.where(picture, 255, 0).astype(np.uint8)).save(file, "PNG")
        answer["cut"] = {"width": picture.shape[1], "height": picture.shape[0],
                         "picture": "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()}
    if result.plate:
        reading = result.plate.reading
        answer |= {"spaced": reading.spaced, "valid": reading.valid, "border": [places(c) for c in result.plate.outline()],
                   "characters": [{"text": c.text, "could_be": checks.shortlist(c), "box": [int(v) for v in box], "place": places(corners)}
                                  for c, box, corners in zip(reading.characters, boxes, result.plate.character_outlines())]}
    return answer


def visit(entry):
    return {"date": entry[0], "time": entry[1], "plate": entry[2], "type": entry[3], "holder": entry[4]}


# ---------- the connection ----------

class Phone:
    """What is remembered about one phone: its live reading and its last photo."""

    def __init__(self):
        self.watch = self.result = self.path = None


class PhoneServer:
    """Waits for phones until close() is called.

    get_reader: gives the GateReader, or None while it is still loading.
    on_photo(result, path), on_log(entry): tell the window what happened.
    on_window(job): runs job() where the window runs and returns its answer, because the log and the window
    must not be used from two places at once."""

    def __init__(self, get_reader, logbook, on_photo=lambda result, path: None, on_log=lambda entry: None,
                 on_window=lambda job: job(), captures=None, host=EVERYWHERE, port=PORT, secure=True):
        self.get_reader, self.logbook, self.captures = get_reader, logbook, captures
        self.on_photo, self.on_log, self.on_window = on_photo, on_log, on_window
        self.code, self.phones = secrets.token_urlsafe(9), OrderedDict()
        self.reading, self.certificate = threading.Lock(), ""
        self.open, self.follows_network = True, host == EVERYWHERE
        hosts = addresses() if self.follows_network else [host]
        if not hosts:
            raise PhoneError("This laptop is in no network. Connect it to the same Wi-Fi as the phone, then press Start.")
        self.host = hosts[0]
        context = None
        if secure:
            try:
                self.certificate, key = make_certificate(hosts)
                context = secure_context(self.certificate, key)
            except OSError:
                pass  # the page still works, but the phone keeps its live camera closed
        self.secure = context is not None
        try:
            self.web = Web((host, port), self, context)
        except OSError:
            self.web = Web((host, 0), self, context)  # the usual port is taken: any free one
        self.port = self.web.server_address[1]
        threading.Thread(target=self.web.serve_forever, daemon=True).start()

    @property
    def address(self):
        return f"{'https' if self.secure else 'http'}://{self.host}:{self.port}/{self.code}/"

    def moved(self):
        """True when this PC is now in another network, so the address on the screen no longer works."""
        return self.follows_network and main_address() != self.host

    def close(self):
        self.open = False  # also for phones whose connection is still open
        self.web.shutdown()
        self.web.server_close()

    def phone(self, name):
        """The phone with this name. Only the latest phones are remembered."""
        known = self.phones.setdefault(name[:40], Phone())
        self.phones.move_to_end(name[:40])
        while len(self.phones) > MOST_PHONES:
            self.phones.popitem(last=False)
        return known

    def reader(self):
        reader = self.get_reader()
        if reader is None:
            raise PhoneError("GateLog is still loading its characters. Try again in a few seconds.", 503)
        return reader

    # ----- the four things a phone can ask -----
    def live(self, phone, body, start=False):
        """Read one live picture."""
        if start or phone.watch is None:
            phone.watch = Watch(self.reader())
        frame = open_picture(body)
        with self.reading:
            result, confirmed = phone.watch.read(frame)
        return {**describe(result), "same": phone.watch.same.count, "needed": SAME_READINGS, "confirmed": confirmed}

    def photo(self, phone, body):
        """Keep the photo in captures/ and read it like any other photo. Saving it again leaves out what the
        phone wrote into the file, such as the place where it was taken."""
        reader, whole = self.reader(), open_picture(body, FULL_SIZE)
        try:
            path = camera.save_capture(whole, self.captures, "phone")
        except OSError:
            raise PhoneError("The laptop could not save the photo in the captures folder.", 500) from None
        with self.reading:
            result = reader.read_file(path)
        phone.result, phone.path = result, path

        def tell():
            self.on_photo(result, path)
            return self.logbook.lookup(result.text) if result.text else ("", "")
        kind, holder = self.on_window(tell)
        return {**describe(result), "kind": kind, "holder": holder, "photo": path.name}

    def log(self, phone, body):
        """Write the car of the last photo in the visitor log, with the number the guard confirmed."""
        try:
            plate = clean_plate(str(json.loads(body)["plate"]))
        except (ValueError, KeyError, TypeError):
            raise PhoneError("The number did not arrive. Try again.") from None
        if phone.result is None:
            raise PhoneError("Take a photo first.")
        if not plate:
            raise PhoneError("Type the plate number first.")

        def write():
            entry = self.logbook.add(plate, phone.result.confidence, plate != phone.result.text, phone.path.name)
            self.on_log(entry)
            return entry
        try:
            return {"entry": visit(self.on_window(write))}
        except OSError:
            raise PhoneError("visitor_log.csv is open in another program on the laptop. Close it and try again.", 409) from None

    def visits(self):
        return {"visits": [visit(entry) for entry in self.on_window(lambda: self.logbook.entries(LATEST_VISITS))]}


def open_picture(body, longest=None):
    try:
        return load_image(io.BytesIO(body), *([longest] if longest else []))[0]
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise PhoneError("This file could not be opened as a picture. Use a JPG or PNG photo.") from None


class Web(ThreadingHTTPServer):
    """Answers every phone in its own thread, so one slow phone does not stop the others."""
    daemon_threads = True
    allow_reuse_address = False  # on Windows two programs could otherwise share one port

    def __init__(self, place, link, context):
        self.link, self.context = link, context
        super().__init__(place, Answer)

    def finish_request(self, request, client_address):
        request.settimeout(30)
        if self.context:
            request = self.context.wrap_socket(request, server_side=True)
        try:
            super().finish_request(request, client_address)
        finally:
            if self.context:
                request.close()

    def handle_error(self, request, client_address):
        pass  # a phone that left or did not accept the certificate; it can simply try again


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # the connection stays open, which makes the live picture faster
    server_version, sys_version = "GateLog", ""

    def do_GET(self):
        self.answer(b"")

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = -1
        if not 0 <= size <= MOST_BYTES:
            self.close_connection = True  # the rest of the file is not read
            return self.send_json({"error": "This file is too large. Use a photo of at most 40 MB."}, 413)
        self.answer(self.rfile.read(size))

    def answer(self, body):
        link, parts = self.server.link, urlsplit(self.path)
        code, _, action = parts.path.lstrip("/").partition("/")
        if not (link.open and secrets.compare_digest(code.encode(), link.code.encode())):
            self.close_connection = True
            return self.send_json({"error": "This link is no longer valid. Scan the code on the laptop again."}, 404)
        asked = parse_qs(parts.query)
        phone = link.phone(asked["phone"][0]) if "phone" in asked else None
        try:
            if self.command == "GET" and action == "":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.command == "GET" and action == "visits":
                return self.send_json(link.visits())
            if self.command == "POST" and phone and action == "live":
                return self.send_json(link.live(phone, body, "start" in asked))
            if self.command == "POST" and phone and action in ("photo", "log"):
                return self.send_json(getattr(link, action)(phone, body))
            self.send_json({"error": "There is nothing at this address."}, 404)
        except PhoneError as problem:
            self.send_json({"error": str(problem)}, problem.status)
        except ConnectionError:
            raise  # the phone left
        except Exception as problem:  # the phone must hear about it; the window stays open
            self.send_json({"error": f"The laptop could not finish this: {problem}"}, 500)

    def send_json(self, answer, status=200):
        self.send(json.dumps(answer).encode(), "application/json", status)

    def send(self, body, kind, status=200):
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                            ("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass  # the addresses hold the secret code, so they are not written anywhere
