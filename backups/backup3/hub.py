#!/usr/bin/env python3
"""MaturAI Hub — WebRTC ingest (câmeras) + WebRTC/MJPEG out (viewers) + YOLO."""
import argparse
import asyncio
import logging
import ssl
import threading
import time
from fractions import Fraction
from pathlib import Path

import cv2
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from av import VideoFrame

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger('maturai')
VIDEO_CLOCK = 90000
TIME_BASE = Fraction(1, VIDEO_CLOCK)
ONLINE_TIMEOUT = 4.0


# --------------------------------------------------------------------------- #
# Câmera: buffer lock-free de último frame + estado compartilhado
# --------------------------------------------------------------------------- #
class Camera:
    def __init__(self, cam_id: str):
        self.cam_id = cam_id
        self.frame: VideoFrame | None = None   # último frame recebido (zero-copy)
        self.event = asyncio.Event()           # sinaliza novo frame
        self.source_pc: RTCPeerConnection | None = None
        self.last_seen = 0.0
        self.received = 0
        self.width = self.height = 0
        # detecções
        self.detections: list[dict] = []
        self.detected_at = 0.0
        self.detect_ms = 0.0
        self.detect_fps = 0.0

    def online(self) -> bool:
        return bool(self.last_seen) and time.monotonic() - self.last_seen < ONLINE_TIMEOUT

    def publish(self, frame: VideoFrame, owner: RTCPeerConnection):
        if self.source_pc is not owner:
            return
        if (self.width, self.height) != (frame.width, frame.height):
            LOG.info('camera %s: resolucao %sx%s', self.cam_id, frame.width, frame.height)
            self.width, self.height = frame.width, frame.height
        self.frame = frame
        self.last_seen = time.monotonic()
        self.received += 1
        self.event.set()

    async def wait_frame(self, timeout: float = 2.0) -> VideoFrame | None:
        """Espera um frame novo (ou devolve o atual)."""
        if self.frame is not None:
            return self.frame
        try:
            await asyncio.wait_for(self.event.wait(), timeout)
        except asyncio.TimeoutError:
            pass
        return self.frame

    def bgr(self) -> 'cv2.typing.MatLike | None':
        f = self.frame
        return f.to_ndarray(format='bgr24') if f is not None else None


class CameraIngestTrack(MediaStreamTrack):
    """Track de saída para viewers: pacing por deadline absoluto, sem drift."""
    kind = 'video'

    def __init__(self, camera: Camera, fps: int):
        super().__init__()
        self.camera = camera
        self.interval = 1.0 / fps
        self.next_t = time.monotonic() + self.interval
        self.index = 0

    async def recv(self) -> VideoFrame:
        delay = self.next_t - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        self.next_t += self.interval          # deadline absoluto: sem acúmulo de drift
        if self.next_t < time.monotonic():    # ficou muito atrás? ressincroniza
            self.next_t = time.monotonic() + self.interval

        src = await self.camera.wait_frame()
        if src is None:
            import numpy as np
            frame = VideoFrame.from_ndarray(np.zeros((540, 960, 3), dtype='uint8'), format='bgr24')
        else:
            # cópia própria p/ cada viewer (o original pode ser substituído a qualquer momento)
            frame = VideoFrame.from_ndarray(src.to_ndarray(format='bgr24'), format='bgr24')
        frame.pts = int(self.index * VIDEO_CLOCK * self.interval)
        frame.time_base = TIME_BASE
        self.index += 1
        return frame


# --------------------------------------------------------------------------- #
# YOLO
# --------------------------------------------------------------------------- #
class Detector:
    def __init__(self, model_path: str, device: str, imgsz: int, conf: float,
                 detect_fps: int, detect_width: int):
        if YOLO is None:
            raise RuntimeError('ultralytics nao instalado: pip install ultralytics')
        self.device, self.conf = device, conf
        self.imgsz = imgsz
        self.detect_width = detect_width      # largura máxima do frame enviado ao modelo
        self.min_interval = 1.0 / max(1, min(60, detect_fps))
        self.lock = threading.Lock()
        self.model = YOLO(model_path)

        if Path(model_path).suffix.lower() == '.onnx':
            try:
                import onnxruntime as ort
                shape = ort.InferenceSession(str(model_path),
                                             providers=['CPUExecutionProvider']).get_inputs()[0].shape
                h, w = shape[-2], shape[-1]
                if isinstance(h, int) and isinstance(w, int):
                    self.imgsz = h if h == w else (h, w)
                    LOG.info('ONNX entrada fixa %sx%s', w, h)
            except Exception as exc:
                LOG.warning('inspecao ONNX falhou (%s); usando imgsz=%s', exc, imgsz)
        LOG.info('YOLO pronto: %s | device=%s | imgsz=%s | detect_width=%s',
                 model_path, device, self.imgsz, detect_width)

    def predict(self, image):
        t0 = time.perf_counter()
        with self.lock:
            results = self.model.predict(source=image, imgsz=self.imgsz, conf=self.conf,
                                         device=self.device, verbose=False)
        dets = []
        if results and results[0].boxes is not None:
            r = results[0]
            h, w = image.shape[:2]
            names = getattr(r, 'names', {}) or {}
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            clss = r.boxes.cls.detach().cpu().numpy().astype(int)
            for box, score, cls in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = map(float, box)
                dets.append({
                    'x1': min(max(x1 / w, 0.0), 1.0), 'y1': min(max(y1 / h, 0.0), 1.0),
                    'x2': min(max(x2 / w, 0.0), 1.0), 'y2': min(max(y2 / h, 0.0), 1.0),
                    'confidence': float(score), 'class_id': int(cls),
                    'label': str(names.get(int(cls), 'face')),
                })
        return dets, (time.perf_counter() - t0) * 1000


# --------------------------------------------------------------------------- #
# Hub
# --------------------------------------------------------------------------- #
class Hub:
    def __init__(self, fps: int, detector: Detector | None, debug: bool):
        self.fps = fps
        self.detector = detector
        self.debug = debug
        self.cameras: dict[str, Camera] = {}
        self.pcs: set[RTCPeerConnection] = set()
        self.tasks: set[asyncio.Task] = set()
        self.client_debug: list = []
        self._jpeg_cache: dict[str, tuple[float, bytes]] = {}  # cam_id -> (tick, jpeg)

    # ---------------- helpers ----------------
    def camera(self, cam_id: str) -> Camera:
        if cam_id not in self.cameras:
            self.cameras[cam_id] = Camera(cam_id)
        return self.cameras[cam_id]

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    @staticmethod
    async def answer(pc: RTCPeerConnection, data: dict) -> web.Response:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=data['sdp'], type=data['type']))
        await pc.setLocalDescription(await pc.createAnswer())
        return web.json_response({'sdp': pc.localDescription.sdp, 'type': pc.localDescription.type})

    def watch(self, pc: RTCPeerConnection, cam: Camera | None = None):
        self.pcs.add(pc)

        @pc.on('connectionstatechange')
        async def _state():
            LOG.info('pc %s: %s/%s', id(pc) % 10000, pc.connectionState, pc.iceConnectionState)
            if pc.connectionState == 'connected' and cam:
                old, cam.source_pc = cam.source_pc, pc
                if old and old is not pc:
                    await old.close()
                    self.pcs.discard(old)
            elif pc.connectionState in ('failed', 'closed'):
                if cam and cam.source_pc is pc:
                    cam.source_pc = None
                if pc.connectionState != 'closed':
                    await pc.close()
                self.pcs.discard(pc)

    # ---------------- loops ----------------
    async def detect_loop(self, cam: Camera):
        LOG.info('camera %s: detector ativo', cam.cam_id)
        last_count = -1
        while True:
            start = time.monotonic()
            try:
                if cam.received != last_count and cam.frame is not None:
                    last_count = cam.received
                    img = cam.bgr()
                    if img is not None:
                        scale = self.detector.detect_width / img.shape[1]
                        if scale < 1.0:
                            img = cv2.resize(img, (self.detector.detect_width,
                                                   round(img.shape[0] * scale)),
                                             interpolation=cv2.INTER_AREA)
                        dets, ms = await asyncio.to_thread(self.detector.predict, img)
                        now = time.monotonic()
                        if cam.detected_at:
                            inst = 1.0 / max(0.001, now - cam.detected_at)
                            cam.detect_fps = inst if not cam.detect_fps else cam.detect_fps * .8 + inst * .2
                        cam.detections, cam.detect_ms, cam.detected_at = dets, ms, now
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception('camera %s: erro no detector', cam.cam_id)
                await asyncio.sleep(0.5)
            await asyncio.sleep(max(0.001, self.detector.min_interval - (time.monotonic() - start)))

    # ---------------- handlers HTTP ----------------
    async def index(self, request):
        raise web.HTTPFound('/viewer')

    async def page(self, request):
        return web.FileResponse(ROOT / f'{request.match_info["name"]}.html',
                                headers={'Cache-Control': 'no-store'})

    async def offer_camera(self, request):
        data = await request.json()
        cam_id = str(data.get('camera_id', '')).strip()
        if not cam_id or len(cam_id) > 32 or not all(c.isalnum() or c in '-_' for c in cam_id):
            raise web.HTTPBadRequest(text='camera_id invalido')
        cam = self.camera(cam_id)
        pc = RTCPeerConnection()
        self.watch(pc, cam)

        @pc.on('track')
        def _track(track):
            if track.kind != 'video':
                return

            async def _ingest():
                LOG.info('camera %s: recepcao iniciada', cam_id)
                try:
                    while True:
                        cam.publish(await track.recv(), pc)
                except Exception as exc:
                    LOG.info('camera %s: trilha encerrada (%s)', cam_id, exc)

            self.spawn(_ingest())
            if self.detector and not getattr(cam, '_detect_task', None) or \
               (getattr(cam, '_detect_task', None) and cam._detect_task.done()):
                cam._detect_task = self.spawn(self.detect_loop(cam))

        return await self.answer(pc, data)

    async def offer_viewer(self, request):
        data = await request.json()
        cam = self.cameras.get(str(data.get('camera_id', '')).strip())
        if not cam:
            raise web.HTTPNotFound(text='camera inexistente')
        pc = RTCPeerConnection()
        self.watch(pc)
        pc.addTrack(CameraIngestTrack(cam, self.fps))
        return await self.answer(pc, data)

    async def status(self, request):
        now = time.monotonic()
        cams = [{
            'id': c.cam_id, 'online': c.online(),
            'age_ms': round((now - c.last_seen) * 1000) if c.last_seen else None,
            'width': c.width, 'height': c.height, 'received': c.received,
            'delay_ms': 0, 'output_fps': self.fps,
            'detections': len(c.detections), 'detect_ms': round(c.detect_ms, 1),
            'detect_fps': round(c.detect_fps, 1),
        } for c in sorted(self.cameras.values(), key=lambda c: c.cam_id)]
        return web.json_response({'cameras': cams})

    async def detections(self, request):
        cam = self.cameras.get(request.match_info['cam_id'])
        if not cam:
            raise web.HTTPNotFound(text='camera inexistente')
        return web.json_response({
            'camera_id': cam.cam_id, 'width': cam.width, 'height': cam.height,
            'detections': cam.detections,
            'age_ms': round((time.monotonic() - cam.detected_at) * 1000) if cam.detected_at else None,
            'inference_ms': round(cam.detect_ms, 1), 'detect_fps': round(cam.detect_fps, 1),
        }, headers={'Cache-Control': 'no-store'})

    async def snapshot(self, request):
        cam = self.cameras.get(request.match_info['cam_id'])
        img = cam.bgr() if cam else None
        if img is None:
            raise web.HTTPNotFound(text='sem frame')
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise web.HTTPInternalServerError()
        return web.Response(body=jpg.tobytes(), content_type='image/jpeg',
                            headers={'Cache-Control': 'no-store'})

    # ---------------- MJPEG ----------------
    @staticmethod
    def encode_jpeg(img, target_bytes: int, quality: int):
        """Qualidade fixa ou busca binária curta para bater o bitrate alvo."""
        if not target_bytes:
            ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            return jpg.tobytes() if ok else None
        lo, hi, best = 30, 92, None
        for _ in range(4):
            mid = (lo + hi) // 2
            ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, mid])
            if not ok:
                return None
            best = jpg.tobytes()
            if len(best) > target_bytes:
                hi = mid - 1
            else:
                lo = mid + 1
        return best

    async def mjpeg(self, request):
        cam = self.cameras.get(request.match_info['cam_id'])
        if not cam:
            raise web.HTTPNotFound(text='camera inexistente')
        fps = max(1, min(30, int(request.query.get('fps', self.fps))))
        quality = max(30, min(92, int(request.query.get('q', 76))))
        kbps = max(0, min(20000, int(request.query.get('bitrate_kbps', 0))))
        target_bytes = int(kbps * 1000 / 8 / fps) if kbps else 0
        interval = 1.0 / fps

        resp = web.StreamResponse(headers={
            'Content-Type': 'multipart/x-mixed-replace; boundary=frame',
            'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no',
        })
        await resp.prepare(request)
        next_t = time.monotonic()
        try:
            while True:
                next_t += interval
                tick = round(next_t * fps)              # cache por tick: N viewers = 1 encode
                cached = self._jpeg_cache.get(cam.cam_id)
                body = cached[1] if cached and cached[0] == tick else None
                if body is None:
                    img = cam.bgr()
                    if img is not None:
                        body = await asyncio.to_thread(self.encode_jpeg, img, target_bytes, quality)
                        if body:
                            self._jpeg_cache[cam.cam_id] = (tick, body)
                if body:
                    await resp.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(body)).encode() + b'\r\n\r\n' + body + b'\r\n')
                delay = next_t - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                elif next_t < time.monotonic():
                    next_t = time.monotonic()
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            LOG.info('mjpeg %s finalizado: %s', cam.cam_id, exc)
        return resp

    # ---------------- debug ----------------
    async def debug_config(self, request):
        return web.json_response({'enabled': self.debug}, headers={'Cache-Control': 'no-store'})

    async def debug_client(self, request):
        if not self.debug:
            raise web.HTTPNotFound()
        data = await request.json()
        entry = {'time': time.time(), 'camera_id': str(data.get('camera_id', '?')),
                 'event': str(data.get('event', 'client')), 'data': data.get('data')}
        self.client_debug.append(entry)
        if len(self.client_debug) > 500:
            del self.client_debug[:-500]
        LOG.warning('BROWSER DEBUG cam=%s event=%s data=%s',
                    entry['camera_id'], entry['event'], entry['data'])
        return web.json_response({'ok': True})

    async def debug_dump(self, request):
        if not self.debug:
            raise web.HTTPNotFound()
        return web.json_response({'events': self.client_debug},
                                 headers={'Cache-Control': 'no-store'})

    # ---------------- app ----------------
    async def shutdown(self, app):
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*(pc.close() for pc in list(self.pcs)), return_exceptions=True)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=2 * 1024 * 1024)
        r = app.router
        r.add_get('/', self.index)
        r.add_get('/{name:camera|viewer}', self.page)
        r.add_post('/api/offer/camera', self.offer_camera)
        r.add_post('/api/offer/viewer', self.offer_viewer)
        r.add_get('/api/status', self.status)
        r.add_get('/api/debug/config', self.debug_config)
        r.add_post('/api/debug/client', self.debug_client)
        r.add_get('/api/debug/dump', self.debug_dump)
        r.add_get('/api/frame/{cam_id}', self.snapshot)
        r.add_get('/api/detections/{cam_id}', self.detections)
        r.add_get('/api/mjpeg/{cam_id}', self.mjpeg)
        app.on_shutdown.append(self.shutdown)
        return app


# --------------------------------------------------------------------------- #
def tls_context(cert: str, key: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    return ctx


def find_cert(root: Path):
    certs = list(root.glob('*.crt')) + list(root.glob('*.pem'))
    keys = {k.stem: k for k in root.glob('*.key')}
    for cert in certs:
        if cert.stem in keys:
            return str(cert), str(keys[cert.stem])
    return (str(certs[0]), str(next(iter(keys.values())))) if certs and keys else (None, None)


def main():
    p = argparse.ArgumentParser(description='MaturAI WebRTC Hub')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8443)
    p.add_argument('--fps', type=int, default=5, help='FPS de saida para viewers WebRTC')
    p.add_argument('--cert'); p.add_argument('--key')
    p.add_argument('-v', '--verbose', action='store_true')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--model', required=True, help='yolov8n-face.pt ou .onnx')
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.35)
    p.add_argument('--detect-fps', type=int, default=10)
    p.add_argument('--detect-width', type=int, default=640,
                   help='Largura maxima do frame enviado ao YOLO (economia de CPU/GPU)')
    a = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if (a.verbose or a.debug) else logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    cert, key = (a.cert, a.key) if a.cert and a.key else find_cert(ROOT)
    if not cert:
        raise SystemExit('Certificado/chave nao encontrados. Use --cert ARQ.crt --key ARQ.key')

    detector = Detector(a.model, a.device, a.imgsz, a.conf, a.detect_fps, a.detect_width)
    LOG.info('MaturAI em https://nitro.tail35309f.ts.net:%s/viewer', a.port)
    web.run_app(Hub(a.fps, detector, a.debug).app(), host=a.host, port=a.port,
                ssl_context=tls_context(cert, key), access_log=None)


if __name__ == '__main__':
    main()
