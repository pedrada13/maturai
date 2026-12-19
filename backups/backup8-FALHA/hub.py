#!/usr/bin/env python3
import argparse, asyncio, json, logging, os, re, ssl, time, threading
from collections import deque
from pathlib import Path
from fractions import Fraction
import cv2, numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack, RTCRtpSender
from av import VideoFrame
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
ROOT=Path(__file__).resolve().parent; LOG=logging.getLogger('maturai'); CLOCK=90000; TB=Fraction(1,CLOCK)

class CameraBuffer:
    def __init__(self,cam_id,delay_ms=200,fps=5,seconds=2):
        self.cam_id=cam_id; self.delay=delay_ms/1000; self.fps=fps
        self.frames=deque(maxlen=max(8,int(fps*seconds))); self.condition=asyncio.Condition()
        self.last_seen=0.; self.width=self.height=self.received=0; self.source_pc=None
        self.detections=[]; self.detected_at=self.detect_ms=self.detect_fps=0.; self.detect_task=None
    async def ingest(self,track,owner):
        LOG.info('camera %s: recepcao WebRTC iniciada',self.cam_id)
        try:
            while True:
                frame=await track.recv()
                if self.source_pc not in (None,owner): continue
                # Uma unica conversao por frame. Viewer e YOLO reutilizam o mesmo BGR.
                img=frame.to_ndarray(format='bgr24'); now=time.monotonic()
                self.height,self.width=img.shape[:2]; self.last_seen=now; self.received+=1
                async with self.condition:
                    self.frames.append((now,img)); self.condition.notify_all()
        except asyncio.CancelledError: raise
        except Exception as exc: LOG.info('camera %s: trilha encerrada (%s)',self.cam_id,exc)
    def choose(self):
        if not self.frames:return None
        target=time.monotonic()-self.delay; chosen=self.frames[-1][1]
        for at,img in self.frames:
            if at<=target: chosen=img
            else: break
        return chosen
    def online(self): return bool(self.last_seen and time.monotonic()-self.last_seen<4)

class BufferedCameraTrack(MediaStreamTrack):
    kind='video'
    def __init__(self,camera,fps):
        super().__init__(); self.camera=camera; self.fps=max(1,min(30,int(fps))); self.started=time.monotonic(); self.index=0; self.last=None
    async def recv(self):
        due=self.started+self.index/self.fps; await asyncio.sleep(max(0,due-time.monotonic()))
        img=self.camera.choose()
        if img is None:
            try:
                async with self.camera.condition: await asyncio.wait_for(self.camera.condition.wait(),.6)
            except asyncio.TimeoutError: pass
            img=self.camera.choose()
        if img is None: img=np.zeros((540,960,3),dtype=np.uint8)
        self.last=img
        frame=VideoFrame.from_ndarray(img,format='bgr24'); frame.pts=int(self.index*CLOCK/self.fps); frame.time_base=TB; self.index+=1
        return frame

class YoloDetector:
    def __init__(self,path,device='cpu',imgsz=640,conf=.35):
        if YOLO is None: raise RuntimeError('ultralytics nao instalado')
        self.model=YOLO(path); self.device=device; self.imgsz=imgsz; self.conf=conf; self.lock=threading.Lock()
        if Path(path).suffix.lower()=='.onnx':
            try:
                import onnxruntime as ort
                shape=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).get_inputs()[0].shape
                if isinstance(shape[-2],int) and isinstance(shape[-1],int): self.imgsz=(shape[-2],shape[-1])
            except Exception as exc: LOG.warning('ONNX nao inspecionado: %s',exc)
        LOG.info('YOLO carregado: %s device=%s imgsz=%s',path,device,self.imgsz)
    def predict(self,image):
        st=time.perf_counter()
        with self.lock: results=self.model.predict(source=image,imgsz=self.imgsz,conf=self.conf,device=self.device,verbose=False)
        out=[]
        if results:
            r=results[0]; h,w=image.shape[:2]; names=getattr(r,'names',{}) or {}
            if r.boxes is not None:
                for box,score,cls in zip(r.boxes.xyxy.detach().cpu().numpy(),r.boxes.conf.detach().cpu().numpy(),r.boxes.cls.detach().cpu().numpy().astype(int)):
                    x1,y1,x2,y2=map(float,box); out.append({'x1':max(0,min(1,x1/w)),'y1':max(0,min(1,y1/h)),'x2':max(0,min(1,x2/w)),'y2':max(0,min(1,y2/h)),'confidence':float(score),'class_id':int(cls),'label':str(names.get(int(cls),'objeto'))})
        return out,(time.perf_counter()-st)*1000

def prefer_video_codecs(transceiver):
    """Prioriza H.264 e preserva VP8 como fallback."""
    try:
        codecs=RTCRtpSender.getCapabilities('video').codecs
        preferred=[c for mime in ('video/H264','video/VP8') for c in codecs if c.mimeType==mime]
        remaining=[c for c in codecs if c.mimeType not in ('video/H264','video/VP8')]
        transceiver.setCodecPreferences(preferred+remaining)
    except Exception as exc:
        LOG.warning('preferencia de codec indisponivel: %s',exc)

def cap_video_sdp(sdp,kbps):
    """Limite de banda apenas na secao de video; nao altera ICE/DTLS."""
    lines=sdp.split('\r\n'); out=[]; in_video=False; inserted=False
    for line in lines:
        if line.startswith('m='):
            in_video=line.startswith('m=video'); inserted=False
        if in_video and line.startswith(('b=AS:','b=TIAS:')): continue
        out.append(line)
        if in_video and not inserted and line.startswith('c='):
            out.extend([f'b=AS:{kbps}',f'b=TIAS:{kbps*1000}']); inserted=True
    return '\r\n'.join(out)

class Hub:
    def __init__(self,delay_ms,fps,detector=None,detect_fps=5,debug=False):
        self.delay_ms=delay_ms; self.fps=fps; self.detector=detector; self.detect_fps=max(1,min(30,detect_fps)); self.debug=debug
        self.cameras={}; self.pcs=set(); self.tasks=set(); self.client_debug=deque(maxlen=500)
    def camera(self,cid):
        if cid not in self.cameras:self.cameras[cid]=CameraBuffer(cid,self.delay_ms,self.fps)
        return self.cameras[cid]
    def task(self,coro):
        t=asyncio.create_task(coro); self.tasks.add(t); t.add_done_callback(self.tasks.discard); return t
    async def detect_loop(self,cam):
        interval=1/self.detect_fps; seen=-1
        while True:
            st=time.monotonic()
            try:
                if cam.frames and cam.received!=seen:
                    seen=cam.received; image=cam.frames[-1][1]
                    det,ms=await asyncio.to_thread(self.detector.predict,image); now=time.monotonic(); prev=cam.detected_at
                    cam.detections=det; cam.detect_ms=ms; cam.detected_at=now
                    if prev:
                        v=1/max(.001,now-prev); cam.detect_fps=v if not cam.detect_fps else cam.detect_fps*.8+v*.2
            except asyncio.CancelledError: raise
            except Exception: LOG.exception('camera %s: erro no YOLO',cam.cam_id)
            await asyncio.sleep(max(.001,interval-(time.monotonic()-st)))
    async def page(self,r): return web.FileResponse(ROOT/f"{r.match_info['name']}.html",headers={'Cache-Control':'no-store'})
    async def index(self,r): raise web.HTTPFound('/viewer')
    async def offer_camera(self,r):
        d=await r.json(); cid=str(d.get('camera_id','')).strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',cid): raise web.HTTPBadRequest(text='camera_id invalido')
        pc=RTCPeerConnection(); self.pcs.add(pc); cam=self.camera(cid); old=cam.source_pc
        @pc.on('track')
        def track(t):
            if t.kind=='video':
                self.task(cam.ingest(t,pc))
                if self.detector and (not cam.detect_task or cam.detect_task.done()): cam.detect_task=self.task(self.detect_loop(cam))
        @pc.on('connectionstatechange')
        async def state():
            if pc.connectionState=='connected':
                cam.source_pc=pc
                if old and old is not pc: await old.close(); self.pcs.discard(old)
            elif pc.connectionState in ('failed','closed'):
                if cam.source_pc is pc: cam.source_pc=None
                if pc.connectionState!='closed': await pc.close()
                self.pcs.discard(pc)
        await pc.setRemoteDescription(RTCSessionDescription(sdp=d['sdp'],type=d['type'])); ans=await pc.createAnswer(); await pc.setLocalDescription(ans)
        return web.json_response({'sdp':pc.localDescription.sdp,'type':pc.localDescription.type})
    async def offer_viewer(self,r):
        d=await r.json(); cid=str(d.get('camera_id','')).strip(); cam=self.cameras.get(cid)
        if not cam: raise web.HTTPNotFound(text='camera inexistente')
        fps=max(1,min(30,int(d.get('fps',self.fps)))); kbps=max(250,min(12000,int(d.get('bitrate_kbps',1200))))
        pc=RTCPeerConnection(); self.pcs.add(pc); transceiver=pc.addTransceiver(BufferedCameraTrack(cam,fps),direction='sendonly'); prefer_video_codecs(transceiver)
        @pc.on('connectionstatechange')
        async def state():
            if pc.connectionState in ('failed','closed'):
                if pc.connectionState!='closed': await pc.close()
                self.pcs.discard(pc)
        await pc.setRemoteDescription(RTCSessionDescription(sdp=d['sdp'],type=d['type'])); ans=await pc.createAnswer()
        # SDP cap e best-effort. WebRTC ainda pode reduzir em congestionamento.
        limited=RTCSessionDescription(sdp=cap_video_sdp(ans.sdp,kbps),type=ans.type); await pc.setLocalDescription(limited)
        return web.json_response({'sdp':pc.localDescription.sdp,'type':pc.localDescription.type})
    async def status(self,r):
        now=time.monotonic(); cams=[]
        for cid,c in sorted(self.cameras.items()): cams.append({'id':cid,'online':c.online(),'age_ms':round((now-c.last_seen)*1000) if c.last_seen else None,'width':c.width,'height':c.height,'received':c.received,'buffered':len(c.frames),'delay_ms':self.delay_ms,'output_fps':self.fps,'detections':len(c.detections),'detect_ms':round(c.detect_ms,1),'detect_fps':round(c.detect_fps,1)})
        return web.json_response({'cameras':cams})
    async def detections(self,r):
        c=self.cameras.get(r.match_info['cam_id'])
        if not c: raise web.HTTPNotFound(text='camera inexistente')
        return web.json_response({'camera_id':c.cam_id,'width':c.width,'height':c.height,'detections':c.detections,'age_ms':round((time.monotonic()-c.detected_at)*1000) if c.detected_at else None,'inference_ms':round(c.detect_ms,1),'detect_fps':round(c.detect_fps,1)},headers={'Cache-Control':'no-store'})
    async def snapshot(self,r):
        c=self.cameras.get(r.match_info['cam_id']); img=c.choose() if c else None
        if img is None: raise web.HTTPNotFound(text='sem frame')
        ok,j=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,72])
        if not ok: raise web.HTTPInternalServerError()
        return web.Response(body=j.tobytes(),content_type='image/jpeg',headers={'Cache-Control':'no-store'})
    async def mjpeg(self,r):
        """Fallback compatível, não usado pelo viewer novo."""
        c=self.cameras.get(r.match_info['cam_id'])
        if not c: raise web.HTTPNotFound(text='camera inexistente')
        fps=max(1,min(10,int(r.query.get('fps',5)))); q=max(35,min(80,int(r.query.get('q',65)))); kbps=max(200,min(5000,int(r.query.get('bitrate_kbps',700)))); target_bytes=max(4000,int(kbps*1000/8/fps)); current_q=q
        resp=web.StreamResponse(headers={'Content-Type':'multipart/x-mixed-replace; boundary=frame','Cache-Control':'no-store','X-Accel-Buffering':'no'}); await resp.prepare(r)
        try:
            while True:
                st=time.monotonic(); img=c.choose()
                if img is not None:
                    ok,j=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,current_q])
                    if ok:
                        b=j.tobytes(); ratio=len(b)/target_bytes
                        if ratio>1.12: current_q=max(35,current_q-4)
                        elif ratio<.72: current_q=min(q,current_q+2)
                        await resp.write(b'--frame\r\nContent-Type: image/jpeg\r\n'+f'Content-Length: {len(b)}\r\n\r\n'.encode()+b+b'\r\n')
                await asyncio.sleep(max(.001,1/fps-(time.monotonic()-st)))
        except (ConnectionResetError,BrokenPipeError,asyncio.CancelledError): pass
        return resp
    async def debug_config(self,r): return web.json_response({'enabled':self.debug})
    async def debug_client(self,r):
        if not self.debug: raise web.HTTPNotFound()
        self.client_debug.append(await r.json()); return web.json_response({'ok':True})
    async def debug_dump(self,r): return web.json_response({'events':list(self.client_debug)})
    async def shutdown(self,app):
        for t in list(self.tasks):t.cancel()
        await asyncio.gather(*(p.close() for p in list(self.pcs)),return_exceptions=True)
    def app(self):
        a=web.Application(client_max_size=2*1024*1024); a.router.add_get('/',self.index); a.router.add_get('/{name:camera|viewer}',self.page)
        a.router.add_post('/api/offer/camera',self.offer_camera); a.router.add_post('/api/offer/viewer',self.offer_viewer); a.router.add_get('/api/status',self.status); a.router.add_get('/api/detections/{cam_id}',self.detections); a.router.add_get('/api/frame/{cam_id}',self.snapshot); a.router.add_get('/api/mjpeg/{cam_id}',self.mjpeg); a.router.add_get('/api/debug/config',self.debug_config); a.router.add_post('/api/debug/client',self.debug_client); a.router.add_get('/api/debug/dump',self.debug_dump); a.on_shutdown.append(self.shutdown); return a

def tls_context(cert,key):
    c=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.minimum_version=ssl.TLSVersion.TLSv1_2; c.load_cert_chain(cert,key); return c
def detect_cert(root):
    certs=list(root.glob('*.crt'))+list(root.glob('*.pem')); keys=list(root.glob('*.key'))
    for cert in certs:
        for key in keys:
            if key.stem==cert.stem:return str(cert),str(key)
    return (str(certs[0]),str(keys[0])) if certs and keys else (None,None)
if __name__=='__main__':
    p=argparse.ArgumentParser(description='MaturAI Hub WebRTC adaptativo')
    p.add_argument('--host',default='127.0.0.1',help='Endereco local do hub; use 127.0.0.1 com cloudflared')
    p.add_argument('--port',type=int,default=8080,help='Porta HTTP/HTTPS local')
    p.add_argument('--fps',type=int,default=5)
    p.add_argument('--delay-ms',type=int,default=180)
    p.add_argument('--cert',help='Certificado TLS opcional')
    p.add_argument('--key',help='Chave TLS opcional')
    p.add_argument('-v','--verbose',action='store_true')
    p.add_argument('--debug',action='store_true')
    p.add_argument('--model',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.35)
    p.add_argument('--detect-fps',type=int,default=5)
    x=p.parse_args()
    logging.basicConfig(level=logging.DEBUG if x.verbose or x.debug else logging.INFO,format='%(asctime)s %(levelname)s %(message)s')

    # TLS e opcional. Quando nao houver certificado, o hub usa HTTP local e o
    # cloudflared fornece o HTTPS publico e o certificado confiavel no navegador.
    cert,key=(x.cert,x.key) if x.cert and x.key else detect_cert(ROOT)
    ssl_context=None
    if cert and key:
        try:
            ssl_context=tls_context(cert,key)
        except Exception as exc:
            LOG.warning('Certificado local ignorado (%s). Iniciando em HTTP para uso com cloudflared.',exc)
    elif x.cert or x.key:
        LOG.warning('--cert e --key precisam ser usados juntos. Iniciando em HTTP.')

    detector=YoloDetector(x.model,x.device,x.imgsz,x.conf)
    protocol='HTTPS' if ssl_context else 'HTTP'
    LOG.info('MaturAI em %s://%s:%s',protocol.lower(),x.host,x.port)
    if not ssl_context:
        LOG.info('Link publico: cloudflared tunnel --url http://%s:%s',x.host,x.port)
    web.run_app(
        Hub(x.delay_ms,x.fps,detector,x.detect_fps,x.debug).app(),
        host=x.host,
        port=x.port,
        ssl_context=ssl_context,
        access_log=None
    )
