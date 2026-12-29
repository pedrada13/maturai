V6 corrige o reset de resolucao: applyConstraints agora reaplica width/height junto do FPS. Abertura usa fallback exact -> ideal -> default e registra cada falha no --debug.

python hub.py --model best.pt --device 0 --imgsz 640 --detect-fps 10 --fps 10 --delay-ms 150 --port 8443
