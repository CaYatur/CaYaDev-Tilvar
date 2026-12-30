# -*- coding: utf-8 -*-
"""Tilvar.bat için port denetimi.

Çıkış kodları:
    0   port boş, sunucu başlatılabilir
    10  portta zaten bir Tilvar sunucusu var (tarayıcı ona bağlanır)
    11  port başka bir program tarafından kullanılıyor
"""
import json
import socket
import sys
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860

s = socket.socket()
s.settimeout(1.5)
try:
    s.connect(("127.0.0.1", port))
    acik = True
except OSError:
    acik = False
finally:
    s.close()

if not acik:
    sys.exit(0)

try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bilgi", timeout=3) as r:
        d = json.load(r)
    if isinstance(d, dict) and "bilgi" in d and "dosyalar" in d:
        sys.exit(10)
except Exception:
    pass
sys.exit(11)
