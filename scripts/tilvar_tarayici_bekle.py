# -*- coding: utf-8 -*-
"""Sunucu hazır olunca (/api/bilgi yanıt verince) tarayıcıyı açar. Sabit bekleme yoktur.

Kullanım: python tilvar_tarayici_bekle.py [port] [izlenen_pid]
izlenen_pid verilirse ve o süreç kapanırsa tarayıcı açılmadan çıkılır.
"""
import ctypes
import json
import os
import sys
import time
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
pid = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None
adres = f"http://127.0.0.1:{port}"


def surec_yasiyor(p):
    if not p or os.name != "nt":
        return True
    h = ctypes.windll.kernel32.OpenProcess(0x00100000, False, p)   # SYNCHRONIZE
    if not h:
        return False
    try:
        return ctypes.windll.kernel32.WaitForSingleObject(h, 0) != 0   # 0 = süreç bitmiş
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


basla = time.time()
while time.time() - basla < 600:          # en fazla 10 dk (yavaş disk / CPU)
    try:
        d = json.load(urllib.request.urlopen(adres + "/api/bilgi", timeout=2))
        if isinstance(d, dict) and "bilgi" in d:
            os.startfile(adres)          # model yüklenemediyse arayüz hatayı kendisi gösterir
            break
    except Exception:
        pass
    if not surec_yasiyor(pid):
        break
    time.sleep(0.4)
