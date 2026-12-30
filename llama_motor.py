# -*- coding: utf-8 -*-
"""llama.cpp motoru (CPU): model llama.dll üzerinden yüklenir, yalnız logitler alınır.

Örnekleme (sıcaklık, top-k, top-p, tekrar cezası, n-gram) tilvar_sunucu.py içindeki kendi kodumuzda yapılır.
Ayrı bir llama-server süreci başlatılmaz.
"""
import ctypes
import os

import numpy as np
import torch


class LlamaKV:
    def __init__(self, motor):
        self.motor = motor
        self.gecmis = []

    def sifirla(self):
        self.gecmis = []
        self.motor.dll.tl_sifirla(self.motor.p)
        self.motor.sahip = self
        self.motor.beslenen = 0

    def ileri(self, yeni):
        m = self.motor
        yeni = list(yeni)
        if m.sahip is not self:
            # başka bir istek araya girdiyse bu isteğin geçmişini yeniden işle
            m.dll.tl_sifirla(m.p)
            m.sahip = self
            yeni = self.gecmis + yeni
            m.beslenen = 0
        if m.beslenen + len(yeni) > m.block_size:
            yeni = (self.gecmis + yeni)[-m.block_size:]
            m.dll.tl_sifirla(m.p)
            m.beslenen = 0
            self.gecmis = []
        self.gecmis = self.gecmis + yeni
        arr = (ctypes.c_int * len(yeni))(*yeni)
        rc = m.dll.tl_ileri(m.p, arr, len(yeni), m.tampon.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"llama.cpp çözümleme hatası: {rc}")
        m.beslenen += len(yeni)
        return torch.from_numpy(m.tampon.copy()).view(1, -1)


class LlamaMotor:
    def __init__(self, gguf, dll_klasor, threads=4, block_size=2048):
        self.block_size = block_size
        dll_klasor = os.path.abspath(dll_klasor)
        self._dizin = os.add_dll_directory(dll_klasor) if hasattr(os, "add_dll_directory") else None
        for ad in ("ggml-base.dll", "ggml.dll", "ggml-cpu.dll", "llama.dll"):
            ctypes.CDLL(os.path.join(dll_klasor, ad))
        self.dll = ctypes.CDLL(os.path.join(dll_klasor, "tilvar_llama_kopru.dll"))
        d = self.dll
        d.tl_yukle.restype = ctypes.c_void_p
        d.tl_yukle.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        d.tl_n_vocab.restype = ctypes.c_int
        d.tl_n_vocab.argtypes = [ctypes.c_void_p]
        d.tl_sifirla.argtypes = [ctypes.c_void_p]
        d.tl_ileri.restype = ctypes.c_int
        d.tl_ileri.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        d.tl_kapat.argtypes = [ctypes.c_void_p]
        self.p = d.tl_yukle(os.path.abspath(gguf).encode("utf-8"), max(1, int(threads)), block_size)
        if not self.p:
            raise RuntimeError(f"GGUF yüklenemedi: {gguf}")
        self.n_vocab = d.tl_n_vocab(self.p)
        self.tampon = np.zeros(self.n_vocab, dtype=np.float32)
        self.sahip = None
        self.beslenen = 0
        self.yol = gguf

    def yeni_onbellek(self):
        kv = LlamaKV(self)
        kv.sifirla()
        return kv
