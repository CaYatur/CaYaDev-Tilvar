# -*- coding: utf-8 -*-
"""ONNX Runtime fp32 motoru (CPU). kv_onbellek.KVOnbellek ile aynı arayüz: ileri(yeni) -> son konum logitleri.

Model scripts/onnx_aktar.py ile aktarılır (KV önbellek giriş/çıkışlı). Yalnız float32 kullanılır.
"""
import os

import numpy as np
import torch


class OnnxKV:
    def __init__(self, motor):
        self.motor = motor
        self.sifirla()

    def sifirla(self):
        self.past = None
        self.n = 0

    def ileri(self, yeni):
        yeni = list(yeni)
        m = self.motor
        if self.n + len(yeni) > m.block_size:
            # pencere doldu: son block_size tokenla baştan (KVOnbellek ile aynı davranış için tüm geçmiş gerekir)
            yeni = (self.gecmis + yeni)[-m.block_size:]
            self.past, self.n = None, 0
            self.gecmis = []
        self.gecmis = getattr(self, "gecmis", []) + yeni
        p0 = self.n
        L = m.katman
        if self.past is None:
            past = [np.zeros((1, m.kafa, 0, m.kafa_boyu), dtype=np.float32) for _ in range(2 * L)]
        else:
            past = self.past
        girdi = {"input_ids": np.array([yeni], dtype=np.int64),
                 "position_ids": np.arange(p0, p0 + len(yeni), dtype=np.int64)}
        for ad, p in zip(m.gecmis_adlar, past):
            girdi[ad] = p
        cikti = m.oturum.run(None, girdi)
        self.past = cikti[1:]
        self.n = p0 + len(yeni)
        return torch.from_numpy(np.asarray(cikti[0], dtype=np.float32))


class OnnxMotor:
    def __init__(self, yol, threads=4):
        import sys
        yerel = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export", "pylib")
        if os.path.isdir(yerel) and yerel not in sys.path:
            sys.path.append(yerel)
        try:
            import onnxruntime as ort
        except ImportError:
            yerel2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pylib")
            if os.path.isdir(yerel2) and yerel2 not in sys.path:
                sys.path.append(yerel2)
            import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.oturum = ort.InferenceSession(yol, so, providers=["CPUExecutionProvider"])
        giris = self.oturum.get_inputs()
        self.gecmis_adlar = [i.name for i in giris if i.name.startswith("past_")]
        self.katman = len(self.gecmis_adlar) // 2
        self.kafa = 12
        self.kafa_boyu = 80
        self.block_size = 2048
        self.yol = yol

    def yeni_onbellek(self):
        kv = OnnxKV(self)
        kv.gecmis = []
        return kv

