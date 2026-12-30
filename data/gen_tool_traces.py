# -*- coding: utf-8 -*-
"""
CaYaDev Tilvar - programatik araç/kod izi (tool-use trace) üreteci.

Amaç: WSD soğutma aşamasında (cooldown_mix_json) %1-3 oranında karışacak, DONMUŞ sohbet/araç
şablonuyla (data/CHAT_TEMPLATE.md) birebir uyumlu Türkçe + İngilizce izler üretmek.

Hiçbir dış model/ağırlık/damıtma yoktur; her iz kuralla üretilir ve araç çağrıları GERÇEKTEN
çalıştırılır:
  calc / python_eval      : güvenli AST hesaplayıcı ve kısıtlı exec (sonuçlar gerçek)
  list_files/read_file/grep_files : her iz için rastgele üretilen sanal dosya sisteminde gerçek işlemler
  search_docs             : her iz için üretilen KURGUSAL varlık belgeleri üzerinde gerçek anahtar kelime araması
                            (gerçek dünya bilgisi uydurulmaz; varlık adları sentetiktir)
  unit_convert / date_diff / weekday / date_add : gerçek hesap (datetime, çarpanlar)
  quran_verse             : data/raw_ext/rel_quran_ayat.jsonl üzerinde birebir ayet SORGUSU (uydurma yok)
  weather / convert_currency / set_timer / send_message : belirlenimci KUKLA (stub) sonuçlar (kaynak_id ile)

Dört dal (asistan turunun ilk tokenı, isteğe bağlı <|think|> sonrası): araç çağrısı, <|no_tool|>, <|ask|>, düz cevap.
Çekimser ("bilmiyorum") örneklerin her biri, neredeyse özdeş olumlu bir eşle (aynı istek, eksik araç/bilgi/kaynak
eklenmiş hâli) YAN YANA yazılır.

Kullanım:
    python data/gen_tool_traces.py --tok tokenizer/tilvar_48k.json --out_dir data/tilvar_v48k --target_tokens 45000000
    python data/gen_tool_traces.py --dry 2000        # belirteç yok, yalnız örnek üret + doğrula
Çıktı: <out_dir>/train_tool.bin, val_tool.bin, tool_meta.json ve data/tool_traces_sample.jsonl
"""
import argparse
import ast
import builtins
import contextlib
import datetime
import hashlib
import io
import json
import math
import operator
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------ gerçek araç yürütücüleri
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def _norm(v):
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("not finite")
        if v.is_integer() and abs(v) < 1e15:
            return int(v)
        return round(v, 6)
    return v


def safe_calc(expr):
    """Aritmetik ifadeyi AST ile güvenle değerlendirir; sonuç {"result": ..} veya {"error": ..}."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 12 or abs(a) > 10 ** 6):
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sqrt", "abs", "round")
                and not n.keywords and 1 <= len(n.args) <= 2):
            args = [ev(a) for a in n.args]
            return {"sqrt": math.sqrt, "abs": abs, "round": round}[n.func.id](*args)
        raise ValueError("unsupported expression")
    try:
        v = ev(ast.parse(expr.strip(), mode="eval"))
        return {"result": _norm(v)}
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except Exception:
        return {"error": "invalid expression"}


_SAFE = {n: getattr(builtins, n) for n in
         "abs all any bin bool chr dict divmod enumerate filter float hex int isinstance len list map max min "
         "oct ord pow print range reversed round set sorted str sum tuple zip".split()}


def run_python(code):
    """Kısıtlı yerleşiklerle exec; stdout toplanır, hata varsa 'error' alanı eklenir."""
    out = io.StringIO()
    g = {"__builtins__": dict(_SAFE), "math": math}
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<tool>", "exec"), g, g)
    except Exception as e:  # gerçek hata iletisi iz içinde görünür
        return {"stdout": out.getvalue(), "error": f"{type(e).__name__}: {e}"}
    return {"stdout": out.getvalue()}


def fnum(x, lang):
    """Sayıyı cevap metni için biçimlendirir (TR'de ondalık virgül)."""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) < 1e15):
        s = str(int(x))
    else:
        s = ("%.6f" % x).rstrip("0").rstrip(".")
    return s.replace(".", ",") if lang == "tr" else s


class FS:
    """Sanal dosya sistemi (iz başına üretilir); araçlar bunun üstünde gerçekten çalışır."""
    def __init__(self, files):
        self.files = dict(files)

    def list_files(self, path):
        path = path.rstrip("/")
        pre = path + "/"
        ents = sorted((p[len(pre):], len(c.encode("utf-8"))) for p, c in self.files.items()
                      if p.startswith(pre) and "/" not in p[len(pre):])
        if not ents:
            return {"error": "no such directory: " + path}
        return {"path": path, "entries": [{"name": n, "size": s} for n, s in ents]}

    def read_file(self, path):
        if path not in self.files:
            return {"error": "no such file: " + path}
        return {"path": path, "content": self.files[path]}

    def grep(self, pattern, path):
        if path not in self.files:
            return {"error": "no such file: " + path}
        m = [{"line": i + 1, "text": t} for i, t in enumerate(self.files[path].split("\n")) if pattern in t]
        return {"path": path, "pattern": pattern, "count": len(m), "matches": m[:5]}


# ------------------------------------------------------------------ araç tanımları (şema)
def P(canon, aliases, typ, en, tr, req=True):
    return dict(canon=canon, aliases=aliases, type=typ, en=en, tr=tr, req=req)


TOOLDEFS = {
    "calc": dict(names=["calc", "calculator", "hesapla", "math_eval"],
                 en="Evaluate an arithmetic expression and return the exact result.",
                 tr="Aritmetik bir ifadeyi hesaplar ve sonucu döndürür.",
                 params=[P("expr", ["expr", "expression", "ifade"], "string", "Arithmetic expression, e.g. (12 + 3) * 4",
                           "Aritmetik ifade, ör. (12 + 3) * 4")]),
    "python_eval": dict(names=["python_eval", "run_python", "python", "kod_calistir"],
                        en="Run a short Python snippet and return what it prints.",
                        tr="Kısa bir Python kodunu çalıştırır ve yazdırdığı çıktıyı döndürür.",
                        params=[P("code", ["code", "script", "kod"], "string", "Python source code", "Python kaynak kodu")]),
    "list_files": dict(names=["list_files", "ls", "dosyalari_listele"],
                       en="List the files in a directory.", tr="Bir klasördeki dosyaları listeler.",
                       params=[P("path", ["path", "dir", "dizin"], "string", "Directory path", "Klasör yolu")]),
    "read_file": dict(names=["read_file", "cat", "dosya_oku"],
                      en="Read a text file and return its content.", tr="Bir metin dosyasını okuyup içeriğini döndürür.",
                      params=[P("path", ["path", "file", "dosya"], "string", "File path", "Dosya yolu")]),
    "grep_files": dict(names=["grep_files", "grep", "dosyada_ara"],
                       en="Find lines containing a text in a file.", tr="Bir dosyada metin geçen satırları bulur.",
                       params=[P("pattern", ["pattern", "text", "desen"], "string", "Text to look for", "Aranacak metin"),
                               P("path", ["path", "file", "dosya"], "string", "File path", "Dosya yolu")]),
    "search_docs": dict(names=["search_docs", "web_search", "ara", "search"],
                        en="Search the document index and return the top matching passages as numbered sources.",
                        tr="Belge dizininde arama yapar ve en iyi eşleşen pasajları numaralı kaynak olarak döndürür.",
                        params=[P("query", ["query", "q", "sorgu"], "string", "Search query", "Arama sorgusu")]),
    "quran_verse": dict(names=["quran_verse", "kuran_ayet", "ayet_getir"],
                        en="Look up one verse of the Quran verbatim (surah name or number, verse number).",
                        tr="Kur'an'dan tek bir ayeti birebir getirir (sure adı veya numarası, ayet numarası).",
                        params=[P("surah", ["surah", "sure"], "string", "Surah name or number", "Sure adı veya numarası"),
                                P("ayah", ["ayah", "ayet"], "integer", "Verse number", "Ayet numarası")]),
    "weather": dict(names=["weather", "get_weather", "hava_durumu"],
                    en="Get the current weather for a city.", tr="Bir şehir için güncel hava durumunu getirir.",
                    params=[P("city", ["city", "location", "sehir"], "string", "City name", "Şehir adı")]),
    "currency": dict(names=["convert_currency", "currency", "kur_cevir"],
                     en="Convert an amount between currencies using the current rate.",
                     tr="Güncel kurla bir tutarı para birimleri arasında çevirir.",
                     params=[P("amount", ["amount", "value", "tutar"], "number", "Amount to convert", "Çevrilecek tutar"),
                             P("from", ["from", "source", "kaynak"], "string", "Source currency code", "Kaynak para birimi kodu"),
                             P("to", ["to", "target", "hedef"], "string", "Target currency code", "Hedef para birimi kodu")]),
    "unit_convert": dict(names=["unit_convert", "convert_units", "birim_cevir"],
                         en="Convert a value between units (km, mi, kg, lb, m, ft, l, gal, cm, in, c, f).",
                         tr="Bir değeri birimler arasında çevirir (km, mi, kg, lb, m, ft, l, gal, cm, in, c, f).",
                         params=[P("value", ["value", "amount", "deger"], "number", "Numeric value", "Sayısal değer"),
                                 P("from_unit", ["from_unit", "from", "kaynak_birim"], "string", "Source unit", "Kaynak birim"),
                                 P("to_unit", ["to_unit", "to", "hedef_birim"], "string", "Target unit", "Hedef birim")]),
    "date_diff": dict(names=["date_diff", "days_between", "gun_farki"],
                      en="Number of days between two ISO dates (end minus start).",
                      tr="İki ISO tarih arasındaki gün sayısı (bitiş eksi başlangıç).",
                      params=[P("start", ["start", "from", "baslangic"], "string", "Start date YYYY-MM-DD", "Başlangıç tarihi YYYY-AA-GG"),
                              P("end", ["end", "to", "bitis"], "string", "End date YYYY-MM-DD", "Bitiş tarihi YYYY-AA-GG")]),
    "weekday": dict(names=["weekday", "day_of_week", "haftanin_gunu"],
                    en="Day of the week for an ISO date.", tr="Bir ISO tarihin haftanın hangi günü olduğu.",
                    params=[P("date", ["date", "tarih"], "string", "Date YYYY-MM-DD", "Tarih YYYY-AA-GG")]),
    "date_add": dict(names=["date_add", "add_days", "gun_ekle"],
                     en="Add a number of days (negative to subtract) to an ISO date.",
                     tr="Bir ISO tarihe gün ekler (çıkarmak için negatif).",
                     params=[P("date", ["date", "tarih"], "string", "Date YYYY-MM-DD", "Tarih YYYY-AA-GG"),
                             P("days", ["days", "gun"], "integer", "Days to add", "Eklenecek gün")]),
    "timer": dict(names=["set_timer", "timer", "zamanlayici"],
                  en="Start a countdown timer.", tr="Geri sayım zamanlayıcısı başlatır.",
                  params=[P("minutes", ["minutes", "duration", "dakika"], "integer", "Duration in minutes", "Dakika cinsinden süre")]),
    "message": dict(names=["send_message", "message", "mesaj_gonder"],
                    en="Send a short text message to a contact.", tr="Bir kişiye kısa mesaj gönderir.",
                    params=[P("to", ["to", "contact", "kisi"], "string", "Contact name", "Kişi adı"),
                            P("text", ["text", "body", "metin"], "string", "Message text", "Mesaj metni")]),
}
GROUP = {"calc": "math", "python_eval": "math", "unit_convert": "units", "currency": "units",
         "list_files": "files", "read_file": "files", "grep_files": "files",
         "search_docs": "info", "quran_verse": "info", "weather": "info",
         "date_diff": "dates", "weekday": "dates", "date_add": "dates", "timer": "act", "message": "act"}
# Bir aracın işini başka hangi araç yapabilir? (no_tool örneklerinde bu araçlar listeden dışlanır)
COVERS = {"calc": {"python_eval"}, "unit_convert": {"calc", "python_eval"}, "currency": {"search_docs"},
          "weather": {"search_docs"}, "quran_verse": {"search_docs"},
          "date_diff": {"python_eval"}, "weekday": {"python_eval"}, "date_add": {"python_eval"},
          "timer": set(), "message": set(), "read_file": {"grep_files"}}


class Inst:
    """Bir izde listelenen araç: ad/argüman adları takma ad olabilir; yürütücü kanonik adlarla çalışır."""
    def __init__(self, rng, canon, lang):
        d = TOOLDEFS[canon]
        alias = rng.random() < 0.25
        self.canon = canon
        self.name = rng.choice(d["names"]) if alias else d["names"][0]
        self.argmap = {p["canon"]: (rng.choice(p["aliases"]) if alias else p["aliases"][0]) for p in d["params"]}
        dl = "en" if rng.random() < 0.6 else lang
        props = {self.argmap[p["canon"]]: {"type": p["type"], "description": p[dl]} for p in d["params"]}
        self.spec = {"name": self.name, "description": d[dl],
                     "parameters": {"type": "object", "properties": props,
                                    "required": [self.argmap[p["canon"]] for p in d["params"] if p["req"]]}}
        self.order = [p["canon"] for p in d["params"]]

    def call(self, args):
        return {"name": self.name, "arguments": {self.argmap[k]: args[k] for k in self.order if k in args}}


def build_tools(rng, lang, need=(), avoid_targets=(), n_extra=None, ban=()):
    """need: listede MUTLAKA olacak araçlar; avoid_targets: bu araçlar ve onların yerini tutabilen araçlar listede OLMAZ."""
    banned = set(avoid_targets) | set(ban)
    for t in avoid_targets:
        banned |= COVERS.get(t, set())
    chosen = list(need)
    pool = [c for c in TOOLDEFS if c not in chosen and c not in banned]
    grp = {GROUP[c] for c in list(need) + list(avoid_targets)}
    conf = [c for c in pool if GROUP[c] in grp]
    n = rng.choice([1, 2, 2, 3]) if n_extra is None else n_extra
    ex = []
    if conf and rng.random() < 0.75 and n > 0:
        ex.append(rng.choice(conf))
    rest = [c for c in pool if c not in ex]
    rng.shuffle(rest)
    ex += rest[:max(0, n - len(ex))]
    insts = [Inst(rng, c, lang) for c in chosen + ex]
    rng.shuffle(insts)
    return insts


def by(insts, canon):
    return next(i for i in insts if i.canon == canon)


# ------------------------------------------------------------------ sohbet kurucu (donmuş şablon)
SYS_TR = ["Sen CaYaDev Tilvar'sın. Gerektiğinde listedeki araçları kullan; araç yoksa veya bilmiyorsan bilmiyorum de.",
          "Sen CaYaDev Tilvar'sın. Kısa ve doğru cevap ver. Araçla öğrendiğin şeyi kaynağıyla belirt, emin değilsen bilmiyorum de.",
          "Sen CaYaDev Tilvar'sın. Yalnız listelenen araçları çağırabilirsin. Eksik bilgi varsa kullanıcıya sor.",
          "Sen CaYaDev Tilvar'sın, yardımcı bir asistansın. Uydurma bilgi verme; bilmiyorsan açıkça söyle."]
SYS_EN = ["You are CaYaDev Tilvar. Use the listed tools when needed; if no tool fits or you do not know, say you don't know.",
          "You are CaYaDev Tilvar. Answer briefly and accurately. Cite what you learn from sources; say you don't know if unsure.",
          "You are CaYaDev Tilvar. You may only call the listed tools. Ask the user when information is missing.",
          "You are CaYaDev Tilvar, a helpful assistant. Never invent facts; say so plainly when you don't know."]

THINK = {
    "tr": {"call": ["{t} aracı bu iş için uygun.", "İstek için {t} aracını çağıracağım.", "Gerekli bilgi tamam; {t} ile bakacağım."],
           "no_tool": ["Listedeki araçlar bu isteği karşılamıyor.", "Bu iş için uygun bir araç yok."],
           "ask": ["Eksik bilgi var: {p}.", "Aracı çağırmak için {p} gerekiyor, belirtilmemiş."],
           "text": ["Araç gerekmiyor.", "Bunu doğrudan cevaplayabilirim."],
           "after": ["Sonuç geldi, cevabı yazıyorum.", "Araç sonucuna göre cevaplıyorum."],
           "src": ["Kaynaklara bakıyorum.", "Kaynaklarda bilgi var mı kontrol ediyorum."]},
    "en": {"call": ["The {t} tool fits this request.", "I'll call {t} for this.", "I have what I need; checking with {t}."],
           "no_tool": ["None of the listed tools can do this.", "No suitable tool is listed for this request."],
           "ask": ["Missing information: {p}.", "{p} is required to call the tool but was not given."],
           "text": ["No tool needed.", "I can answer this directly."],
           "after": ["The result is in; writing the answer.", "Answering from the tool result."],
           "src": ["Checking the sources.", "Looking for the fact in the sources."]},
}


def make_system(rng, lang, today=None, force_date=False):
    s = rng.choice(SYS_TR if lang == "tr" else SYS_EN)
    if today is not None and (force_date or rng.random() < 0.5):
        s += (" Bugünün tarihi: " if lang == "tr" else " Today's date: ") + today.isoformat() + "."
    return s


class Conv:
    def __init__(self, rng, lang, insts, system=None, today=None):
        self.rng, self.lang = rng, lang
        if system is None:
            system = make_system(rng, lang, today)
        self.used = []
        self.parts = ["<|bos|><|system|>" + system + "<|end|>\n<|tools|>"
                      + json.dumps([i.spec for i in insts], ensure_ascii=False) + "<|/tools|>"]
        self.first = None      # ilk asistan turunun dalı
        self.n_calls = 0

    def user(self, t):
        self.parts.append("\n<|user|>" + t + "<|end|>")

    def _think(self, kind, force=None, **kw):
        p = 0.3 if force is None else force
        if self.rng.random() < p:
            return "<|think|>" + self.rng.choice(THINK[self.lang][kind]).format(**kw) + "<|/think|>"
        return ""

    def _mark(self, b):
        if self.first is None:
            self.first = b

    def call(self, inst, args):
        self._mark("call")
        self.n_calls += 1
        self.used.append(inst.canon)
        self.parts.append("\n<|assistant|>" + self._think("call", t=inst.name)
                          + "<|tool_call|>" + json.dumps(inst.call(args), ensure_ascii=False) + "<|/tool_call|>")

    def result(self, res):
        s = res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
        self.parts.append("\n<|tool_result|>" + s + "<|/tool_result|>")

    def say(self, text, kind="text"):
        self._mark("answer")
        force = 0.12 if kind == "after" else None
        self.parts.append("\n<|assistant|>" + self._think(kind, force=force) + text + "<|end|>")

    def no_tool(self, text):
        self._mark("no_tool")
        self.parts.append("\n<|assistant|>" + self._think("no_tool") + "<|no_tool|>" + text + "<|end|>")

    def ask(self, text, param=""):
        self._mark("ask")
        self.parts.append("\n<|assistant|>" + self._think("ask", p=param) + "<|ask|>" + text + "<|end|>")

    def text(self):
        return "".join(self.parts)


def cite(i):
    return "<|cite|>%d<|/cite|>" % i


# ------------------------------------------------------------------ tek çağrılık senaryolar (çağır / no_tool / ask eşleri için)
NAMES = ["Ali", "Ayşe", "Mehmet", "Elif", "Can", "Zeynep", "Deniz", "Burak", "Selin", "Emre", "Derya", "Kerem",
         "Alex", "Maya", "Liam", "Nora", "Sam", "Emma", "Noah", "Zoe"]
CITIES = [("Ankara", "Ankara"), ("İzmir", "Izmir"), ("Bursa", "Bursa"), ("Konya", "Konya"), ("Antalya", "Antalya"),
          ("Trabzon", "Trabzon"), ("Paris", "Paris"), ("Berlin", "Berlin"), ("Tokyo", "Tokyo"), ("Madrid", "Madrid"),
          ("Kahire", "Cairo"), ("Lima", "Lima"), ("Roma", "Rome"), ("Viyana", "Vienna"), ("Oslo", "Oslo"), ("Seul", "Seoul")]
CONDS = {"sunny": "güneşli", "cloudy": "bulutlu", "rainy": "yağmurlu", "snowy": "karlı", "windy": "rüzgârlı"}
RATE = {"USD": 1.0, "EUR": 0.92, "TRY": 34.0, "GBP": 0.79, "JPY": 150.0}   # SABİT kukla tablo (gerçek kur değildir)
CUR_NAMES = {"USD": ("dolar", "dollars"), "EUR": ("euro", "euros"), "TRY": ("lira", "liras"),
             "GBP": ("sterlin", "pounds"), "JPY": ("yen", "yen")}
UNITS = {"km": ("kilometre", "kilometers"), "mi": ("mil", "miles"), "kg": ("kilogram", "kilograms"),
         "lb": ("pound", "pounds"), "m": ("metre", "meters"), "ft": ("fit", "feet"), "l": ("litre", "liters"),
         "gal": ("galon", "gallons"), "cm": ("santimetre", "centimeters"), "in": ("inç", "inches"),
         "c": ("°C", "°C"), "f": ("°F", "°F")}
UPAIRS = [("km", "mi"), ("mi", "km"), ("kg", "lb"), ("lb", "kg"), ("m", "ft"), ("ft", "m"), ("l", "gal"),
          ("cm", "in"), ("in", "cm"), ("c", "f"), ("f", "c")]
UFACT = {("km", "mi"): 0.621371, ("mi", "km"): 1.609344, ("kg", "lb"): 2.204623, ("lb", "kg"): 0.453592,
         ("m", "ft"): 3.28084, ("ft", "m"): 0.3048, ("l", "gal"): 0.264172, ("cm", "in"): 0.393701, ("in", "cm"): 2.54}
WD_TR = {"Monday": "Pazartesi", "Tuesday": "Salı", "Wednesday": "Çarşamba", "Thursday": "Perşembe",
         "Friday": "Cuma", "Saturday": "Cumartesi", "Sunday": "Pazar"}
MSG_TR = ["geliyorum", "toplantı saat üçte", "akşam yemeğe gelir misin?", "dosyaları gönderdim", "biraz geç kalacağım"]
MSG_EN = ["on my way", "the meeting is at 3 pm", "are you coming to dinner?", "I sent the files", "I will be a bit late"]


def ch(rng, seq):
    return seq[rng.randrange(len(seq))]


def rand_date(rng, y0=2025, y1=2028):
    d0 = datetime.date(y0, 1, 1)
    return d0 + datetime.timedelta(days=rng.randrange((datetime.date(y1, 12, 31) - d0).days))


def city_name(c, lang):
    return c[0] if lang == "tr" else c[1]


def scn_weather(rng, lang, today, world):
    c = ch(rng, CITIES)
    cn = city_name(c, lang)
    h = int(hashlib.md5(c[0].encode()).hexdigest(), 16) + rng.randrange(10 ** 6)
    t, cond = (h % 38) - 4, list(CONDS)[h // 7 % 5]
    user = ch(rng, ["%s için hava durumu nasıl?", "%s hava kaç derece?", "Şu an %s havası nasıl?", "%s için güncel hava durumunu söyler misin?"]
              if lang == "tr" else ["What's the weather in %s?", "How is the weather in %s right now?", "Give me the current weather for %s.", "Is it cold in %s now?"]) % cn
    miss = [dict(user=ch(rng, ["Hava durumu nasıl?", "Bugün hava nasıl olacak?"] if lang == "tr" else ["What's the weather like?", "How's the weather today?"]),
                 ask="Hangi şehir için bakmamı istersin?" if lang == "tr" else "Which city should I check?",
                 label="şehir" if lang == "tr" else "the city",
                 reply=ch(rng, ["%s için.", "%s."]) % cn)]
    nt = ("Güncel hava durumunu bilmiyorum ve elimdeki araçlarla da öğrenemem." if lang == "tr"
          else "I don't know the current weather, and none of my tools can look it up.")

    def ans(res):
        ct = CONDS[res["condition"]] if lang == "tr" else res["condition"]
        if lang == "tr":
            s = ch(rng, ["%s için şu an hava %s, sıcaklık %d °C.", "%s şu an %s ve %d °C."]) % (cn, ct, res["temp_c"])
        else:
            s = ch(rng, ["It is %s in %s right now, %d °C.", "Right now %s has %s weather at %d °C."])
            s = s % ((ct, cn, res["temp_c"]) if s.startswith("It is") else (cn, ct, res["temp_c"]))
        return s + cite(1)
    return dict(tool="weather", args={"city": c[0]}, user=user, miss=miss, nt=nt, ans=ans,
                run=lambda a: {"city": a["city"], "temp_c": t, "condition": cond, "source_id": 1})


def scn_currency(rng, lang, today, world):
    f, to = rng.sample(list(RATE), 2)
    amt = ch(rng, [5, 10, 20, 25, 50, 100, 120, 250, 500, 750, 1000, 1500, 2500, 5000])
    li = 0 if lang == "tr" else 1
    if rng.random() < 0.5:
        user = (ch(rng, ["%d %s kaç %s eder?", "%d %s kaç %s yapar?"]) % (amt, CUR_NAMES[f][0], CUR_NAMES[to][0]) if lang == "tr"
                else ch(rng, ["How many %s is %d %s?"]) % (CUR_NAMES[to][1], amt, CUR_NAMES[f][1]))
    else:
        user = (ch(rng, ["%d %s tutarını %s cinsine çevir.", "%d %s kaç %s?"]) % (amt, f, to) if lang == "tr"
                else ch(rng, ["Convert %d %s to %s.", "What is %d %s in %s?"]) % (amt, f, to))
    miss = [dict(user=("%d %s kaç eder?" % (amt, CUR_NAMES[f][0])) if lang == "tr" else "How much is %d %s?" % (amt, CUR_NAMES[f][1]),
                 ask="Hangi para birimine çevirmemi istersin?" if lang == "tr" else "Which currency should I convert it to?",
                 label="hedef para birimi" if lang == "tr" else "the target currency",
                 reply=("%s cinsinden." % to) if lang == "tr" else "In %s." % to)]
    nt = ("Güncel döviz kurunu bilmiyorum; elimdeki araçlarla kura bakamam, tahminle yanıtlamak istemem." if lang == "tr"
          else "I don't know the current exchange rate and none of my tools can check it, so I won't guess.")

    def run(a):
        rate = round(RATE[a["to"]] / RATE[a["from"]], 4)
        return {"amount": a["amount"], "from": a["from"], "to": a["to"], "rate": rate,
                "result": round(a["amount"] * RATE[a["to"]] / RATE[a["from"]], 2), "source_id": 1}

    def ans(r):
        if lang == "tr":
            return "%s %s yaklaşık %s %s eder (kur: %s)." % (fnum(r["amount"], lang), r["from"], fnum(r["result"], lang), r["to"], fnum(r["rate"], lang)) + cite(1)
        return "%s %s is about %s %s (rate: %s)." % (fnum(r["amount"], lang), r["from"], fnum(r["result"], lang), r["to"], fnum(r["rate"], lang)) + cite(1)
    return dict(tool="currency", args={"amount": amt, "from": f, "to": to}, user=user, miss=miss, nt=nt, ans=ans, run=run)


def scn_unit(rng, lang, today, world):
    f, to = ch(rng, UPAIRS)
    v = ch(rng, [2, 5, 10, 12, 15, 21, 30, 42, 50, 75, 100, 150, 212, 250, 5.5, 12.5, 37.5, 0, -10, 98.6, 451])
    li = 0 if lang == "tr" else 1
    fn, tn = UNITS[f][li], UNITS[to][li]
    vs = fnum(v, lang)
    user = (ch(rng, ["%s %s kaç %s eder?", "%s %s kaç %s yapar?"]) % (vs, fn, tn) if lang == "tr"
            else ch(rng, ["How many %s is %s %s?"]) % (tn, vs, fn)) if rng.random() < 0.6 else (
        "%s %s değerini %s birimine çevir." % (vs, fn, tn) if lang == "tr" else "Convert %s %s to %s." % (vs, fn, tn))
    miss = [dict(user=("%s %s kaç eder?" % (vs, fn)) if lang == "tr" else "How much is %s %s?" % (vs, fn),
                 ask="Hangi birime çevirmemi istersin?" if lang == "tr" else "Which unit should I convert it to?",
                 label="hedef birim" if lang == "tr" else "the target unit",
                 reply=("%s cinsinden." % tn) if lang == "tr" else "In %s." % tn)]

    def run(a):
        k = (a["from_unit"], a["to_unit"])
        if k == ("c", "f"):
            r = a["value"] * 9 / 5 + 32
        elif k == ("f", "c"):
            r = (a["value"] - 32) * 5 / 9
        else:
            r = a["value"] * UFACT[k]
        return {"value": a["value"], "from_unit": a["from_unit"], "to_unit": a["to_unit"], "result": _norm(round(r, 4))}

    def ans(r):
        if lang == "tr":
            return "%s %s yaklaşık %s %s eder." % (fnum(r["value"], lang), fn, fnum(r["result"], lang), tn)
        return "%s %s is about %s %s." % (fnum(r["value"], lang), fn, fnum(r["result"], lang), tn)
    return dict(tool="unit_convert", args={"value": v, "from_unit": f, "to_unit": to}, user=user, miss=miss, nt=None, ans=ans, run=run)


NT_DATE_TR = "Bunu doğru hesaplayabilecek bir aracım yok ve tahminle yanlış sonuç vermek istemem; bilmiyorum."
NT_DATE_EN = "I have no tool that can compute this reliably and I don't want to guess, so I don't know."


def scn_date_diff(rng, lang, today, world):
    s, e = rand_date(rng), rand_date(rng)
    use_today = rng.random() < 0.3
    if use_today:
        s = today
        user = ("Bugünden %s tarihine kaç gün var?" if lang == "tr" else "How many days from today until %s?") % e.isoformat()
    else:
        user = ("%s ile %s arasında kaç gün var?" if lang == "tr" else "How many days are there between %s and %s?") % (s.isoformat(), e.isoformat())
    miss = [dict(user="İki tarih arasında kaç gün var?" if lang == "tr" else "How many days are there between two dates?",
                 ask="Hangi iki tarih arasını hesaplayayım? (YYYY-AA-GG)" if lang == "tr" else "Which two dates? (YYYY-MM-DD)",
                 label="başlangıç ve bitiş tarihi" if lang == "tr" else "the start and end dates",
                 reply="%s ile %s." % (s.isoformat(), e.isoformat()) if lang == "tr" else "%s and %s." % (s.isoformat(), e.isoformat()))] if not use_today else None

    def run(a):
        return {"start": a["start"], "end": a["end"],
                "days": (datetime.date.fromisoformat(a["end"]) - datetime.date.fromisoformat(a["start"])).days}

    def ans(r):
        if lang == "tr":
            return "%s ile %s arasında %d gün var." % (r["start"], r["end"], r["days"]) if r["days"] >= 0 else \
                "%s tarihi %s tarihinden %d gün önce." % (r["end"], r["start"], -r["days"])
        return "There are %d days between %s and %s." % (r["days"], r["start"], r["end"]) if r["days"] >= 0 else \
            "%s is %d days before %s." % (r["end"], -r["days"], r["start"])
    return dict(tool="date_diff", args={"start": s.isoformat(), "end": e.isoformat()}, user=user, miss=miss,
                nt=NT_DATE_TR if lang == "tr" else NT_DATE_EN, ans=ans, run=run, today=today if use_today else None)


def scn_weekday(rng, lang, today, world):
    d = rand_date(rng)
    user = ch(rng, ["%s tarihi haftanın hangi gününe denk geliyor?", "%s hangi gün?"] if lang == "tr"
              else ["What day of the week is %s?", "Which weekday is %s?"]) % d.isoformat()
    miss = [dict(user="Bir tarih hangi güne denk geliyor?" if lang == "tr" else "Which weekday does a date fall on?",
                 ask="Hangi tarihi soruyorsun? (YYYY-AA-GG)" if lang == "tr" else "Which date? (YYYY-MM-DD)",
                 label="tarih" if lang == "tr" else "the date", reply=d.isoformat() + ".")]

    def run(a):
        return {"date": a["date"], "weekday": datetime.date.fromisoformat(a["date"]).strftime("%A")}

    def ans(r):
        w = WD_TR[r["weekday"]] if lang == "tr" else r["weekday"]
        return ("%s tarihi %s gününe denk geliyor." if lang == "tr" else "%s falls on a %s.") % (r["date"], w)
    return dict(tool="weekday", args={"date": d.isoformat()}, user=user, miss=miss,
                nt=NT_DATE_TR if lang == "tr" else NT_DATE_EN, ans=ans, run=run)


def scn_date_add(rng, lang, today, world):
    d = rand_date(rng)
    n = ch(rng, [7, 10, 14, 30, 45, 60, 90, 100, 120, 180, 365, -7, -30, -45, -90])
    if lang == "tr":
        user = ("%s tarihine %d gün eklersek hangi tarih olur?" % (d.isoformat(), n)) if n > 0 else \
            ("%s tarihinden %d gün öncesi hangi tarih?" % (d.isoformat(), -n))
    else:
        user = ("What date is %d days after %s?" % (n, d.isoformat())) if n > 0 else \
            ("What date is %d days before %s?" % (-n, d.isoformat()))
    miss = [dict(user=("%s tarihine gün eklersek hangi tarih olur?" % d.isoformat()) if lang == "tr" else "What date is some days after %s?" % d.isoformat(),
                 ask="Kaç gün eklemem gerekiyor?" if lang == "tr" else "How many days should I add?",
                 label="gün sayısı" if lang == "tr" else "the number of days",
                 reply=("%d gün." % abs(n)) if lang == "tr" else "%d days." % abs(n))] if n > 0 else None

    def run(a):
        return {"date": (datetime.date.fromisoformat(a["date"]) + datetime.timedelta(days=a["days"])).isoformat()}

    def ans(r):
        return ("Sonuç tarih: %s." if lang == "tr" else "The resulting date is %s.") % r["date"]
    return dict(tool="date_add", args={"date": d.isoformat(), "days": n}, user=user, miss=miss,
                nt=NT_DATE_TR if lang == "tr" else NT_DATE_EN, ans=ans, run=run)


def scn_timer(rng, lang, today, world):
    m = ch(rng, [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 45, 60, 90, 120])
    tid = rng.randrange(1000, 9999)
    user = (ch(rng, ["%d dakikalık bir zamanlayıcı kur.", "%d dakika sonrası için zamanlayıcı başlat."]) if lang == "tr"
            else ch(rng, ["Set a timer for %d minutes.", "Start a %d minute timer."])) % m
    miss = [dict(user="Bir zamanlayıcı kur." if lang == "tr" else "Set a timer.",
                 ask="Kaç dakikalık olsun?" if lang == "tr" else "How many minutes?",
                 label="süre (dakika)" if lang == "tr" else "the duration in minutes",
                 reply=("%d dakika." % m) if lang == "tr" else "%d minutes." % m)]
    nt = "Zamanlayıcı kurabilecek bir araç listede yok; bu yüzden bunu yapamıyorum." if lang == "tr" else \
        "There is no tool in the list that can set a timer, so I can't do that."

    def ans(r):
        return ("%d dakikalık zamanlayıcı kuruldu (no: %d)." if lang == "tr" else "The %d minute timer is set (id: %d).") % (r["minutes"], r["timer_id"])
    return dict(tool="timer", args={"minutes": m}, user=user, miss=miss, nt=nt, ans=ans,
                run=lambda a: {"ok": True, "timer_id": tid, "minutes": a["minutes"]})


def scn_message(rng, lang, today, world):
    to = ch(rng, NAMES)
    txt = ch(rng, MSG_TR if lang == "tr" else MSG_EN)
    mid = rng.randrange(1000, 9999)
    user = ("%s kişisine şu mesajı gönder: %s" % (to, txt)) if lang == "tr" else ch(rng, ["Send %s this message: %s", "Message %s: %s"]) % (to, txt)
    if rng.random() < 0.5:
        miss = [dict(user=("Şu mesajı gönder: %s" % txt) if lang == "tr" else "Send this message: %s" % txt,
                     ask="Mesajı kime göndermemi istersin?" if lang == "tr" else "Who should I send it to?",
                     label="alıcı" if lang == "tr" else "the recipient", reply=("%s kişisine." % to) if lang == "tr" else "To %s." % to)]
    else:
        miss = [dict(user=("%s kişisine mesaj gönder." % to) if lang == "tr" else "Send a message to %s." % to,
                     ask="Mesajın metni ne olsun?" if lang == "tr" else "What should the message say?",
                     label="mesaj metni" if lang == "tr" else "the message text", reply=txt)]
    nt = "Mesaj gönderebilecek bir araç listede yok; bunu yapamıyorum." if lang == "tr" else \
        "No tool in the list can send messages, so I can't do that."

    def ans(r):
        return ("Mesaj %s kişisine gönderildi." if lang == "tr" else "The message was sent to %s.") % to
    return dict(tool="message", args={"to": to, "text": txt}, user=user, miss=miss, nt=nt, ans=ans,
                run=lambda a: {"ok": True, "message_id": mid})


def _calc_item(rng, lang):
    k = rng.randrange(8)
    if k == 0:
        a, b = rng.randint(100, 9999), rng.randint(12, 999)
        return "%d * %d" % (a, b), ("%d × %d kaç eder?" % (a, b)) if lang == "tr" else "What is %d × %d?" % (a, b)
    if k == 1:
        a, b, c = rng.randint(100, 5000), rng.randint(100, 5000), rng.randint(2, 40)
        return "%d + %d * %d" % (a, b, c), ("%d + %d × %d işleminin sonucu nedir?" % (a, b, c)) if lang == "tr" else "Compute %d + %d × %d." % (a, b, c)
    if k == 2:
        a, b, c = rng.randint(100, 3000), rng.randint(100, 3000), rng.randint(3, 25)
        return "(%d + %d) / %d" % (a, b, c), ("(%d + %d) / %d hesapla." % (a, b, c)) if lang == "tr" else "Calculate (%d + %d) / %d." % (a, b, c)
    if k == 3:
        x, p = rng.randint(120, 9000), ch(rng, [8, 10, 12, 15, 18, 20, 25])
        if rng.random() < 0.5:
            return "%d * (1 + %d / 100)" % (x, p), (("Fiyatı %d TL olan bir ürüne %%%d zam gelirse yeni fiyat kaç TL olur?" % (x, p)) if lang == "tr"
                                                  else "A product costs %d and gets a %d%% price increase. What is the new price?" % (x, p))
        return "%d * (1 - %d / 100)" % (x, p), (("Fiyatı %d TL olan ürüne %%%d indirim yapılırsa kaç TL ödenir?" % (x, p)) if lang == "tr"
                                              else "An item costs %d and is discounted by %d%%. What do you pay?" % (x, p))
    if k == 4:
        nums = [rng.randint(100, 999) for _ in range(rng.choice([3, 4, 5]))]
        e = "(" + " + ".join(map(str, nums)) + ") / %d" % len(nums)
        lst = ", ".join(map(str, nums))
        return e, ("%s sayılarının ortalaması kaçtır?" % lst) if lang == "tr" else "What is the average of %s?" % lst
    if k == 5:
        v, t = rng.randint(95, 190), ch(rng, [2, 3, 4, 5, 6, 7, 2.5, 3.5, 4.5])
        return "%d * %s" % (v, t), (("Saatte %d km hızla giden bir araç %s saatte kaç km yol alır?" % (v, fnum(t, lang))) if lang == "tr"
                                    else "A car going %d km/h travels for %s hours. How many km does it cover?" % (v, fnum(t, lang)))
    if k == 6:
        a, b = rng.randint(1000, 99999), rng.randint(7, 97)
        return "%d / %d" % (a, b), ("%d sayısını %d sayısına böl." % (a, b)) if lang == "tr" else "Divide %d by %d." % (a, b)
    a = rng.randint(13, 99)
    return "%d ** 2 + %d ** 2" % (a, a + 1), ("%d ve %d sayılarının karelerinin toplamı kaçtır?" % (a, a + 1)) if lang == "tr" else "What is the sum of the squares of %d and %d?" % (a, a + 1)


def scn_calc(rng, lang, today, world):
    if rng.random() < 0.06:
        b = rng.randint(3, 99)
        a = rng.randint(100, 9999)
        expr = "%d / (%d - %d)" % (a, b, b)
        user = ("%d sayısını (%d - %d) değerine böl." % (a, b, b)) if lang == "tr" else "Divide %d by (%d - %d)." % (a, b, b)
    else:
        expr, user = _calc_item(rng, lang)
    miss = [dict(user=ch(rng, ["Şu işlemi hesapla.", "Bir hesap yapar mısın?"]) if lang == "tr" else ch(rng, ["Please calculate this for me.", "Can you do a calculation?"]),
                 ask="Hangi işlemi hesaplamamı istersin?" if lang == "tr" else "Which calculation should I do?",
                 label="işlem" if lang == "tr" else "the expression", reply=user)]

    def ans(r):
        if "error" in r:
            return ("Bu işlem tanımsız: sıfıra bölme hatası verdi." if lang == "tr" else "That is undefined: it divides by zero.")
        s = fnum(r["result"], lang)
        if lang == "tr":
            return ch(rng, ["Sonuç: %s.", "Hesapladım: %s.", "Cevap %s."]) % s
        return ch(rng, ["The result is %s.", "That comes to %s.", "Answer: %s."]) % s
    return dict(tool="calc", args={"expr": expr}, user=user, miss=miss, nt=None, ans=ans, run=lambda a: safe_calc(a["expr"]))


def _gen_fs(rng, lang):
    base = ch(rng, ["proje", "belgeler", "notlar", "project", "docs", "work"])
    files = {}
    port, host = ch(rng, [3000, 5000, 8000, 8080, 9090, 5432]), ch(rng, ["localhost", "10.0.0.5", "db.local"])
    files[base + "/ayarlar.json"] = json.dumps({"host": host, "port": port, "debug": ch(rng, [True, False])})
    n = rng.randint(2, 4)
    rows = ["urun,adet,fiyat"]
    for nm in rng.sample(["kalem", "defter", "silgi", "kitap", "çanta", "lamba"], n):
        rows.append("%s,%d,%s" % (nm, rng.randint(2, 40), ch(rng, ["12.5", "8", "45", "19.9", "120", "6.75"])))
    files[base + "/satis.csv"] = "\n".join(rows)
    days = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma"] if lang == "tr" else ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    files[base + "/notlar.txt"] = "\n".join(
        [("Toplantı %s günü saat %d:00." if lang == "tr" else "Meeting on %s at %d:00.") % (ch(rng, days), rng.randint(9, 17)),
         ("Rapor %s gününe kadar teslim edilecek." if lang == "tr" else "The report is due by %s.") % ch(rng, days)])
    lv = ["INFO", "INFO", "WARN", "ERROR"]
    files[base + "/log.txt"] = "\n".join("2026-03-%02d %02d:%02d %s %s" % (rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), ch(rng, lv), ch(rng, ["servis başladı", "bağlantı kesildi", "yedek alındı", "disk dolu", "istek tamamlandı"]))
                                    for _ in range(rng.randint(5, 8)))
    return base, FS(files)


def scn_read_file(rng, lang, today, world):
    base, fs = _gen_fs(rng, lang)
    name = ch(rng, ["ayarlar.json", "notlar.txt"])
    path = base + "/" + name
    user = (ch(rng, ["%s dosyasında ne yazıyor?", "%s dosyasını oku."]) if lang == "tr" else ch(rng, ["What does %s say?", "Read the file %s."])) % path
    miss = [dict(user="Dosyayı oku." if lang == "tr" else "Read the file.",
                 ask="Hangi dosyayı okumamı istersin?" if lang == "tr" else "Which file should I read?",
                 label="dosya yolu" if lang == "tr" else "the file path", reply=path + ".")]
    nt = "Dosyalara erişebilecek bir araç listede yok; içeriğini bilmiyorum." if lang == "tr" else \
        "No tool in the list can access files, so I don't know what it contains."

    def ans(r):
        if "error" in r:
            return ("Dosya bulunamadı." if lang == "tr" else "The file was not found.")
        return ("%s dosyasının içeriği:\n%s" if lang == "tr" else "Contents of %s:\n%s") % (r["path"], r["content"])
    return dict(tool="read_file", args={"path": path}, user=user, miss=miss, nt=nt, ans=ans,
                run=lambda a: fs.read_file(a["path"]))


_QURAN = None


def load_quran(path):
    global _QURAN
    if _QURAN is not None:
        return _QURAN
    rows, names = [], {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            o = json.loads(line)
            names.setdefault(o["surah_tr"], set()).add(o["surah"])
            if 20 <= len(o.get("tr_elmalili") or "") <= 240 and 20 <= len(o.get("en_pickthall") or "") <= 240:
                rows.append(o)
    ok = {n for n, s in names.items() if len(s) == 1}
    _QURAN = [r for r in rows if r["surah_tr"] in ok]
    return _QURAN


def _fold(s):
    return "".join(c for c in s.lower().replace("ı", "i") if c.isalnum())


def quran_lookup(rows_all, surah, ayah):
    for r in rows_all:
        if (str(r["surah"]) == str(surah) or _fold(r["surah_tr"]) == _fold(str(surah))) and r["ayah"] == ayah:
            return {"ref": r["ref"], "surah": r["surah_tr"], "ayah": r["ayah"], "tr": r["tr_elmalili"], "en": r["en_pickthall"],
                    "translators": "tr: Elmalılı Muhammed Hamdi Yazır; en: Pickthall"}
    return {"error": "verse not found"}


def scn_quran(rng, lang, today, world):
    rows = world["quran"]
    if not rows:
        return None
    r = ch(rng, rows)
    sn = r["surah_tr"]
    user = (ch(rng, ["%s suresi %d. ayet ne diyor?", "%s suresinin %d. ayetini yazar mısın?"]) if lang == "tr"
            else ch(rng, ["Quote verse %d of surah %s.", "What does verse %d of surah %s say?"]))
    user = user % ((sn, r["ayah"]) if lang == "tr" else (r["ayah"], sn))
    miss = [dict(user=("%s suresinden bir ayet getir." % sn) if lang == "tr" else "Quote a verse from surah %s." % sn,
                 ask="Kaçıncı ayeti istiyorsun?" if lang == "tr" else "Which verse number do you want?",
                 label="ayet numarası" if lang == "tr" else "the verse number", reply=("%d. ayet." % r["ayah"]) if lang == "tr" else "Verse %d." % r["ayah"])]
    nt = ("Ayeti hafızamdan yazarsam yanlış alıntı riski olur; doğrulayabileceğim bir aracım yok. Bilmiyorum, birebir ifadesi için güvenilir bir meale veya mushafa bakmanı öneririm."
          if lang == "tr" else
          "If I wrote the verse from memory I could misquote it, and I have no tool to verify it. I don't know the exact wording; please check a trusted translation or the Quran itself.")

    def ans(res):
        if "error" in res:
            return "Bu ayeti bulamadım." if lang == "tr" else "I could not find that verse."
        if lang == "tr":
            return "%s Suresi, %d. ayet (Elmalılı meali): \"%s\"" % (res["surah"], res["ayah"], res["tr"])
        return "Surah %s, verse %d (Pickthall): \"%s\"" % (res["surah"], res["ayah"], res["en"])
    return dict(tool="quran_verse", args={"surah": sn, "ayah": r["ayah"]}, user=user, miss=miss, nt=nt, ans=ans,
                run=lambda a: quran_lookup(rows, a["surah"], a["ayah"]), religious=True)


SINGLES = {"weather": scn_weather, "currency": scn_currency, "unit_convert": scn_unit, "date_diff": scn_date_diff,
           "weekday": scn_weekday, "date_add": scn_date_add, "timer": scn_timer, "message": scn_message,
           "calc": scn_calc, "read_file": scn_read_file, "quran_verse": scn_quran}


# ------------------------------------------------------------------ Python kod senaryoları (gerçekten çalıştırılır)
WORDS_TR = ["masa", "kitap", "deniz", "güneş", "yıldız", "bulut", "orman", "köprü", "kapı", "çiçek", "pencere", "sabah"]
WORDS_EN = ["table", "book", "ocean", "sun", "star", "cloud", "forest", "bridge", "door", "flower", "window", "morning"]
PAL_TR, PAL_EN = ["kayak", "ana", "ele", "aha", "radar", "level"], ["radar", "level", "civic", "refer", "noon", "kayak"]


def snippet(rng, lang):
    k = rng.randrange(11)
    tr = lang == "tr"
    if k == 0:
        n = rng.randint(20, 600)
        return dict(code="print(sum(i * i for i in range(1, %d + 1)))" % n,
                    user=("1 ile %d arasındaki (dahil) sayıların karelerinin toplamı kaçtır?" % n) if tr else "What is the sum of the squares of the integers from 1 to %d?" % n,
                    ans=lambda o: ("Toplam %s." if tr else "The sum is %s.") % o[0])
    if k == 1:
        n = rng.randint(50, 3000)
        return dict(code="n = %d\nprimes = [p for p in range(2, n) if all(p %% d for d in range(2, int(p ** 0.5) + 1))]\nprint(len(primes))" % n,
                    user=("%d sayısından küçük kaç asal sayı vardır?" % n) if tr else "How many primes are there below %d?" % n,
                    ans=lambda o: (("%d sayısından küçük %s asal sayı var." % (n, o[0])) if tr else "There are %s primes below %d." % (o[0], n)))
    if k == 2:
        n = rng.randint(15, 90)
        return dict(code="a, b = 1, 1\nfor _ in range(%d - 2):\n    a, b = b, a + b\nprint(b)" % n,
                    user=("%d. Fibonacci sayısı kaçtır? (F1 = F2 = 1)" % n) if tr else "What is the %dth Fibonacci number? (F1 = F2 = 1)" % n,
                    ans=lambda o: (("%d. Fibonacci sayısı %s." % (n, o[0])) if tr else "The %dth Fibonacci number is %s." % (n, o[0])))
    if k == 3:
        n = rng.randint(10, 45)
        return dict(code="print(sum(int(c) for c in str(math.factorial(%d))))" % n,
                    user=("%d! sayısının rakamları toplamı kaçtır?" % n) if tr else "What is the sum of the digits of %d!?" % n,
                    ans=lambda o: (("%d! sayısının rakamları toplamı %s." % (n, o[0])) if tr else "The digit sum of %d! is %s." % (n, o[0])))
    if k == 4:
        a, b = rng.randint(120, 9999), rng.randint(120, 9999)
        return dict(code="a, b = %d, %d\ng = math.gcd(a, b)\nprint(g, a * b // g)" % (a, b),
                    user=("%d ve %d sayılarının EBOB ve EKOK değerlerini bul." % (a, b)) if tr else "Find the GCD and LCM of %d and %d." % (a, b),
                    ans=lambda o: (("EBOB %s, EKOK %s." % tuple(o[0].split())) if tr else "GCD %s, LCM %s." % tuple(o[0].split())))
    if k == 5:
        ws = rng.sample(PAL_TR if tr else PAL_EN, 2) + rng.sample(WORDS_TR if tr else WORDS_EN, 3)
        rng.shuffle(ws)
        lst = ", ".join(ws)
        return dict(code="words = %s\nprint([w for w in words if w == w[::-1]])" % json.dumps(ws, ensure_ascii=False),
                    user=("Şu kelimelerden hangileri palindromdur: %s?" % lst) if tr else "Which of these words are palindromes: %s?" % lst,
                    ans=lambda o: (("Palindrom olanlar: %s." % o[0]) if tr else "The palindromes are: %s." % o[0]))
    if k == 6:
        ws = rng.sample(WORDS_TR if tr else WORDS_EN, rng.randint(5, 8))
        s, letter = " ".join(ws), ch(rng, list("aeiou"))
        return dict(code="s = %s\nprint(s.count(%s))" % (json.dumps(s, ensure_ascii=False), json.dumps(letter)),
                    user=("\"%s\" cümlesinde '%s' harfi kaç kez geçiyor?" % (s, letter)) if tr else "How many times does the letter '%s' appear in \"%s\"?" % (letter, s),
                    ans=lambda o: (("'%s' harfi %s kez geçiyor." % (letter, o[0])) if tr else "The letter '%s' appears %s times." % (letter, o[0])))
    if k == 7:
        nums = [rng.randint(3, 999) for _ in range(rng.randint(6, 9))]
        lst = ", ".join(map(str, nums))
        return dict(code="nums = %s\nnums.sort()\nprint(nums)\nprint(sum(nums) / len(nums))" % json.dumps(nums),
                    user=("Şu sayıları küçükten büyüğe sırala ve ortalamasını bul: %s" % lst) if tr else "Sort these numbers ascending and find their mean: %s" % lst,
                    ans=lambda o: (("Sıralı liste: %s. Ortalama: %s." % (o[0], fnum(round(float(o[1]), 2), "tr"))) if tr else "Sorted: %s. Mean: %s." % (o[0], fnum(round(float(o[1]), 2), "en"))))
    if k == 8:
        n = rng.randint(100, 99999)
        base, fn = ch(rng, [("bin", "ikilik"), ("hex", "onaltılık")]), None
        if base[0] == "bin":
            return dict(code="print(bin(%d)[2:])" % n,
                        user=("%d sayısının ikilik tabandaki karşılığı nedir?" % n) if tr else "What is %d in binary?" % n,
                        ans=lambda o: (("%d sayısı ikilik tabanda %s olarak yazılır." % (n, o[0])) if tr else "%d in binary is %s." % (n, o[0])))
        return dict(code="print(hex(%d)[2:])" % n,
                    user=("%d sayısının onaltılık tabandaki karşılığı nedir?" % n) if tr else "What is %d in hexadecimal?" % n,
                    ans=lambda o: (("%d sayısı onaltılık tabanda %s olarak yazılır." % (n, o[0])) if tr else "%d in hexadecimal is %s." % (n, o[0])))
    if k == 9:
        a = rng.randint(1600, 2000)
        b = a + rng.randint(20, 300)
        return dict(code="print(sum(1 for y in range(%d, %d + 1) if y %% 4 == 0 and (y %% 100 != 0 or y %% 400 == 0)))" % (a, b),
                    user=("%d ile %d yılları arasında (dahil) kaç artık yıl vardır?" % (a, b)) if tr else "How many leap years are there from %d to %d inclusive?" % (a, b),
                    ans=lambda o: (("%d–%d arasında %s artık yıl var." % (a, b, o[0])) if tr else "There are %s leap years between %d and %d." % (o[0], a, b)))
    n = rng.randint(20, 400)
    return dict(code="n = %d\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n %% 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps)" % n,
                user=("%d sayısından başlayıp Collatz kuralıyla 1 değerine kaç adımda inilir?" % n) if tr else "Starting from %d, how many Collatz steps does it take to reach 1?" % n,
                ans=lambda o: (("%d sayısı %s adımda 1 değerine iner." % (n, o[0])) if tr else "%d reaches 1 in %s steps." % (n, o[0])))


ERR_CODES = ["print(10 / (3 - 3))", "print(int('abc'))", "items = [1, 2, 3]\nprint(items[5])", "print(undefined_value + 1)", "print('a' + 1)"]


def unit_python(rng, lang, world, today):
    tr = lang == "tr"
    insts = build_tools(rng, lang, need=["python_eval"])
    py = by(insts, "python_eval")
    c = Conv(rng, lang, insts)
    r = rng.random()
    if r < 0.12:
        code = ch(rng, ERR_CODES)
        c.user(("Şu kodu çalıştırıp çıktısını söyle:\n" if tr else "Run this code and tell me its output:\n") + "```python\n" + code + "\n```")
        c.call(py, {"code": code})
        res = run_python(code)
        c.result(res)
        c.say(("Kod çalışırken hata verdi: %s" if tr else "The code failed with an error: %s") % res["error"], "after")
        return [(c, "py")]
    sn = snippet(rng, lang)
    if r < 0.4:
        c.user(("Şu kodu çalıştırıp çıktısını söyle:\n" if tr else "Run this code and tell me its output:\n") + "```python\n" + sn["code"] + "\n```")
    else:
        c.user(sn["user"])
    c.call(py, {"code": sn["code"]})
    res = run_python(sn["code"])
    c.result(res)
    if "error" in res:
        return []
    o = res["stdout"].strip().split("\n")
    if r < 0.4:
        c.say(("Kod şunu yazdırdı:\n%s" if tr else "The code printed:\n%s") % res["stdout"].strip(), "after")
    else:
        c.say(sn["ans"](o), "after")
    return [(c, "py")]


# ------------------------------------------------------------------ dosya senaryoları (çok adımlı, gerçek)
def unit_files(rng, lang, world, today):
    tr = lang == "tr"
    base, fs = _gen_fs(rng, lang)
    kind = ch(rng, ["list", "config", "csv", "grep", "grep"])
    if kind == "list":
        insts = build_tools(rng, lang, need=["list_files"])
        c = Conv(rng, lang, insts)
        c.user((ch(rng, ["%s klasöründeki dosyaları listele.", "%s klasöründe hangi dosyalar var?"]) if tr else ch(rng, ["List the files in %s.", "Which files are in the %s folder?"])) % base)
        c.call(by(insts, "list_files"), {"path": base})
        res = fs.list_files(base)
        c.result(res)
        names = ", ".join(e["name"] for e in res["entries"])
        c.say(("%s klasöründe %d dosya var: %s." if tr else "The %s folder has %d files: %s.") % (base, len(res["entries"]), names), "after")
        return [(c, "files")]
    if kind == "config":
        insts = build_tools(rng, lang, need=["read_file"])
        c = Conv(rng, lang, insts)
        path, key = base + "/ayarlar.json", ch(rng, ["port", "host", "debug"])
        c.user(("%s dosyasındaki %s değeri nedir?" if tr else "What is the %s value in %s?") % ((path, key) if tr else (key, path)))
        c.call(by(insts, "read_file"), {"path": path})
        res = fs.read_file(path)
        c.result(res)
        val = json.loads(res["content"])[key]
        vs = json.dumps(val).lower() if isinstance(val, bool) else str(val)
        c.say(("%s dosyasında %s değeri %s." if tr else "In %s the %s value is %s.") % (path, key, vs), "after")
        return [(c, "files")]
    if kind == "csv":
        insts = build_tools(rng, lang, need=["read_file", "calc"], ban=["python_eval"])
        c = Conv(rng, lang, insts)
        path = base + "/satis.csv"
        c.user(("%s dosyasındaki ürünlerin toplam tutarı (adet × fiyat) kaç?" if tr else "What is the total amount (quantity × price) of the items in %s?") % path)
        c.call(by(insts, "read_file"), {"path": path})
        res = fs.read_file(path)
        c.result(res)
        rows = [l.split(",") for l in res["content"].split("\n")[1:]]
        expr = " + ".join("%s * %s" % (r[1], r[2]) for r in rows)
        c.call(by(insts, "calc"), {"expr": expr})
        cr = safe_calc(expr)
        c.result(cr)
        c.say(("Toplam tutar %s." if tr else "The total amount is %s.") % fnum(cr["result"], lang), "after")
        return [(c, "files")]
    insts = build_tools(rng, lang, need=["grep_files"])
    c = Conv(rng, lang, insts)
    path, pat = base + "/log.txt", ch(rng, ["ERROR", "WARN"])
    c.user(("%s dosyasında kaç %s satırı var?" if tr else "How many %s lines are in %s?") % ((path, pat) if tr else (pat, path)))
    c.call(by(insts, "grep_files"), {"pattern": pat, "path": path})
    res = fs.grep(pat, path)
    c.result(res)
    if res["count"]:
        first = res["matches"][0]
        c.say(("%s dosyasında %d adet %s satırı var. İlki %d. satırda: %s" if tr else "There are %d %s lines in %s. The first is on line %d: %s")
              % ((path, res["count"], pat, first["line"], first["text"]) if tr else (res["count"], pat, path, first["line"], first["text"])), "after")
    else:
        c.say(("%s dosyasında %s içeren satır yok." if tr else "There are no %s lines in %s.") % ((path, pat) if tr else (pat, path)), "after")
    return [(c, "files")]


# ------------------------------------------------------------------ kurgusal varlık belgeleri + arama (kaynak/atıf)
def syl_name(rng):
    s = "".join(ch(rng, list("bdgkmnprstvzlh")) + ch(rng, ["a", "e", "i", "o", "u", "a", "e", "o"]) for _ in range(rng.randint(2, 3)))
    return (s + ch(rng, ["", "", "n", "r", "l", "k", "s", "m"])).capitalize()


def A(key, lo, hi, doc, q, ans, qry, kw, cmp=None, vg=None):
    return dict(key=key, lo=lo, hi=hi, doc=doc, q=q, ans=ans, qry=qry, kw=kw, cmp=cmp, vg=vg)


KINDS = {
    "company": dict(suffix=(["Sistemleri", "Teknoloji", "Enerji"], ["Systems", "Dynamics", "Labs"]), attrs=[
        A("founded", 1950, 2019, ("%s, %s yılında kuruldu.", "%s was founded in %s."),
          (["%s hangi yılda kuruldu?", "%s kaç yılında kuruldu?"], ["In what year was %s founded?", "When was %s founded?"]),
          ("%s %s yılında kuruldu.", "%s was founded in %s."), ("%s kuruluş yılı", "%s founding year"), ("kuruluş yılı", "founding year"),
          cmp=("early", "{W} daha önce kuruldu", "{W} was founded earlier")),
        A("hq", 0, 0, ("%s şirketinin merkezi %s şehrindedir.", "%s is headquartered in %s."),
          (["%s şirketinin merkezi hangi şehirdedir?"], ["Where is %s headquartered?"]),
          ("%s şirketinin merkezi %s şehrindedir.", "%s is headquartered in %s."), ("%s merkez", "%s headquarters"), ("merkez", "headquarters"), vg="place"),
        A("staff", 120, 48000, ("%s şirketinde yaklaşık %s kişi çalışır.", "%s employs about %s people."),
          (["%s şirketinde kaç kişi çalışıyor?"], ["How many people work at %s?"]),
          ("%s şirketinde yaklaşık %s kişi çalışıyor.", "%s employs about %s people."), ("%s çalışan sayısı", "%s employees"), ("çalışan sayısı", "employees"),
          cmp=("more", "{W} daha fazla çalışana sahip", "{W} has more employees")),
        A("founder", 0, 0, ("%s şirketinin kurucusu %s.", "%s was founded by %s."),
          (["%s şirketinin kurucusu kimdir?"], ["Who founded %s?"]),
          ("%s şirketinin kurucusu %s.", "%s was founded by %s."), ("%s kurucu", "%s founder"), ("kurucu", "founder"), vg="person")]),
    "city": dict(suffix=([""], [""]), attrs=[
        A("population", 12000, 900000, ("%s şehrinin nüfusu %s kişidir.", "%s has a population of %s."),
          (["%s şehrinin nüfusu kaçtır?"], ["What is the population of %s?"]),
          ("%s şehrinin nüfusu %s kişidir.", "%s has a population of %s."), ("%s nüfus", "%s population"), ("nüfus", "population"),
          cmp=("more", "{W} daha kalabalık", "{W} is more populous")),
        A("elevation", 5, 2400, ("%s şehri deniz seviyesinden %s metre yüksektedir.", "%s lies %s meters above sea level."),
          (["%s şehrinin rakımı kaç metredir?"], ["What is the elevation of %s?"]),
          ("%s şehri deniz seviyesinden %s metre yüksektedir.", "%s lies %s meters above sea level."), ("%s rakım", "%s elevation"), ("rakım", "elevation"),
          cmp=("more", "{W} daha yüksekte", "{W} lies higher")),
        A("cfounded", 800, 1950, ("%s şehri %s yılında kuruldu.", "%s was established in %s."),
          (["%s şehri hangi yılda kuruldu?"], ["When was the city of %s established?"]),
          ("%s şehri %s yılında kuruldu.", "%s was established in %s."), ("%s kuruluş yılı", "%s established year"), ("kuruluş yılı", "established year"),
          cmp=("early", "{W} daha önce kuruldu", "{W} was established earlier"))]),
    "bridge": dict(suffix=(["Köprüsü"], ["Bridge"]), attrs=[
        A("length", 120, 3800, ("%s %s metre uzunluğundadır.", "%s is %s meters long."),
          (["%s kaç metre uzunluğundadır?"], ["How long is %s?"]),
          ("%s %s metre uzunluğundadır.", "%s is %s meters long."), ("%s uzunluk", "%s length"), ("uzunluk", "length"),
          cmp=("more", "{W} daha uzun", "{W} is longer")),
        A("opened", 1930, 2022, ("%s %s yılında trafiğe açıldı.", "%s opened to traffic in %s."),
          (["%s hangi yılda trafiğe açıldı?"], ["In what year did %s open to traffic?"]),
          ("%s %s yılında trafiğe açıldı.", "%s opened to traffic in %s."), ("%s açılış yılı", "%s opening year"), ("açılış yılı", "opening year"),
          cmp=("early", "{W} daha önce açıldı", "{W} opened earlier")),
        A("traffic", 4000, 180000, ("%s üzerinden günde ortalama %s araç geçer.", "About %s vehicles cross %s every day."),
          (["%s üzerinden günde kaç araç geçer?"], ["How many vehicles cross %s per day?"]),
          ("%s üzerinden günde ortalama %s araç geçer.", "About %s vehicles cross %s every day."), ("%s günlük araç", "%s daily vehicles"), ("günlük araç", "daily vehicles"))]),
    "tower": dict(suffix=(["Kulesi"], ["Tower"]), attrs=[
        A("height", 40, 520, ("%s %s metre yüksekliğindedir.", "%s is %s meters tall."),
          (["%s kaç metre yüksekliğindedir?"], ["How tall is %s?"]),
          ("%s %s metre yüksekliğindedir.", "%s is %s meters tall."), ("%s yükseklik", "%s height"), ("yükseklik", "height"),
          cmp=("more", "{W} daha yüksek", "{W} is taller")),
        A("topened", 1900, 2022, ("%s %s yılında halka açıldı.", "%s opened to the public in %s."),
          (["%s hangi yılda halka açıldı?"], ["In what year did %s open to the public?"]),
          ("%s %s yılında halka açıldı.", "%s opened to the public in %s."), ("%s açılış yılı", "%s opening year"), ("açılış yılı", "opening year"),
          cmp=("early", "{W} daha önce açıldı", "{W} opened earlier")),
        A("floors", 8, 90, ("%s %s katlıdır.", "%s has %s floors."),
          (["%s kaç katlıdır?"], ["How many floors does %s have?"]),
          ("%s %s katlıdır.", "%s has %s floors."), ("%s kat sayısı", "%s floors"), ("kat sayısı", "floors"))]),
}


def sent(attr, which, lang, e, v):
    t = attr[which][0 if lang == "tr" else 1]
    if lang == "en" and attr["key"] == "traffic" and which == "doc":
        return t % (v, e)
    if lang == "en" and attr["key"] == "traffic" and which == "ans":
        return t % (v, e)
    return t % (e, v)


def make_entity(rng, lang, kind=None):
    kind = kind or ch(rng, list(KINDS))
    kd = KINDS[kind]
    suf = ch(rng, kd["suffix"][0 if lang == "tr" else 1])
    name = (syl_name(rng) + (" " + suf if suf else "")).strip()
    vals = {}
    for a in kd["attrs"]:
        if a["vg"] == "place":
            vals[a["key"]] = syl_name(rng)
        elif a["vg"] == "person":
            vals[a["key"]] = ch(rng, NAMES) + " " + syl_name(rng)
        else:
            vals[a["key"]] = rng.randint(a["lo"], a["hi"])
    return dict(name=name, kind=kind, vals=vals)


def entity_doc(ent, lang, keys):
    kd = KINDS[ent["kind"]]
    amap = {a["key"]: a for a in kd["attrs"]}
    return " ".join(sent(amap[k], "doc", lang, ent["name"], ent["vals"][k]) for k in keys)


def _tok(s):
    out, cur = [], []
    for chh in s.lower():
        if chh.isalnum():
            cur.append(chh)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def search_index(rng, corpus, query, k=3):
    """Gerçek anahtar kelime araması: sorgu sözcüklerinin (5 harflik önek) belge sözcükleriyle eşleşme sayısı."""
    q = _tok(query)
    scored = []
    for i, d in enumerate(corpus):
        toks = _tok(d["title"] + " " + d["text"])
        s = 0
        for w in q:
            p = w[:5]
            s += min(2, sum(1 for t in toks if t.startswith(p)))
        if s > 0:
            scored.append((-s, i))
    scored.sort()
    return [corpus[i] for _, i in scored[:k]]


def fmt_sources(res, lang):
    return "<|search|>" + "\n".join("<|source|>[%d] %s · %s\n%s<|/source|>" % (i + 1, d["title"], d["url"], d["text"]) for i, d in enumerate(res)) + "<|/search|>"


def make_doc(ent, lang, keys):
    slug = "".join(c for c in ent["name"].lower() if c.isalnum() or c == " ").replace(" ", "-")
    return dict(title=ent["name"], url="https://bilgi.example/" + slug, text=entity_doc(ent, lang, keys), ent=ent)


def _pos_target(res, target_doc, pos):
    others = [d for d in res if d is not target_doc]
    pos = min(pos, len(others))
    return others[:pos] + [target_doc] + others[pos:]


ABSTAIN_SRC_TR = ["Kaynaklar bunu söylemiyor; bu bilgiyi bilmiyorum.", "Verilen kaynaklarda bu bilgi yok, bu yüzden bilmiyorum.",
                  "Kaynaklar %s hakkında bunu belirtmiyor; bilmiyorum."]
ABSTAIN_SRC_EN = ["The sources don't say; I don't know.", "That information is not in the provided sources, so I don't know.",
                  "The sources say nothing about this for %s; I don't know."]


def unit_search(rng, lang, world, today):
    """Aynı soru: biri kaynakta bilgi var (atıflı cevap), diğerinde yok ('bilmiyorum'). İkisi yan yana döner."""
    tr = lang == "tr"
    cmp_mode = rng.random() < 0.22
    kind = ch(rng, list(KINDS))
    kd = KINDS[kind]
    amap = {a["key"]: a for a in kd["attrs"]}
    if cmp_mode:
        cands = [a for a in kd["attrs"] if a["cmp"]]
        attr = ch(rng, cands)
        e1, e2 = make_entity(rng, lang, kind), make_entity(rng, lang, kind)
        if e1["name"] == e2["name"] or e1["vals"][attr["key"]] == e2["vals"][attr["key"]]:
            return []
        targets = [e1, e2]
    else:
        attr = ch(rng, kd["attrs"])
        targets = [make_entity(rng, lang, kind)]
    others = [k for k in amap if k != attr["key"]]
    n_extra = min(len(others), 2)
    t_keys = [rng.sample(others, n_extra) for _ in targets]
    # distraktör varlıklar: aynı özelliği taşıyabilir (yanlış varlığa atıf yapılmamalı)
    dis = []
    for _ in range(rng.randint(2, 4)):
        de = make_entity(rng, lang, kind if rng.random() < 0.7 else None)
        dk = rng.sample([a["key"] for a in KINDS[de["kind"]]["attrs"]], 2)
        if de["kind"] == kind and rng.random() < 0.7 and attr["key"] not in dk:
            dk[0] = attr["key"]
        dis.append(make_doc(de, lang, dk))
    names = {t["name"] for t in targets}
    dis = [d for d in dis if d["ent"]["name"] not in names]
    tpos = rng.choice([0, 0, 0, 1, 2])
    if cmp_mode:
        qn = {"staff": ("%s ve %s şirketlerinden hangisinin çalışan sayısı daha fazla?", "Which has more employees, %s or %s?"),
              "population": ("%s ve %s şehirlerinden hangisi daha kalabalık?", "Which city is more populous, %s or %s?"),
              "elevation": ("%s ve %s şehirlerinden hangisi daha yüksekte?", "Which city lies higher, %s or %s?"),
              "cfounded": ("%s ve %s şehirlerinden hangisi daha önce kuruldu?", "Which city was established first, %s or %s?"),
              "founded": ("%s ve %s şirketlerinden hangisi daha önce kuruldu?", "Which company was founded first, %s or %s?"),
              "length": ("%s ve %s köprülerinden hangisi daha uzun?", "Which bridge is longer, %s or %s?"),
              "opened": ("%s ve %s köprülerinden hangisi daha önce açıldı?", "Which bridge opened first, %s or %s?"),
              "height": ("%s ve %s kulelerinden hangisi daha yüksek?", "Which tower is taller, %s or %s?"),
              "topened": ("%s ve %s kulelerinden hangisi daha önce açıldı?", "Which tower opened first, %s or %s?")}[attr["key"]]
        user = qn[0 if tr else 1] % (e1["name"], e2["name"])
        query = "%s %s %s" % (e1["name"], e2["name"], attr["kw"][0 if tr else 1])
    else:
        user = ch(rng, attr["q"][0 if tr else 1]) % targets[0]["name"]
        query = attr["qry"][0 if tr else 1] % targets[0]["name"]

    def build(with_fact):
        tdocs = []
        for t, ks in zip(targets, t_keys):
            keys = ([attr["key"]] if (with_fact or (cmp_mode and t is not targets[-1])) else []) + list(ks)
            tdocs.append(make_doc(t, lang, keys))
        corpus = tdocs + dis
        res = search_index(rng, corpus, query, 3)
        for td in tdocs:
            if td not in res:
                res = (res + [td])[-3:] if len(tdocs) == 1 else res
        if len(tdocs) == 1:
            if tdocs[0] not in res:
                res = [tdocs[0]] + res[:2]
            res = _pos_target(res, tdocs[0], tpos)
        else:
            for td in tdocs:
                if td not in res:
                    res = [td] + [d for d in res if d is not td][:2]
            res = res[:3] if all(td in res[:3] for td in tdocs) else tdocs + dis[:1]
        return tdocs, res

    insts = build_tools(rng, lang, need=["search_docs"], n_extra=2)
    system = make_system(rng, lang)
    out = []
    for with_fact in (True, False):
        # iki eş aynı rastgele akışı paylaşmasın diye ayrı yerel rng kullanılmaz; yapı aynı, yalnız bilgi var/yok
        tdocs, res = build(with_fact)
        c = Conv(rng, lang, insts, system=system)
        c.user(user)
        c.call(by(insts, "search_docs"), {"query": query})
        c.result(fmt_sources(res, lang))
        ids = [res.index(td) + 1 for td in tdocs]
        if with_fact:
            if cmp_mode:
                v = [t["vals"][attr["key"]] for t in targets]
                better = (0 if v[0] > v[1] else 1) if attr["cmp"][0] == "more" else (0 if v[0] < v[1] else 1)
                W = targets[better]["name"]
                txt = ("%s: %s%s, %s: %s%s. Yani %s." if tr else "%s: %s%s, %s: %s%s. So %s.") % (
                    e1["name"], v[0], cite(ids[0]), e2["name"], v[1], cite(ids[1]), attr["cmp"][1 if tr else 2].format(W=W))
            else:
                txt = sent(attr, "ans", lang, targets[0]["name"], targets[0]["vals"][attr["key"]]) + cite(ids[0])
            c.say(txt, "after")
        else:
            lacking = targets[-1]["name"] if cmp_mode else targets[0]["name"]
            t = ch(rng, ABSTAIN_SRC_TR if tr else ABSTAIN_SRC_EN)
            if "%s" in t:
                t = t % lacking
            c.say(t, "src")
        out.append((c, "search_" + ("pos" if with_fact else "abs")))
    if rng.random() < 0.5:
        out.reverse()
    return out



# ------------------------------------------------------------------ bağlam içi (araçsız) cevap ve doğrudan cevap senaryoları
def unit_context(rng, lang, world, today):
    """Kullanıcı metni verir; bilgi metinde var (cevapla) / yok ('bilmiyorum'). Araç GEREKMEZ; iki eş yan yana."""
    tr = lang == "tr"
    kind = ch(rng, list(KINDS))
    kd = KINDS[kind]
    ent = make_entity(rng, lang, kind)
    attr = ch(rng, kd["attrs"])
    others = rng.sample([a["key"] for a in kd["attrs"] if a["key"] != attr["key"]], 2)
    q = ch(rng, attr["q"][0 if tr else 1]) % ent["name"]
    insts = build_tools(rng, lang, n_extra=ch(rng, [2, 3]))
    system = make_system(rng, lang)
    out = []
    for with_fact in (True, False):
        keys = ([attr["key"]] if with_fact else []) + others
        rng_keys = list(keys)
        passage = entity_doc(ent, lang, rng_keys)
        c = Conv(rng, lang, insts, system=system)
        c.user(("Metin: %s\nSoru: %s" if tr else "Text: %s\nQuestion: %s") % (passage, q))
        if with_fact:
            a = sent(attr, "ans", lang, ent["name"], ent["vals"][attr["key"]])
            c.say(ch(rng, ["Metne göre: %s", "Metinde şöyle geçiyor: %s"] if tr else ["According to the text: %s", "The text says: %s"]) % a)
        else:
            c.say(ch(rng, ["Metin bunu söylemiyor; bilmiyorum.", "Verilen metinde bu bilgi yok, bu yüzden bilmiyorum."] if tr
                     else ["The text doesn't say; I don't know.", "That information is not in the given text, so I don't know."]))
        out.append((c, "ctx_" + ("pos" if with_fact else "abs")))
    if rng.random() < 0.5:
        out.reverse()
    return out


CAPS = [("Türkiye", "Ankara", "Turkey", "Ankara"), ("Fransa", "Paris", "France", "Paris"), ("Almanya", "Berlin", "Germany", "Berlin"),
        ("İtalya", "Roma", "Italy", "Rome"), ("İspanya", "Madrid", "Spain", "Madrid"), ("Japonya", "Tokyo", "Japan", "Tokyo"),
        ("Yunanistan", "Atina", "Greece", "Athens"), ("Mısır", "Kahire", "Egypt", "Cairo"), ("Rusya", "Moskova", "Russia", "Moscow"),
        ("Kanada", "Ottawa", "Canada", "Ottawa"), ("Portekiz", "Lizbon", "Portugal", "Lisbon"), ("Polonya", "Varşova", "Poland", "Warsaw"),
        ("Avusturya", "Viyana", "Austria", "Vienna"), ("Macaristan", "Budapeşte", "Hungary", "Budapest"), ("Norveç", "Oslo", "Norway", "Oslo"),
        ("İsveç", "Stokholm", "Sweden", "Stockholm"), ("Finlandiya", "Helsinki", "Finland", "Helsinki"), ("Hindistan", "Yeni Delhi", "India", "New Delhi"),
        ("Çin", "Pekin", "China", "Beijing"), ("Güney Kore", "Seul", "South Korea", "Seoul"), ("Avustralya", "Canberra", "Australia", "Canberra"),
        ("Peru", "Lima", "Peru", "Lima"), ("Irak", "Bağdat", "Iraq", "Baghdad"), ("İran", "Tahran", "Iran", "Tehran"),
        ("Azerbaycan", "Bakü", "Azerbaijan", "Baku"), ("Bulgaristan", "Sofya", "Bulgaria", "Sofia"), ("Romanya", "Bükreş", "Romania", "Bucharest"),
        ("Hollanda", "Amsterdam", "the Netherlands", "Amsterdam"), ("Belçika", "Brüksel", "Belgium", "Brussels"), ("İsviçre", "Bern", "Switzerland", "Bern"),
        ("Danimarka", "Kopenhag", "Denmark", "Copenhagen"), ("İrlanda", "Dublin", "Ireland", "Dublin"), ("Arjantin", "Buenos Aires", "Argentina", "Buenos Aires")]
ELEMS = [("Hidrojen", "H", "hydrogen"), ("Helyum", "He", "helium"), ("Karbon", "C", "carbon"), ("Oksijen", "O", "oxygen"),
         ("Sodyum", "Na", "sodium"), ("Magnezyum", "Mg", "magnesium"), ("Kalsiyum", "Ca", "calcium"), ("Demir", "Fe", "iron"),
         ("Bakır", "Cu", "copper"), ("Çinko", "Zn", "zinc"), ("Gümüş", "Ag", "silver"), ("Altın", "Au", "gold"), ("Kurşun", "Pb", "lead"),
         ("Potasyum", "K", "potassium"), ("Klor", "Cl", "chlorine"), ("Kükürt", "S", "sulfur")]
DICT = [("ev", "house"), ("kitap", "book"), ("su", "water"), ("ekmek", "bread"), ("araba", "car"), ("kedi", "cat"), ("köpek", "dog"),
        ("güneş", "sun"), ("ay", "moon"), ("yıldız", "star"), ("deniz", "sea"), ("dağ", "mountain"), ("okul", "school"),
        ("öğretmen", "teacher"), ("arkadaş", "friend"), ("elma", "apple"), ("süt", "milk"), ("kapı", "door"), ("pencere", "window"),
        ("masa", "table"), ("yol", "road"), ("şehir", "city"), ("nehir", "river"), ("bulut", "cloud"), ("yağmur", "rain"),
        ("ağaç", "tree"), ("çiçek", "flower"), ("kuş", "bird"), ("balık", "fish"), ("zaman", "time"), ("gece", "night"), ("sabah", "morning")]
GREET_TR = [("Merhaba!", "Merhaba! Sana nasıl yardımcı olabilirim?"), ("Günaydın!", "Günaydın! Bugün sana nasıl yardımcı olabilirim?"),
            ("Teşekkür ederim.", "Rica ederim! Başka bir şey lazım olursa söyle."), ("İyi geceler!", "İyi geceler! Kendine iyi bak.")]
GREET_EN = [("Hello!", "Hello! How can I help you today?"), ("Good morning!", "Good morning! How can I help you?"),
            ("Thank you.", "You're welcome! Let me know if you need anything else."), ("Good night!", "Good night! Take care.")]


def unit_direct(rng, lang, world, today):
    tr = lang == "tr"
    insts = build_tools(rng, lang, n_extra=ch(rng, [2, 3, 3]))
    c = Conv(rng, lang, insts)
    k = rng.randrange(7)
    if k == 0:
        co = ch(rng, CAPS)
        c.user((ch(rng, ["%s ülkesinin başkenti neresidir?", "%s ülkesinin başkenti hangi şehirdir?"]) % co[0]) if tr
               else ch(rng, ["What is the capital of %s?", "Which city is the capital of %s?"]) % co[2])
        c.say(("Başkent %s." % co[1]) if tr else "The capital is %s." % co[3])
    elif k == 1:
        el = ch(rng, ELEMS)
        c.user(("Kimyasal simgesi nedir: %s?" % el[0]) if tr else "What is the chemical symbol for %s?" % el[2])
        c.say(("%s elementinin simgesi %s." % (el[0], el[1])) if tr else "The symbol for %s is %s." % (el[2], el[1]))
    elif k == 2:
        w = ch(rng, DICT)
        if tr:
            c.user("'%s' kelimesinin İngilizcesi nedir?" % w[0])
            c.say("'%s' kelimesinin İngilizcesi '%s'." % w)
        else:
            c.user("How do you say '%s' in Turkish?" % w[1])
            c.say("'%s' in Turkish is '%s'." % (w[1], w[0]))
    elif k == 3:
        a, b = rng.randint(2, 20), rng.randint(2, 20)
        op = ch(rng, ["+", "-", "*"]) if True else "+"
        if op == "*":
            a, b = rng.randint(2, 10), rng.randint(2, 10)
        r = {"+": a + b, "-": a - b, "*": a * b}[op]
        sym = "×" if op == "*" else op
        c.user(("%d %s %d kaç eder?" % (a, sym, b)) if tr else "What is %d %s %d?" % (a, sym, b))
        c.say("%d %s %d = %d." % (a, sym, b, r))
    elif k == 4:
        g = ch(rng, GREET_TR if tr else GREET_EN)
        c.user(g[0])
        c.say(g[1])
    elif k == 5:
        n, city = ch(rng, NAMES), ch(rng, CITIES)
        cn = city_name(city, lang)
        c.user(("Adım %s ve %s şehrinde yaşıyorum. Adımı ve yaşadığım şehri tekrar eder misin?" % (n, cn)) if tr
               else "My name is %s and I live in %s. Can you repeat my name and my city?" % (n, cn))
        c.say(("Adın %s, %s şehrinde yaşıyorsun." % (n, cn)) if tr else "Your name is %s and you live in %s." % (n, cn))
    else:
        el = ch(rng, ELEMS)
        co = ch(rng, CAPS)
        c.user(("%s ülkesinin başkenti neresidir? Bir de %s elementinin simgesi nedir?" % (co[0], el[0])) if tr
               else "What is the capital of %s, and what is the symbol for %s?" % (co[2], el[2]))
        c.say(("Başkent %s; %s elementinin simgesi %s." % (co[1], el[0], el[1])) if tr else "The capital is %s, and the symbol for %s is %s." % (co[3], el[2], el[1]))
    return [(c, "direct")]


# ------------------------------------------------------------------ eşli ve tekli birimler (tek çağrılık senaryolar)
def run_call(c, inst, s, args=None):
    args = s["args"] if args is None else args
    c.call(inst, args)
    res = s["run"](args)
    c.result(res)
    c.say(s["ans"](res), "after")


def pick_single(rng, need_nt=False, need_miss=False):
    W = {"calc": 20, "weather": 10, "currency": 9, "unit_convert": 8, "date_diff": 6, "weekday": 5, "date_add": 5,
         "timer": 4, "message": 5, "read_file": 7, "quran_verse": 1.4}
    if need_nt:
        W.pop("calc"); W.pop("unit_convert")
        W["calc"] = 0
    names = [k for k, w in W.items() if w > 0]
    return rng.choices(names, [W[k] for k in names])[0]


def unit_single(rng, lang, world, today, mode):
    name = pick_single(rng, need_nt=(mode == "no_tool"))
    s = SINGLES[name](rng, lang, today, world)
    if s is None:
        return []
    tool = s["tool"]
    system = make_system(rng, lang, s.get("today") or today, s.get("today") is not None)
    ban = ["python_eval"] if tool in ("calc", "read_file") else []
    if mode == "call":
        insts = build_tools(rng, lang, need=[tool] + (["calc"] if False else []), ban=ban if tool == "read_file" else [])
        c = Conv(rng, lang, insts, system=system)
        c.user(s["user"])
        run_call(c, by(insts, tool), s)
        return [(c, "call")]
    if mode == "no_tool":
        if not s["nt"]:
            return []
        ia = build_tools(rng, lang, avoid_targets=[tool], n_extra=ch(rng, [2, 3, 3, 4]))
        ib = list(ia) + [Inst(rng, tool, lang)]
        rng.shuffle(ib)
        a = Conv(rng, lang, ia, system=system)
        a.user(s["user"])
        a.no_tool(s["nt"])
        b = Conv(rng, lang, ib, system=system)
        b.user(s["user"])
        run_call(b, by(ib, tool), s)
        out = [(a, "nt_abs"), (b, "nt_pos")]
        if rng.random() < 0.5:
            out.reverse()
        return out
    # ask
    if not s["miss"]:
        return []
    m = s["miss"][0]
    insts = build_tools(rng, lang, need=[tool])
    a = Conv(rng, lang, insts, system=system)
    a.user(m["user"])
    a.ask(m["ask"], m["label"])
    if rng.random() < 0.6:
        a.user(m["reply"])
        run_call(a, by(insts, tool), s)
    out = [(a, "ask")]
    if rng.random() < 0.35:
        b = Conv(rng, lang, insts, system=system)
        b.user(s["user"])
        run_call(b, by(insts, tool), s)
        out.append((b, "ask_pos"))
        if rng.random() < 0.5:
            out.reverse()
    return out


def unit_search_nt(rng, lang, world, today):
    """Kurgusal varlık sorusu: arama aracı yoksa no_tool/bilmiyorum; arama aracı varsa ara + atıflı cevap."""
    tr = lang == "tr"
    kind = ch(rng, list(KINDS))
    kd = KINDS[kind]
    ent = make_entity(rng, lang, kind)
    attr = ch(rng, kd["attrs"])
    others = rng.sample([a["key"] for a in kd["attrs"] if a["key"] != attr["key"]], 2)
    user = ch(rng, attr["q"][0 if tr else 1]) % ent["name"]
    query = attr["qry"][0 if tr else 1] % ent["name"]
    system = make_system(rng, lang)
    ia = build_tools(rng, lang, avoid_targets=["search_docs"], n_extra=ch(rng, [2, 3, 3]))
    ib = list(ia) + [Inst(rng, "search_docs", lang)]
    rng.shuffle(ib)
    a = Conv(rng, lang, ia, system=system)
    a.user(user)
    a.no_tool(("Bu bilgiye bakabileceğim bir araç listede yok ve tahmin etmek istemem; bilmiyorum." if tr
               else "No tool in the list can look this up and I don't want to guess; I don't know."))
    target = make_doc(ent, lang, [attr["key"]] + others)
    dis = []
    for _ in range(rng.randint(2, 3)):
        de = make_entity(rng, lang, kind)
        dk = rng.sample([x["key"] for x in KINDS[kind]["attrs"]], 2)
        dis.append(make_doc(de, lang, dk))
    res = _pos_target(search_index(rng, [target] + dis, query, 3) if target in search_index(rng, [target] + dis, query, 3) else [target] + dis[:2],
                      target, ch(rng, [0, 0, 1, 2]))
    b = Conv(rng, lang, ib, system=system)
    b.user(user)
    b.call(by(ib, "search_docs"), {"query": query})
    b.result(fmt_sources(res, lang))
    b.say(sent(attr, "ans", lang, ent["name"], ent["vals"][attr["key"]]) + cite(res.index(target) + 1), "after")
    out = [(a, "nt_abs"), (b, "nt_pos")]
    if rng.random() < 0.5:
        out.reverse()
    return out


UNITS_W = [("single_call", 3, lambda r, l, w, t: unit_single(r, l, w, t, "call")),
           ("no_tool_pair", 16, lambda r, l, w, t: unit_single(r, l, w, t, "no_tool")),
           ("search_nt", 3, unit_search_nt),
           ("ask", 18, lambda r, l, w, t: unit_single(r, l, w, t, "ask")),
           ("python", 4, unit_python), ("files", 3, unit_files), ("search_pair", 4, unit_search),
           ("context_pair", 5, unit_context), ("direct", 11, unit_direct)]


# ------------------------------------------------------------------ doğrulayıcı
SPECIAL_PAIRS = [("<|tool_call|>", "<|/tool_call|>"), ("<|tool_result|>", "<|/tool_result|>"), ("<|tools|>", "<|/tools|>"),
                 ("<|think|>", "<|/think|>"), ("<|search|>", "<|/search|>"), ("<|source|>", "<|/source|>"), ("<|cite|>", "<|/cite|>")]


def validate(text):
    import re
    if not text.startswith("<|bos|><|system|>"):
        return "bos"
    for a, b in SPECIAL_PAIRS:
        if text.count(a) != text.count(b):
            return "unbalanced " + a
    if text.count("<|user|>") < 1 or text.count("<|assistant|>") < 1:
        return "roles"
    tools_json = text.split("<|tools|>", 1)[1].split("<|/tools|>", 1)[0]
    specs = {t["name"]: t for t in json.loads(tools_json)}
    seen_src, nres = set(), 0
    pos = 0
    for m in re.finditer(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", text, re.S):
        call = json.loads(m.group(1))
        if list(call) != ["name", "arguments"] or call["name"] not in specs:
            return "bad call name"
        props = specs[call["name"]]["parameters"]["properties"]
        req = specs[call["name"]]["parameters"]["required"]
        if not set(call["arguments"]) <= set(props) or not set(req) <= set(call["arguments"]):
            return "bad call args"
        if json.dumps(call, ensure_ascii=False) != m.group(1):
            return "call not canonical"
        if not text[m.end():].startswith("\n<|tool_result|>"):
            return "call without result"
    # atıf kontrolü: her atıf, ondan ÖNCE gelen bir kaynak/source_id'ye işaret etmeli
    for m in re.finditer(r"<\|cite\|>(\d+)<\|/cite\|>", text):
        before = text[:m.start()]
        ids = {int(x) for x in re.findall(r"<\|source\|>\[(\d+)\]", before)} | {int(x) for x in re.findall(r'"source_id": (\d+)', before)}
        if int(m.group(1)) not in ids:
            return "dangling cite"
    for tok in ("<|no_tool|>", "<|ask|>"):
        for m in re.finditer(re.escape(tok), text):
            pre = text[:m.start()]
            pre = re.sub(r"<\|think\|>.*?<\|/think\|>$", "", pre)
            if not pre.endswith("<|assistant|>"):
                return tok + " position"
    if not text.endswith("<|end|>"):
        return "end"
    return None


# ------------------------------------------------------------------ ana akış: üret, doğrula, tokenize et
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="tokenizer/tilvar_48k.json")
    ap.add_argument("--out_dir", default="data/tilvar_v48k")
    ap.add_argument("--target_tokens", type=float, default=45e6, help="train_tool.bin için hedef token")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--quran", default="data/raw_ext/rel_quran_ayat.jsonl")
    ap.add_argument("--dry", type=int, default=0, help=">0: tokenizer olmadan bu kadar iz üret, doğrula, özet bas")
    ap.add_argument("--sample_out", default="data/tool_traces_sample.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    world = {"quran": load_quran(os.path.join(ROOT, args.quran))}
    names = [u[0] for u in UNITS_W]
    wts = [u[1] for u in UNITS_W]
    fns = {u[0]: u[2] for u in UNITS_W}

    tok = None
    out_dir = os.path.join(ROOT, args.out_dir)
    if not args.dry:
        from tokenizers import Tokenizer
        import numpy as np
        tok = Tokenizer.from_file(os.path.join(ROOT, args.tok))
        # özel tokenlar tek id olmalı (donmuş şablon)
        for t, i in [("<|bos|>", 1), ("<|system|>", 2), ("<|user|>", 3), ("<|assistant|>", 4), ("<|end|>", 5), ("<|tool_call|>", 6),
                     ("<|tool_result|>", 7), ("<|tools|>", 8), ("<|think|>", 9), ("<|/think|>", 10), ("<|search|>", 11),
                     ("<|/tool_call|>", 15), ("<|/tool_result|>", 16), ("<|/tools|>", 17), ("<|/search|>", 18),
                     ("<|cite|>", 20), ("<|/cite|>", 21), ("<|no_tool|>", 22), ("<|ask|>", 23), ("<|source|>", 24), ("<|/source|>", 25)]:
            assert tok.encode(t, add_special_tokens=False).ids == [i], (t, i, tok.encode(t, add_special_tokens=False).ids)
        os.makedirs(out_dir, exist_ok=True)
        ftr = open(os.path.join(out_dir, "train_tool.bin.part"), "wb")
        fva = open(os.path.join(out_dir, "val_tool.bin.part"), "wb")

    st = dict(n=0, tokens=0, val_tokens=0, val_n=0, fail=0, dup=0, by_branch={}, by_tag={}, by_lang={}, by_tool={}, by_unit={},
              tokens_by_branch={}, religious=0, with_think=0, multi_call=0, errors={}, chars=0)
    seen, samples, per_tag_samples = set(), [], {}
    buf = []   # (text, is_val, branch)

    def flush():
        nonlocal buf
        if not buf:
            return
        if tok is None:
            for t, v, b in buf:
                n = int(len(t) / 3.4) + 1
                st["tokens" if not v else "val_tokens"] += n
                st["tokens_by_branch"][b] = st["tokens_by_branch"].get(b, 0) + n
        else:
            enc = tok.encode_batch([t for t, _, _ in buf], add_special_tokens=False)
            for (t, v, b), e in zip(buf, enc):
                arr = np.array(e.ids + [0], dtype=np.uint16)
                arr.tofile(fva if v else ftr)
                st["val_tokens" if v else "tokens"] += len(arr)
                st["tokens_by_branch"][b] = st["tokens_by_branch"].get(b, 0) + len(arr)
        buf = []

    target = args.target_tokens
    while True:
        if args.dry:
            if st["n"] >= args.dry:
                break
        elif st["tokens"] >= target:
            break
        un = rng.choices(names, wts)[0]
        lang = "tr" if rng.random() < 0.55 else "en"
        today = rand_date(rng, 2026, 2027)
        try:
            unit = fns[un](rng, lang, world, today)
        except Exception as e:  # bir senaryo hatası tüm üretimi durdurmasın ama sayılsın
            key = un + ":" + type(e).__name__ + ":" + str(e)[:60]
            st["errors"][key] = st["errors"].get(key, 0) + 1
            continue
        if not unit:
            continue
        texts = [(c.text(), c, tag) for c, tag in unit]
        bad = None
        for t, c, tag in texts:
            bad = validate(t)
            if bad:
                break
        if bad:
            st["fail"] += 1
            st["errors"]["validate:" + bad] = st["errors"].get("validate:" + bad, 0) + 1
            continue
        hs = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t, _, _ in texts]
        if any(h in seen for h in hs) or len(set(hs)) < len(hs):
            st["dup"] += 1
            continue
        seen.update(hs)
        is_val = int(hs[0][:6], 16) % 100 < 2
        for (t, c, tag), h in zip(texts, hs):
            b = c.first
            buf.append((t, is_val, b))
            st["n"] += 1
            st["val_n"] += 1 if is_val else 0
            st["chars"] += len(t)
            st["by_branch"][b] = st["by_branch"].get(b, 0) + 1
            st["by_tag"][tag] = st["by_tag"].get(tag, 0) + 1
            st["by_lang"][lang] = st["by_lang"].get(lang, 0) + 1
            for u in set(c.used):
                st["by_tool"][u] = st["by_tool"].get(u, 0) + 1
            st["religious"] += 1 if "quran_verse" in c.used else 0
            st["with_think"] += 1 if "<|think|>" in t else 0
            st["multi_call"] += 1 if c.n_calls > 1 else 0
            if per_tag_samples.get(tag, 0) < 6:
                per_tag_samples[tag] = per_tag_samples.get(tag, 0) + 1
                samples.append({"unit": un, "tag": tag, "branch": b, "lang": lang, "text": t})
        st["by_unit"][un] = st["by_unit"].get(un, 0) + 1
        if len(buf) >= 4000:
            flush()
            if not args.dry:
                print("  %d iz, %.1fM token" % (st["n"], st["tokens"] / 1e6), flush=True)
    flush()
    if tok is not None:
        ftr.close()
        fva.close()
        for n in ("train_tool", "val_tool"):
            os.replace(os.path.join(out_dir, n + ".bin.part"), os.path.join(out_dir, n + ".bin"))
    meta = dict(st, seed=args.seed, target_tokens=target, tokenizer=args.tok, dry=bool(args.dry),
                unique_traces=len(seen), branch_share={k: round(v / st["n"], 3) for k, v in st["by_branch"].items()},
                note="train_tool.bin: her iz sonunda <|endoftext|> (id 0). Kayıp maskesi ön-eğitimde YOK (SFT'de uygulanır).")
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    if not args.dry:
        json.dump(meta, open(os.path.join(out_dir, "tool_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        with open(os.path.join(ROOT, args.sample_out), "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
