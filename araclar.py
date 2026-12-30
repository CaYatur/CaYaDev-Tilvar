# -*- coding: utf-8 -*-
"""
Tilvar'ın sohbette çağırabildiği gerçek araçlar (test arayüzü ve dağıtım için).
Tanımlar ve sonuç biçimi eğitimdeki araç izleriyle aynıdır (data/gen_tool_traces.py):
  calc, date_diff, weekday, date_add, unit_convert  -> {"result": ...} gibi JSON
  search_docs                                        -> <|search|><|source|>[1] başlık · adres\\nmetin<|/source|>...<|/search|>
Arama çevrimdışıdır: data/raw/{tr,en}_wiki.jsonl başlık dizini (ilk kullanımda data/arama/ altına bir kez kurulur).

    python araclar.py "Mustafa Kemal Atatürk"     # aramayı dener
"""
import datetime
import json
import os
import pickle
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "data"))
import gen_tool_traces as G  # noqa: E402

KANON = ["calc", "search_docs", "date_diff", "weekday", "date_add", "unit_convert"]
DIZIN = os.path.join(ROOT, "data/arama/wiki_dizin.pkl")
WIKI = {"tr": "data/raw/tr_wiki.jsonl", "en": "data/raw/en_wiki.jsonl"}
BOS = set("nedir kimdir ne kim nerede nereye nasıl hangi kaç neden niçin zaman hakkında ile ve veya bir bu şu o mi mı mu mü "
          "midir mıdır dır dir tır tir bilgi ver anlat söyle kısaca açıkla ara bul what who is are the of a an about tell me "
          "when where which how why in on did does was".split())
_dizin = None
WDIZIN = os.path.join(ROOT, "data/arama/windows_dizin.pkl")      # data/gen_sft_windows.py: cmd komutları ve PowerShell cmdlet'leri
_wdizin = None
BAGLAM = set("windows komut komutu komutunda komutunun cmd powershell cmdlet terminal istemi parametre parametresi command".split())


def ozellikler(dil="tr"):
    """<|tools|> içine konan liste (eğitimdeki kanonik adlar)."""
    out = []
    for k in KANON:
        d = G.TOOLDEFS[k]
        props = {p["aliases"][0]: {"type": p["type"], "description": p["en"]} for p in d["params"]}
        out.append({"name": d["names"][0], "description": d[dil] if dil in d else d["en"],
                    "parameters": {"type": "object", "properties": props, "required": [p["aliases"][0] for p in d["params"] if p["req"]]}})
    return out


def nrm(s):
    return re.sub(r"[^\w]+", " ", s.replace("İ", "i").replace("I", "ı").lower()).strip()


def wiki_var():
    """Kaynak Vikipedi dosyalarından en az biri yerinde mi (HDD'ye taşınmış olabilir)."""
    return any(os.path.exists(os.path.join(ROOT, yol)) for yol in WIKI.values())


def dizin():
    """{normalleşmiş başlık: (dil, bayt konumu)}. Bir kez kurulur (~2-4 dk), sonra diskten okunur.
    Kaynak dosyalar yoksa elde hazır dizin kullanılmaz ve boş dizin diske yazılmaz."""
    global _dizin
    if _dizin is None:
        if not wiki_var():
            return {}                      # kaynak yok: arama sessizce devre dışı, önbelleğe alınmaz
        if os.path.exists(DIZIN):
            with open(DIZIN, "rb") as f:
                _dizin = pickle.load(f)
        else:
            _dizin = {}
            for dil, yol in WIKI.items():
                p = os.path.join(ROOT, yol)
                if not os.path.exists(p):
                    continue
                with open(p, "rb") as f:
                    konum = 0
                    for satir in f:
                        bas = satir[10:200].split(b"\\n", 1)[0]            # {"text": "BAŞLIK\n\n...
                        try:
                            t = json.loads(b'"' + bas + b'"')
                        except ValueError:
                            t = ""
                        if t:
                            _dizin.setdefault(nrm(t), (dil, konum))
                        konum += len(satir)
            os.makedirs(os.path.dirname(DIZIN), exist_ok=True)
            with open(DIZIN + ".tmp", "wb") as f:
                pickle.dump(_dizin, f, protocol=4)
            os.replace(DIZIN + ".tmp", DIZIN)
    return _dizin


def oku(dil, konum, n=600):
    yol = os.path.join(ROOT, WIKI[dil])
    if not os.path.exists(yol):
        return None
    with open(yol, "rb") as f:
        f.seek(konum)
        t = json.loads(f.readline())["text"]
    bas, _, govde = t.partition("\n\n")
    parca = ""
    for p in govde.split("\n\n"):
        if len(parca) + len(p) > n and parca:
            break
        parca += ("\n" if parca else "") + p
    return bas, parca[:n + 200]


def windows_ara(sorgu):
    """Komut/cmdlet adı geçiyorsa Windows belgesi. Tek sözcüklü adlar ('date', 'copy') yalnız Windows bağlamında eşleşir."""
    global _wdizin
    if _wdizin is None:
        _wdizin = pickle.load(open(WDIZIN, "rb")) if os.path.exists(WDIZIN) else {}
    sz = nrm(sorgu.replace("/", " ")).split()
    baglam = bool(BAGLAM & set(sz))
    for n in (3, 2, 1):
        for i in range(len(sz) - n + 1):
            aday = " ".join(sz[i:i + n])
            if aday in _wdizin and (n > 1 or baglam):        # 'convert', 'replace' gibi sıradan sözcükler bağlamsız eşleşmesin
                return [_wdizin[aday]]
    return []


def ara(sorgu, k=3):
    """Başlık araması: tam eşleşme, sonra sorgudaki en uzun sözcük dizileri. Sonuç yoksa boş liste."""
    w = windows_ara(sorgu)
    d = dizin()
    sz = [w for w in nrm(sorgu).split() if w not in BOS]
    if not sz:
        return w
    bul, gor = [], set()
    for n in range(len(sz), 0, -1):                      # uzun ifadeler önce
        for i in range(len(sz) - n + 1):
            aday = " ".join(sz[i:i + n])
            for c in (aday, aday[:-1], aday[:-2]) if n == 1 and len(aday) > 5 else (aday,):   # Türkçe ek: "atatürk'ün"
                if c in d and c not in gor:
                    gor.add(c)
                    bul.append(d[c])
        if len(bul) >= k:
            break
    out = []
    for dil, konum in bul[:k]:
        okunan = oku(dil, konum)
        if okunan is None:                               # o dilin kaynak dosyası taşınmış
            continue
        bas, metin = okunan
        url = f"https://{dil}.wikipedia.org/wiki/" + bas.replace(" ", "_")
        out.append({"title": bas, "url": url, "text": metin})
    return (w + out)[:k]


def bilinen(ad):
    """Araç adı Tilvar'ın kendi araçlarından biri mi (takma adlar dahil)."""
    return any(ad in G.TOOLDEFS[k]["names"] for k in KANON)


def calistir(ad, arg):
    """Bir çağrıyı çalıştırır -> araç sonucu metni (eğitimdeki biçimde)."""
    kanon = next((k for k in KANON if ad in G.TOOLDEFS[k]["names"]), None)
    if not kanon:
        return json.dumps({"error": "unknown tool: " + str(ad)}, ensure_ascii=False)
    d = G.TOOLDEFS[kanon]
    a = {}
    for p in d["params"]:                                 # takma adları kanonik ada çevir
        for al in p["aliases"]:
            if al in arg:
                a[p["canon"]] = arg[al]
    try:
        if kanon == "calc":
            r = G.safe_calc(str(a["expr"]))
        elif kanon == "search_docs":
            s = ara(str(a["query"]))
            if not s and not wiki_var():
                # kaynak dosyalar yok: modele aramanın kullanılamadığını bildir, hata fırlatma
                return json.dumps({"error": "belge kaynağı yok"}, ensure_ascii=False)
            return G.fmt_sources(s, "tr") if s else "<|search|><|/search|>"
        elif kanon == "date_diff":
            r = {"start": a["start"], "end": a["end"],
                 "days": (datetime.date.fromisoformat(a["end"]) - datetime.date.fromisoformat(a["start"])).days}
        elif kanon == "weekday":
            r = {"date": a["date"], "weekday": datetime.date.fromisoformat(a["date"]).strftime("%A")}
        elif kanon == "date_add":
            r = {"date": (datetime.date.fromisoformat(a["date"]) + datetime.timedelta(days=int(a["days"]))).isoformat()}
        else:
            k = (a["from_unit"], a["to_unit"])
            v = float(a["value"])
            x = v * 9 / 5 + 32 if k == ("c", "f") else (v - 32) * 5 / 9 if k == ("f", "c") else v * G.UFACT[k]
            r = {"value": a["value"], "from_unit": a["from_unit"], "to_unit": a["to_unit"], "result": G._norm(round(x, 4))}
    except (KeyError, ValueError, TypeError) as e:
        r = {"error": f"{type(e).__name__}: {e}"}
    return json.dumps(r, ensure_ascii=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import time
    t = time.time()
    for x in ara(" ".join(sys.argv[1:]) or "Mustafa Kemal Atatürk kimdir"):
        print(x["title"], x["url"], "\n ", x["text"][:300], "\n")
    print(f"{time.time() - t:.1f} sn |", calistir("calc", {"expr": "(17 + 25) * 3"}), calistir("weekday", {"date": "2026-12-16"}))
