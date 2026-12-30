# -*- coding: utf-8 -*-
"""Tilvar sunucusu için "önce ara, sonra cevapla" (retrieval-first) adımı.

Sohbet modunda son kullanıcı mesajı bir bilgi sorusuysa yerel Vikipedi dizininden
(araclar.py ile aynı data/raw/{tr,en}_wiki.jsonl ve data/arama/wiki_dizin.pkl)
en alakalı 1-3 kısa pasaj seçilir ve eğitimdeki belge biçimiyle
("Aşağıdaki metne göre cevap ver.") son kullanıcı mesajına eklenir.

- Bilgi sorusu olmayan istekler (hesap, selamlaşma, kimlik, yaratıcı yazım, kod) atlanır.
- Alaka eşiği: yeterince ilgili pasaj yoksa belge eklenmez.
- Kullanıcı belge yapıştırdıysa ya da wiki dosyaları yoksa devre dışıdır.
- Başlık sözcük dizini ve takma adlar ilk kullanımda kurulur, data/arama/getirme_dizin.pkl içine yazılır.
"""
import json
import math
import os
import pickle
import re
import threading
import time

import araclar

ROOT = os.path.dirname(os.path.abspath(__file__))
ONBELLEK = os.path.join(ROOT, "data", "arama", "getirme_dizin.pkl")
SURUM = 2
BELGE_ONEKI = "Aşağıdaki metne göre cevap ver."
BELGE_KARAKTER = 2400          # yaklaşık 600-750 token
PASAJ_KARAKTER = 900

_kilit = threading.Lock()
_durum = {"hazir": False, "kapali": False, "basliklar": None, "kayit": None, "ters": None, "takma": None,
          "kurulum_sn": None}


def _katla(s):
    """Küçük harf + Türkçe aksanları sadeleştir (kullanıcı 'ankarada' ya da 'Ankara'da' yazabilir)."""
    s = s.replace("İ", "i").replace("I", "ı").lower()
    s = s.translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))
    return s.replace("mehmed", "mehmet")


def _sozcukler(s):
    return re.findall(r"[a-z0-9]+", _katla(s))


# Soru ve işlev sözcükleri: konu taşımazlar
ISLEV = set("""nedir kimdir neresi nerede nerede nereye nereden nereli ne kim nasıl hangi kaç neden niçin niye zaman kadar
var mı mi mu mü yok mudur mıdır midir hakkında ile ve veya ya da bir bu şu o da de ki için gibi olan olarak
bana bize bize bize bize misin mısın musun müsün miyim lütfen acaba şey biraz çok daha en diye ise ama fakat
the of a an is are what who where when which how why in on did does was were do you me my your tell about
bilgi ver anlat söyle açıkla kısaca bahset örnek yazar mısın misiniz musunuz""".split())
ISLEV |= {"varmi", "varmidir", "yokmu", "hangisi", "hangileri", "hangisidir", "kimlerdir", "nelerdir", "nereleri", "kactir", "midir"}
ISLEV = {_katla(w) for w in ISLEV}

# Türkçe çekim ekleri (katlanmış biçimde), uzun olan önce denenir
EKLER = sorted({_katla(e) for e in [
    "ndeki", "ndaki", "ndekiler", "daki", "deki", "taki", "teki", "larında", "lerinde", "larından", "lerinden",
    "ları", "leri", "lar", "ler", "nın", "nin", "nun", "nün", "ın", "in", "un", "ün",
    "ndan", "nden", "dan", "den", "tan", "ten", "nda", "nde", "da", "de", "ta", "te",
    "ya", "ye", "yı", "yi", "yu", "yü", "sı", "si", "su", "sü", "la", "le", "yla", "yle",
    "dır", "dir", "dur", "dür", "tır", "tir", "a", "e", "ı", "i", "u", "ü", "daki",
]}, key=len, reverse=True)


def _kokler(w):
    """Sözcüğün kendisi + ekleri atılmış biçimleri (en fazla iki ek)."""
    out = [w]
    for _ in range(2):
        eklendi = False
        for kok in list(out):
            for ek in EKLER:
                if kok.endswith(ek) and len(kok) - len(ek) >= 3:
                    yeni = kok[: len(kok) - len(ek)]
                    if yeni not in out:
                        out.append(yeni)
                        eklendi = True
        if not eklendi:
            break
    return out


# ---------------------------------------------------------------- istek türü
SELAM = re.compile(r"^(merhaba|selam|selamlar|hey|gunaydin|iyi (aksamlar|gunler|geceler)|naber|nasilsin|ne haber)\b")
KIMLIK = re.compile(r"\b(sen kimsin|kimsin|adin ne|ismin ne|seni kim|kim yapti|kim gelistirdi|nesin sen|kendini tanit|hangi modelsin)\b")
YARATICI = re.compile(r"\b(siir|hikaye|oyku|masal|sarki|kompozisyon|mektup|e-?posta|mail|fikra|saka|senaryo|replik|slogan|reklam metni|deneme yaz|liste olustur)\b|\b(yaz|yazabilir|uydur|olustur)\b.*\b(siir|hikaye|oyku)")
KOD = re.compile(r"\b(kod|kodu|python|javascript|html|css|sql|fonksiyon|program|script|regex|komut satiri)\b")
MATEMATIK = re.compile(r"\d\s*[+\-*/x×:]\s*\d")
HESAP_SOZ = re.compile(r"\b(hesapla|kac eder|topla|carp|bol|cikar)\b")
SORU_IZI = re.compile(r"\?|\b(nedir|kimdir|neresi|nerede|nereye|nereden|ne zaman|kim|kac|hangi|hangisi|nasil|neden|nicin|niye|"
                      r"ne kadar|var mi|varmi|var miydi|neler|ne demek|neydi|mi|mı|mu|mü|midir|mıdır|hakkinda|anlat|bilgi ver)\b")
# başlıkta geçmesi beklenmeyen, sorunun ne istediğini söyleyen sözcükler
NITELIK = re.compile(r"^(nufus|buyuk|kucuk|uzun|yuksek|dogdu|dogum|dogdugu|neler|zaman|kadar|yil|yilda|yilinda|kimdir|nedir)")
TAKIP = re.compile(r"^(peki|orada|orasi|oraya|orada|ya|burada|bunun|onun|orada)\b")


def bilgi_sorusu_mu(metin):
    """Son kullanıcı mesajı bilgi sorusu gibi mi? (hesap, selam, kimlik, yaratıcı yazım, kod değilse)"""
    ham = (metin or "").strip()
    if not ham or len(ham) > 400:
        return False
    if ham.startswith(BELGE_ONEKI):
        return False
    k = " ".join(_sozcukler(ham))
    if not k:
        return False
    if SELAM.search(k) and len(k.split()) <= 5:
        return False
    if KIMLIK.search(k):
        return False
    if YARATICI.search(k):
        return False
    if KOD.search(k) or "```" in ham:
        return False
    if MATEMATIK.search(ham):
        return False
    if len(re.findall(r"\d+", ham)) >= 2 and not re.search(r"yıl|tarih|nüfus|doğ", ham.lower()):
        return False          # sözel problem (ör. gözlük sorusu): belge aranmaz
    if HESAP_SOZ.search(k) and re.search(r"\d", k):
        return False
    if not SORU_IZI.search(_katla(ham)) and not SORU_IZI.search(k):
        return False
    return bool(_icerik(ham))


def _icerik(metin):
    """Konu taşıyan sözcükler (işlev sözcükleri atılır)."""
    return [w for w in _sozcukler(metin) if w not in ISLEV and not w.isdigit() or (w.isdigit() and len(w) == 4)]


# ---------------------------------------------------------------- dizin
def _baslik_ayir(anahtar):
    return [w for w in anahtar.split() if w]


def hazirla():
    """Dizinleri belleğe alır. Wiki dosyaları yoksa sessizce kapalı kalır."""
    with _kilit:
        if _durum["hazir"] or _durum["kapali"]:
            return _durum["hazir"]
        if not araclar.wiki_var():
            _durum["kapali"] = True
            return False
        t0 = time.time()
        veri = None
        if os.path.exists(ONBELLEK):
            try:
                with open(ONBELLEK, "rb") as f:
                    veri = pickle.load(f)
                if veri.get("surum") != SURUM:
                    veri = None
            except Exception:
                veri = None
        if veri is None:
            veri = _kur()
            try:
                os.makedirs(os.path.dirname(ONBELLEK), exist_ok=True)
                with open(ONBELLEK + ".tmp", "wb") as f:
                    pickle.dump(veri, f, protocol=4)
                os.replace(ONBELLEK + ".tmp", ONBELLEK)
            except OSError:
                pass
        _durum.update(veri["veri"])
        _durum["hazir"] = True
        _durum["kurulum_sn"] = round(time.time() - t0, 2)
        return True


def _kur():
    """Başlık sözcük dizini + 'bilinen adıyla ...' takma adları. Bir kez kurulur."""
    with open(araclar.DIZIN, "rb") as f:
        dizin = pickle.load(f)
    basliklar = []          # [(katlanmış başlık sözcükleri, dil, konum, görünen başlık)]
    kayit = {}              # (dil, konum) -> sıra
    ters = {}               # sözcük -> [sıra]
    for anahtar, (dil, konum) in dizin.items():
        kk = _katla(anahtar)
        sira = len(basliklar)
        basliklar.append((kk, dil, konum, anahtar))
        kayit[(dil, konum)] = sira
        for w in set(kk.split()):
            ters.setdefault(w, []).append(sira)
    # Takma adlar: maddenin ilk paragrafında "bilinen adıyla X", "olarak da bilinen X", "ya da kısaca X"
    takma = {}
    kalip = re.compile(r"(?:bilinen adıyla|olarak da bilinen adıyla|diğer adıyla|ya da kısaca|veya kısaca)\s+([^,\.\(\)\n]{3,60})")
    for dil, yol in araclar.WIKI.items():
        p = os.path.join(ROOT, yol)
        if not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            konum = 0
            for satir in f:
                if "adıyla".encode() in satir[:1500] or "kısaca".encode() in satir[:1500]:
                    try:
                        metin = json.loads(satir)["text"]
                    except Exception:
                        konum += len(satir)
                        continue
                    bas, _, govde = metin.partition("\n\n")
                    for m in kalip.finditer(govde[:700]):
                        ham_ad = m.group(1)
                        for parca in re.split(r"\s+(?:ya da|veya)\s+(?:kısaca\s+)?|\s+kısaca\s+", ham_ad):
                            ad = " ".join(re.findall(r"[a-z0-9]+", _katla(parca)))
                            if 2 <= len(ad.split()) <= 6 and ad not in takma:
                                takma[ad] = (dil, konum, bas)
                konum += len(satir)
    return {"surum": SURUM, "veri": {"basliklar": basliklar, "kayit": kayit, "ters": ters, "takma": takma}}


def _oku_madde(dil, konum):
    yol = os.path.join(ROOT, araclar.WIKI[dil])
    if not os.path.exists(yol):
        return None
    with open(yol, "rb") as f:
        f.seek(konum)
        try:
            return json.loads(f.readline())["text"]
        except Exception:
            return None


def _tam_baslik(ifade):
    """Katlanmış ifade bir başlıkla birebir eşleşiyor mu -> (dil, konum, başlık)"""
    for kk, dil, konum, gorunen in ():
        pass
    return None


# ---------------------------------------------------------------- aday bulma
def _baslik_haritasi():
    h = _durum.get("harita")
    if h is None:
        h = {}
        for kk, dil, konum, gorunen in _durum["basliklar"]:
            h.setdefault(kk, (dil, konum, gorunen))
        _durum["harita"] = h
    return h


def _adaylar(kelimeler, baglam=()):
    """Sorgu sözcüklerinden aday maddeler -> [(puan, dil, konum, başlık, kapsanan sözcükler)]"""
    if not kelimeler:
        return []
    harita = _baslik_haritasi()
    ters = _durum["ters"]
    basliklar = _durum["basliklar"]
    takma = _durum["takma"]
    kok = [_kokler(w) for w in kelimeler]
    aday = {}

    def ekle(dil, konum, baslik, puan, kapsanan):
        key = (dil, konum)
        eski = aday.get(key)
        if eski is None or puan > eski[0]:
            aday[key] = (puan, dil, konum, baslik, kapsanan)

    n = len(kelimeler)
    # 1) ardışık sözcük dizileri, birebir başlık ya da takma ad
    for uz in range(n, 0, -1):
        for i in range(n - uz + 1):
            parca = kelimeler[i:i + uz]
            if uz == 1 and (len(parca[0]) < 3):
                continue
            secenekler = [[parca[j]] if j < uz - 1 else kok[i + j] for j in range(uz)]
            # son sözcüğün ekleri atılmış biçimleri de denenir
            for son in secenekler[-1]:
                ifade = " ".join(parca[:-1] + [son])
                for kaynak, agirlik in ((harita, 1.0), (takma, 0.95)):
                    v = kaynak.get(ifade)
                    if v:
                        dil, konum, bas = v
                        puan = 10.0 * uz * agirlik + (3.0 if uz == n else 0.0)
                        # başlık sorgunun tamamını karşılıyorsa en iyi aday
                        ekle(dil, konum, bas, puan, set(range(i, i + uz)))
    # 2) birden çok sözcük: başlığında sorgu sözcüklerinin çoğu geçen maddeler (ör. "ataturk orman ciftligi hayvanat bahcesi")
    if n >= 1:
        tum = set(kelimeler) | set(baglam)
        gorulen = set()
        for idx, ks in enumerate(kok):
            for kv in ks:
                for sira in ters.get(kv, [])[:4000]:
                    if sira in gorulen:
                        continue
                    gorulen.add(sira)
                    kk, dil, konum, gorunen = basliklar[sira]
                    bs = set(kk.split())
                    kapsanan = set()
                    for j, kj in enumerate(kok):
                        if bs & set(kj):
                            kapsanan.add(j)
                    baglam_var = bool(set(baglam) & bs)
                    if len(kapsanan) + (1 if baglam_var else 0) < 2 and not (n == 1 and baglam_var):
                        continue
                    fazla = len([w for w in bs if w not in tum and w not in ISLEV])
                    puan = 4.0 * len(kapsanan) + (5.0 if baglam_var else 0.0) - 1.2 * fazla - 0.3 * len(bs)
                    # bağlam varken sorgu sözcüklerinin tümünü başlığında taşıyan maddeler elenmez
                    if puan > 3.0 or (baglam and kelimeler and len(kapsanan) == len(kelimeler)):
                        ekle(dil, konum, gorunen, max(puan, 3.1), kapsanan)
    if baglam:
        bk = set()
        for b in baglam:
            bk.update(k for k in _kokler(b) if len(k) >= 4)
        ifade = " ".join(kelimeler)
        for puan, dil, konum, baslik, kapsanan in list(aday.values()):
            if len(kapsanan) < len(kelimeler) or ifade not in _katla(baslik):
                continue
            metin = _oku_madde(dil, konum)
            if not metin:
                continue
            mk = _katla(metin[:6000])
            gecen = sum(mk.count(b) for b in bk)
            if gecen and _katla(baslik) == ifade:
                gecen = 0          # genel madde bağlamla eşleşmiş sayılmaz
            if gecen:
                # bağlam sözcüğü metinde ne kadar sık geçiyorsa o kadar ilgili; sorgunun kendisiyle aynı adlı
                # genel madde (ör. "Hayvanat bahçesi") tek bir geçişle öne geçmesin
                ek = 6.0 + 4.0 * min(gecen, 4)
                if _katla(baslik) != ifade:
                    ek += 4.0
                ekle(dil, konum, baslik, puan + ek, set(kapsanan))
    out = sorted(aday.values(), key=lambda x: -x[0])
    return out


def _konu_baglami(onceki_kullanici):
    """Önceki kullanıcı mesajlarından konu sözcükleri (en yeniden başlayarak)."""
    for m in reversed(onceki_kullanici or []):
        kel = _icerik(m)
        if not kel:
            continue
        adaylar = _adaylar(kel)
        if adaylar and adaylar[0][0] >= 8.0:
            # en iyi adayın başlık sözcükleri + sorgu sözcükleri
            bs = [w for w in _katla(adaylar[0][3]).split() if w not in ISLEV]
            return list(dict.fromkeys(kel + bs))
    return []


# ---------------------------------------------------------------- pasaj seçimi
NIYET = [
    (re.compile(r"nufus"), ["nufus"]),
    (re.compile(r"ne zaman|dogdu|dogum|kac yilinda|hangi yil|tarih"), ["dog", "yil"]),
    (re.compile(r"neler var|nereler|gezilecek|gezilir|gorulecek"), ["muze", "turizm", "kale", "park", "cami", "tarihi"]),
    (re.compile(r"baskent"), ["baskent"]),
    (re.compile(r"en buyuk|en uzun|en yuksek|en kucuk"), ["en buyuk", "en uzun", "en yuksek", "en kucuk"]),
    (re.compile(r"nerede|neresi|nereli"), ["yer al", "bulun", "sehr", "il"]),
]


def _pasajlar(metin, soru, kelimeler, baglam, butce):
    bas, _, govde = metin.partition("\n\n")
    paragraflar = [p.strip() for p in govde.split("\n\n") if p.strip()]
    if re.search(r"baskent", _katla(soru)):
        # "başkent Ankara" gibi cümleler öne alınır; tarihî başka başkentlerden söz eden paragraflar yanıltmasın
        cumleler = []
        for p in paragraflar:
            for c in re.split(r"(?<=[.!?])\s+", p):
                if re.search(r"başkent\w*\s+[A-ZÇĞİÖŞÜ]", c):
                    cumleler.append(c.strip())
        if cumleler:
            # "X'in başkenti Y'dir" biçimindeki kesin cümleler önce
            cumleler.sort(key=lambda c: 0 if re.search(r"başkenti\s+[A-ZÇĞİÖŞÜ]\w+['’]?(dır|dir|dur|dür)\b", c) else 1)
            kesin = [c for c in cumleler if re.search(r"başkenti\s+[A-ZÇĞİÖŞÜ]\w+['’]?(dır|dir|dur|dür)\b", c)]
            paragraflar = [paragraflar[0]] + (kesin[:1] if kesin else cumleler[:2])
    if not paragraflar:
        return bas, ""
    en_kal = re.search(r"en (büyük|küçük|uzun|yüksek|kalabalık)\s+\w+", soru.lower())
    if en_kal:
        # "en büyük gezegen" gibi ifadeyi içeren cümleler giriş paragrafının hemen ardına alınır
        ifade = en_kal.group(0)
        cumleler = []
        for p in paragraflar[1:]:
            for c in re.split(r"(?<=[.!?])\s+", p):
                if ifade in c.lower() and c.strip() not in cumleler:
                    cumleler.append(c.strip())
        if cumleler:
            paragraflar = [paragraflar[0]] + cumleler[:2]
    kokler = set()
    for w in list(kelimeler) + list(baglam):
        kokler.update(k for k in _kokler(w) if len(k) >= 3)
    sk = _katla(soru)
    niyet = []
    for kal, ekler in NIYET:
        if kal.search(sk):
            niyet += ekler
    puanli = []
    for i, p in enumerate(paragraflar):
        if len(p) < 20 and i > 0:
            continue          # ara başlık
        if i > 0 and p[-1] not in '.!?':
            continue          # kategori ya da liste satırı (cümle değil)
        pk = _katla(p)
        puan = sum(1.0 for k in kokler if k in pk)
        for ny in niyet:
            if ny in pk:
                puan += 3.0
                if ny == "nufus" and re.search(r"\d[\d\.]+", p):
                    puan += 1.5
                if ny == "baskent" and re.search(r"başkent\w*\s+[A-ZÇĞİÖŞÜ]", p):
                    puan += 2.0
        if i == 0:
            puan += 4.0       # giriş paragrafı tanımı verir
        puanli.append((puan, i, p))
    puanli.sort(key=lambda x: (-x[0], x[1]))
    secili, uzunluk = [], 0
    # giriş paragrafı önce ayrılır
    for puan, i, p in puanli:
        if i == 0:
            parca = p if len(p) <= PASAJ_KARAKTER else p[:PASAJ_KARAKTER].rsplit(" ", 1)[0] + "…"
            secili.append((0, parca))
            uzunluk += len(parca)
    for puan, i, p in puanli:
        if i == 0:
            continue
        if puan <= 0 and secili:
            break
        if len(secili) >= 3:
            break
        parca = p if len(p) <= PASAJ_KARAKTER else p[:PASAJ_KARAKTER].rsplit(" ", 1)[0] + "…"
        if uzunluk + len(parca) > butce:
            kalan = butce - uzunluk
            if kalan < 250:
                break
            parca = parca[:kalan].rsplit(" ", 1)[0] + "…"
        secili.append((i, parca))
        uzunluk += len(parca)
    secili.sort()
    return bas, "\n".join(p for _, p in secili)


def getir(mesajlar, tok=None, en_fazla_token=320):
    """mesajlar: [{role, content}] (son eleman kullanıcı mesajı).
    Döner: {"belge": str, "kaynaklar": [{"baslik", "url"}], "sorgu": str, "sure_sn": float} ya da None."""
    t0 = time.time()
    if not mesajlar or mesajlar[-1].get("role") != "user":
        return None
    soru = str(mesajlar[-1].get("content") or "")
    if not bilgi_sorusu_mu(soru):
        return None
    if not hazirla():
        return None
    kelimeler = _icerik(soru)
    onceki = [str(m.get("content") or "") for m in mesajlar[:-1] if m.get("role") == "user"]
    onceki = [re.sub(r"^" + re.escape(BELGE_ONEKI) + r".*?\n\n", "", o, flags=re.S) for o in onceki]
    baglam = []
    kendi = _adaylar(kelimeler)
    # takip sorusu: önceki turlardaki konu eklenir (ör. "Ankara" + "hayvanat bahçesi var mı?")
    if onceki:
        zayif = (not kendi) or kendi[0][0] < 10.0 * max(1, len(kelimeler)) or len(kelimeler) <= 3
        if zayif or TAKIP.search(_katla(soru)):
            baglam = [b for b in _konu_baglami(onceki) if b not in kelimeler]
    adaylar = _adaylar(kelimeler, baglam) if baglam else kendi
    if not adaylar:
        return None
    en_iyi = adaylar[0]
    # alaka eşiği: en az bir konu sözcüğü başlıkta birebir bulunmalı ve puan yeterli olmalı
    if en_iyi[0] < 6.0:
        return None
    konu = [w for w in kelimeler if not NITELIK.match(w)] or kelimeler
    gerekli = 1 if len(konu) <= 2 else math.ceil(len(konu) * 0.6)
    kapsanan_konu = sum(1 for j in en_iyi[4] if j < len(kelimeler) and not NITELIK.match(kelimeler[j]))
    if kapsanan_konu < gerekli:
        return None
    secilen = [en_iyi]
    for a in adaylar[1:]:
        if len(secilen) >= 2:
            break
        # ikinci kaynak yalnız güçlü ve farklıysa
        if a[0] >= max(9.0, en_iyi[0] * 0.75) and a[3] != en_iyi[3] and len(_katla(a[3]).split()) > 1 and _katla(a[3]) not in _katla(en_iyi[3]):
            secilen.append(a)
    parcalar, kaynaklar = [], []
    butce = BELGE_KARAKTER // len(secilen)
    for puan, dil, konum, baslik, kapsanan in secilen:
        metin = _oku_madde(dil, konum)
        if not metin:
            continue
        bas, pasaj = _pasajlar(metin, soru, kelimeler, baglam, butce)
        if not pasaj:
            continue
        # "Ankara (/ˈaŋkaɾa/), ..." gibi okunus parantezleri modeli yaniltabiliyor
        pasaj = re.sub(r"\s*\(/[^()]*/\)", "", pasaj)
        parcalar.append(bas.strip() + "\n" + pasaj)
        kaynaklar.append({"baslik": bas.strip(), "url": f"https://{dil}.wikipedia.org/wiki/" + bas.strip().replace(" ", "_")})
    if not parcalar:
        return None
    belge = "\n\n".join(parcalar)
    if tok is not None:
        ids = tok.encode(belge).ids
        if len(ids) > en_fazla_token:
            belge = tok.decode(ids[:en_fazla_token]).rsplit(" ", 1)[0] + "…"
    return {"belge": belge, "kaynaklar": kaynaklar, "sorgu": " ".join(baglam + kelimeler),
            "sure_sn": round(time.time() - t0, 3)}


def belge_ekle(soru, belge):
    return BELGE_ONEKI + "\n\n" + belge.strip() + "\n\n" + soru.strip()
