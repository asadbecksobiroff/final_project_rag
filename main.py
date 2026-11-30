"""
Yakuniy loyiha — 6-karta: Hujjat bo'yicha savol-javob (RAG)
Ma'lumot: data/python_qollanma.txt

Ishga tushirish:
    python main.py                 # testlar + interaktiv rejim
    python main.py "Funksiya nima?"  # bitta savolga javob
"""
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------- 1-qadam. Karta
KARTA = 6

# ---------------------------------------------------------------- 2-qadam. Ma'lumot
# Fayl yo'li skript turgan papkaga nisbatan olinadi (data/ papkasi skript yonida bo'lsin)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAYL = os.path.join(BASE_DIR, "data", "python_qollanma.txt")

with open(FAYL, encoding="utf-8") as f:
    bolaklar = [b.strip() for b in f.read().split("\n\n") if b.strip()]

# ---------------------------------------------------------------- 3-qadam. Model
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
X = vec.fit_transform(bolaklar)
CHEGARA = 0.1


# ---------------------------------------------------------------- 5-qadam. ishlat
def ishlat(savol):
    s = cosine_similarity(vec.transform([savol]), X)[0]
    i = int(s.argmax())
    if s[i] < CHEGARA:
        return "Javob topilmadi: savol qo'llanmaga aloqador emas"
    return f"{bolaklar[i]}\n\nManba: {i+1}-bo'lak (o'xshashlik {s[i]:.2f})"


# ---------------------------------------------------------------- 4-qadam. Tekshirish
sinov = [
    ("Funksiya nima?", "def"),
    ("O'zgaruvchi nima?", "o'zgaruvchi"),
    ("Ro'yhat qanday yaratiladi?", "ro'yhat"),
    ("Sikl qanday yoziladi?", "for"),
    ("Bugun ob-havo qanday?", "topilmadi"),
    ("Eng yaxshi pitsa retsepti?", "topilmadi"),
]


def tekshir():
    natijalar = [kalit.lower() in ishlat(q).lower() for q, kalit in sinov]
    for (q, _), ok in zip(sinov, natijalar):
        print(ok, "|", q)
    metrika = sum(natijalar) / len(natijalar)
    metrika_nomi = "To'g'ri javoblar ulushi (6 ta o'z misolimda)"
    print(metrika_nomi, "=", metrika)
    return metrika, metrika_nomi


# ---------------------------------------------------------------- 6-qadam. Model qayerda adashadi?
qiyin = [
    "Funkisyani qanday chaqiraman?",
    "Kod xato bersa nima qilaman?",
    "Ro'yhatdan element o'chirish",
]
xatolar = list(qiyin)  # 6-qadam: model adashishi mumkin bo'lgan savollar


def xatolarni_korsat():
    for q in qiyin:
        print("Savol:", q)
        print(ishlat(q)[:300])
        print("-" * 40)


# ---------------------------------------------------------------- Asosiy qism
if __name__ == "__main__":
    print(len(bolaklar), "ta bo'lak yuklandi\n")

    # Bitta savol buyruq qatorida berilgan bo'lsa — faqat javob
    if len(sys.argv) > 1:
        print(ishlat(" ".join(sys.argv[1:])))
        sys.exit(0)

    print("=== 4-qadam: tekshirish ===")
    metrika, metrika_nomi = tekshir()

    print("\n=== 6-qadam: qiyin savollar ===")
    xatolarni_korsat()

    print("\n=== Interaktiv rejim (chiqish uchun bo'sh qator) ===")
    while True:
        try:
            savol = input("Savol: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not savol:
            break
        print(ishlat(savol), "\n")
