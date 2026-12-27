"""SpillTheTruth: web pendeteksi berita hoaks.   Jalankan:  streamlit run app.py"""
import html
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer

from src.config import BERT_MAX_LEN, DISTILBERT_SOURCE, LABEL_NAMES, MODELS_DIR, RESULTS_DIR
from src.distilbert_model import DistilBertPredictor
from src.scratch_models import ScratchPredictor

CLASS_NAMES = [LABEL_NAMES[0], LABEL_NAMES[1]]
FAKE_IDX = CLASS_NAMES.index("Fake")

MODELS = {
    "DistilBERT": ("distilbert", "Model pretrained yang di-fine-tune. Biasanya paling akurat."),
    "Transformer": ("transformer", "Self-attention yang dilatih dari nol."),
    "BiLSTM": ("bilstm", "Recurrent dua arah. Ringan dan cepat."),
}
PRETTY = {"bilstm": "BiLSTM", "transformer": "Transformer", "distilbert": "DistilBERT", "ensemble": "Ensemble"}

UNSURE_BELOW = 75  # di bawah ini (persen) hasil ditampilkan sebagai "belum yakin"
RED, GREEN, AMBER = "#C4604F", "#3F7A55", "#B08A2E"

EXAMPLE_HOAX = (
    "UNBELIEVABLE! Secret documents PROVE the government has been hiding the truth about the election, "
    "and the mainstream media refuses to report it! SHARE this before they delete it!"
)
EXAMPLE_REAL = (
    "The central bank said on Tuesday it would keep interest rates unchanged, citing stable inflation and "
    "steady employment figures in the latest quarterly report, according to a statement released in the capital."
)

HYPE_WORDS = ["unbelievable", "shocking", "bombshell", "exposed", "secret", "banned", "wake up",
              "they don't want you", "before they delete", "share this", "mainstream media", "hidden truth"]
SOURCE_WORDS = ["according to", "said on", "told reporters", "said in a statement", "spokesman",
                "spokeswoman", "spokesperson", "officials said", "the report", "the study"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Albert+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#EEF3EC;--panel:#E1EBE1;--panel2:#D2E0D3;--line:#C6D6C7;--ink:#243329;--muted:#62786A;--deep:#35553F}
html,body,.stApp,[data-testid="stAppViewContainer"],button,input,textarea{font-family:'Albert Sans',system-ui,sans-serif}
.stApp{background:var(--bg);color:var(--ink)}
.stApp p,.stApp li,.stApp label,.stApp span{color:inherit}
[data-testid="stAppViewContainer"],[data-testid="stMain"],header[data-testid="stHeader"]{background:transparent!important}
[data-testid="stToolbar"],footer,#MainMenu,[data-testid="stDecoration"],[data-testid="stAppDeployButton"]{display:none!important}
.block-container{max-width:100%;padding:3.4rem 3.5rem 4rem}
@media (max-width:760px){.block-container{padding:3.2rem 1rem 3rem}}

.hero{padding:.2rem 0 1rem;border-bottom:1px solid var(--line);margin:0 0 .6rem}
.hero .brand{font-weight:800;font-size:clamp(2rem,3.6vw,2.8rem);line-height:1;letter-spacing:-.02em;margin:0;color:var(--deep)}
.hero .tag{font-size:1.05rem;margin:8px 0 0;color:var(--ink)}
.hero .desc{margin:4px 0 0;font-size:.95rem;color:var(--muted)}
.how{margin:0 0 1rem;color:var(--muted);font-size:.95rem}

.stTabs [role="tablist"]{gap:26px;border-bottom:none!important;box-shadow:none!important;padding:2px 0 10px}
.stTabs div:has(>[role="tablist"]){border-bottom:none!important;box-shadow:none!important}
.stTabs [role="tab"]{border:none!important;border-bottom:3px solid transparent!important;border-radius:0!important;background:transparent!important;padding:6px 2px!important;height:auto!important;margin:0!important}
.stTabs [role="tab"] p{font-weight:600;font-size:1rem;margin:0;color:var(--muted)}
.stTabs [role="tab"]:hover p{color:var(--ink)}
.stTabs [role="tab"][aria-selected="true"]{border-bottom-color:var(--deep)!important}
.stTabs [role="tab"][aria-selected="true"] p{color:var(--deep);font-weight:700}
.stTabs [role="tablist"]::after,.stTabs [role="tablist"]::before,.stTabs [role="tab"]>div:empty,.stTabs [role="tab"]::before,.stTabs [role="tab"]::after,
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.react-aria-SelectionIndicator{display:none!important}
h3.panel{font-weight:800;font-size:1.25rem;margin:.1rem 0 .8rem;color:var(--deep)}

div[data-testid="stTextArea"] textarea{background:#F8FBF7;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:14px 16px;line-height:1.6}
div[data-testid="stTextArea"] textarea:focus{border-color:var(--deep);box-shadow:0 0 0 2px rgba(53,85,63,.15);outline:none}
div[data-testid="stTextArea"] textarea::placeholder{color:#8DA294}
div[data-testid="stTextArea"] label p,div[data-testid="stRadio"]>label p{font-weight:600;color:var(--ink)}
.stButton>button,[data-testid="stDownloadButton"] button{border-radius:8px;border:1px solid var(--deep);background:transparent;color:var(--deep);font-weight:600;padding:.5rem 1.3rem;transition:background .15s}
.stButton>button:hover,[data-testid="stDownloadButton"] button:hover{background:var(--panel);border-color:var(--deep);color:var(--deep)}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:var(--deep);color:#EEF3EC;border-color:var(--deep)}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#456B52;color:#EEF3EC}
.stButton>button:disabled{opacity:.45}
.stButton>button:focus-visible{outline:3px solid #6F9A7B;outline-offset:2px}
div[role="radiogroup"]{gap:10px;flex-wrap:wrap}
div[role="radiogroup"] label{background:transparent;border:1px solid var(--line);border-radius:8px;padding:4px 14px;margin:0}
div[role="radiogroup"] label:has(input:checked){background:var(--panel2);border-color:var(--deep)}
div[role="radiogroup"] label p{font-weight:600;color:var(--ink)}
details{background:transparent!important;border:1px solid var(--line)!important;border-radius:8px!important}
[data-testid="stAlert"]{background:var(--panel);border:1px solid var(--line);border-radius:8px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px;overflow:hidden}
[data-testid="stMetric"]{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 18px}
[data-testid="stCaptionContainer"],.stCaption{color:var(--muted)}
[data-testid="stImage"] img{border-radius:8px;border:1px solid var(--line)}

.report{background:#F8FBF7;border:1px solid var(--line);border-radius:10px;overflow:hidden}
.verdict{display:flex;gap:16px;align-items:stretch;padding:20px 24px 14px}
.verdict .badge{display:none}
.verdict::before{content:"";width:5px;border-radius:3px;background:var(--vc)}
.verdict .lab{font-weight:800;font-size:2.4rem;line-height:1;color:var(--vc);margin:0}
.verdict .sub{color:var(--ink);margin:6px 0 0;max-width:60ch;font-size:.95rem}
.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;padding:6px 24px 4px}
.facts>div{background:var(--panel);border-radius:8px;padding:10px 16px}
.facts .k{font-size:.82rem;color:var(--muted)}
.facts .v{font-weight:700;font-size:1.1rem;color:var(--ink)}
.sect{padding:16px 24px 4px}
.sect h4{font-weight:700;font-size:1.02rem;margin:0 0 10px;color:var(--deep)}
.meter{display:flex;height:12px;border-radius:99px;overflow:hidden;background:var(--panel2)}
.meter .r{background:__GREEN__}.meter .f{background:__RED__}
.meter-key{display:flex;justify-content:space-between;font-size:.86rem;color:var(--muted);margin-top:6px}
.ev{display:grid;grid-template-columns:110px 1fr 56px;gap:12px;align-items:center;padding:6px 0;border-bottom:1px solid var(--panel2);font-size:.95rem}
.ev .track{height:8px;background:var(--panel2);border-radius:99px}
.ev .fill{height:8px;border-radius:99px}
.ev .n{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.read{line-height:2.05;font-size:1rem;color:var(--ink)}
.mk-for{background:linear-gradient(transparent 55%,var(--vc-t) 55%);border-bottom:2px solid var(--vc);padding:0 1px}
.mk-against{background:var(--panel2);border-radius:3px;padding:0 2px}
.key{font-size:.86rem;color:var(--muted);margin-top:8px}
.key i{display:inline-block;width:20px;height:8px;margin:0 6px 0 0;border-radius:99px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{border:1px solid var(--line);border-radius:6px;padding:3px 11px;font-size:.88rem;background:var(--panel)}
.chip.warn{border-color:#E3AFA5;background:#F7DDD8}.chip.ok{border-color:#A9CDB0;background:#D9ECDC}
.note{font-size:.86rem;color:var(--muted);margin-top:8px}
.foot{padding:8px 24px 22px;font-size:.86rem;color:var(--muted)}

.card2{background:#F8FBF7;border:1px solid var(--line);border-radius:10px;padding:18px 22px;height:100%}
.card2 h4{font-weight:700;font-size:1.08rem;margin:0 0 8px;color:var(--deep)}
.card2 p{margin:0 0 8px;line-height:1.65;color:var(--ink)}
.card2 ul{margin:6px 0 0;padding-left:1.1rem;line-height:1.7}
.card2 li{color:var(--ink)}
.stat{border-radius:8px;padding:14px 20px;background:var(--panel)!important}
.stat .v{font-weight:800;font-size:1.8rem;line-height:1.1;color:var(--deep)}
.stat .k{font-size:.86rem;color:var(--muted);margin-top:2px}
.steps{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.steps span{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:3px 11px;font-size:.9rem}
.steps b{color:var(--muted)}
</style>
""".replace("__RED__", RED).replace("__GREEN__", GREEN)


def text_clues(text: str):
    """Ciri bahasa yang sering muncul di hoaks. Aturan sederhana, BUKAN keluaran model."""
    words = re.findall(r"[A-Za-z']+", text)
    n = len(words)
    low = text.lower()
    caps = sum(1 for w in words if len(w) >= 4 and w.isupper())
    bang = text.count("!")
    hype = [w for w in HYPE_WORDS if w in low]
    src = [w for w in SOURCE_WORDS if w in low]
    out = []
    if caps >= 3:
        out.append(("warn", f"{caps} kata huruf kapital semua"))
    if bang >= 2:
        out.append(("warn", f"{bang} tanda seru"))
    if hype:
        out.append(("warn", "kata pancingan: " + ", ".join(hype[:3])))
    if src:
        out.append(("ok", "menyebut sumber: " + src[0]))
    if 0 < n < 40:
        out.append(("", f"teks baru {n} kata, prediksi kurang stabil"))
    return out


def marker_text(text: str, weights: dict) -> str:
    peak = max((abs(w) for w in weights.values()), default=1) or 1
    out = []
    for tok in re.split(r"(\s+)", text):
        w = weights.get(re.sub(r"\W+", "", tok))
        if w is None:
            out.append(html.escape(tok))
        else:
            cls = "mk-for" if w > 0 else "mk-against"
            out.append(f'<span class="{cls}">{html.escape(tok)}</span>')
    return "".join(out)


def fmt(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def share_card(is_fake, conf, text, model_name) -> bytes:
    """Kartu hasil 1080x1080 (PNG), polos."""
    import io
    import textwrap

    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

    def font(size, bold=True):
        try:
            return ImageFont.truetype(str(fdir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)
        except OSError:
            return ImageFont.load_default()

    ink, muted, deep = "#243329", "#62786A", "#35553F"
    unsure = conf < UNSURE_BELOW
    label, color = ("Belum yakin", AMBER) if unsure else (("Hoaks", RED) if is_fake else ("Asli", GREEN))
    W = 1080
    im = Image.new("RGB", (W, W), "#EEF3EC")
    d = ImageDraw.Draw(im)
    d.text((80, 80), "SpillTheTruth", font=font(56), fill=deep)
    d.text((82, 152), "Spill the Facts, Not the Fake.", font=font(28, False), fill=muted)
    d.line((80, 215, W - 80, 215), fill="#C6D6C7", width=3)

    d.text((80, 270), "Hasil", font=font(28, False), fill=muted)
    d.text((80, 312), label, font=font(126), fill=color)
    d.text((82, 470), f"Keyakinan model {conf:.0f}% ({model_name})", font=font(34, False), fill=ink)

    shown = " ".join(text.split())
    shown = shown if len(shown) <= 230 else shown[:230].rsplit(" ", 1)[0] + "..."
    d.rounded_rectangle((80, 560, W - 80, 900), 14, fill="#E1EBE1")
    d.text((115, 590), "Teks yang diperiksa", font=font(28), fill=deep)
    y = 644
    for line in textwrap.wrap(shown, 50)[:6]:
        d.text((115, y), line, font=font(30, False), fill=ink)
        y += 42

    d.text((80, 950), "Model membaca pola bahasa, bukan memeriksa fakta.", font=font(25, False), fill=muted)
    d.text((80, 986), "Periksa sumber aslinya sebelum menyebarkan.", font=font(25, False), fill=muted)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_predictor(key: str):
    if key == "distilbert":
        return DistilBertPredictor(DISTILBERT_SOURCE, BERT_MAX_LEN)
    return ScratchPredictor(MODELS_DIR / key)


def available(key):
    if key == "distilbert":
        return Path(DISTILBERT_SOURCE).exists() or bool(os.getenv("DISTILBERT_SOURCE"))
    return (MODELS_DIR / key / "model.pt").exists()


def set_example(text):
    st.session_state["news"] = text


def result_html(is_fake, conf, p_real, p_fake, pairs, text, model_name) -> str:
    word = "hoaks" if is_fake else "asli"
    other = "asli" if is_fake else "hoaks"
    n_words = len(text.split())
    if conf < UNSURE_BELOW:
        label, color, tint = "Belum yakin", AMBER, "rgba(176,138,46,.28)"
        sub = (f"Model condong ke {word}, tetapi keyakinannya hanya {conf:.0f}%. "
               "Periksa ke sumber resmi sebelum menyimpulkan.")
    elif is_fake:
        label, color, tint = "Hoaks", RED, "rgba(196,96,79,.24)"
        sub = "Pola bahasa teks ini mirip berita hoaks pada data latih."
    else:
        label, color, tint = "Asli", GREEN, "rgba(63,122,85,.26)"
        sub = "Pola bahasa teks ini mirip berita asli pada data latih."
    vbg = "#E1EBE1"
    glyph = {"Hoaks": "!", "Asli": "&#10003;"}.get(label, "?")
    parts = [
        f'<div class="report" style="--vc:{color};--vc-t:{tint};--vbg:{vbg}">',
        f'<div class="verdict"><div class="badge">{glyph}</div><div><p class="lab">{label}</p>'
        f'<p class="sub">{html.escape(sub)}</p></div></div>',
        '<div class="facts">'
        f'<div><div class="k">Keyakinan</div><div class="v">{conf:.0f}%</div></div>'
        f'<div><div class="k">Model</div><div class="v">{html.escape(model_name)}</div></div>'
        f'<div><div class="k">Panjang teks</div><div class="v">{n_words} kata</div></div></div>',
        '<div class="sect"><h4>Peluang tiap kelas</h4>'
        f'<div class="meter" role="img" aria-label="Asli {p_real:.0f} persen, hoaks {p_fake:.0f} persen">'
        f'<span class="r" style="width:{p_real:.1f}%"></span><span class="f" style="width:{p_fake:.1f}%"></span></div>'
        f'<div class="meter-key"><span>Asli {p_real:.0f}%</span><span>Hoaks {p_fake:.0f}%</span></div></div>',
    ]
    if pairs:
        weights = dict(pairs)
        peak = max(abs(w) for _, w in pairs) or 1
        top = sorted(pairs, key=lambda p: -abs(p[1]))[:6]
        rows = "".join(
            f'<div class="ev"><span>{html.escape(wd)}</span><div class="track"><div class="fill" '
            f'style="width:{abs(w) / peak * 100:.0f}%;background:{color if w > 0 else "#B9CDBB"}"></div></div>'
            f'<span class="n">{"+" if w > 0 else "-"}{abs(w):.2f}</span></div>' for wd, w in top)
        parts += [
            '<div class="sect"><h4>Kata yang jadi petunjuk (LIME)</h4>' + rows +
            f'<div class="key" style="margin-top:8px">Batang berwarna: kata yang jadi petunjuk {word}. Batang pucat: kata yang mirip ciri berita {other}. Makin panjang batang, makin kuat petunjuknya.</div></div>',
            '<div class="sect"><h4>Teks dengan penanda</h4>'
            f'<div class="read">{marker_text(" ".join(text.split()), weights)}</div>'
            f'<div class="key"><i style="background:{color}"></i>petunjuk {word}'
            f'&nbsp;&nbsp;&nbsp;<i style="background:#B9CDBB"></i>petunjuk {other}</div></div>',
        ]
    clues = text_clues(text)
    body = "".join(f'<span class="chip {k}">{html.escape(t)}</span>' for k, t in clues) \
        or '<span class="chip">tidak ada ciri yang mencolok</span>'
    parts += [
        '<div class="sect"><h4>Ciri bahasa pada teks</h4>'
        f'<div class="chips">{body}</div>'
        '<div class="note">Pemeriksaan aturan sederhana, terpisah dari model.</div></div>',
        '<div class="foot">Model membaca pola bahasa, bukan memeriksa fakta. Periksa sumber aslinya sebelum menyebarkan.</div>',
        "</div>",
    ]
    return "".join(p.strip() for p in parts)


# ---------------------------------------------------------------- halaman
st.set_page_config(page_title="SpillTheTruth", page_icon=None, layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><p class="brand">SpillTheTruth</p><p class="tag">Spill the Facts, Not the Fake.</p>'
    '<p class="desc">Cek apakah sebuah berita berbahasa Inggris itu hoaks atau asli, lengkap dengan alasannya.</p></div>',
    unsafe_allow_html=True)

tab_check, tab_models, tab_about = st.tabs(["Cek berita", "Perbandingan model", "Tentang"])

with tab_check:
    models = {name: v for name, v in MODELS.items() if available(v[0])}
    if not models:
        st.warning("Model belum ditemukan. Jalankan training lalu taruh folder models/ di samping app.py.")
        st.stop()

    st.markdown('<p class="how">Tempel berita, pilih model, lalu lihat hasil dan kata yang jadi petunjuknya.</p>',
                unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<h3 class="panel">Masukkan berita</h3>', unsafe_allow_html=True)
        choice = st.radio("Model", list(models), horizontal=True)
        st.caption(models[choice][1])
        text = st.text_area("Teks berita (bahasa Inggris)", key="news", height=260,
                            placeholder="Tempel judul dan isi berita di sini")
        st.caption(f"{len(text.split())} kata")
        c1, c2, c3 = st.columns([1, 1, 1.2], gap="small")
        run = c1.button("Cek berita", type="primary", disabled=not text.strip())
        c2.button("Contoh hoaks", on_click=set_example, args=(EXAMPLE_HOAX,))
        c3.button("Contoh berita asli", on_click=set_example, args=(EXAMPLE_REAL,))
        with st.expander("Pengaturan penjelasan"):
            explain = st.checkbox("Tampilkan penjelasan LIME", value=True)
            n_samples = st.slider("Jumlah sampel LIME (makin banyak makin lama)", 100, 1000, 300, 100)

    with right:
        st.markdown('<h3 class="panel">Hasil</h3>', unsafe_allow_html=True)
        if run:
            with st.spinner("Memproses..."):
                predictor = load_predictor(models[choice][0])
                probs = predictor.predict_proba([text])[0]
                pred = int(np.argmax(probs))
                pairs = []
                if explain:
                    explainer = LimeTextExplainer(class_names=CLASS_NAMES, random_state=42)
                    exp = explainer.explain_instance(text, predictor.predict_proba, num_features=10,
                                                     num_samples=n_samples, labels=(pred,))
                    pairs = exp.as_list(label=pred)
            st.session_state["last"] = dict(text=text, probs=[float(x) for x in probs], pred=pred,
                                            pairs=pairs, model=choice)

        last = st.session_state.get("last")
        if not last:
            st.info("Tempel teks berita di sebelah kiri, lalu tekan Cek berita.")
        else:
            pr, pd_ = last["probs"], last["pred"]
            st.markdown(result_html(pd_ == FAKE_IDX, pr[pd_] * 100, pr[1 - FAKE_IDX] * 100,
                                    pr[FAKE_IDX] * 100, last["pairs"], last["text"], last["model"]),
                        unsafe_allow_html=True)
            st.write("")
            st.download_button("Unduh kartu hasil (PNG)",
                               data=share_card(pd_ == FAKE_IDX, pr[pd_] * 100, last["text"], last["model"]),
                               file_name="spillthetruth.png", mime="image/png")

with tab_models:
    table = RESULTS_DIR / "comparison.csv"
    if not table.exists():
        st.info("Hasil perbandingan belum ada. Jalankan: python -m src.compare")
    else:
        df = pd.read_csv(table)
        df["Model"] = df["Model"].map(lambda m: PRETTY.get(m, m))
        best = df.loc[df["F1-score"].idxmax()]
        lat = df.dropna(subset=["Latensi CPU (ms/artikel)"])
        fast = lat.loc[lat["Latensi CPU (ms/artikel)"].idxmin()]
        par = df.dropna(subset=["Parameter (juta)"])
        small = par.loc[par["Parameter (juta)"].idxmin()]
        a, b, c = st.columns(3, gap="medium")
        with a:
            st.metric("Paling akurat", best["Model"])
            st.caption(f"F1-score {fmt(best['F1-score'])}")
        with b:
            st.metric("Paling cepat", fast["Model"])
            st.caption(f"{fmt(fast['Latensi CPU (ms/artikel)'], 1)} ms per artikel di CPU")
        with c:
            st.metric("Paling ringan", small["Model"])
            st.caption(f"{fmt(small['Parameter (juta)'], 2)} juta parameter")
        st.write("")
        st.dataframe(df.round(4), hide_index=True)
        st.caption("Ensemble merata-ratakan probabilitas ketiga model, sehingga tidak punya latensi atau ukuran sendiri.")
        img = RESULTS_DIR / "comparison.png"
        if img.exists():
            _l, _m, _r = st.columns([1, 3, 1])
            with _m:
                st.image(str(img), width=820)
        with st.expander("Confusion matrix tiap model"):
            cols = st.columns(4)
            for i, key in enumerate(["bilstm", "transformer", "distilbert", "ensemble"]):
                p = RESULTS_DIR / f"{key}_confusion_matrix.png"
                if p.exists():
                    cols[i].image(str(p), caption=PRETTY[key])

with tab_about:
    def sec(title, top=True):
        st.markdown(f'<h3 class="panel"{"" if top else " style=margin-top:1.6rem"}>{title}</h3>', unsafe_allow_html=True)

    palette = ["#3D3AE8", "#FFC83D", "#E5484D", "#1FA971"]
    counter = [0]

    def card(tag, title, body):
        c = palette[counter[0] % 4]
        counter[0] += 1
        return f'<div class="card2" style="--cc:{c}"><h4>{title}</h4>{body}</div>'

    # 1. Ringkasan
    sec("Ringkasan proyek")
    st.markdown(card(
        "Ujian Akhir Praktikum Machine Learning",
        "Deteksi Berita Hoaks Berbahasa Inggris Menggunakan BiLSTM, Transformer, dan DistilBERT "
        "dengan Explainable AI (LIME) Berbasis Web",
        "<p>Aplikasi ini mengklasifikasikan teks berita berbahasa Inggris menjadi <b>Asli</b> atau <b>Hoaks</b>, "
        "lalu menampilkan keyakinan model dan kata-kata yang mendasari keputusannya.</p>"
        "<p><b>Urgensi.</b> Hoaks menyebar jauh lebih cepat daripada kemampuan orang memverifikasinya. "
        "Deteksi otomatis bisa menjadi penyaring awal, dan penjelasan LIME membuat hasilnya bisa diperiksa, "
        "bukan sekadar dipercaya.</p>"
        "<p>Tema: Technology. Jenis data: teks. Tugas: klasifikasi biner (Asli atau Hoaks). Bahasa: Inggris.</p>"), unsafe_allow_html=True)

    # 2. Dataset dan kelas
    sec("Dataset dan kelas", top=False)
    t = st.columns(5, gap="small")
    tints = ["#E1EBE1"] * 5
    for col, tint, (v, k) in zip(t, tints, [("63.101", "artikel setelah dibersihkan"), ("2", "kelas: Real dan Fake"),
                               ("50.480", "data latih (80%)"), ("6.310", "data validasi (10%)"),
                               ("6.311", "data uji (10%)")]):
        col.markdown(f'<div class="stat" style="background:{tint}"><div class="v">{v}</div><div class="k">{k}</div></div>', unsafe_allow_html=True)
    st.write("")
    d1, d2 = st.columns(2, gap="medium")
    d1.markdown(card(
        "Sumber data", "WELFake",
        "<p>Gabungan empat sumber berita (Kaggle, McIntire, Reuters, BuzzFeed Political) yang dipublikasikan "
        "di Kaggle dan Zenodo. Data mentah berisi 72.134 baris dengan kolom judul, isi berita, dan label.</p>"
        "<p>Kelas yang dipakai: <b>Real</b> (label 0) dan <b>Fake</b> (label 1).</p>"
        '<div class="meter" style="margin-top:10px"><span class="r" style="width:55.1%"></span>'
        '<span class="f" style="width:44.9%"></span></div>'
        '<div class="meter-key"><span>Real 34.788 (55,1%)</span><span>Fake 28.313 (44,9%)</span></div>'),
        unsafe_allow_html=True)
    d2.markdown(card(
        "Pra-pemrosesan", "Dari data mentah ke data latih",
        '<div class="steps"><span>Gabung judul dan isi</span><b>&rarr;</b><span>Bersihkan URL dan HTML</span><b>&rarr;</b>'
        "<span>Buang teks kosong (71.351)</span><b>&rarr;</b><span>Buang duplikat (63.101)</span><b>&rarr;</b>"
        "<span>Split stratified 80/10/10, seed 42</span></div>"
        "<p style='margin-top:10px'>Split stratified menjaga perbandingan kelas yang sama di data latih, validasi, "
        "dan uji. Model tidak pernah melihat data uji saat training.</p>"), unsafe_allow_html=True)

    # 3. Model
    sec("Model yang digunakan", top=False)
    st.markdown("Tiga model Deep Learning dibandingkan dengan data dan pembagian yang sama, lalu digabung menjadi ensemble.")
    m = st.columns(2, gap="medium")
    m[0].markdown(card(
        "Recurrent dua arah", "BiLSTM",
        "<p>Membaca teks dari kiri ke kanan dan sebaliknya. Ringan dan cepat, dipakai sebagai pembanding dasar.</p>"
        "<ul><li>Tokenisasi kata huruf kecil, kosakata maks. 30.000, panjang maks. 300 token</li>"
        "<li>Embedding 128, BiLSTM hidden 128, max-pooling, dropout 0,4, lapisan keluaran 2 kelas</li>"
        "<li>Adam, learning rate 1e-3, cross-entropy, maks. 6 epoch dengan early stopping</li>"
        "<li>Sekitar 4,1 juta parameter</li></ul>"), unsafe_allow_html=True)
    m[1].markdown(card(
        "Attention, dilatih dari nol", "Transformer",
        "<p>Memakai self-attention tanpa pretraining, untuk melihat kemampuan attention murni pada data ini.</p>"
        "<ul><li>2 lapisan encoder, 4 head, d_model 128, feed-forward 256</li>"
        "<li>Positional embedding yang dipelajari, mean-pooling, dropout 0,2</li>"
        "<li>Adam, learning rate 5e-4, maks. 6 epoch dengan early stopping</li>"
        "<li>Sekitar 4,14 juta parameter</li></ul>"), unsafe_allow_html=True)
    st.write("")
    m = st.columns(2, gap="medium")
    m[0].markdown(card(
        "Pretrained, di-fine-tune", "DistilBERT",
        "<p>Versi ringkas BERT yang sudah memahami bahasa Inggris dari data besar. Di sini hanya disesuaikan "
        "untuk membedakan berita asli dan hoaks.</p>"
        "<ul><li>distilbert-base-uncased, panjang maks. 256 token</li>"
        "<li>2 epoch, learning rate 2e-5, batch 16, warmup 10%, fp16 di GPU</li>"
        "<li>Sekitar 67 juta parameter</li></ul>"), unsafe_allow_html=True)
    m[1].markdown(card(
        "Upaya peningkatan akurasi", "Ensemble soft voting",
        "<p>Probabilitas ketiga model dirata-ratakan, lalu kelas dengan peluang tertinggi dipilih. "
        "Tujuannya melihat apakah menggabungkan model yang berbeda cara belajarnya bisa mengungguli model tunggal.</p>"
        "<p>Upaya lain: learning rate berbeda per arsitektur dan early stopping berdasarkan macro-F1 validasi "
        "agar model tidak overfitting.</p>"), unsafe_allow_html=True)

    # 4. Hasil evaluasi
    sec("Hasil evaluasi pada data uji", top=False)
    res = RESULTS_DIR / "comparison.csv"
    if res.exists():
        rdf = pd.read_csv(res)
        rdf["Model"] = rdf["Model"].map(lambda x: PRETTY.get(x, x))
        top_row = rdf.loc[rdf["F1-score"].idxmax()]
        st.dataframe(rdf[["Model", "Accuracy", "Precision", "Recall", "F1-score"]].round(4), hide_index=True)
        st.caption(f"Model terbaik berdasarkan F1-score: {top_row['Model']} ({fmt(top_row['F1-score'])}). "
                   "Accuracy adalah proporsi tebakan benar. Precision dan Recall dihitung rata-rata kedua kelas, "
                   "dan F1-score adalah keseimbangan keduanya. Perbandingan lengkap ada di tab Perbandingan model.")
    else:
        st.info("Tabel hasil muncul setelah file results/comparison.csv tersedia.")

    # 5. Fitur
    sec("Fitur aplikasi", top=False)
    f = st.columns(3, gap="medium")
    f[0].markdown(card("Explainable AI", "LIME",
        "<p>LIME mengacak teks dengan menghapus sebagian kata, lalu melihat perubahan prediksi. Kata yang paling "
        "menggeser prediksi ditampilkan sebagai batang dan ditandai pada teks.</p>"), unsafe_allow_html=True)
    f[1].markdown(card("Interaktif", "Input dan visualisasi",
        "<p>Tempel teks sendiri, pilih model, lalu lihat label, keyakinan, grafik peluang tiap kelas, ciri bahasa, "
        "dan unduh kartu hasil. Jika keyakinan di bawah 75%, hasil ditampilkan sebagai Belum yakin.</p>"), unsafe_allow_html=True)
    f[2].markdown(card("Teknologi", "Yang dipakai",
        '<div class="chips"><span class="chip">Python 3.10+</span><span class="chip">PyTorch</span>'
        '<span class="chip">Hugging Face Transformers</span><span class="chip">scikit-learn</span>'
        '<span class="chip">LIME</span><span class="chip">Streamlit</span><span class="chip">Google Colab (GPU T4)</span></div>'),
        unsafe_allow_html=True)

    # 6. Batasan
    sec("Batasan", top=False)
    st.markdown(card("Perlu diperhatikan", "Petunjuk awal, bukan putusan",
        "<ul><li>Hanya untuk berita berbahasa Inggris.</li>"
        "<li>Model membaca pola bahasa, bukan memeriksa fakta. Hoaks yang ditulis rapi bisa lolos.</li>"
        "<li>Dilatih dari berita periode dan sumber tertentu. Berita dari sumber di luar dataset, misalnya "
        "siaran pers resmi, bisa salah dikenali (domain shift).</li>"
        "<li>Akurasi tinggi pada WELFake belum tentu berlaku di data nyata, karena model bisa memanfaatkan "
        "pola sumber, bukan hanya isi berita.</li></ul>"), unsafe_allow_html=True)
