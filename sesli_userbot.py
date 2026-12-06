"""
Telegram sesli sohbet userbot - Türkçe, ücretsiz araçlar
STT: Groq Whisper (ücretsiz katman)  |  LLM: Groq Llama (ücretsiz katman)  |  TTS: edge-tts (ücretsiz)

Kurulum:
  pip install pyrogram tgcrypto py-tgcalls edge-tts groq numpy
  ffmpeg sistemde kurulu olmalı
Kullanım:
  OWNER_ID'deki kullanıcı userbot hesabına özelden "/katil <grup linki>" yazar.
  Çıkmak için "/ayril <grup linki>". Grupta linksiz "/katil" de çalışır.
"""
import asyncio, os, subprocess, wave
import numpy as np
import edge_tts
from groq import Groq
from pyrogram import Client, filters
from pyrogram.handlers import MessageHandler
from pyrogram.errors import UserAlreadyParticipant
from pytgcalls import PyTgCalls
from pytgcalls.types import MediaStream, AudioQuality
try:  # gelen sesi kare kare almak için (py-tgcalls sürümüne bağlı)
    from pytgcalls import filters as fl
    from pytgcalls.types import RecordStream, Device, Direction
    FRAMES_OK, FRAMES_ERR = True, ""
except Exception as _e:
    FRAMES_OK, FRAMES_ERR = False, f"{type(_e).__name__}: {_e}"

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
GROQ_KEY = os.environ["GROQ_API_KEY"]

OWNER_ID = int(os.environ.get("OWNER_ID", "8109663867"))  # komut verebilen tek kullanıcı

# Botun adı: bu kelimelerden biri geçerse cevap verir (virgülle ayır). Boş bırakırsan her şeye cevap verir.
WAKE_WORDS = [w.strip() for w in os.environ.get("WAKE_WORDS", "asistan").split(",") if w.strip()]
ACTIVE_SEC = 20   # seslenildikten sonra bu kadar saniye çağırmadan da sohbet sürer
active_until = {}  # chat_id -> zaman

RATE, CH = 48000, 1          # kayıt formatı; /katil sırasında kütüphaneden okunur
SILENCE_RMS = 500            # sessizlik eşiği; ortama göre ayarla
SILENCE_SEC = 1.0            # bu kadar sessizlik = konuşma bitti
MIN_SPEECH_SEC = 0.6         # çok kısa sesleri yok say
VOICE = "tr-TR-EmelNeural"   # erkek için: tr-TR-AhmetNeural

# Client ve PyTgCalls, çalışan event loop içinde (main) oluşturulur; yoksa "different loop" hatası verir
app = None
calls = None
groq = Groq(api_key=GROQ_KEY)
history = {}       # chat_id -> mesaj geçmişi
tasks = {}         # chat_id -> çalışan döngü
bot_speaking = {}  # chat_id -> bool (kendi sesini dinlemesin)

SYSTEM = ("Sen Telegram sesli sohbetinde konuşan samimi bir asistansın. "
          "Sadece Türkçe konuş. Cevapların KISA olsun (1-2 cümle), "
          "emoji, madde işareti ve markdown kullanma.")


BAD_STT = ("altyazı", "izlediğiniz için", "abone ol", "teşekkürler", "amara.org")


def stt(wav_path: str) -> str:
    with open(wav_path, "rb") as f:
        r = groq.audio.transcriptions.create(
            file=(wav_path, f.read()), model="whisper-large-v3",
            language="tr", response_format="text", temperature=0,
            prompt="Türkçe günlük sohbet. Asistan, merhaba, nasılsın.")
    text = (r if isinstance(r, str) else r.text).strip()
    if any(b in text.lower() for b in BAD_STT) and len(text) < 40:
        return ""   # Whisper'ın sessizlikte uydurduğu kalıp cümleler
    return text


_model = {"name": None}
PREFERRED = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant",
             "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
SKIP = ("whisper", "tts", "guard", "compound", "orpheus", "prompt", "embed", "safeguard")


def pick_model() -> str:
    """LLM_MODEL verilmişse onu, yoksa hesapta gerçekten var olan uygun modeli seç."""
    if _model["name"]:
        return _model["name"]
    env = os.environ.get("LLM_MODEL", "").strip()
    if env:
        _model["name"] = env
    else:
        ids = [m.id for m in groq.models.list().data]
        print("Groq modelleri:", ids, flush=True)
        chosen = next((m for m in PREFERRED if m in ids), None)
        if not chosen:
            chosen = next((m for m in ids if not any(x in m.lower() for x in SKIP)), None)
        if not chosen:
            raise RuntimeError("Groq hesabında kullanılabilir sohbet modeli bulunamadı")
        _model["name"] = chosen
    print("Seçilen LLM:", _model["name"], flush=True)
    return _model["name"]


def llm(chat_id: int, text: str) -> str:
    h = history.setdefault(chat_id, [])
    h.append({"role": "user", "content": text})
    model = pick_model()
    kw = {}
    if "gpt-oss" in model:   # muhakeme modeli: kısa düşünsün, cevaba token kalsın
        kw = {"reasoning_effort": "low", "max_tokens": 600}
    else:
        kw = {"max_tokens": 150}
    r = groq.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM}] + h[-12:], **kw)
    ans = (r.choices[0].message.content or "").strip()
    if not ans:
        h.pop()
        raise RuntimeError("Model boş cevap döndürdü")
    h.append({"role": "assistant", "content": ans})
    return ans


async def speak(chat_id: int, text: str):
    out = f"reply_{chat_id}.mp3"
    await edge_tts.Communicate(text, VOICE).save(out)
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", out]).decode().strip())
    bot_speaking[chat_id] = True
    await calls.play(chat_id, MediaStream(
        out, audio_parameters=AudioQuality.HIGH,
        video_flags=MediaStream.Flags.IGNORE))
    await asyncio.sleep(dur + 0.5)
    bot_speaking[chat_id] = False


def save_wav(path: str, pcm: bytes):
    """Ham PCM'i Whisper için 16 kHz mono, normalize edilmiş WAV'a çevir."""
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16).astype(np.float32)
    if CH > 1:
        x = x[: len(x) // CH * CH].reshape(-1, CH).mean(axis=1)
    if RATE != 16000 and len(x) > 1:
        n = int(len(x) * 16000 / RATE)
        if RATE % 16000 == 0:   # tam katsa ortalama alarak küçült (filtreli)
            k = RATE // 16000
            x = x[: len(x) // k * k].reshape(-1, k).mean(axis=1)
        else:
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 100:
        x = x * (24000.0 / peak)   # sesi dengele
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())


rx = {}   # chat_id -> {ssrc: {"buf": bytearray, "last": t, "spoken": sn}}
stats = {"frames": 0, "last_print": 0.0}


async def notify(text: str):
    print(text, flush=True)
    try:
        await app.send_message(OWNER_ID, text)
    except Exception:
        pass


def audio_params():
    ap = AudioQuality.HIGH
    rate = int(os.environ.get("REC_RATE") or getattr(ap, "bitrate", 48000))
    ch = int(os.environ.get("REC_CH") or getattr(ap, "channels", 1))
    return ap, rate, ch


async def on_frames(_, update):
    """Gruptaki katılımcılardan gelen ses kareleri (her katılımcı ayrı ssrc)."""
    chat_id = update.chat_id
    if bot_speaking.get(chat_id):
        return
    now = asyncio.get_event_loop().time()
    users = rx.setdefault(chat_id, {})
    for f in update.frames:
        data = getattr(f, "frame", None) or getattr(f, "data", None)
        if not data:
            continue
        stats["frames"] += 1
        ssrc = getattr(f, "ssrc", 0)
        st = users.setdefault(ssrc, {"buf": bytearray(), "last": now, "spoken": 0.0})
        samples = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16)
        if not len(samples):
            continue
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
        dur = len(samples) / (RATE * CH)
        if rms > SILENCE_RMS:
            st["buf"].extend(data); st["spoken"] += dur; st["last"] = now
        elif st["buf"]:
            st["buf"].extend(data)
    if now - stats["last_print"] > 10:
        stats["last_print"] = now
        print(f"[dinleme] toplam kare: {stats['frames']}, konuşan sayısı: {len(users)}", flush=True)


async def sweeper(chat_id: int):
    """Sessizlik bekleyip biten konuşmaları işler."""
    while True:
        await asyncio.sleep(0.2)
        now = asyncio.get_event_loop().time()
        for ssrc, st in list(rx.get(chat_id, {}).items()):
            if st["buf"] and now - st["last"] >= SILENCE_SEC:
                pcm, spoken = bytes(st["buf"]), st["spoken"]
                st["buf"].clear(); st["spoken"] = 0.0
                if spoken >= MIN_SPEECH_SEC and not bot_speaking.get(chat_id):
                    wav = f"utt_{chat_id}_{ssrc}.wav"
                    save_wav(wav, pcm)
                    asyncio.create_task(handle(chat_id, wav))


def norm(t: str) -> str:
    t = t.replace("İ", "i").replace("I", "ı").lower()
    for a, b in zip("ığşçöü", "igscou"):
        t = t.replace(a, b)
    return t


def called(chat_id: int, text: str) -> bool:
    if not WAKE_WORDS:
        return True
    now = asyncio.get_event_loop().time()
    if any(norm(w) in norm(text) for w in WAKE_WORDS):
        active_until[chat_id] = now + ACTIVE_SEC
        return True
    return now < active_until.get(chat_id, 0)


async def handle(chat_id: int, wav: str):
    try:
        text = await asyncio.to_thread(stt, wav)
        if len(text) < 2:
            return
        print("Duyulan:", text)
        if os.environ.get("DEBUG_HEARD", "1") == "1":
            await notify(f"Duyduğum: {text}")
        if not called(chat_id, text):
            return
        ans = await asyncio.to_thread(llm, chat_id, text)
        print("Cevap:", ans)
        await speak(chat_id, ans)
        active_until[chat_id] = asyncio.get_event_loop().time() + ACTIVE_SEC
    except Exception as e:
        await notify(f"Hata (işleme): {type(e).__name__}: {e}")


async def resolve_chat(arg: str):
    """Grup linkini/kullanıcı adını çöz; üye değilse gruba katıl."""
    arg = arg.strip()
    res = None
    try:
        res = await app.join_chat(arg)
    except UserAlreadyParticipant:
        pass
    # Sürüme göre join_chat Chat ya da ChatJoinResultSuccess döndürebilir
    for obj in (res, getattr(res, "chat", None)):
        if obj is not None and getattr(obj, "id", None):
            return obj
    # Genel link ise kullanıcı adını çıkar, değilse davet linkiyle sor
    target = arg
    low = arg.lower()
    for pre in ("https://t.me/", "http://t.me/", "t.me/", "@"):
        if low.startswith(pre):
            target = arg[len(pre):]
            break
    if "+" in arg or "joinchat" in low:
        target = arg
    return await app.get_chat(target.split("?")[0].strip("/"))


def owner_only():
    return filters.user(OWNER_ID) & filters.command(["katil", "ayril"], prefixes="/")


async def komut(_, m):
    cmd = m.command[0].lower()
    try:
        if len(m.command) > 1:
            chat = await resolve_chat(m.command[1])
            cid = chat.id
        elif m.chat.type.name in ("GROUP", "SUPERGROUP"):
            cid = m.chat.id
        else:
            return await m.reply("Kullanım: /katil <grup linki>")
    except Exception as e:
        return await m.reply(f"Gruba ulaşamadım: {e}")

    if cmd == "katil":
        if cid in tasks:
            return await m.reply("Zaten orada ben.")
        try:
            # Medya vermeden sadece sesli sohbete katıl
            await asyncio.wait_for(calls.play(cid), 90)
        except Exception as e:
            return await m.reply(f"Sesli sohbete katılamadım (açık mı?): {e}")
        if not FRAMES_OK:
            return await m.reply("Bu py-tgcalls sürümü gelen sesi almayı desteklemiyor: " + FRAMES_ERR)
        global RATE, CH
        ap, RATE, CH = audio_params()
        try:
            await calls.record(cid, RecordStream(True, ap))
        except Exception as e:
            return await m.reply(f"Dinlemeyi başlatamadım: {type(e).__name__}: {e}")
        tasks[cid] = asyncio.create_task(sweeper(cid))
        await m.reply(f"Katıldım, dinliyorum. ({RATE} Hz, {CH} kanal)")
    else:
        t = tasks.pop(cid, None)
        if t:
            t.cancel()
        try:
            await calls.leave_call(cid)
        except Exception:
            pass
        await m.reply("Ayrıldım.")


async def main():
    global app, calls
    app = Client("userbot", api_id=API_ID, api_hash=API_HASH,
                 session_string=os.environ["SESSION_STRING"], in_memory=True)
    app.add_handler(MessageHandler(komut, owner_only()))
    await app.start()
    calls = PyTgCalls(app)
    if FRAMES_OK:
        calls.on_update(fl.stream_frame(Direction.INCOMING, Device.MICROPHONE))(on_frames)
    else:
        print("UYARI: kare tabanlı dinleme yok:", FRAMES_ERR, flush=True)
    await calls.start()
    print("Hazır.", flush=True)
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())
