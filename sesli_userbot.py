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
from pyrogram.errors import UserAlreadyParticipant
from pytgcalls import PyTgCalls
from pytgcalls.types import MediaStream, AudioQuality

API_ID = int(os.environ["API_ID"])
API_HASH = os.environ["API_HASH"]
GROQ_KEY = os.environ["GROQ_API_KEY"]

OWNER_ID = int(os.environ.get("OWNER_ID", "8109663867"))  # komut verebilen tek kullanıcı

RATE, CH = 48000, 2          # kayıt formatı (sürüme göre değişebilir, test et)
SILENCE_RMS = 500            # sessizlik eşiği; ortama göre ayarla
SILENCE_SEC = 1.0            # bu kadar sessizlik = konuşma bitti
MIN_SPEECH_SEC = 0.6         # çok kısa sesleri yok say
VOICE = "tr-TR-EmelNeural"   # erkek için: tr-TR-AhmetNeural

app = Client("userbot", api_id=API_ID, api_hash=API_HASH,
             session_string=os.environ["SESSION_STRING"], in_memory=True)
calls = PyTgCalls(app)
groq = Groq(api_key=GROQ_KEY)
history = {}       # chat_id -> mesaj geçmişi
tasks = {}         # chat_id -> çalışan döngü
bot_speaking = {}  # chat_id -> bool (kendi sesini dinlemesin)

SYSTEM = ("Sen Telegram sesli sohbetinde konuşan samimi bir asistansın. "
          "Sadece Türkçe konuş. Cevapların KISA olsun (1-2 cümle), "
          "emoji, madde işareti ve markdown kullanma.")


def stt(wav_path: str) -> str:
    with open(wav_path, "rb") as f:
        r = groq.audio.transcriptions.create(
            file=(wav_path, f.read()), model="whisper-large-v3",
            language="tr", response_format="text")
    return r.strip() if isinstance(r, str) else r.text.strip()


def llm(chat_id: int, text: str) -> str:
    h = history.setdefault(chat_id, [])
    h.append({"role": "user", "content": text})
    r = groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": SYSTEM}] + h[-12:],
        max_tokens=150)
    ans = r.choices[0].message.content.strip()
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
    with wave.open(path, "wb") as w:
        w.setnchannels(CH); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(pcm)


async def listen_loop(chat_id: int):
    rec_path = f"rec_{chat_id}.raw"
    open(rec_path, "wb").close()
    # Gelen sesi dosyaya kaydet (py-tgcalls 2.x record)
    await calls.record(chat_id, MediaStream(
        rec_path, audio_parameters=AudioQuality.HIGH,
        video_flags=MediaStream.Flags.IGNORE))

    offset, buf, silent, spoken = 0, bytearray(), 0.0, 0.0
    chunk = 0.1
    while True:
        await asyncio.sleep(chunk)
        with open(rec_path, "rb") as f:
            f.seek(offset)
            data = f.read()
        offset += len(data)
        if not data or bot_speaking.get(chat_id):
            buf.clear(); silent = spoken = 0.0
            continue

        samples = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16)
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if len(samples) else 0

        if rms > SILENCE_RMS:
            buf.extend(data); spoken += chunk; silent = 0.0
        elif buf:
            buf.extend(data); silent += chunk
            if silent >= SILENCE_SEC:
                if spoken >= MIN_SPEECH_SEC:
                    wav = f"utt_{chat_id}.wav"
                    save_wav(wav, bytes(buf))
                    asyncio.create_task(handle(chat_id, wav))
                buf.clear(); silent = spoken = 0.0


async def handle(chat_id: int, wav: str):
    try:
        text = await asyncio.to_thread(stt, wav)
        if len(text) < 2:
            return
        print("Duyulan:", text)
        ans = await asyncio.to_thread(llm, chat_id, text)
        print("Cevap:", ans)
        await speak(chat_id, ans)
    except Exception as e:
        print("Hata:", e)


async def resolve_chat(arg: str):
    """Grup linkini/kullanıcı adını çöz; üye değilse gruba katıl."""
    arg = arg.strip()
    try:
        chat = await app.join_chat(arg)
    except UserAlreadyParticipant:
        chat = await app.get_chat(arg)
    return chat


def owner_only():
    return filters.user(OWNER_ID) & filters.command(["katil", "ayril"], prefixes="/")


@app.on_message(owner_only())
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
            await calls.play(cid, MediaStream(
                "silence.mp3", audio_parameters=AudioQuality.HIGH,
                video_flags=MediaStream.Flags.IGNORE))
        except Exception as e:
            return await m.reply(f"Sesli sohbete katılamadım (açık mı?): {e}")
        tasks[cid] = asyncio.create_task(listen_loop(cid))
        await m.reply("Katıldım, dinliyorum.")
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
    await app.start()
    await calls.start()
    print("Hazır.")
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())
