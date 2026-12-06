# Bunu kendi telefonunda/bilgisayarında BİR KEZ çalıştır, Railway'de değil.
import asyncio
from pyrogram import Client

async def main():
    api_id = int(input("API_ID: "))
    api_hash = input("API_HASH: ")
    async with Client("gecici", api_id=api_id, api_hash=api_hash, in_memory=True) as app:
        print("\nSESSION_STRING (kimseyle paylaşma):\n")
        print(await app.export_session_string())

asyncio.run(main())
