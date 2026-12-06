FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN ffmpeg -y -f lavfi -i anullsrc=r=48000:cl=stereo -t 2 -q:a 9 silence.mp3
CMD ["python", "sesli_userbot.py"]
