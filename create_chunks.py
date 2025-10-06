import re
import json

INPUT_FILE = "WhatsApp Chat with Go goa gone.txt"
OUTPUT_FILE = "whatsapp_chunks.json"
CHUNK_SIZE = 5

message_pattern = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2}) - (.*?): (.*)$"
)

def parse_whatsapp_chat(filepath):
    messages = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_message = None
    for line in lines:
        line = line.strip()
        match = message_pattern.match(line)
        if match:
            if current_message:
                messages.append(current_message)
            date, time, sender, text = match.groups()
            current_message = {
                "timestamp": f"{date} {time}",
                "sender": sender,
                "text": text
            }
        else:
            if current_message:
                current_message["text"] += " " + line

    if current_message:
        messages.append(current_message)
    return messages

def create_user_chunks(messages, chunk_size=5):
    user_chunks = {}
    current_user = None
    current_texts = []

    for msg in messages:
        sender = msg["sender"]
        text = msg["text"].strip()
        if "<Media omitted>" in text or not text:
            continue

        if sender != current_user:
            if current_user and current_texts:
                user_chunks.setdefault(current_user, []).append(" ".join(current_texts))
            current_user = sender
            current_texts = [text]
        else:
            current_texts.append(text)

        if len(current_texts) >= chunk_size:
            user_chunks.setdefault(sender, []).append(" ".join(current_texts))
            current_texts = []

    if current_user and current_texts:
        user_chunks.setdefault(current_user, []).append(" ".join(current_texts))

    return user_chunks

def main():
    messages = parse_whatsapp_chat(INPUT_FILE)
    user_chunks = create_user_chunks(messages, CHUNK_SIZE)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(user_chunks, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()