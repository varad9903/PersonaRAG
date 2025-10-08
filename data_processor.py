# data_processor.py
import re
import json
from config import MAX_CHUNK_SIZE

message_pattern = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2}) - (.*?): (.*)$"
)

def parse_whatsapp_chat(filepath):
    messages = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: Input file not found at '{filepath}'")
        return None

    current_message = None
    for line in lines:
        line = line.strip()
        match = message_pattern.match(line)
        if match:
            if current_message:
                messages.append(current_message)
            date, time, sender, text = match.groups()
            current_message = {"timestamp": f"{date} {time}", "sender": sender, "text": text}
        elif current_message:
            current_message["text"] += " " + line

    if current_message:
        messages.append(current_message)
    return messages

def create_user_chunks(messages):
    user_chunks = {}
    current_user = None
    current_message_list = []
    
    def commit_chunk(sender, message_list):
        if not message_list:
            return
        chunk_text = " ".join([msg["text"].strip() for msg in message_list])
        if chunk_text.strip() and "<Media omitted>" not in chunk_text:
            user_chunks.setdefault(sender, []).append(chunk_text)

    for msg in messages:
        sender = msg["sender"]
        if sender != current_user:
            commit_chunk(current_user, current_message_list)
            current_user = sender
            current_message_list = [msg]
        else:
            current_message_list.append(msg)
    
    commit_chunk(current_user, current_message_list)
    return user_chunks

def process_chat_file(input_path, output_path):
    """Main function to run the data processing pipeline."""
    print(f"Starting to process chat file: {input_path}")
    messages = parse_whatsapp_chat(input_path)
    if messages is not None:
        user_chunks = create_user_chunks(messages)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(user_chunks, f, indent=2, ensure_ascii=False)
        print(f"Successfully created chunks file at: {output_path}")