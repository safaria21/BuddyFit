import gradio as gr
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer
import torch
import re

# do not mess with stuff from lines 9-43 ish. thank you!
import kaggle
import os
import json

# Only run this if we haven't already built the knowledge base from Kaggle
if not os.path.exists('.kaggle_data_added'):
    kaggle.api.dataset_download_files(
        'elvis23/mental-health-conversational-data',
        path='data',
        unzip=True
    )
    with open('data/intents.json', encoding='utf-8') as f:
        data = json.load(f)
    with open('knowledge.txt', 'a', encoding='utf-8') as out:  # 'a' = append, not overwrite
        out.write("\n\n--- Mental Health Conversational Data (Kaggle) ---\n\n")
        for intent in data['intents']:
            tag = intent.get('tag', '')
            patterns = intent.get('patterns', [])
            responses = intent.get('responses', [])
            out.write(f"Topic: {tag}\n")
            if patterns and patterns != ['']:
                out.write(f"Example questions: {'; '.join(patterns)}\n")
            if responses:
                out.write(f"Response: {' '.join(responses)}\n")
            out.write("\n")
    # Create a marker file so this doesn't run again on every restart
    with open('.kaggle_data_added', 'w') as f:
        f.write('done')
    print("Kaggle dataset appended to knowledge.txt")
# working in progress lines 9-43 ish. thank you!

# 1. Initialize Hugging Face Inference Client
client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")

# 2. Read Knowledge Base
with open("knowledge.txt", "r", encoding="utf-8") as file:
    database_text = file.read()

def preprocess_text(text):
    # UPDATED: Split by double newlines so entire entries (with video links) stay together as chunks
    chunks = text.strip().split("\n\n")
    cleaned_chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return cleaned_chunks

cleaned_chunks = preprocess_text(database_text)

# 3. Embedding Pipeline Setup
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
    chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True)
    return chunk_embeddings

chunk_embeddings = create_embeddings(cleaned_chunks)

def get_top_chunks(query, chunk_embeddings, text_chunks):
    query_embedding = model.encode(query, convert_to_tensor=True)
    query_embedding_normalized = query_embedding / query_embedding.norm()
    chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)
    
    similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized)
    
    k = min(3, len(text_chunks))
    top_indices = torch.topk(similarities, k=k).indices
    
    top_chunks = []
    for i in top_indices:
        relevant_info = text_chunks[i]
        top_chunks.append(relevant_info)
        
    return top_chunks

# ADDED: Video Parser Function to turn links into HTML players
def format_video_previews(text):
    # 1. Direct MP4 files or hosted video files
    mp4_pattern = r'(https?://\S+\.(?:mp4|webm|ogg))'
    text = re.sub(mp4_pattern, r'<br><video controls src="\1" style="max-width:100%; border-radius: 8px; margin-top: 8px;"></video><br>', text)
    
    # 2. Standard YouTube URLs (watch?v= or show shorts/embed)
    youtube_pattern = r'(?:https?://)?(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]+)'
    text = re.sub(youtube_pattern, r'<br><iframe width="100%" height="250" src="https://www.youtube.com/embed/\1" frameborder="0" allowfullscreen style="border-radius: 8px; margin-top: 8px;"></iframe><br>', text)
    
    return text

def respond(message, history):
    rag_info_list = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    rag_info = "\n\n".join(rag_info_list)
    
    system_message = (
        "You are a friendly chatbot who uses the following context to answer questions "
        "about mental health. If the context contains video URLs, include the exact video URLs "
        f"in your answer:\n\n{rag_info}"
    )
    
    messages = [{"role": "system", "content": system_message}]
    
    if history:
        for turn in history:
            if isinstance(turn, dict):
                messages.append(turn)
            elif isinstance(turn, (list, tuple)):
                messages.append({"role": "user", "content": turn[0]})
                messages.append({"role": "assistant", "content": turn[1]})
                
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        max_tokens=512
    )
    
    bot_text = response.choices[0].message.content.strip()
    
    # UPDATED: Convert any video URLs in the chatbot output to playable video previews
    return format_video_previews(bot_text)

def show_info(topic):
    responses = {
        "Mental Health Hotline": "988",
        "U.S Center of Sports and Mental Health Website": "https://mentalhealthandsport.org/",
        "Student Helpline": "9318325049",
        "World Health Organization": "https://www.who.int/",
        "International Association for Suicide Prevention": "https://wfmh.global/",
        "World Federation for Mental Health": "https://wfmh.global/",
        "United for Global Health": "https://unitedgmh.org/"
    }
    return str(responses.get(topic, ""))

with gr.Blocks() as app:
    with gr.Tab("Mental Health Assistant"):
        gr.ChatInterface(fn=respond)
        
    with gr.Tab("Call a Hotline"): 
        gr.Markdown("## Helpline & Resource Directory")
        dropdown = gr.Dropdown(
            choices=[
                "Mental Health Hotline", 
                "U.S Center of Sports and Mental Health Website", 
                "Student Helpline",
                "World Health Organization",
                "International Association for Suicide Prevention",
                "World Federation for Mental Health",
                "United for Global Health"
            ],
            label="Choose Your Hotline"
        )
        output = gr.Textbox(label="Hotline Info", interactive=False)
        dropdown.change(fn=show_info, inputs=dropdown, outputs=output)

app.launch()