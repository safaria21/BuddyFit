import gradio as gr
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer
import torch
import re

# ~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~ beginning of kaggle stuff!! ~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~
import kaggle
import os
import json
import pandas as pd

# ~-~-~-~-~-~-~ this is for the exercises dataset code ~-~-~-~-~-~-~
if not os.path.exists('.exercise_data_added'):
    kaggle.api.dataset_download_files(
        'prajwaldongre/best-50-exercise-for-your-body',
        path='data2',
        unzip=True
    )
    df = pd.read_csv('data2/Top 50 Excerice for your body.csv')
    print("Columns:", df.columns.tolist())  # just for your own reference in the logs
    with open('knowledge.txt', 'a', encoding='utf-8') as out:
        out.write("\n\n--- Best 50 Exercises for Your Body (Kaggle) ---\n\n")
        for _, row in df.iterrows():
            line = "; ".join(f"{col}: {row[col]}" for col in df.columns)
            out.write(line + "\n")
    with open('.exercise_data_added', 'w') as f:
        f.write('done')
    print("Exercise dataset appended to knowledge.txt")

# ~-~-~-~-~-~-~ this is for the mental health dataset code ~-~-~-~-~-~-~
if not os.path.exists('.kaggle_data_added'): # Only runs if knowledge base hasn't been already built from Kaggle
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
# ~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~ ending of kaggle stuff!! ~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~-~

# 1. Initialize Hugging Face Inference Client
client = InferenceClient("meta-llama/Llama-3.1-8B-Instruct", bill_to="kode-with-klossy")

# 2. Read Knowledge Base
with open("knowledge.txt", "r", encoding="utf-8") as file:
    database_text = file.read()

def preprocess_text(text):
    # Split by double newlines so entire entries (with video links) stay together as chunks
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

# Video Parser Function to handle YouTube links safely with parameters and special characters
def format_video_previews(text):
    youtube_pattern = r'https?://(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})(?:\?\S*)?'
    
    def yt_replacement(match):
        video_id = match.group(1)
        
        # Guard against placeholder or invalid IDs
        if video_id == "example_vid" or len(video_id) != 11:
            return match.group(0)
            
        return (
            f'\n\n<iframe width="100%" height="280" '
            f'src="https://www.youtube-nocookie.com/embed/{video_id}" '
            f'frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" '
            f'allowfullscreen style="border-radius: 10px; margin-top: 10px;"></iframe>\n'
            f'[▶ Watch video on YouTube](https://www.youtube.com/watch?v={video_id})\n\n'
        )

    # Convert YouTube URLs to embedded players
    text = re.sub(youtube_pattern, yt_replacement, text)
    
    # Direct MP4 / WebM / Ogg video links
    mp4_pattern = r'(https?://\S+\.(?:mp4|webm|ogg))'
    text = re.sub(
        mp4_pattern, 
        r'<br><video controls src="\1" style="max-width:100%; border-radius: 8px; margin-top: 8px;"></video><br>', 
        text
    )
    
    return text

def respond(message, history):
    rag_info_list = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    rag_info = "\n\n".join(rag_info_list)
    
    system_message = (
        "You are a friendly chatbot who uses the following context to answer questions "
        "about mental health and exercises. If the retrieved context contains a video URL, "
        f"always include the exact video URL in your answer as plain text:\n\n{rag_info}"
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
    
    bot_text = re.sub(r':\s*\[\s*$', ':', bot_text)
    bot_text = bot_text.replace(":[", ": ")
    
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

# Clean Pastel Theme with Scoped Yellow for Hotline Tab Only & Custom Markdown/Header Styling
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Baloo+Thambi+2:wght@700&display=swap');

/* Full Page Soft Pastel Gradient Background */
body, .gradio-container, gradio-app {
    background: linear-gradient(180deg, #FDE2E4 0%, #E2ECE9 50%, #DFE7FD 100%) !important;
    border: none !important;
}

/* Header Title */
.buddyfit-header {
    text-align: center;
    color: #35063e !important;
    font-family: 'Baloo Thambi 2', cursive, sans-serif !important;
    font-size: 2.8rem !important;
    font-weight: 700 !important;
    margin-top: 15px;
    margin-bottom: 10px;
    background: transparent !important;
}

/* White About Me / Markdown Box below header with Pastel Mint text */
.about-me-box {
    background-color: #FFFFFF !important;
    color: #4A8270 !important; /* Pastel Mint Green Text */
    border-radius: 16px !important;
    padding: 16px 22px !important;
    margin-bottom: 20px !important;
    box-shadow: 0px 4px 15px rgba(142, 125, 190, 0.08) !important;
    text-align: center;
    font-size: 1.05rem;
    line-height: 1.5;
}

.about-me-box p, .about-me-box h2, .about-me-box h3, .about-me-box span {
    color: #4A8270 !important;
}

/* Main Content Box Card (Visible White Box) */
.gradio-container .tabs {
    background: #FFFFFF !important;
    border-radius: 18px !important;
    padding: 20px !important;
    box-shadow: 0px 8px 24px rgba(142, 125, 190, 0.12) !important;
    border: none !important;
}

/* Strip default borders and outlines across components */
* {
    border-color: transparent !important;
    outline: none !important;
}

/* General Block Reset (Transparent everywhere else) */
.gradio-container .block, .gradio-container .panel {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#main-chatbot {
    background-color: #A44397 !important;
    border-radius: 12px !important;
    border: none !important;
}
/* Some Gradio versions put another white container inside */
#main-chatbot .wrap,
#main-chatbot .bubble-wrap,
#main-chatbot .message-wrap {
    background-color: #A44397 !important;
}


/* Remove message box wrappers */
.gradio-container [data-testid="bot"], 
.gradio-container [data-testid="user"],
.gradio-container .message-row,
.gradio-container .message-wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 2px !important;
}

/* Pastel Speech Bubbles */
.gradio-container [data-testid="bot"] .message,
.gradio-container .message.bot {
    background-color: #FFFFFF !important; /* Soft Pastel Yellow */
    color: #4A4A4A !important;
    border-radius: 16px !important;
    border: none !important;
    padding: 12px 18px !important;
    box-shadow: none !important;
}

.gradio-container [data-testid="user"] .message,
.gradio-container .message.user {
    background-color: #FFFFFF !important; /* Soft Pastel Yellow */
    color: #4A4A4A !important;
    border-radius: 16px !important;
    border: none !important;
    padding: 12px 18px !important;
    box-shadow: none !important;
}

/* Chat Input Bar */
.gradio-container textarea {
    background-color: #F8F9FA !important;
    color: #4A4A4A !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 10px 14px !important;
}

/* Starter Examples / Suggested Prompts Buttons Styling */
.gradio-container .examples, .gradio-container [data-testid="examples"] {
    margin-bottom: 15px !important;
}

.gradio-container .examples button, .gradio-container [data-testid="examples"] button {
    background-color: #FFFFFF !important;
    color: #4A4A4A !important;
    border: 1px solid #EAEAEA !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    box-shadow: 0px 2px 8px rgba(0, 0, 0, 0.04) !important;
    transition: all 0.2s ease-in-out !important;
}

.gradio-container .examples button:hover, .gradio-container [data-testid="examples"] button:hover {
    background-color: #F8F9FA !important;
    transform: translateY(-2px) !important;
    box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.08) !important;
}

/* TARGET ONLY THE HOTLINE TAB BLOCKS FOR PASTEL YELLOW */
#hotline-tab .block, 
#hotline-tab .panel,
#hotline-tab [data-testid="block-container"] {
    background-color: #FFFFFF !important; /* Pastel Yellow for Hotline Blocks */
    border-radius: 16px !important;
    border: none !important;
    padding: 12px !important;
}

/* Inner dropdown and text fields inside Hotline Tab stay white */
#hotline-tab .dropdown-container,
#hotline-tab [data-testid="dropdown"],
#hotline-tab .secondary-wrap,
#hotline-tab select,
#hotline-tab input,
#hotline-tab [data-testid="textbox"] textarea {
    background-color: #FFFFFF !important;
    color: #4A4A4A !important;
    border: none !important;
    border-radius: 12px !important;
}

/* Hotline Tab Label Colors */
.gradio-container label span {
    color: #7A6B9B !important;
    font-weight: 600 !important;
}
"""

# Customizable Starter Prompts
starter_examples = [
    "How can I manage stress during busy weeks?",
    "What are some simple breathing exercises for anxiety?",
    "Can you recommend exercises to improve posture?",
    "How does regular movement affect mental well-being?"
]

with gr.Blocks(css=custom_css) as app:
    gr.HTML("<h1 class='buddyfit-header'>BuddyFit</h1>")
        
    # Markdown "About Me" box right below the title with white background & pastel mint text
    gr.Markdown(
        "Welcome to **BuddyFit**! I am your supportive mental health chatbot! "
        "Feel free to ask me questions about mental health, coping strategies, or any physical exercises that you might want to do.",
        elem_classes="about-me-box"
    )
        
    with gr.Tab("Mental Health Assistant"):
        custom_chatbot = gr.Chatbot(sanitize_html=False, elem_id="main-chatbot", layout="bubble")
        gr.ChatInterface(
            fn=respond,
            chatbot=custom_chatbot,
           examples=starter_examples
        )
            
    with gr.Tab("Call a Hotline", elem_id="hotline-tab"): 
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