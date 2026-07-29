import gradio as gr
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer # necessary library for converting text into vectors
import torch # pytorch allows for working with tensors

# Initialize Hugging Face Inference Client
client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")

# Open the .txt file in read mode with UTF-8 encoding
with open("knowledge.txt", "r", encoding="utf-8") as file:
    database_text = file.read()

print(database_text)

def preprocess_text(text):
    cleaned_text = text.strip()
    chunks = cleaned_text.split("\n")
    cleaned_chunks = []
    
    for chunk in chunks:
        stripped_chunk = chunk.strip()
        if stripped_chunk:  # Only add non-empty chunks
            cleaned_chunks.append(stripped_chunk)
            
    return cleaned_chunks # Moved outside the loop

cleaned_chunks = preprocess_text(database_text)

# Load the pre-trained embedding model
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
    
    # Select top 3 or total available chunks (whichever is smaller)
    k = min(3, len(text_chunks))
    top_indices = torch.topk(similarities, k=k).indices
    
    top_chunks = []
    for i in top_indices:
        relevant_info = text_chunks[i]
        top_chunks.append(relevant_info)
        
    return top_chunks

def respond(message, history):
    rag_info_list = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    # Join list of chunks into a single string context block
    rag_info = "\n".join(rag_info_list)
    
    system_message = f"You are a friendly chatbot who uses the following context to answer questions about mental health:\n{rag_info}"
    messages = [{"role": "system", "content": system_message}]
    
    if history:
        messages.extend(history)
        
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        max_tokens=32669
    )

    
    return response.choices[0].message.content.strip()

def show_info(topic):
    responses = {
        "Mental Health Hotline": 988,
        "U.S Center of Sports and Mental Health Website": "https://mentalhealthandsport.org/",
        "Student Helpline": 9318325049,
        
    }
    return responses.get(topic)
with gr.Blocks() as chatbot:
    with gr.TabItem("Call a Hotline"): 
        gr.Markdown(title_hotline)
        #gr.Markdown(hotline_text)
        dropdown = gr.Dropdown(choices=["Mental Health Hotline", "U.S Center of Sports and Mental Health Website", "Student Helpline"],
                           label="Choose Your Hotline"
                                  )

        output = gr.Textbox(label="Hotline Info", interactive=False)
    dropdown.change(fn = show_info, inputs = dropdown, outputs = output)
    

chatbot = gr.ChatInterface(respond)
chatbot.launch()