import gradio as gr
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer #necessary library for converting text into vectors (embeddings) that capture meaning (direction) and intensity (magnitude)
import torch # pytorch allows for working with tensors

'''
This is the same pattern from the Generative AI lesson! 
It uses the Inference Provider API to send your messages to an AI model and get a response back. 
Swap out the model below for a different one if you want to experiment!
Note: if this Space doesn't already have one, you'll need to add an HF_TOKEN secret in the Space's Settings tab for this to work: 
Settings -> Variables and secrets -> New secret.
'''
client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")


# Open the .txt file in read mode with UTF-8 encoding
with open("knowledge.txt", "r", encoding="utf-8") as file:
  # Read the entire contents of the file and store it in a variable
  database_text = file.read()

print(database_text)

def preprocess_text(text):
  # Strip extra whitespace from the beginning and the end of the text
  cleaned_text = text.strip()

  # Split the cleaned_text by every newline character (\n)
  chunks = cleaned_text.split("\n")

  # Create an empty list to store cleaned chunks
  cleaned_chunks = []

  # Write your for-in loop below to clean each chunk and add it to the cleaned_chunks list

  for chunk in chunks:
    stripped_chunk = chunk.strip()
    cleaned_chunks.append(stripped_chunk)
    '''
  print(cleaned_chunks)
  print(len(cleaned_chunks))
    '''
    return cleaned_chunks    # Return the cleaned_chunks
cleaned_chunks = preprocess_text(database_text) # Call the preprocess_text function and store the result in a cleaned_chunks variable

# Load the pre-trained embedding model that converts text to vectors
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
  # Convert each text chunk into a vector embedding and store as a tensor
  chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True) # Replace ... with the text_chunks list
    '''
  print(chunk_embeddings)
  print(chunk_embeddings.shape)
    '''
    return chunk_embeddings

chunk_embeddings = create_embeddings(cleaned_chunks) # Call the create_embeddings function and store the result in a new chunk_embeddings variable

# Define a function to find the most relevant text chunks for a given query, chunk_embeddings, and text_chunks
def get_top_chunks(query, chunk_embeddings, text_chunks):
    query_embedding = model.encode(query, convert_to_tensor = True)   # Convert the query text into a vector embedding

    query_embedding_normalized = query_embedding / query_embedding.norm() # Normalize the query embedding to unit length for accurate similarity comparison

    chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)   # Normalize all chunk embeddings to unit length for consistent comparison
    similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized) # Calculate cosine similarity between all chunks and the query using matrix multiplication
    # print(similarities)
    top_indices = torch.topk(similarities, k=3).indices # Find the indices of the 3 chunks with highest similarity scores
    # print(top_indices)
    top_chunks = [] # Create an empty list to store the most relevant chunks
    for i in top_indices:  # Loop through the top indices and retrieve the corresponding text chunks
        relevant_info = text_chunks[i]
        top_chunks.append(relevant_info)
    return top_chunks # Return the list of most relevant chunks

def respond(message, history):
    rag_info = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    system_message = "You are a friendly chatbot who uses " + rag_info + " to answer questions about mental health."
    messages = [{"role": "system", "content": system_message}]

    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": message})

    response = client.chat_completion(
        messages,
        max_tokens=100
    )

    return response.choices[0].message.content.strip()

chatbot = gr.ChatInterface(respond)

chatbot.launch()


# TODO: This is just a starting point! Customize the system prompt,
# the model, and the interface to make this project your own!
