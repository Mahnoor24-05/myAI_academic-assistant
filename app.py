import os
import gradio as gr
import torch
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util

# -------------------- MODEL SETUP --------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
)
model.to(device)
model.eval()

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)

# Stores text chunks and their embeddings from uploaded PDFs.
chunks = []
chunk_embeddings = None


# -------------------- PDF FUNCTIONS --------------------

def split_into_chunks(text, chunk_size=1000, overlap=150):
    """Split extracted PDF text into overlapping chunks."""
    text = " ".join(text.split())

    if not text:
        return []

    result = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        result.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return result


def upload_multiple_pdfs(files):
    """Read one or more PDF files and prepare searchable text chunks."""
    global chunks, chunk_embeddings

    if not files:
        return "Please upload at least one PDF file."

    all_text = []

    for file_path in files:
        try:
            reader = PdfReader(file_path)
            pdf_text = ""

            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pdf_text += page_text + "\n"

            if pdf_text.strip():
                all_text.append(pdf_text)

        except Exception as error:
            return f"Could not read a PDF file: {error}"

    if not all_text:
        return "No readable text was found in the uploaded PDF files."

    combined_text = "\n".join(all_text)
    chunks = split_into_chunks(combined_text)

    if not chunks:
        chunk_embeddings = None
        return "No text chunks could be created from the PDFs."

    chunk_embeddings = embedding_model.encode(
        chunks,
        convert_to_tensor=True,
        show_progress_bar=False
    )

    return f"Successfully processed {len(files)} PDF file(s). Created {len(chunks)} searchable text chunks. You can now ask questions."


# -------------------- RETRIEVAL FUNCTIONS --------------------

def retrieve_context(question, top_k=4):
    """Find the PDF chunks most relevant to the user's question."""
    if not chunks or chunk_embeddings is None:
        return ""

    question_embedding = embedding_model.encode(
        question,
        convert_to_tensor=True
    )

    search_results = util.semantic_search(
        question_embedding,
        chunk_embeddings,
        top_k=min(top_k, len(chunks))
    )[0]

    return "\n\n".join(
        chunks[item["corpus_id"]]
        for item in search_results
    )


def extract_user_text(message):
    """Support the text field used by Gradio's multimodal chat input."""
    if isinstance(message, str):
        return message

    if isinstance(message, dict):
        return message.get("text", "") or ""

    return str(message)


def format_history(history):
    """Convert previous Gradio messages into a short conversation history."""
    if not history:
        return ""

    formatted = []

    for item in history[-6:]:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = item.get("content", "")

            if isinstance(content, str) and content.strip():
                formatted.append(f"{role}: {content}")

        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_message, assistant_message = item[0], item[1]

            if isinstance(user_message, str):
                formatted.append(f"user: {user_message}")

            if isinstance(assistant_message, str):
                formatted.append(f"assistant: {assistant_message}")

    return "\n".join(formatted)


# -------------------- CHAT FUNCTION --------------------

def chat_with_ai(message, history):
    question = extract_user_text(message).strip()

    if not question:
        return "Please enter a question."

    pdf_context = retrieve_context(question)
    previous_history = format_history(history)

    if pdf_context:
        system_prompt = (
            "You are a helpful AI Academic Assistant. "
            "Answer in simple, clear English. Use the uploaded PDF context "
            "when it is relevant. Do not invent facts or claim that the PDF "
            "says something that is not in the provided context. If the answer "
            "is not available in the PDF context, say so clearly. "
            "You may still explain general concepts when the user asks for them."
        )
        user_prompt = (
            f"Relevant PDF context:\n{pdf_context}\n\n"
            f"Previous conversation:\n{previous_history}\n\n"
            f"Current question:\n{question}"
        )
    else:
        system_prompt = (
            "You are a helpful AI Academic Assistant. "
            "Answer in simple, clear English. Explain academic topics step by step "
            "when useful. If no PDF has been uploaded, answer using your general knowledge."
        )
        user_prompt = (
            f"Previous conversation:\n{previous_history}\n\n"
            f"Current question:\n{question}"
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        ).strip()

        return answer if answer else "I could not generate an answer. Please try again."

    except Exception as error:
        return f"An error occurred while generating the answer: {error}"


# -------------------- GRADIO WEBSITE --------------------

custom_css = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}
body {
    background: #111827;
}
"""

with gr.Blocks(
    title="AI Academic Assistant",
    theme=gr.themes.Soft(primary_hue="purple", secondary_hue="violet"),
    css=custom_css
) as demo:

    gr.Markdown(
        """
        # 🎓 AI Academic Assistant
        Ask academic questions and upload PDF files to get answers based on your study material.
        """
    )

    with gr.Row():
        pdf_files = gr.File(
            label="Upload PDF files",
            file_count="multiple",
            file_types=[".pdf"],
            type="filepath"
        )

    upload_button = gr.Button("Process PDF Files", variant="primary")
    upload_status = gr.Markdown("Upload your PDF files and click **Process PDF Files**.")

    upload_button.click(
        fn=upload_multiple_pdfs,
        inputs=pdf_files,
        outputs=upload_status
    )

    gr.ChatInterface(
        fn=chat_with_ai,
        title="Chat with AI Assistant",
        description="Ask a question about your PDF or any academic topic.",
        multimodal=False,
        save_history=True,
        chatbot=gr.Chatbot(height=450)
    )

# Render provides the PORT environment variable.
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )
