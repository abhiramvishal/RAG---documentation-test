import gradio as gr

from chain import ask, create_chain

print("Loading RAG chain...")
chain = create_chain()
print("Chain loaded. Starting UI...")


def respond(message: str, history: list) -> str:
    """Handle chat messages from Gradio."""
    _ = history  # Memory is handled in the chain itself.
    if not message.strip():
        return "Please enter a question."

    result = ask(chain, message, user_id="gradio-user")
    response = result["answer"]
    if result["sources"]:
        response += "\n\n---\n"
        response += "**Sources:** " + ", ".join(result["sources"])
    return response


demo = gr.ChatInterface(
    fn=respond,
    title="Knowledge Base Assistant",
    description="Ask questions about your documents. Powered by RAG + Groq.",
    examples=[
        "What topics are covered in the documents?",
        "Summarize the key points.",
        "What is the refund policy?",
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
