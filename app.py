import gradio as gr
from assistant import Assistant


async def setup():
    assistant = Assistant()
    await assistant.setup()
    return assistant


async def handle_message(assistant, message, success_criteria, history):
    # Ensure assistant is initialized (can be None if load not finished yet)
    if assistant is None:
        assistant = Assistant()
        await assistant.setup()
    results = await assistant.run_superstep(message, success_criteria, history)
    return results, assistant


async def reset():
    new_assistant = Assistant()
    await new_assistant.setup()
    return "", "", None, new_assistant


def cleanup(assistant):
    print("Cleaning up")
    try:
        if assistant:
            assistant.cleanup()
    except Exception as e:
        print(f"Exception during cleanup: {e}")

# Gradio interface
ui_theme = gr.themes.Soft(
    primary_hue="red",
    secondary_hue="rose",
    neutral_hue="gray",
).set(
    body_background_fill="linear-gradient(135deg, #be185d 0%, #881337 100%)",
    button_primary_background_fill="*primary_600",
    panel_background_fill="rgba(255, 255, 255, 0.1)",
)

with gr.Blocks(title="Assistant", theme=ui_theme) as ui:
    gr.Markdown("## My Smart Personal Assistant")
    assistant = gr.State(delete_callback=cleanup)
    
    with gr.Group():
        with gr.Row():
            message = gr.Textbox(show_label=False, placeholder="Ask your assistant...")
        with gr.Row():
            success_criteria = gr.Textbox(
                show_label=False, placeholder="Enter your success criteria here..."
            )

    with gr.Row():
        chatbot = gr.Chatbot(label="Assistant", height=500, type="messages")

    with gr.Row():
        reset_button = gr.Button("Reset", variant="stop")
        go_button = gr.Button("Go!", variant="primary")

    ui.load(setup, [], [assistant])
    message.submit(
        handle_message, [assistant, message, success_criteria, chatbot], [chatbot, assistant]
    )
    success_criteria.submit(
        handle_message, [assistant, message, success_criteria, chatbot], [chatbot, assistant]
    )
    go_button.click(
        handle_message, [assistant, message, success_criteria, chatbot], [chatbot, assistant]
    )
    reset_button.click(reset, [], [message, success_criteria, chatbot, assistant])


ui.launch(inbrowser=True)
