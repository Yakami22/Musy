"""Hugging Face Space entry point for the Musy web UI."""

import gradio as gr

from musy.web import CSS, EXAMPLES_DIR, WORK_ROOT, build_app

demo = build_app()
demo.queue(default_concurrency_limit=1, max_size=20)

if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Soft(), allowed_paths=[str(WORK_ROOT), str(EXAMPLES_DIR)])
