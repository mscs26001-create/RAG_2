"""
Simple desktop GUI for the Hybrid RAG system (built with tkinter, no extra install).
Run from the project folder:  python src/gui.py
"""
import contextlib
import io
import os
import threading
import tkinter as tk
from tkinter import scrolledtext

import hybrid_rag as hr

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
EXAMPLES = ["What does CALCULATE do in DAX?",
            "How can overfitting be reduced?",
            "What is the difference between drill-down and drill-through?",
            "Why did Transformers replace RNNs?"]
NAVY, TEAL, BG = "#1F3A5F", "#2A9D8F", "#F4F6F8"


class App:
    def __init__(self, root):
        self.root = root
        self.retriever = None
        root.title("Hybrid RAG - Ask your documents")
        root.geometry("980x780")
        root.configure(bg=BG)

        tk.Label(root, text="Hybrid RAG Question Answering", font=("Segoe UI", 20, "bold"),
                 fg=NAVY, bg=BG).pack(pady=(14, 0))
        backend = f"Cohere ({hr.COHERE_MODEL})" if os.getenv("COHERE_API_KEY") else f"local {hr.LOCAL_GEN_MODEL}"
        tk.Label(root, text=f"BM25 + Dense (FAISS) + RRF + Cross-encoder re-rank  |  Generator: {backend}",
                 font=("Segoe UI", 9), fg="#555", bg=BG).pack()
        self.status = tk.Label(root, text="Loading models, please wait...", font=("Segoe UI", 10, "italic"),
                               fg="#B56576", bg=BG)
        self.status.pack(pady=4)

        row = tk.Frame(root, bg=BG)
        row.pack(fill="x", padx=16, pady=6)
        self.entry = tk.Entry(row, font=("Segoe UI", 13))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self.ask())
        self.btn = tk.Button(row, text="Ask", font=("Segoe UI", 12, "bold"), bg=TEAL, fg="white",
                             width=10, state="disabled", command=self.ask)
        self.btn.pack(side="left", padx=(8, 0))

        ex = tk.Frame(root, bg=BG)
        ex.pack(fill="x", padx=16)
        tk.Label(ex, text="Examples:", bg=BG, fg="#555", font=("Segoe UI", 9)).pack(side="left")
        for q in EXAMPLES:
            tk.Button(ex, text=q, font=("Segoe UI", 8), relief="flat", bg="#E3EBF3", fg=NAVY,
                      command=lambda q=q: self.set_question(q)).pack(side="left", padx=3, pady=3)

        self.answer = self.panel("Answer", 6, bold=True)
        self.stages = self.panel("Retrieval stages (BM25 / Dense / RRF / Reranked)", 6)
        self.context = self.panel("Top retrieved chunks used as context", 12)

        threading.Thread(target=self.load, daemon=True).start()

    def panel(self, title, height, bold=False):
        tk.Label(self.root, text=title, font=("Segoe UI", 10, "bold"), fg=NAVY, bg=BG,
                 anchor="w").pack(fill="x", padx=16, pady=(8, 0))
        box = scrolledtext.ScrolledText(self.root, height=height, wrap="word",
                                        font=("Segoe UI", 11 if bold else 10), bd=1, relief="solid")
        box.pack(fill="both", expand=True, padx=16, pady=(2, 0))
        box.configure(state="disabled")
        return box

    @staticmethod
    def show(box, text):
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("end", text)
        box.configure(state="disabled")

    def set_question(self, q):
        self.entry.delete(0, "end")
        self.entry.insert(0, q)
        self.ask()

    def load(self):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.retriever = hr.HybridRetriever(hr.load_and_chunk(DATA_DIR))
            self.root.after(0, lambda: (self.status.config(text="Ready. Type a question and press Ask.", fg=TEAL),
                                        self.btn.config(state="normal")))
        except Exception as e:
            self.root.after(0, lambda: self.status.config(text=f"Load error: {e}", fg="red"))

    def ask(self):
        q = self.entry.get().strip()
        if not q or self.retriever is None or str(self.btn["state"]) == "disabled":
            return
        self.btn.config(state="disabled")
        self.status.config(text="Retrieving and generating answer...", fg="#B56576")
        self.show(self.answer, "")
        threading.Thread(target=self.work, args=(q,), daemon=True).start()

    def work(self, q):
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                hits = self.retriever.search(q, top_k=3)
            stages = buf.getvalue().replace("[retrieve] ranking at each stage:\n", "").rstrip()
            ctx = "\n\n".join(f"[{i+1}] {h['source']} (chunk {h['chunk_id']})\n{h['text']}"
                              for i, h in enumerate(hits))
            with contextlib.redirect_stdout(io.StringIO()):          # hide any fallback warnings
                ans = hr.generate(hr.build_prompt(q, hits))
            self.root.after(0, lambda: self.done(ans, stages, ctx))
        except Exception as e:
            self.root.after(0, lambda: self.done(f"Error: {e}", "", ""))

    def done(self, ans, stages, ctx):
        self.show(self.answer, ans)
        self.show(self.stages, stages)
        self.show(self.context, ctx)
        self.status.config(text="Ready. Type another question.", fg=TEAL)
        self.btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
