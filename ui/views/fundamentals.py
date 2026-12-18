from __future__ import annotations

import numpy as np
import streamlit as st

from promptlab.config import PROVIDERS
from promptlab.sampling import probabilities
from ui import charts
from ui.components import esc, get_lab, guard, header, stats
from ui.theme import LINE, MUTED, ORANGE, PANEL, TEXT, VIOLET


@st.cache_resource(show_spinner=False)
def _own_local():
    from promptlab.llm.local import LocalTransformerClient
    spec = PROVIDERS["local"]
    return LocalTransformerClient(spec.default_model, spec.context_window)


def inspector():
    """The model we can look inside. With an API provider, the default local model is used instead."""
    client = get_lab().client
    return client if client.provider == "local" else _own_local()


def _svg(body: str, w: int, h: int, label: str) -> None:
    st.markdown(f'<div class="pl-fig"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
                f'font-family="Manrope, sans-serif">{body}</svg></div>', unsafe_allow_html=True)


def _box(x, y, w, h, text, color=LINE, sub="") -> str:
    ty = y + h / 2 + (5 if not sub else -2)
    out = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#202127" stroke="{color}" stroke-width="1.5"/>'
           f'<text x="{x + w / 2}" y="{ty}" text-anchor="middle" font-size="14" font-weight="600" fill="{TEXT}">{esc(text)}</text>')
    return out + (f'<text x="{x + w / 2}" y="{ty + 17}" text-anchor="middle" font-size="11.5" fill="{MUTED}">{esc(sub)}</text>'
                  if sub else "")


def _arrow(x1, y1, x2, y2) -> str:
    a = np.arctan2(y2 - y1, x2 - x1)
    p = [(x2 - 8 * np.cos(a + d), y2 - 8 * np.sin(a + d)) for d in (0.45, -0.45)]
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MUTED}" stroke-width="1.5"/>'
            f'<polygon points="{x2},{y2} {p[0][0]:.1f},{p[0][1]:.1f} {p[1][0]:.1f},{p[1][1]:.1f}" fill="{MUTED}"/>')


def _pipeline() -> None:
    steps = [("Text", "The cat sat"), ("Tokens", "pieces with IDs"), ("Embeddings", "+ position"),
             ("Layers", "attention + network"), ("Scores", "one per token"), ("Next token", "on")]
    body = ""
    for i, (a, b) in enumerate(steps):
        x = 4 + i * 143
        body += _box(x, 30, 119, 62, a, ORANGE if i in (0, 5) else VIOLET if i == 3 else LINE, b)
        if i:
            body += _arrow(x - 22, 61, x - 3, 61)
    body += (f'<path d="M 778 98 V 126 H 64 V 98" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="5 5"/>'
             f'<text x="421" y="145" text-anchor="middle" font-size="12" fill="{MUTED}">'
             "The new token joins the text and the whole process repeats</text>")
    _svg(body, 850, 155, "From text to the next token")


def _architectures() -> None:
    body = ""
    data = [("Encoder only", "BERT", "Reads the whole text at once", "Classification, search", VIOLET, "Encoder"),
            ("Decoder only", "GPT, Llama, Qwen", "Each token sees only earlier ones", "Chat, text generation", ORANGE, "Decoder")]
    for i, (name, ex, how, use, color, label) in enumerate(data):
        x = 20 + i * 250
        body += _box(x + 35, 40, 140, 70, label, color, "many layers")
        body += "".join(f'<text x="{x + 105}" y="{y}" text-anchor="middle" font-size="{s}" font-weight="{w}" fill="{c}">{esc(t)}</text>'
                        for y, s, w, c, t in ((24, 14, 700, TEXT, name), (136, 12.5, 600, TEXT, ex), (155, 12, 400, MUTED, how),
                                              (173, 12, 400, MUTED, use)))
    x = 530
    body += _box(x, 40, 120, 70, "Encoder", VIOLET, "reads input") + _arrow(x + 122, 75, x + 168, 75)
    body += _box(x + 170, 40, 120, 70, "Decoder", ORANGE, "writes output")
    body += "".join(f'<text x="{x + 145}" y="{y}" text-anchor="middle" font-size="{s}" font-weight="{w}" fill="{c}">{esc(t)}</text>'
                    for y, s, w, c, t in ((24, 14, 700, TEXT, "Encoder and decoder"), (136, 12.5, 600, TEXT, "T5, the original Transformer"),
                                          (155, 12, 400, MUTED, "The decoder looks at the encoder's output"),
                                          (173, 12, 400, MUTED, "Translation, summarising")))
    _svg(body, 840, 185, "Encoder-only, decoder-only and encoder-decoder models")


def _layer() -> None:
    parts = [("Self-attention", "tokens share information", VIOLET), ("Add and normalise", "keeps training stable", LINE),
             ("Feed-forward network", "processes each token", ORANGE), ("Add and normalise", "", LINE)]
    body = ""
    for i, (a, b, c) in enumerate(parts):
        x = 6 + i * 212
        body += _box(x, 12, 184, 60, a, c, b)
        if i:
            body += _arrow(x - 26, 42, x - 3, 42)
    _svg(body, 840, 84, "The parts of one Transformer layer")


def _big_picture() -> None:
    st.subheader("What is a Transformer?", anchor=False)
    st.markdown("A Transformer is a neural network for sequences, introduced in 2017 in the paper *Attention Is All You Need*. "
                "Older networks read text one word after another. A Transformer processes all tokens in parallel and uses "
                "**attention** to decide which other tokens matter for each one.")
    _pipeline()
    st.markdown("The middle step is a stack of identical layers. Each layer has two main parts:")
    _layer()
    st.caption("This is the order in the original paper. Many newer models, including Qwen, normalise before each part instead.")
    st.subheader("What is an LLM?", anchor=False)
    st.markdown("A large language model is a Transformer with millions to billions of learned numbers, trained on a huge amount "
                "of text to predict the next token. A second training stage teaches it to follow instructions. It stores "
                "patterns, not a database, so it can write a fluent sentence that is false.")
    with guard("Reading the model's configuration..."):
        client = inspector()
        info = client.architecture()
        st.markdown(f"**The model in this laboratory: {client.model}**")
        stats([(k, f"{v:,}") for k, v in info.items()])
    st.subheader("Encoder and decoder", anchor=False)
    _architectures()
    st.markdown("Chat models are decoder-only. A **causal mask** hides later tokens during training, because the model must "
                "learn to predict them.")


def _vectors() -> None:
    st.subheader("Tokenization", anchor=False)
    st.markdown("Text is cut into tokens from a fixed vocabulary, and each token has an ID. Try it in the Token explorer.")
    pieces = get_lab().counter.pieces("Transformers read tokenized text")
    if pieces:
        st.markdown('<div class="pl-tokens">' + "".join(f"<i>{esc(p.text)}</i>" for p in pieces) + "</div>", unsafe_allow_html=True)
        st.caption("IDs: " + ", ".join(str(p.id) for p in pieces))
    st.subheader("Embeddings", anchor=False)
    st.markdown("Each ID selects a vector: a long list of learned numbers. Tokens used in similar ways end up with similar "
                "vectors. The chart compares words using the local model's own embedding table. 1 means the same direction.")
    words = st.text_input("Words, separated by commas", "king, queen, man, woman, apple, banana, Monday, Tuesday")
    if st.button("Compare embeddings"):
        with guard("Reading the embedding table..."):
            st.session_state["emb"] = inspector().embedding_similarity(words.split(","))
    if "emb" in st.session_state:
        w, sim = st.session_state["emb"]
        st.plotly_chart(charts.matrix(sim, w, w, "Cosine similarity of input embeddings", "", ""), width="stretch")
    st.subheader("Positional encoding", anchor=False)
    st.markdown("Attention by itself ignores order: *dog bites man* and *man bites dog* would look the same. So position "
                "information is added. The original Transformer adds a pattern of sine and cosine waves, and every row below "
                "is a unique signature for one position.")
    st.plotly_chart(charts.positional(), width="stretch")
    st.caption("This chart is calculated from the formula in the paper. Newer models such as Qwen use rotary position "
               "embeddings, which rotate the vectors inside attention instead of adding a pattern.")


def _attention() -> None:
    st.subheader("Self-attention", anchor=False)
    st.markdown("""
For every token the model computes three vectors:

- **Query:** what am I looking for?
- **Key:** what do I offer?
- **Value:** what information do I pass on?

A query is compared with every key. The scores go through softmax, so they add up to 1, and become weights for mixing the values.
""")
    st.latex(r"\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V")
    st.subheader("Multi-head attention", anchor=False)
    st.markdown("Each layer runs several attention calculations, called heads, in parallel. Each head has its own weights, so "
                "different heads can follow different patterns. Look at real weights from the local model:")
    text = st.text_input("Sentence", "The animal did not cross the street because it was tired")
    if st.button("Show attention", type="primary"):
        with guard("Running the model..."):
            st.session_state["att"] = inspector().attention(text)
    if "att" not in st.session_state:
        st.info("Show attention to load the weights for this sentence.")
        return
    att = st.session_state["att"]
    n_layers, n_heads = att["weights"].shape[:2]
    a, b, c = st.columns(3)
    layer = a.slider("Layer", 1, n_layers, min(12, n_layers))
    view = b.radio("Heads", ["One head", "Average of all heads"], horizontal=True)
    head = c.slider("Head", 1, n_heads, 1, disabled=view != "One head")
    w = att["weights"][layer - 1]
    w = w[head - 1] if view == "One head" else w.mean(0)
    skip = st.toggle("Hide the first token", value=True,
                     help="Many heads put most of their weight on the first token. Hiding it makes other patterns visible.")
    toks = [t.strip() or "\u2423" for t in att["tokens"]]
    if skip and len(toks) > 2:
        w, x, y = w[1:, 1:], toks[1:], toks[1:]
    else:
        x = y = toks
    st.plotly_chart(charts.matrix(w, x, y, f"Attention in layer {layer}" + (f", head {head}" if view == "One head" else ""),
                                  "looks at this token", "this token", 520), width="stretch")
    st.caption("Each row is one token and shows where it looks. The upper right is empty because of the causal mask. Attention "
               "weights show where information flows, not a full explanation of why the model gave an answer."
               + (" With the first token hidden, rows no longer add up to 1." if skip else ""))


def _writing() -> None:
    st.subheader("Next-token prediction", anchor=False)
    st.markdown("An LLM writes one token at a time. It gives every token in its vocabulary a score, turns the scores into "
                "probabilities, picks one token, adds it to the text and starts again.")
    text = st.text_input("Beginning of a sentence", "The capital of France is")
    if st.button("Predict the next token", type="primary"):
        with guard("Running the model..."):
            st.session_state["nxt"] = (text, inspector().next_logits(text))
    st.subheader("Temperature and sampling", anchor=False)
    st.latex(r"p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}")
    st.markdown("Here *z* are the scores and *T* is the temperature. A low *T* sharpens the distribution and a high *T* flattens it.")
    if "nxt" in st.session_state:
        shown, (names, logits) = st.session_state["nxt"]
        a, b = st.columns(2)
        t = a.slider("Temperature", 0.0, 2.0, 1.0, 0.1, key="fund_t")
        p = b.slider("Top-p", 0.05, 1.0, 1.0, 0.05, key="fund_p")
        probs = probabilities(logits, t, p)
        top = np.argsort(-logits)[:10]
        st.markdown(f"After **{esc(shown)}**", unsafe_allow_html=True)
        st.plotly_chart(charts.next_token([names(i) for i in top], [float(probs[i]) for i in top]), width="stretch")
        st.caption(f"Real scores from the local model over {len(logits):,} tokens. The other tokens share "
                   f"{max(0.0, 1 - float(probs[top].sum())):.1%}. {int((probs > 0).sum()):,} tokens can still be chosen. "
                   "\u2423 marks a space.")
    else:
        st.info("Predict the next token, then move the temperature and watch the probabilities change.")
    st.subheader("Context windows", anchor=False)
    st.markdown("""
The context window is the most tokens a model can handle at once: system instruction, conversation, documents **and** the answer.

- Text outside the window does not exist for the model. A chat seems to forget because old messages were removed.
- In standard attention every token is compared with every earlier token, so long prompts cost more time and memory.
- A long context is not a perfect memory. Models can miss details, often in the middle of a long text.
""")


def render() -> None:
    header("Transformer fundamentals", "How a language model turns text into numbers and numbers back into text, with "
                                       "experiments on a real model.")
    for tab, draw in zip(st.tabs(["The big picture", "From text to vectors", "Attention", "Writing text"]),
                         (_big_picture, _vectors, _attention, _writing)):
        with tab:
            draw()
