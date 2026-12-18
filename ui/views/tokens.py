from __future__ import annotations

import pandas as pd
import streamlit as st

from promptlab.tokens import encoding_counter
from ui import charts
from ui.components import esc, get_lab, header, stats
from ui.theme import ORANGE, VIOLET

SAMPLE = "Tokenization splits text into pieces. Common words stay whole, but unbelievably rare words are broken up! 12345"
SAME_MEANING = {"English": "How are you today?", "Hindi": "आज आप कैसे हैं?", "Spanish": "¿Cómo estás hoy?",
                "Python code": "print('How are you today?')", "Emoji": "👋🙂❓"}
MAX_CHARS = 20_000


def render() -> None:
    lab = get_lab()
    header("Token explorer", "Models do not read words. They read tokens: pieces of text from a fixed vocabulary. Cost, "
                             "speed and the context limit are all counted in tokens.")
    own = lab.counter
    options = {f"{own.name} (selected model)": own, "o200k_base (GPT-4o family)": None, "cl100k_base (GPT-4, GPT-3.5)": None}
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c2:
        name = st.selectbox("Tokenizer", list(options))
        counter = options[name] or encoding_counter(name.split()[0])
        reserve = st.slider("Tokens reserved for the answer", 16, 4096, 256, 16)
        if not counter.real:
            st.warning("This tokenizer could not be downloaded, so the count is a rough estimate: characters divided by 4.")
        elif counter is own and own.exact:
            st.caption("This is the model's real tokenizer, so counts for your text are exact.")
        elif counter is own:
            st.caption(f"The provider does not publish its tokenizer. {own.name} gives an estimate.")
        else:
            st.caption("A real GPT tokenizer, shown for comparison. The selected model splits text differently.")
    with c1:
        text = st.text_area("Text", SAMPLE, height=150, max_chars=MAX_CHARS)

    if not text.strip():
        st.info("Enter some text to see its tokens.")
        return
    count, words = counter.count(text), len(text.split())
    stats([("Tokens" if counter.real else "Tokens (estimated)", f"{count:,}"), ("Words", f"{words:,}"),
           ("Characters", f"{len(text):,}"), ("Tokens per word", f"{count / words:.2f}")])

    pieces = counter.pieces(text)
    if pieces:
        shown = pieces[:1500]
        st.markdown('<div class="pl-tokens">' + "".join(
            f'<i title="ID {p.id}">{esc(p.text).replace(chr(10), "&#8629;<br>")}</i>' for p in shown) + "</div>",
            unsafe_allow_html=True)
        st.caption("Each colour change is a new token. Spaces usually belong to the token that follows. A � means one "
                   "character was split across several tokens."
                   + (f" Showing the first 1,500 of {count:,}." if count > 1500 else ""))
        with st.expander("Token table"):
            st.dataframe(pd.DataFrame([{"Position": i + 1, "Token": repr(p.text)[1:-1], "ID": p.id,
                                        "Characters": len(p.text)} for i, p in enumerate(shown)]),
                         hide_index=True, width="stretch", height=300)

    st.subheader("Context window", anchor=False)
    window = lab.client.context_window
    a, b = min(100.0, count / window * 100), min(100.0, reserve / window * 100)
    st.markdown(f'<div class="pl-window"><i style="width:{a}%;background:{VIOLET}"></i>'
                f'<i style="width:{b}%;background:{ORANGE}"></i></div><div class="pl-key">'
                f'<span><i style="background:{VIOLET}"></i>Your text {count:,} ({a:.2f}%)</span>'
                f'<span><i style="background:{ORANGE}"></i>Reserved for the answer {reserve:,} ({b:.2f}%)</span>'
                f'<span>Free {max(0, window - count - reserve):,} of {window:,}</span></div>', unsafe_allow_html=True)
    limit = lab.context.budget(reserve)
    if count > limit:
        st.error(f"Too long to send: PromptLab's limit is {limit:,} input tokens for this setting.")
    st.caption(f"PromptLab also caps prompts at {lab.settings.max_input_tokens:,} tokens (MAX_INPUT_TOKENS) so one request "
               "cannot become unexpectedly slow or expensive.")

    left, right = st.columns(2, gap="large")
    with left:
        vals = {k: counter.count(v) for k, v in SAME_MEANING.items()}
        st.plotly_chart(charts.simple_bars(list(vals), list(vals.values()), "Tokens for similar short messages", fmt=".0f"),
                        width="stretch")
        st.caption("The text inside each: " + "  |  ".join(SAME_MEANING.values()))
    with right:
        st.subheader("Why tokens are not words", anchor=False)
        st.markdown("""
- A common word is usually one token. A rare word becomes several pieces.
- Punctuation, spaces, digits and line breaks use tokens too.
- Languages that are less common in the training data often need more tokens for the same meaning.
- Every model family has its own vocabulary, so the same text has different counts.
""")
    runs = lab.history.all()
    st.subheader("Tokens used in your experiments", anchor=False)
    if runs:
        rep = [r for r in runs if r.usage_source == "reported"]
        stats([("Input tokens", f"{sum(r.input_tokens for r in runs):,}"),
               ("Output tokens", f"{sum(r.output_tokens for r in runs):,}"),
               ("Runs with reported usage", f"{len(rep)} of {len(runs)}")])
        st.caption("Reported means the model or provider counted the tokens it processed, including the hidden role "
                   "markers around each message. That is why a prompt costs slightly more than its visible text.")
    else:
        st.info("No runs yet. Input and output tokens appear here after your first experiment.")
