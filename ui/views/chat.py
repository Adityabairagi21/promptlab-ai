from __future__ import annotations

import streamlit as st

from promptlab.schemas import Message
from ui.components import get_lab, get_personas, guard, header, params_panel, run_facts


def render() -> None:
    lab = get_lab()
    header("AI chat", "Talk to the model. Change its system instruction or parameters at any point and see how the next "
                      "answer reacts.")
    turns = st.session_state.setdefault("chat_turns", [])  # (Message, Run | None)
    main, side = st.columns([2.1, 1], gap="large")

    with side:
        people = get_personas().all()
        names = list(people)
        chosen = st.session_state.get("active_persona", names[0])
        name = st.selectbox("Personality", names, index=names.index(chosen) if chosen in names else 0)
        st.session_state["active_persona"] = name
        system = st.text_area("System instruction", people[name], height=130, key=f"chat_sys_{name}")
        params = params_panel(lab, "chat")
        if st.button("Clear conversation", disabled=not turns, width="stretch"):
            turns.clear()
            st.rerun()
        if turns:
            runs = [r for _, r in turns if r]
            used = lab.counter.count_messages([Message(role="system", content=system)] + [m for m, _ in turns])
            st.caption(f"Conversation: about {used:,} tokens. All of it is sent again with every message. "
                       f"Total used so far: {sum(r.result.usage.total for r in runs):,}.")

    with main:
        box = st.container(height=560, border=True)
        with box:
            if not turns:
                st.markdown("**No messages yet.** Ask something below, for example: *What is the difference between a "
                            "token and a word?*")
            for msg, run in turns:
                with st.chat_message(msg.role):
                    st.markdown(msg.content)
                    if run:
                        run_facts(run)
        text = st.chat_input("Write a message")
        if text and text.strip():
            user = Message(role="user", content=text.strip())
            with box:
                with st.chat_message("user"):
                    st.markdown(user.content)
                with st.chat_message("assistant"), guard():
                    history = [Message(role="system", content=system)] if system.strip() else []
                    run = lab.run("Chat", history + [m for m, _ in turns] + [user], params, trim_history=True)
                    if run.dropped:
                        st.toast(f"The context was full, so the {run.dropped} oldest messages were not sent.")
                    turns += [(user, None), (Message(role="assistant", content=run.result.text or "(no text)"), run)]
                    st.rerun()
