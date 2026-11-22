"""Local chat UI: uv run streamlit run app.py --server.address 127.0.0.1."""

import json
import logging
from threading import Lock
import time

import streamlit as st

from src.utils.tools import is_valid_qid

logger = logging.getLogger(__name__)
MAX_QUESTION_CHARS = 2000
STOP_REASONS = {
    "finish": "The system chose to stop retrieval",
    "max_iterations": "Maximum number of iterations reached",
    "no_source_nodes": "No Wikidata entities to start from",
    "no_triplets": "No facts found in this retrieval iteration",
    "no_selected_relations": "No selected relations matched the facts",
    "no_next_entity_to_explore": "No more entities to explore",
    "invalid_entity_response": "Invalid entity selection output",
}


@st.cache_resource(show_spinner=False)
def get_runtime():
    from src.pipeline import AQAPipeline

    # shortcut: one question per process; isolate runtimes when concurrency matters.
    return AQAPipeline(strict_errors=True), Lock()


def process_turn(turn, runtime, show_details=True):
    stage = "Preparing to process your question"
    results_container = st.container()

    def report_result(data):
        turn.setdefault("partial_result", {}).update(data)
        if show_details:
            with results_container:
                render_details(data)

    with st.status(stage, expanded=show_details) as status:
        def report_progress(label):
            nonlocal stage
            stage = label
            status.update(label=label, expanded=show_details)
            if show_details:
                status.write(label)
                if label == "Wikidata graph retrieval":
                    status.caption("Wikidata may take a few minutes when requests are rate limited.")

        try:
            pipeline, lock = runtime
            if not lock.acquire(blocking=False):
                turn["error"] = "The system is processing another question. Please try again later."
            else:
                started = time.perf_counter()
                try:
                    result = pipeline.run(
                        turn["question"], on_progress=report_progress,
                        on_step_result=report_result,
                    )
                    if isinstance(result, dict):
                        turn["result"] = result
                    answers = result.get("answer") if isinstance(result, dict) else None
                    if not (
                        isinstance(answers, list) and answers
                        and all(isinstance(answer, str) and answer.strip() for answer in answers)
                    ):
                        turn["error"] = "Could not read an answer from the system output."
                finally:
                    turn["elapsed_seconds"] = time.perf_counter() - started
                    lock.release()
        except Exception as error:
            logger.error("Question failed at %s (%s)", stage, type(error).__name__)
            code = getattr(error, "status_code", getattr(error, "code", None))
            if code == 429:
                turn["error"] = f"The service rate limit was reached during {stage}. Please try again later."
            elif code in (401, 403):
                turn["error"] = f"The service denied access during {stage}. Check the server configuration."
            elif isinstance(error, TimeoutError):
                turn["error"] = f"The service timed out during {stage}. Please try again later."
            else:
                turn["error"] = f"Could not complete {stage}. Check the configuration or service connection and try again."

        status.update(
            label="Incomplete" if turn["error"] else "Question completed",
            state="error" if turn["error"] else "complete",
            expanded=bool(turn["error"]),
        )


def render_answer(turn, show_details=True):
    result = turn["result"]
    if show_details:
        render_details({**turn.get("partial_result", {}), **(result or {})})
    if turn["error"]:
        st.error(turn["error"])
    elif result is None:
        st.warning("This question was not completed. Please submit it again.")
    else:
        answers = [answer.strip() for answer in result["answer"]]
        st.markdown("### 4. Answer" if show_details else "### Answer")
        if len(answers) == 1 and answers[0].casefold() == "unknown":
            st.info("The system could not determine an answer to this question.")
        elif len(answers) == 1 and answers[0].casefold() in ("true", "false"):
            st.text("Yes" if answers[0].casefold() == "true" else "No")
        else:
            st.text("\n".join(answers))

    if result is None:
        return
    elapsed = turn["elapsed_seconds"]
    if elapsed is not None:
        calls = result.get("total_llm_calls")
        summary = f"Pipeline runtime: {elapsed:.1f} seconds"
        if calls is not None:
            summary += f" · LLM calls: {calls}"
        st.caption(summary)

    if show_details:
        with st.expander("Raw output"):
            st.code(result.get("response") or "No raw output available.", language=None)


def render_details(result):
    if "entities" in result:
        with st.expander("1. Recognized entities · Complete", expanded=True):
            entities = result.get("entities") or []
            if entities:
                for entity in entities:
                    st.text(entity)
            else:
                st.info("No entities recognized.")

    if "linked_entities" in result:
        rows = []
        for entity in result.get("linked_entities") or []:
            for candidate in entity.get("candidates") or []:
                qid = candidate.get("id", "")
                rows.append({
                    "Entity": entity.get("text", ""),
                    "QID": qid,
                    "Label": candidate.get("label", ""),
                    "Description": candidate.get("description", ""),
                    "Rerank score": candidate.get("rerank_score"),
                    "Wikidata": f"https://www.wikidata.org/wiki/{qid.strip()}" if is_valid_qid(qid) else None,
                })
        with st.expander("2. Wikidata candidates · Complete", expanded=True):
            if rows:
                st.dataframe(
                    rows, hide_index=True, width="stretch",
                    column_config={"Wikidata": st.column_config.LinkColumn(display_text="Open")},
                )
                st.caption("Rerank scores compare candidates; they are not confidence percentages.")
            else:
                st.info("No Wikidata candidates found.")

    if "graph_context" in result:
        with st.expander("3. Retrieved facts · Complete", expanded=True):
            context = result.get("graph_context") or []
            if context:
                for fact in context:
                    st.text(fact)
            else:
                st.info("No graph facts available for this result.")
            st.caption("These facts provide retrieval context and do not guarantee a correct answer.")

    if "retrieve_info" in result:
        with st.expander("Retrieval details"):
            info = result.get("retrieve_info") or {}
            st.write("Retrieval iterations:", info.get("num_iterations_used", 0))
            st.write("Stopped early:", "Yes" if info.get("early_stopped") else "No")
            reason = info.get("stop_reason")
            st.write("Stop reason:", STOP_REASONS.get(reason, reason or "Not available"))
            if reason == "invalid_entity_response":
                st.warning("Retrieval stopped because the entity selection output was invalid.")
            st.write("Triplets discovered (may include duplicates):", info.get("total_triplets_discovered", 0))
            for detail in info.get("iterations_detail") or []:
                st.markdown(f"**Iteration {detail.get('iteration', '?')}**")
                st.json(detail)
            if not info.get("iterations_detail"):
                st.caption("No iteration details available.")


def export_markdown(turns):
    # Indented blocks preserve user/model text without interpreting Markdown or HTML.
    def block(text):
        return "\n".join("    " + line for line in str(text).splitlines())

    sections = ["# AQA Q&A history"]
    for index, turn in enumerate(turns, 1):
        result = turn.get("result") or {}
        data = {**turn.get("partial_result", {}), **result}
        sections.extend([f"## Question {index}", block(turn["question"])])
        if turn.get("error"):
            sections.extend(["**Error**", block(turn["error"])])
        elif turn.get("result") is None:
            sections.append("**Status:** Incomplete.")
        else:
            sections.extend(["**Answer**", block("\n".join(result.get("answer") or []))])
        if turn.get("elapsed_seconds") is not None:
            sections.append(f"Pipeline runtime: {turn['elapsed_seconds']:.1f} seconds.")
        if "graph_context" in data:
            sections.extend(["**Retrieved facts**", block("\n".join(data["graph_context"] or []) or "No facts available.")])
    return "\n\n".join(sections) + "\n"


def main():
    st.set_page_config(page_title="Knowledge Graph Q&A", page_icon="📖", layout="centered")
    st.caption("KNOWLEDGE SEARCH")
    st.title("What would you like to know?")
    st.caption("Ask a question, get an answer, and explore facts retrieved from Wikidata.")
    turns = st.session_state.setdefault("turns", [])
    runtime = None
    try:
        with st.spinner("Loading BAAI/bge-reranker-large and initializing the system…", show_time=True):
            runtime = get_runtime()
        pipeline, _ = runtime
        st.session_state["model_name"] = getattr(getattr(pipeline, "llm", None), "model_name", None)
    except Exception as error:
        logger.error("Runtime initialization failed (%s)", type(error).__name__)
        st.error("Could not initialize the system. Check the LLM configuration, model download connection, and available server memory.")
        st.button("Retry initialization", key="retry_runtime")

    submitted = st.chat_input(
        "Enter a complete question…", key="question",
        max_chars=MAX_QUESTION_CHARS, submit_mode="disable", disabled=runtime is None,
    )
    question = submitted.strip() if submitted is not None else ""
    valid_question = runtime is not None and bool(question) and len(question) <= MAX_QUESTION_CHARS
    if valid_question:
        st.session_state["selected_turn"] = -1

    with st.sidebar:
        st.markdown("## Q&A session")
        if st.button("New Q&A session", disabled=valid_question, width="stretch"):
            turns.clear()
            st.session_state["selected_turn"] = -1
            st.rerun()
        mode = st.radio(
            "Display", ["Step-by-step details", "Answer only"],
            key="display_mode", disabled=valid_question,
        )
        selected = st.radio(
            "Session questions", [-1, *range(len(turns))], key="selected_turn",
            format_func=lambda index: "All questions" if index == -1 else f"{index + 1}. {' '.join(turns[index]['question'].split())[:70]}",
            disabled=valid_question,
        )
        st.divider()
        st.markdown("### Export results")
        st.caption("Export the entire session: full JSON, or Markdown with questions, answers, and facts.")
        disabled_export = valid_question or not turns
        st.download_button(
            "Download JSON", json.dumps({"model": st.session_state.get("model_name"), "turns": turns}, ensure_ascii=False, indent=2),
            file_name="aqa-session.json", mime="application/json",
            disabled=disabled_export, on_click="ignore", width="stretch",
        )
        st.download_button(
            "Download Markdown", export_markdown(turns),
            file_name="aqa-session.md", mime="text/markdown; charset=utf-8",
            disabled=disabled_export, on_click="ignore", width="stretch",
        )
        st.divider()
        st.markdown("### Session information")
        completed = sum(turn["result"] is not None and not turn["error"] for turn in turns)
        failed = sum(bool(turn["error"]) for turn in turns)
        st.caption(f"{len(turns)} questions · {completed} completed · {failed} failed")
        unfinished = len(turns) - completed - failed
        if unfinished:
            st.caption(f"{unfinished} incomplete questions")
        # st.text(f"Model: {st.session_state.get('model_name') or 'Not initialized'}")
        st.caption("Source: Wikidata · Each question is independent.")
        st.caption("History may be lost when you reload this tab. Export any results you want to keep.")

    show_details = mode == "Step-by-step details"

    if not turns and submitted is None:
        st.markdown("**A few questions to get started**")
        st.text("Who founded Microsoft?\nWhat is the capital of France?\nIs Paris the capital of France?")
        # st.caption("These English examples match the current prompts; enter your question below.")

    visible_turns = turns if selected == -1 else [turns[selected]]
    for turn in visible_turns:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            render_answer(turn, show_details=show_details)

    if runtime is None:
        return

    if submitted is not None:
        if not valid_question:
            st.warning(f"Enter a question with 1 to {MAX_QUESTION_CHARS:,} characters, not just whitespace.")
            return
        turn = {"question": question, "result": None, "error": None, "elapsed_seconds": None}
        turns.append(turn)
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            process_turn(turn, runtime, show_details=show_details)
        st.rerun()


if __name__ == "__main__":
    main()
