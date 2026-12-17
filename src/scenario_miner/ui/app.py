"""Streamlit UI: search driving frames by text and tags, and view the coverage report."""

import pandas as pd
import streamlit as st

from scenario_miner.ui import api_client

CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


@st.cache_data(show_spinner=False, max_entries=500)
def cached_image(token: str, _hit: dict) -> bytes:
    """One fetch per frame; the leading underscore keeps the dict out of the cache key.

    A missing image raises instead of returning None: Streamlit does not cache exceptions,
    so a frame that failed once is fetched again on the next run instead of staying blank.
    """
    image = api_client.image_bytes(_hit)
    if image is None:
        raise LookupError(token)
    return image


def show_hit(hit: dict) -> None:
    try:
        image = cached_image(hit["frame_token"], hit)
    except LookupError:
        image = None
    if image:
        st.image(image)
    else:
        st.caption("(image unavailable)")
    st.markdown(f"**{hit['scene_name']}** · {hit['channel']}")
    if hit.get("score") is not None:
        st.caption(f"score {hit['score']:.3f}")
    st.caption("tags: " + (", ".join(hit["tags"]) or "none"))
    counts = ", ".join(f"{k}: {v}" for k, v in hit["object_counts"].items())
    st.caption("objects: " + (counts or "none"))


def search_page() -> None:
    st.header("Search")
    tag_options = [t["tag"] for t in api_client.tags()]
    text = st.text_input("Describe a scene (optional)")
    channel = st.selectbox("Camera", ["All", *CHANNELS])
    chosen = st.multiselect("Tags", tag_options)
    limit = st.slider("Max results", 1, 50, 12)
    hide = st.checkbox("Hide near-duplicates (latest snapshot)", value=False)
    channel = None if channel == "All" else channel

    if text.strip():
        hits = api_client.search(text.strip(), channel, chosen, limit, hide)
    elif chosen:
        hits = api_client.scenarios(chosen, channel, limit, hide)
    else:
        st.info("Type a description, pick at least one tag, or both.")
        return
    if not hits:
        st.warning("No frames match.")
        return
    st.caption(f"{len(hits)} results")
    columns = st.columns(3)
    for i, hit in enumerate(hits):
        with columns[i % 3]:
            show_hit(hit)


def coverage_page() -> None:
    st.header("Coverage")
    report = api_client.coverage()
    st.write(f"{report['total_samples']} samples in total.")
    snap = report.get("snapshot")
    if snap:
        st.write(
            f"Latest snapshot v{snap['version']}: {snap['near_duplicates']} frames marked "
            f"as near-duplicates at cut-off {snap['near_dup_cutoff']:g} (marked, not removed)."
        )
    else:
        st.write("No snapshot yet, so no frames are marked as near-duplicates.")

    shares = pd.DataFrame(report["tags"]).set_index("tag")
    st.subheader("Share of samples per tag")
    st.bar_chart(shares["share"])
    no_hits = [t["tag"] for t in report["tags"] if t["samples"] == 0]
    if no_hits:
        st.write("Tags with no hits: " + ", ".join(no_hits) + ".")

    st.subheader("Tag by scene (number of samples)")
    by_scene = pd.DataFrame(report["by_scene"]).fillna(0).astype(int)
    st.dataframe(by_scene.style.background_gradient(cmap="Blues"))

    st.subheader("Tags that occur together")
    st.dataframe(pd.DataFrame(report["cooccurrence"]).fillna(0).astype(int))

    st.subheader("CAN bus")
    can = report["can"]
    st.write(f"{can['with']} samples with CAN data, {can['without']} without.")

    st.subheader("Redundancy (similarity of neighbouring frames)")
    red = report["redundancy"]
    st.write(
        f"{red['pairs']} pairs of consecutive frames (same camera) compared; "
        f"{red['above_0_95']} above 0.95 cosine similarity (a fixed reference line). "
        "Near-duplicates are marked with the snapshot's cut-off above, judged by eye on pairs."
    )
    st.table(pd.DataFrame([red["quantiles"]], index=["similarity"]))
    hist = red["histogram"]
    bins = pd.DataFrame(hist["bins"])
    bins.index = [f"{b:.2f}" for b in bins["from"]]
    st.caption(
        f"Pairs per similarity bin (0.01 wide, labelled by its lower edge); "
        f"{hist['below']} pairs below {hist['bins'][0]['from']:.2f} are not drawn."
    )
    st.bar_chart(bins["pairs"])


st.set_page_config(page_title="Driving Scenario Miner", layout="wide")
st.title("Driving Scenario Miner")
page = st.sidebar.radio("Page", ["Search", "Coverage"])
try:
    if page == "Search":
        search_page()
    else:
        coverage_page()
except api_client.ApiError as exc:
    st.error(str(exc))
