import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="AI Industry Image Search",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------
# HEADER
# --------------------------------
st.title("🔍 AI Industry Image Search")

st.write(
    """
    Search semantically across multiple industries using AI embeddings.
    """
)

# --------------------------------
# SIDEBAR
# --------------------------------
st.sidebar.title("📌 Project Information")

st.sidebar.markdown("### Industries Covered")

st.sidebar.write("💆 Spa: 305")
st.sidebar.write("👕 Clothing: 417")
st.sidebar.write("🦷 Dental: 431")
st.sidebar.write("💍 Jewelry: 95")
st.sidebar.write("💻 Electronics: 94")
st.sidebar.write("🛋 Furniture: 97")
st.sidebar.write("🏋 Gym: 102")

st.sidebar.markdown("---")

st.sidebar.metric(
    "Total Images",
    "1541"
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **Technologies Used**

    • Streamlit

    • Sentence Transformers

    • Qdrant Vector Database

    • Semantic Search
    """
)

# --------------------------------
# LOAD MODEL
# --------------------------------
@st.cache_resource
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


# --------------------------------
# LOAD QDRANT
# --------------------------------
@st.cache_resource
def load_qdrant():

    return QdrantClient(
        path=r"C:\Users\LIKITHASREE\OneDrive\internship work\qdrant_db"
    )


model = load_model()
client = load_qdrant()

# --------------------------------
# SEARCH INPUTS
# --------------------------------
query = st.text_input(
    "🔎 Enter your search query"
)

industry = st.selectbox(
    "🏢 Select Industry",
    [
        "All",
        "Spa",
        "Clothing",
        "Dental",
        "Jewelry",
        "Electronics",
        "Furniture",
        "Gym"
    ]
)

top_k = st.slider(
    "📊 Number of Results",
    min_value=5,
    max_value=30,
    value=10
)

minimum_score = st.slider(
    "🎯 Minimum Similarity Score",
    min_value=0.00,
    max_value=1.00,
    value=0.25,
    step=0.05
)

# --------------------------------
# SEARCH BUTTON
# --------------------------------
if st.button("🚀 Search"):

    if not query.strip():

        st.warning(
            "Please enter a search query."
        )

    else:

        # Generate embedding
        with st.spinner(
            "Generating query embedding..."
        ):

            query_embedding = model.encode(
                query
            ).tolist()

        # Search
        with st.spinner(
            "Searching images..."
        ):

            if industry == "All":

                results = client.query_points(
                    collection_name="industry_images",
                    query=query_embedding,
                    limit=top_k
                )

            else:

                results = client.query_points(
                    collection_name="industry_images",
                    query=query_embedding,
                    query_filter=Filter(
                        must=[
                            FieldCondition(
                                key="industry",
                                match=MatchValue(
                                    value=industry.lower()
                                )
                            )
                        ]
                    ),
                    limit=top_k
                )

        # Filter by similarity score
        filtered_results = []

        for result in results.points:

            if result.score >= minimum_score:

                filtered_results.append(
                    result
                )

        # Display Results
        if len(filtered_results) == 0:

            st.error(
                "No matching images found."
            )

        else:

            st.success(
                f"Found {len(filtered_results)} matching images."
            )

            cols = st.columns(2)

            for i, result in enumerate(
                filtered_results
            ):

                payload = result.payload

                with cols[i % 2]:

                    st.image(
                        payload["image_url"],
                        use_container_width=True
                    )

                    st.markdown(
                        f"### {payload['industry'].title()}"
                    )

                    st.markdown(
                        f"**Category:** "
                        f"{payload.get('category', 'N/A')}"
                    )

                    st.markdown(
                        f"**Description:** "
                        f"{payload['description']}"
                    )

                    st.markdown(
                        f"**Similarity Score:** "
                        f"{result.score:.4f}"
                    )

                    st.markdown(
                        f"[🔗 Open Image]"
                        f"({payload['image_url']})"
                    )

                    st.markdown("---")

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("---")

st.caption(
    "Built using Streamlit, Sentence Transformers, "
    "and Qdrant Vector Database."
)

