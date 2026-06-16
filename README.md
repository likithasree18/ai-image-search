# AI Industry Image Search

An AI-powered semantic image search application that enables users to search images across multiple industries using natural language queries.

## Features

- Semantic image search
- Multi-industry support
- Industry filtering
- Streamlit web interface
- Qdrant vector database integration

## Industries Covered

- Spa (305)
- Clothing (417)
- Dental (431)
- Jewelry (95)
- Electronics (94)
- Furniture (97)
- Gym (102)

Total Images: 1541

## Technologies Used

- Python
- Streamlit
- Sentence Transformers
- Qdrant
- Pandas

## How to Run

```bash
pip install -r requirements.txt

py rebuild_industry_qdrant.py

cd streamlit_app

py -m streamlit run app.py