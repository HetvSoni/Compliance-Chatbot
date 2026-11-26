# Hugging Face Space (Docker SDK) image for the Streamlit chatbot.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake the generator models into the image so the first "polished"/"rag"
# query doesn't stall on a ~3GB download at runtime.
RUN python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM as M; \
[(AutoTokenizer.from_pretrained(n), M.from_pretrained(n)) for n in ('google/flan-t5-large', 'google/flan-t5-base')]"

COPY --chown=user . .

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
