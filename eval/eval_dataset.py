"""
eval/eval_dataset.py

Labelled evaluation samples for the ML/DS domain.
Use these to benchmark pipeline quality and compare versions.

Run end-to-end eval:
    python eval/run_eval.py
"""

from eval.evaluator import EvalSample

EVAL_SAMPLES = [
    EvalSample(
        id="q01",
        query="What is the attention mechanism in Transformers?",
        expected_answer=(
            "The attention mechanism allows each token to attend to every other token "
            "in the sequence, computing weighted sums using query-key dot products scaled "
            "by the square root of the embedding dimension."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q02",
        query="What is the difference between LSTM and Transformers?",
        expected_answer=(
            "LSTMs process sequences token-by-token with a hidden state and struggle "
            "with long sequences. Transformers use self-attention to process sequences "
            "in parallel, enabling better scaling and capturing long-range dependencies."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q03",
        query="What techniques prevent overfitting in deep neural networks?",
        expected_answer=(
            "Common regularisation techniques include dropout, L1/L2 weight decay, "
            "data augmentation, early stopping, and batch normalisation."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q04",
        query="How does Adam optimiser differ from standard SGD?",
        expected_answer=(
            "Adam maintains per-parameter learning rates using first and second moment "
            "estimates of gradients, making it more robust to sparse gradients and "
            "varying learning rates compared to SGD."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q05",
        query="What is the purpose of positional encoding in Transformers?",
        expected_answer=(
            "Positional encodings are added to token embeddings to provide sequence "
            "order information, since self-attention is permutation-invariant."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q06",
        query="How does RAG combine retrieval with generation?",
        expected_answer=(
            "RAG embeds a query, retrieves relevant documents from a vector store, "
            "and appends them as context for a language model to generate a grounded answer."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q07",
        query="What are word embeddings and how does Word2Vec learn them?",
        expected_answer=(
            "Word embeddings map tokens to dense vectors. Word2Vec uses skip-gram "
            "(predict surrounding words) or CBOW (predict centre word) objectives."
        ),
        expected_route="vector_db",
    ),
    EvalSample(
        id="q08",
        query="What are skip connections in ResNet and why do they help?",
        expected_answer=(
            "Skip connections allow gradients to flow directly through shortcut paths, "
            "enabling training of very deep networks without vanishing gradients."
        ),
        expected_route="vector_db",
    ),
]
