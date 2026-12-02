import math
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

import src.ingestion.embedder as embedder_module
from src.common.models import EMBEDDING_DIMENSIONS
from src.ingestion.chunking import EMBEDDING_MODEL, TiktokenEncoder
from src.ingestion.embedder import (
    EMBEDDING_MODELS,
    EMBEDDING_PRICE_PER_MILLION,
    LARGE_EMBEDDING_MODEL,
    META_EMBEDDING_MODEL,
    EmbeddingError,
    EmbeddingResult,
    OpenAIEmbedder,
    cost_usd,
    embed_texts,
    embedding_model,
    make_batches,
)

KEY = "sk-test-not-a-real-key"


def vector(value: float = 0.5) -> list[float]:
    return [value] * EMBEDDING_DIMENSIONS


class RecordingEmbedder:
    model = "text-embedding-3-small"

    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    def embed_batch(self, texts):
        self.requests.append(list(texts))
        # The first number of each vector identifies the text, so order mistakes would show.
        vectors = [[float(len(t))] + [0.0] * (EMBEDDING_DIMENSIONS - 1) for t in texts]
        return EmbeddingResult(vectors=vectors, billed_tokens=len(texts) * 7)


# --- cost ---------------------------------------------------------------------------------


def test_cost_is_two_cents_per_million_tokens() -> None:
    assert cost_usd(1_000_000) == pytest.approx(0.02)
    assert cost_usd(11_384_366) == pytest.approx(0.22768732)
    assert cost_usd(0) == 0


# --- batching -----------------------------------------------------------------------------


def test_batches_respect_the_token_limit_and_keep_order() -> None:
    assert make_batches([300] * 10, max_texts=100, max_tokens=1000) == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9],
    ]


def test_batches_respect_the_text_limit() -> None:
    assert make_batches([1] * 5, max_texts=2, max_tokens=1000) == [[0, 1], [2, 3], [4]]


def test_a_large_text_gets_a_request_to_itself() -> None:
    assert make_batches([10, 5000, 10], max_texts=100, max_tokens=1000) == [[0], [1], [2]]


def test_a_text_over_the_models_limit_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_batches([8193])


def test_no_texts_means_no_batches() -> None:
    assert make_batches([]) == []


def test_default_batches_stay_far_below_openais_limits() -> None:
    batches = make_batches([800] * 1000)
    assert max(len(b) for b in batches) <= 100  # OpenAI allows 2,048 texts
    assert max(sum([800] * len(b)) for b in batches) <= 100_000  # OpenAI allows 300,000 tokens


# --- embedding many texts -------------------------------------------------------------------


def test_vectors_come_back_in_the_order_of_the_texts_across_requests() -> None:
    embedder = RecordingEmbedder()
    texts = ["a" * n for n in range(1, 8)]
    result = embed_texts(embedder, texts, [400] * 7, before_request=None)
    assert [v[0] for v in result.vectors] == [float(n) for n in range(1, 8)]
    assert len(embedder.requests) == 1  # 7 x 400 = 2,800 tokens: one request
    assert result.billed_tokens == 7 * 7


def test_many_texts_are_split_into_several_requests() -> None:
    embedder = RecordingEmbedder()
    texts = ["x" * (i + 1) for i in range(250)]
    result = embed_texts(embedder, texts, [10] * 250)
    assert [len(r) for r in embedder.requests] == [100, 100, 50]
    assert [v[0] for v in result.vectors] == [float(i + 1) for i in range(250)]


def test_the_guard_sees_cumulative_tokens_and_can_stop_the_run() -> None:
    embedder = RecordingEmbedder()
    seen: list[int] = []

    def guard(tokens_so_far: int) -> None:
        seen.append(tokens_so_far)
        if len(seen) == 2:
            raise RuntimeError("stop")

    texts = ["t"] * 250
    with pytest.raises(RuntimeError):
        embed_texts(embedder, texts, [10] * 250, before_request=guard)
    assert seen == [1000, 2000]
    assert len(embedder.requests) == 1  # the second request was never sent


@pytest.mark.parametrize("texts", [[""], ["ok", "   "], ["ok", "\n"]])
def test_empty_text_is_rejected_before_anything_is_sent(texts: list[str]) -> None:
    embedder = RecordingEmbedder()
    with pytest.raises(ValueError):
        embed_texts(embedder, texts, [1] * len(texts))
    assert embedder.requests == []


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError):
        embed_texts(RecordingEmbedder(), ["a", "b"], [1])


def test_a_wrong_number_of_vectors_from_the_embedder_is_an_error() -> None:
    class Broken:
        model = "m"

        def embed_batch(self, texts):
            return EmbeddingResult(vectors=[vector()], billed_tokens=1)

    with pytest.raises(EmbeddingError):
        embed_texts(Broken(), ["a", "b"], [1, 1])


# --- the real OpenAI embedder, with the client replaced by a recorder -----------------------


class FakeOpenAI:
    created: list[dict] = []
    requests: list[dict] = []
    reply = None
    error: Exception | None = None

    def __init__(self, **kwargs) -> None:
        FakeOpenAI.created.append(kwargs)
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        FakeOpenAI.requests.append(kwargs)
        if FakeOpenAI.error is not None:
            raise FakeOpenAI.error
        return FakeOpenAI.reply


def reply(vectors: list[list[float]], indexes: list[int] | None = None, tokens: int = 11):
    indexes = indexes if indexes is not None else list(range(len(vectors)))
    data = [SimpleNamespace(index=i, embedding=v) for i, v in zip(indexes, vectors, strict=True)]
    return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=tokens))


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch):
    FakeOpenAI.created, FakeOpenAI.requests = [], []
    FakeOpenAI.reply, FakeOpenAI.error = None, None
    monkeypatch.setattr(embedder_module, "OpenAI", FakeOpenAI)
    return FakeOpenAI


def test_the_client_is_built_with_the_key_and_retries(fake_openai) -> None:
    OpenAIEmbedder(SecretStr(KEY))
    (kwargs,) = fake_openai.created
    assert kwargs["api_key"] == KEY and kwargs["max_retries"] == 6


def test_the_request_names_the_model_and_asks_for_plain_numbers(fake_openai) -> None:
    fake_openai.reply = reply([vector(), vector()])
    result = OpenAIEmbedder(SecretStr(KEY)).embed_batch(["one", "two"])
    (request,) = fake_openai.requests
    assert request == {
        "model": "text-embedding-3-small",
        "input": ["one", "two"],
        "encoding_format": "float",
    }
    assert result.billed_tokens == 11 and len(result.vectors) == 2


def test_vectors_are_put_back_in_input_order_even_if_the_reply_is_shuffled(fake_openai) -> None:
    first, second = vector(0.1), vector(0.2)
    fake_openai.reply = reply([second, first], indexes=[1, 0])
    result = OpenAIEmbedder(SecretStr(KEY)).embed_batch(["a", "b"])
    assert result.vectors == [first, second]


@pytest.mark.parametrize(
    "bad",
    [[0.1] * 10, vector()[:-1], vector() + [0.0]],
)
def test_a_vector_of_the_wrong_size_is_rejected(fake_openai, bad: list[float]) -> None:
    fake_openai.reply = reply([bad])
    with pytest.raises(EmbeddingError, match="1536"):
        OpenAIEmbedder(SecretStr(KEY)).embed_batch(["a"])


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_a_vector_with_a_non_finite_number_is_rejected(fake_openai, bad_value: float) -> None:
    bad = vector()
    bad[3] = bad_value
    fake_openai.reply = reply([bad])
    with pytest.raises(EmbeddingError, match="finite"):
        OpenAIEmbedder(SecretStr(KEY)).embed_batch(["a"])


def test_the_wrong_number_of_vectors_is_rejected(fake_openai) -> None:
    fake_openai.reply = reply([vector()])
    with pytest.raises(EmbeddingError):
        OpenAIEmbedder(SecretStr(KEY)).embed_batch(["a", "b"])


def test_a_failed_request_shows_only_the_error_type_and_status(fake_openai) -> None:
    class RateLimited(Exception):
        status_code = 429

    fake_openai.error = RateLimited(f"Incorrect API key provided: {KEY}. Text was: SECRET TEXT")
    with pytest.raises(EmbeddingError) as info:
        OpenAIEmbedder(SecretStr(KEY)).embed_batch(["SECRET TEXT"])
    message = str(info.value)
    assert "RateLimited" in message and "429" in message
    assert KEY not in message and "SECRET TEXT" not in message


# --- money spent before a failure is still reported ---------------------------------------


class FailsOnSecondRequest(RecordingEmbedder):
    def embed_batch(self, texts):
        if self.requests:  # the first request already happened
            self.requests.append(list(texts))
            raise EmbeddingError("embedding request failed: ApiError (status 500)")
        return super().embed_batch(texts)


def test_a_failure_part_way_reports_the_tokens_already_billed() -> None:
    texts = ["x" * (i + 1) for i in range(250)]  # three requests: 100, 100 and 50 texts
    with pytest.raises(EmbeddingError) as info:
        embed_texts(FailsOnSecondRequest(), texts, [10] * 250)
    assert info.value.billed_tokens == 100 * 7  # the first request was paid for


def test_stopping_with_the_guard_also_reports_tokens_already_billed() -> None:
    calls = []

    def guard(tokens_so_far: int) -> None:
        calls.append(tokens_so_far)
        if len(calls) == 2:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError) as info:
        embed_texts(RecordingEmbedder(), ["t"] * 250, [10] * 250, before_request=guard)
    assert info.value.billed_tokens == 100 * 7


class AlwaysFails:
    model = "m"

    def embed_batch(self, texts):
        raise EmbeddingError("embedding request failed: ApiError (status 500)")


def test_a_request_that_fails_before_anything_is_billed_reports_zero() -> None:
    with pytest.raises(EmbeddingError) as info:
        embed_texts(AlwaysFails(), ["a"], [1])
    assert info.value.billed_tokens == 0


def test_a_wrong_vector_count_still_counts_the_tokens_that_were_charged() -> None:
    class Broken:
        model = "m"

        def embed_batch(self, texts):
            return EmbeddingResult(vectors=[vector()], billed_tokens=5)

    with pytest.raises(EmbeddingError) as info:
        embed_texts(Broken(), ["a", "b"], [1, 1])
    assert info.value.billed_tokens == 5


# --- the model descriptions: the small model exactly as it was, the large one new --------------


def test_the_small_model_keeps_its_stored_name_and_sends_no_dimensions_setting() -> None:
    assert EMBEDDING_MODEL == "text-embedding-3-small"
    spec = embedding_model(EMBEDDING_MODEL)
    assert (spec.name, spec.api_name, spec.dimensions, spec.price_per_million) == (
        "text-embedding-3-small",
        "text-embedding-3-small",
        None,
        0.02,
    )
    assert EMBEDDING_PRICE_PER_MILLION == 0.02


def test_the_small_models_request_is_exactly_what_it_always_was(fake_openai) -> None:
    fake_openai.reply = reply([vector(), vector()])
    embedder = OpenAIEmbedder(SecretStr(KEY))
    embedder.embed_batch(["one", "two"])
    OpenAIEmbedder(SecretStr(KEY), EMBEDDING_MODEL).embed_batch(["one", "two"])
    for request in fake_openai.requests:
        assert request == {
            "model": "text-embedding-3-small",
            "input": ["one", "two"],
            "encoding_format": "float",
        }
        assert list(request) == [
            "model",
            "input",
            "encoding_format",
        ]  # no more, no fewer, same order
        assert "dimensions" not in request
    assert embedder.model == "text-embedding-3-small"  # the name stored with every vector


def test_the_large_models_request_names_the_api_model_and_sets_the_dimensions(fake_openai) -> None:
    fake_openai.reply = reply([vector()])
    embedder = OpenAIEmbedder(SecretStr(KEY), LARGE_EMBEDDING_MODEL)
    embedder.embed_batch(["one"])
    (request,) = fake_openai.requests
    assert request == {
        "model": "text-embedding-3-large",  # what OpenAI is asked for
        "input": ["one"],
        "encoding_format": "float",
        "dimensions": 1536,
    }
    assert embedder.model == "text-embedding-3-large@1536"  # what is stored with the vector
    assert LARGE_EMBEDDING_MODEL == "text-embedding-3-large@1536"


def test_the_model_name_the_api_reports_is_recorded(fake_openai) -> None:
    embedder = OpenAIEmbedder(SecretStr(KEY), LARGE_EMBEDDING_MODEL)
    assert embedder.reported_models == []
    for _ in range(2):
        answer = reply([vector()])
        answer.model = "text-embedding-3-large"
        fake_openai.reply = answer
        embedder.embed_batch(["one"])
    other = reply([vector()])
    other.model = "text-embedding-3-large-2026-12-01"
    fake_openai.reply = other
    embedder.embed_batch(["one"])
    assert embedder.reported_models == [
        "text-embedding-3-large",
        "text-embedding-3-large-2026-12-01",
    ]


def test_a_reply_that_names_no_model_records_nothing(fake_openai) -> None:
    fake_openai.reply = reply([vector()])  # this fake reply has no ``model`` at all
    embedder = OpenAIEmbedder(SecretStr(KEY))
    embedder.embed_batch(["one"])
    assert embedder.reported_models == []


def test_an_unknown_model_name_is_refused_before_a_client_is_built(fake_openai) -> None:
    with pytest.raises(ValueError):
        OpenAIEmbedder(SecretStr(KEY), "text-embedding-4")
    with pytest.raises(ValueError):
        embedding_model("text-embedding-3-large")  # the API name is not a stored name
    assert fake_openai.created == []


def test_the_large_model_costs_thirteen_cents_per_million_tokens() -> None:
    assert cost_usd(1_000_000, LARGE_EMBEDDING_MODEL) == pytest.approx(0.13)
    assert cost_usd(11_383_525, LARGE_EMBEDDING_MODEL) == pytest.approx(1.47985, abs=1e-5)
    assert cost_usd(6_464, LARGE_EMBEDDING_MODEL) == pytest.approx(0.00084, abs=1e-5)
    assert cost_usd(1_000_000, EMBEDDING_MODEL) == pytest.approx(0.02)
    assert cost_usd(1_000_000) == pytest.approx(0.02)  # the default is still the small model
    with pytest.raises(ValueError):
        cost_usd(1, "unknown-model")


def test_every_stored_name_is_listed_once_and_matches_its_description() -> None:
    assert set(EMBEDDING_MODELS) == {
        "text-embedding-3-small",
        "text-embedding-3-large@1536",
        "text-embedding-3-small+meta-v1",
    }
    for name, spec in EMBEDDING_MODELS.items():
        assert spec.name == name
    assert EMBEDDING_MODELS[LARGE_EMBEDDING_MODEL].dimensions == EMBEDDING_DIMENSIONS


def test_both_models_count_tokens_with_the_same_tokenizer() -> None:
    small = TiktokenEncoder(embedding_model(EMBEDDING_MODEL).api_name)
    large = TiktokenEncoder(embedding_model(LARGE_EMBEDDING_MODEL).api_name)
    sample = "Net revenue for fiscal 2022 was 5.2 billion dollars."
    assert small.name == large.name == "cl100k_base"
    assert small.encode(sample) == large.encode(sample)


# --- the labelled variant of the small model (row 8) ---------------------------------------------


def test_the_labelled_variant_is_the_small_model_under_another_stored_name() -> None:
    assert META_EMBEDDING_MODEL == "text-embedding-3-small+meta-v1"
    spec = embedding_model(META_EMBEDDING_MODEL)
    small = embedding_model(EMBEDDING_MODEL)
    assert (spec.api_name, spec.dimensions, spec.price_per_million) == (
        small.api_name,
        None,  # no dimensions setting: exactly the small model's request
        small.price_per_million,
    )
    assert spec.name != small.name


def test_the_labelled_variants_questions_are_embedded_with_the_plain_small_model() -> None:
    assert embedding_model(META_EMBEDDING_MODEL).questions_with == EMBEDDING_MODEL
    # the other models embed their own questions, as they always did
    assert embedding_model(EMBEDDING_MODEL).questions_with == EMBEDDING_MODEL
    assert embedding_model(LARGE_EMBEDDING_MODEL).questions_with == LARGE_EMBEDDING_MODEL


def test_the_labelled_variants_request_is_exactly_the_small_models_request(fake_openai) -> None:
    texts = ["Document: X.\n\nchunk one", "chunk two"]  # the first one carries a label
    fake_openai.reply = reply([vector(), vector()])
    OpenAIEmbedder(SecretStr(KEY)).embed_batch(texts)
    labelled = OpenAIEmbedder(SecretStr(KEY), META_EMBEDDING_MODEL)
    labelled.embed_batch(texts)
    plain_request, labelled_request = fake_openai.requests
    assert (
        labelled_request
        == plain_request
        == {
            "model": "text-embedding-3-small",
            "input": texts,
            "encoding_format": "float",
        }
    )
    assert "dimensions" not in labelled_request
    assert labelled.model == "text-embedding-3-small+meta-v1"  # what is stored with the vector


def test_the_labelled_variant_costs_what_the_small_model_costs() -> None:
    assert cost_usd(1_000_000, META_EMBEDDING_MODEL) == pytest.approx(0.02)
    assert cost_usd(11_661_599, META_EMBEDDING_MODEL) == pytest.approx(0.233232, abs=1e-6)
