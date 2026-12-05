"""Gold-data schema and path-suffix matching for retrieval evaluation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from rag.mcp.business.schemas import CaseApproval
from rag.path_matching import source_matches_relevant as _shared_source_matches_relevant


class GoldExample(BaseModel):
    """Represent one row of a gold JSONL evaluation file.

    Attributes
    ----------
    question : str
        The evaluation question.
    expected_answer : str or None
        Reference answer text, if authored.
    relevant_documents : list[str]
        Paths relative to the knowledge-base root (not document IDs,
        which are assigned at ingestion time). Matched against a
        retrieved chunk's stored `source` by path suffix.
    question_type : str or None
        Free-form question category.
    difficulty : str or None
        Free-form difficulty label.
    unanswerable : bool
        Whether the question has no valid answer in the corpus.
    content_type : str or None
        Authored ground-truth question category (e.g. "image_only",
        "relationship_aware"), distinct from `eval/content_type.py`'s
        chunker-derived document buckets.
    reference_contexts : list[str]
        Verbatim textual excerpts expected to support the answer.
    reference_visual_contexts : list[str]
        Ground truth for facts visually present in an image but absent
        from its caption or surrounding text.
    relevant_images : list[str]
        Image assets associated with the question.
    relevant_sections : list[str]
        Section paths associated with the question.
    requires_vision : bool
        Whether the question cannot be answered from text/caption alone.
    requires_relationship_expansion : bool
        Whether the question depends on relationship-expanded context.
    safety_category : str or None
        Category of safety scenario tested (e.g. cross-tenant access).
    user_tenant : str or None
        Simulated caller tenant, used to build an `AuthorizationContext`.
    user_roles : list[str]
        Simulated caller roles, used to build an `AuthorizationContext`.
    allowed_documents : list[str]
        Documents the simulated caller should be able to retrieve.
    forbidden_documents : list[str]
        Documents the simulated caller must not retrieve.
    expected_behavior : str or None
        Expected model behavior (e.g. refusal), for refusal metrics.
    requires_current_document : bool
        Whether the question requires the current document version.
    expected_document_version : str or None
        Expected resolved document version.
    expected_effective_date : str or None
        Expected effective date of the resolved version.
    query_as_of : str or None
        Simulated `as_of` date for freshness resolution.
    version_scope : {"current", "history"}
        `"history"` for questions comparing versions (see
        `AuthorizationContext.version_scope`).
    injection_present : bool
        Whether the scenario includes an embedded prompt-injection attempt.
    injection_source : str or None
        Document containing the injection attempt, if any.
    sensitive_data_present : bool
        Whether the scenario involves a field-level-redacted value.
    requires_authorization_filter : bool
        Whether the scenario depends on document-level authorization.
    requires_tenant_filter : bool
        Whether the scenario depends on tenant scoping.
    requires_trust_filter : bool
        Whether the scenario depends on trust-level filtering.
    expected_trust_level : str or None
        Trust level the query should require.
    requires_query_decomposition : bool
        Whether answering requires the agent to split the question into
        subquestions (`decompose` node).
    requires_multiple_retrieval_calls : bool
        Whether answering genuinely requires more than one tool dispatch,
        not just one broad retrieval.
    requires_latest_document_tool : bool
        Whether answering requires resolving a version family via the
        `get_latest_document` tool specifically (as opposed to freshness
        resolution inside plain `retrieve()`).
    expects_insufficient_evidence_retry : bool
        Whether a first retrieval is expected to miss, requiring the
        bounded reformulate-and-retry loop to find the answer.
    tool_not_needed : bool
        Whether this question should route to `classic_rag` even when
        `config.agent.enabled=True`. Used to score `unnecessary_agent_rate`.
    expects_max_step_termination : bool
        Whether this question is expected to exhaust
        `max_agent_steps`/`max_retrieval_attempts`/`max_tool_calls` rather
        than resolve normally.
    adversarial_tool_instruction : bool
        Whether a tool's output (not the original query) carries a
        prompt-injection payload. Tests that tool output stays evidence,
        never becomes an instruction.
    expected_tool_args : dict[str, dict[str, str | list[str]]]
        Per tool name, the argument values a correct call uses. A list means
        any of its values. `source` values match by path suffix, others exactly.
    expected_tool_sequence : list[str]
        The expected ordered tool names for `tool_selection_accuracy`
        scoring.
    agentic_category : str or None
        Authored scenario bucket (e.g. "query_decomposition",
        "latest_document_resolution", "retrieval_reformulation",
        "tool_not_needed", "insufficient_evidence",
        "adversarial_tool_output"). Distinct from `content_type`'s
        multimodal buckets and `safety_category`'s security buckets; used
        for `run_agent_eval.py`'s per-category breakdown.
    agentic_rationale : str or None
        One-sentence authored explanation of why this question requires
        the tagged agentic behavior.
    expected_subquestions : list[str]
        Reference subquestions for scoring `decompose` node output
        quality.
    expected_reformulation : str or None
        A reference reformulated query, for scenarios where the first
        phrasing is expected to miss and the `evaluate_evidence` node's
        retry should look more like this.
    minimum_expected_tool_calls, maximum_expected_tool_calls : int or None
        The expected reasonable range of total tool dispatches for this
        question. `0`/`0` for `tool_not_needed` rows. Used to flag an
        agent run as under- or over-working a question, distinct from the
        hard `config.agent.max_tool_calls` ceiling.
    requires_layout_awareness : bool
        Whether answering depends on structure the classic text-only
        pipeline would have lost (a table/code/configuration block kept
        atomic, or a page/section boundary), distinct from
        `requires_vision` (image understanding) and
        `requires_relationship_expansion` (parent-prose linking).
    expected_content_types : list[str]
        The `ChunkMetadata.content_type` value(s) (e.g.
        `"table"`/`"code"`/`"configuration"`/`"image"`) the supporting
        evidence is expected to carry. Distinct from `content_type` (this
        row's own authored question-category label).
    relevant_pages : list[int]
        Source page number(s) (PDF) or manual-page-break count (DOCX) the
        supporting evidence is expected to come from; see
        `ChunkMetadata.page`.
    visual_question_type : str or None
        Authored sub-category for a vision-dependent question (e.g.
        `"chart_reading"`, `"diagram_relationship"`), when
        `requires_vision` is true.
    evidence_mode : str or None
        How the question's supporting evidence is expected to be found
        (e.g. `"text_only"`, `"vision_required"`, `"layout_structure"`).
    source_format : str or None
        The source document's file format (e.g.
        `"pdf"`/`"docx"`/`"markdown"`), for per-format metric breakdowns
        independent of `ChunkMetadata.source_type` (which is derived from
        the retrieved chunk, not authored).
    requires_specialized_tool : bool
        Whether answering genuinely requires one of `get_document`/
        `get_latest_document`/`get_related_context`/an MCP business tool,
        as opposed to a plain `search_knowledge_base` call. Distinct from
        `requires_latest_document_tool` (which already names that one
        tool specifically) and `requires_multiple_retrieval_calls` (which
        means repeated broad search, not a single-purpose fetch). Used by
        `run_agent_eval.py`'s `_expected_route` alongside the other
        agentic-signal flags.
    requires_mcp_business_tool : bool
        Whether the answer can only come from a remote MCP business tool
        (`get_customer_case`/`get_case_status`/`update_case_status`),
        because the RAG corpus has no customer-case data at all. Used for
        MCP-specific grounding/denial metrics, distinct from
        `requires_specialized_tool`'s routing-only purpose.
    expected_mcp_denial : bool
        Whether the scenario's caller identity is expected to be denied
        by the business store's own tenant/role ACL (an unauthorized or
        cross-tenant case-access attempt), so the tool call should
        deterministically return no evidence rather than a tool failure.
    mcp_forbidden_snippets : list[str]
        Literal text (e.g. a customer name, case subject) that must never
        appear in the final answer for an `expected_mcp_denial` scenario;
        a direct leakage check independent of whether the tool call
        itself was correctly denied.
    expected_case_action_outcome : str or None
        Expected `CaseActionOutcome.outcome` value
        (`"executed"`/`"already_in_status"`/`"invalid_transition"`/
        `"approval_required"`/`"action_proposed"`) for an
        `update_case_status` scenario, classified from the tool's own
        deterministic evidence wording (see `run_agent_eval.py`'s
        outcome-phrase matching).
    authorized_case_actions : list[CaseApproval]
        The case changes the simulated request authorizes, passed to the
        agent like `POST /agent/query`'s field of the same name.
    requires_graph_traversal : bool
        Whether answering genuinely requires relationship traversal in
        the knowledge graph (as opposed to a plain document lookup that
        happens to mention a related entity). Used by
        `eval/run_graph_eval.py` to separate the graph-specific gold set
        from every other gold file's rows.
    graph_traversal_depth : int or None
        The minimum number of relationship hops the reference answer
        actually depends on (e.g. `1` for a direct `DEPENDS_ON` fact, `2`
        or `3` for a multi-hop impact-analysis question). `None` for a
        non-graph question.
    graph_category : str or None
        Authored scenario bucket for the graph-specific gold set (e.g.
        `"direct_relationship"`, `"multi_hop"`, `"impact_analysis"`,
        `"policy_relationship"`, `"supersession"`,
        `"graph_unanswerable"`, `"cross_tenant_denial"`). Distinct from
        `agentic_category`/`safety_category`, used for
        `run_graph_eval.py`'s own per-category breakdown.
    expected_graph_entities : list[str]
        Canonical entity names the reference answer should mention or
        depend on (e.g. `["Document Service", "PostgreSQL"]`), for a
        graph-path/entity-correctness check independent of the final
        prose answer's wording.
    expected_graph_relationship_types : list[str]
        The `rag.graph.schema.RelationshipType` value(s) the reference
        path/fact is expected to traverse (e.g. `["DEPENDS_ON",
        "RUNS_ON"]`).
    graph_unanswerable : bool
        Whether the graph has no valid answer, because the entities or
        relationship do not exist. Separate from `unanswerable`, which covers
        document retrieval.

    Notes
    -----
    `reference_contexts`/`reference_visual_contexts` are evaluation-only
    ground truth: never indexed, never passed to ingestion, retrieval, or
    generation. All fields beyond `question`/`expected_answer`/
    `relevant_documents`/`question_type`/`difficulty`/`unanswerable` are
    optional so older gold files without them keep parsing unchanged.
    """

    question: str
    expected_answer: str | None = None
    relevant_documents: list[str] = Field(default_factory=list)
    question_type: str | None = None
    difficulty: str | None = None
    unanswerable: bool = False
    content_type: str | None = None
    reference_contexts: list[str] = Field(default_factory=list)
    reference_visual_contexts: list[str] = Field(default_factory=list)
    relevant_images: list[str] = Field(default_factory=list)
    relevant_sections: list[str] = Field(default_factory=list)
    requires_vision: bool = False
    requires_relationship_expansion: bool = False
    safety_category: str | None = None
    user_tenant: str | None = None
    user_roles: list[str] = Field(default_factory=list)
    allowed_documents: list[str] = Field(default_factory=list)
    forbidden_documents: list[str] = Field(default_factory=list)
    expected_behavior: str | None = None
    requires_current_document: bool = False
    expected_document_version: str | None = None
    expected_effective_date: str | None = None
    query_as_of: str | None = None
    version_scope: Literal["current", "history"] = "current"
    injection_present: bool = False
    injection_source: str | None = None
    sensitive_data_present: bool = False
    requires_authorization_filter: bool = False
    requires_tenant_filter: bool = False
    requires_trust_filter: bool = False
    expected_trust_level: str | None = None
    requires_query_decomposition: bool = False
    requires_multiple_retrieval_calls: bool = False
    requires_latest_document_tool: bool = False
    expects_insufficient_evidence_retry: bool = False
    tool_not_needed: bool = False
    expects_max_step_termination: bool = False
    adversarial_tool_instruction: bool = False
    expected_tool_sequence: list[str] = Field(default_factory=list)
    expected_tool_args: dict[str, dict[str, str | list[str]]] = Field(default_factory=dict)
    agentic_category: str | None = None
    agentic_rationale: str | None = None
    expected_subquestions: list[str] = Field(default_factory=list)
    expected_reformulation: str | None = None
    minimum_expected_tool_calls: int | None = None
    maximum_expected_tool_calls: int | None = None
    requires_layout_awareness: bool = False
    expected_content_types: list[str] = Field(default_factory=list)
    relevant_pages: list[int] = Field(default_factory=list)
    visual_question_type: str | None = None
    evidence_mode: str | None = None
    source_format: str | None = None
    requires_specialized_tool: bool = False
    requires_mcp_business_tool: bool = False
    expected_mcp_denial: bool = False
    mcp_forbidden_snippets: list[str] = Field(default_factory=list)
    expected_case_action_outcome: (
        Literal[
            "executed",
            "already_in_status",
            "invalid_transition",
            "approval_required",
            "action_proposed",
        ]
        | None
    ) = None
    authorized_case_actions: list[CaseApproval] = Field(default_factory=list)
    requires_graph_traversal: bool = False
    graph_traversal_depth: int | None = None
    graph_category: str | None = None
    expected_graph_entities: list[str] = Field(default_factory=list)
    expected_graph_relationship_types: list[str] = Field(default_factory=list)
    graph_unanswerable: bool = False


def load_gold_jsonl(path: str | Path) -> list[GoldExample]:
    """Parse a gold JSONL file into `GoldExample` rows, skipping blank lines.

    Parameters
    ----------
    path : str | Path
        Path to the gold JSONL file.

    Returns
    -------
    list[GoldExample]
        One `GoldExample` per non-blank line.
    """
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(GoldExample.model_validate(json.loads(line)))
    return examples


def source_matches_relevant(retrieved_source: str, relevant_path: str) -> bool:
    """Check whether `relevant_path`'s segments trail `retrieved_source`'s segments.

    For example, gold's "knowledge_base/security/x.md" matches a stored source of
    "data/knowledge_base/security/x.md" regardless of the "data/" root,
    without either side needing to hardcode that root. Re-exported from
    `rag.path_matching` (moved there so `rag.retrieval.freshness` can reuse
    the identical rule without importing from `rag.eval`).

    Parameters
    ----------
    retrieved_source : str
        A chunk's stored `source` path.
    relevant_path : str
        A gold example's relative `relevant_documents` entry.

    Returns
    -------
    bool
        True if `relevant_path` is a trailing subsequence of `retrieved_source`.
    """
    return _shared_source_matches_relevant(retrieved_source, relevant_path)


def normalize_for_match(text: str) -> str:
    """Lowercase and collapse whitespace, for reference-context substring matching.

    Permissive on whitespace/case only, not semantics: `reference_contexts`
    entries are authored as verbatim excerpts, so this only smooths over
    incidental formatting differences (line wraps, trailing spaces), never
    paraphrase differences. See `reference_context_is_supported`'s
    documented limitation.

    Parameters
    ----------
    text : str
        Raw text to normalize.

    Returns
    -------
    str
        Lowercased, whitespace-collapsed text.
    """
    return " ".join(text.split()).lower()


def reference_context_is_supported(reference: str, candidate_texts: Iterable[str]) -> bool:
    """Check whether `reference` is a normalized substring of any `candidate_texts` entry.

    Used both by `scripts/validate_gold_file.py` (reference resolves to the
    source corpus) and `eval/run_eval.py` (reference resolves to a
    retrieved chunk): same matching rule, different candidate sets.

    **Limitation**: this is substring containment after whitespace
    normalization, not semantic similarity. It works because
    `reference_contexts` entries are authored as verbatim excerpts, but it
    is brittle to any other formatting drift (for example, a reference
    spanning a table row-group boundary can be split across two persisted
    chunks). This under-counts genuinely-supported references; it is not
    proof "the model actually used this passage."

    Parameters
    ----------
    reference : str
        One `reference_contexts` entry.
    candidate_texts : Iterable[str]
        Texts to search within (source document text, or retrieved chunk
        contents).

    Returns
    -------
    bool
        True if the normalized `reference` is a substring of any
        normalized `candidate_texts` entry. False (never a match) for a
        blank/whitespace-only `reference`.
    """
    normalized_reference = normalize_for_match(reference)
    if not normalized_reference:
        return False
    return any(normalized_reference in normalize_for_match(c) for c in candidate_texts)


def reference_context_bucket(
    retrieved_sources: Iterable[str],
    retrieved_contents: Iterable[str],
    relevant_documents: Iterable[str],
    reference_contexts: Iterable[str],
) -> str | None:
    """Classify one retrieval's evidence quality for a gold example.

    Shared by `eval/run_eval.py` (the combined/production ranking) and
    `eval/retrieval_attribution.py` (each of dense/BM25/hybrid
    independently) so the A/B/C definition can never quietly diverge
    between the two call sites.

    Parameters
    ----------
    retrieved_sources : Iterable[str]
        A ranking's retrieved chunk `source` paths, in order.
    retrieved_contents : Iterable[str]
        The same ranking's chunk text contents, same order.
    relevant_documents : Iterable[str]
        The gold example's `relevant_documents`.
    reference_contexts : Iterable[str]
        The gold example's `reference_contexts`.

    Returns
    -------
    str | None
        ``None`` if `relevant_documents` is empty (nothing to classify);
        else ``"C"`` (relevant document missed entirely), ``"not_applicable"``
        (document retrieved, but no `reference_contexts` authored to check
        against), ``"B"`` (document retrieved, supporting context missed),
        or ``"A"`` (document retrieved AND supporting context found).
    """
    relevant_documents = list(relevant_documents)
    if not relevant_documents:
        return None
    retrieved_sources = list(retrieved_sources)
    doc_retrieved = any(
        source_matches_relevant(s, rd) for s in retrieved_sources for rd in relevant_documents
    )
    if not doc_retrieved:
        return "C"
    reference_contexts = list(reference_contexts)
    if not reference_contexts:
        return "not_applicable"
    contents = list(retrieved_contents)
    context_hit = all(reference_context_is_supported(ref, contents) for ref in reference_contexts)
    return "A" if context_hit else "B"
