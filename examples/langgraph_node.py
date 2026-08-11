"""LangGraph integration example for pybulkhead.

Run:
    uv sync --group examples
    uv run --group examples python -m examples.langgraph_node

Shows `pybulkhead.Router` wired into a LangGraph node two ways: a
synchronous graph (`graph.invoke`) and an async graph (`graph.ainvoke`) via
`asyncio.to_thread`. `Router` is sync-only (see the README's "Deferred:
AsyncRouter" section for why), so `asyncio.to_thread` is the interim way to
call it from an async node without blocking the event loop.

Uses fake `invoke` callables instead of `make_bedrock_invoke`, so it runs
offline with no AWS credentials -- the point here is the LangGraph wiring,
not a real model call.
"""

import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from pybulkhead import Deployment, RetryConfig, Router, TransientProviderError


def make_always_raise(exc_factory):
    def _invoke(messages, **kwargs):
        raise exc_factory()

    return _invoke


def make_ok(payload):
    def _invoke(messages, **kwargs):
        return payload

    return _invoke


# Built once and reused across graph invocations -- Router owns a
# ThreadPoolExecutor, so it isn't meant to be recreated per call.
router = Router(
    [
        Deployment(
            name="claude-primary",
            invoke=make_always_raise(lambda: TransientProviderError("throttled")),
            retry_config=RetryConfig(max_attempts=2, initial_wait=0.05, max_wait=0.1, timeout_seconds=5),
        ),
        Deployment(
            name="claude-fallback",
            invoke=make_ok({"text": "hello from the fallback deployment"}),
            retry_config=RetryConfig(timeout_seconds=5),
        ),
    ]
)


class GraphState(TypedDict):
    messages: list[dict]
    response: str | None
    served_by: str | None


def call_llm(state: GraphState) -> dict:
    result = router.call(state["messages"])
    return {"response": result.raw_response["text"], "served_by": result.deployment_name}


async def call_llm_async(state: GraphState) -> dict:
    result = await asyncio.to_thread(router.call, state["messages"])
    return {"response": result.raw_response["text"], "served_by": result.deployment_name}


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("call_llm", call_llm)
    builder.add_edge(START, "call_llm")
    builder.add_edge("call_llm", END)
    return builder.compile()


def build_async_graph():
    builder = StateGraph(GraphState)
    builder.add_node("call_llm", call_llm_async)
    builder.add_edge(START, "call_llm")
    builder.add_edge("call_llm", END)
    return builder.compile()


def run_sync() -> None:
    print("=== sync graph.invoke() ===")
    graph = build_graph()
    result = graph.invoke({"messages": [{"role": "user", "content": "hi"}], "response": None, "served_by": None})
    print(f"served by {result['served_by']!r}: {result['response']!r}")


async def run_async() -> None:
    print("=== async graph.ainvoke() (Router run via asyncio.to_thread) ===")
    graph = build_async_graph()
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "hi"}], "response": None, "served_by": None}
    )
    print(f"served by {result['served_by']!r}: {result['response']!r}")


if __name__ == "__main__":
    try:
        run_sync()
        asyncio.run(run_async())
    finally:
        router.close()
