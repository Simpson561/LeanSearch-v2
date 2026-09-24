import threading

from leansearchv2.server import _graph_expand_call, _search_call, app


class _Pipeline:
    def search(self, **kwargs):
        return ("search", kwargs)

    def graph_expand(self, **kwargs):
        return ("expand", kwargs)


def test_queued_search_and_graph_expand_dispatch_to_their_own_methods():
    old_pipeline = getattr(app, "pipeline", None)
    old_semaphore = getattr(app, "request_semaphore", None)
    try:
        app.pipeline = _Pipeline()
        app.request_semaphore = threading.BoundedSemaphore(1)
        assert _search_call(query="q") == ("search", {"query": "q"})
        assert _graph_expand_call(seeds=["x"]) == ("expand", {"seeds": ["x"]})
    finally:
        app.pipeline = old_pipeline
        app.request_semaphore = old_semaphore
