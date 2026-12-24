"""Lucene retrieval over the same passage IDs as Dense."""

import base64
import json
import os
import socket
from hisearch.agent.dense_search_tool import DenseSearchTool
from hisearch.retrieval.corpus.schemas import tool_schema
from hisearch.retrieval.corpus.observations import dense_observation
from verl.tools.schemas import OpenAIFunctionToolSchema


class BM25SearchTool(DenseSearchTool):
    def __init__(self, config, tool_schema=None):
        super().__init__(config)
        self.name = "bm25_search"
        self.native_schema = bm25_schema()
        self.tool_schema = OpenAIFunctionToolSchema.model_validate(self.native_schema)
        self.parameter_schema = self.native_schema["function"]["parameters"]

    def _retrieve_observation(self, query, session):
        with socket.create_connection(
            ("127.0.0.1", int(os.getenv("HISEARCH_BM25_PORT", "18224"))), timeout=90
        ) as client:
            client.sendall(base64.b64encode(query.encode()) + b"\n")
            with client.makefile("rb") as stream:
                hits = json.loads(stream.readline(4096))
        results = [
            dict(rank=rank, score=float(score), document=self.store.read(str(i))[1])
            for rank, (i, score) in enumerate(hits, 1)
        ]
        return dense_observation(
            results,
            session.register(results),
            self.store.version,
            self._tokenizer,
            self.max_output_tokens,
            tool_name=self.name,
        )


def bm25_schema():
    schema = tool_schema("dense_search")
    schema["function"].update(
        name="bm25_search",
        description="Retrieve the top three Wiki18 passages by BM25 lexical matching.",
    )
    return schema
