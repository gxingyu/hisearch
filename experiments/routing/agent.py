"""Preserve the stop decision and regenerate a tool call under a routing rule."""

import copy
import json
from contextvars import ContextVar
from vllm.sampling_params import StructuredOutputsParams
from hisearch.agent.hybrid_agent_loop import HybridAgentLoop
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from experiments.routing.rules import choose


class RoutingAgent(HybridAgentLoop):
    def __init__(self, *args, **kwargs):
        self.rule = kwargs.pop("rule")
        self.seed = int(kwargs.pop("seed"))
        self.shell_fraction = float(kwargs.pop("shell_fraction"))
        self.question = ContextVar("question")
        super().__init__(*args, **kwargs)

    async def run(self, sampling_params, **kwargs):
        token = self.question.set(kwargs["extra_info"]["qid"])
        try:
            return await super().run(sampling_params, **kwargs)
        finally:
            self.question.reset(token)

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        response, reward, result = await super()._call_tool(
            tool_call, tools_kwargs, agent_data
        )
        payload = json.loads(response.text)
        ids = {d["passage_id"] for d in payload.get("documents", [])}
        agent_data.history.append(ids)
        return response, reward, result

    async def _handle_generating_state(
        self, agent_data, sampling_params, ignore_termination=False
    ):
        if not hasattr(agent_data, "history"):
            agent_data.history = []
        if agent_data.extra_fields.get("force_final_answer_next_turn"):
            return await super()._handle_generating_state(
                agent_data, sampling_params, ignore_termination
            )
        # Isolate the proposed generation from the actual rollout and tool session.
        proposal = copy.copy(agent_data)
        for key, value in vars(agent_data).items():
            if isinstance(value, (list, dict)) and key != "_active_tools":
                setattr(proposal, key, copy.deepcopy(value))
        state = await super()._handle_generating_state(
            proposal, sampling_params, ignore_termination
        )
        if state != AgentState.PROCESSING_TOOLS:
            vars(agent_data).update(vars(proposal))
            return state
        target = choose(
            self.rule,
            agent_data.history,
            self.question.get(),
            self.seed,
            self.shell_fraction,
        )
        prefix = self.tokenizer.encode(
            f"I will use {target} for this step. ", add_special_tokens=False
        )
        agent_data.prompt_ids += prefix
        agent_data.response_mask += [0] * len(prefix)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(prefix)
        regex = (
            r"[^<]*</think>\s*<tool_call>\s*<function="
            + target
            + r">[\s\S]*</tool_call>"
        )
        params = dict(
            sampling_params,
            structured_outputs=StructuredOutputsParams(regex=regex),
            stop=["</tool_call>"],
            include_stop_str_in_output=True,
            max_tokens=512 - len(prefix),
        )
        params.pop("max_new_tokens", None)
        return await super()._handle_generating_state(
            agent_data, params, ignore_termination
        )
