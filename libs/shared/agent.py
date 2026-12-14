#!/usr/bin/env python
#
# Responses API Wrapper Class
#

import warnings

# plain string inputs are valid for the Responses API, but the generated client
# model emits a pydantic serializer warning on every request: silence it
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
)


class AgentSession:
    def __init__(self, agent):
        self.agent = agent
        self.continuity_id = None

    # perform inference
    def generate(self, prompt, stream=False):
        sampling_params = dict(self.agent.sampling_params or {})

        # timeout is a client-side request option, not part of the request body
        request_timeout = sampling_params.pop("timeout", None)
        if request_timeout is not None:
            request_timeout = float(request_timeout)

        api_response = self.agent.client.responses.create(
            model=self.agent.model,
            instructions=self.agent.instructions,
            tools=self.agent.tools,
            previous_response_id=self.continuity_id,
            input=prompt,
            include=[
                "web_search_call.action.sources",
                "code_interpreter_call.outputs",
                "computer_call_output.output.image_url",
                "file_search_call.results",
                "message.input_image.image_url",
                "message.output_text.logprobs",
                "reasoning.encrypted_content",
            ],
            stream=stream,
            _request_timeout=request_timeout,
            **sampling_params,
        )

        if not stream:
            self.continuity_id = api_response.id
            return api_response
        else:
            # keep the generator in a separate method: a `yield` in this one
            # would turn non-streaming calls into generators too
            return self._stream(api_response)

    def _stream(self, api_response):
        for api_message in api_response:
            match api_message.type:
                case "response.created" | "response.completed":
                    self.continuity_id = api_message.response.id
            yield api_message

    def forget(self):
        # reset continuity id and start from scratch
        self.continuity_id = None


class Agent:
    def __init__(
        self, ogx_client, model, instructions, tools=None, sampling_params: dict = None
    ):
        self.model = model
        self.instructions = instructions
        self.client = ogx_client
        self.tools = tools
        self.sampling_params = sampling_params

        # agent session object
        self.session = AgentSession(self)

    def create_turn(self, prompt, stream=False):
        return self.session.generate(prompt, stream=stream)

    def reset_turn(self):
        self.session.forget()
