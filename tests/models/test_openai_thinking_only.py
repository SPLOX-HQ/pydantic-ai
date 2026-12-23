"""What a Chat Completions request holds of an earlier response of nothing but thinking, read from its HTTP body."""

from __future__ import annotations

import json
from typing import Any, Literal

import httpx2
import pytest

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider

pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures('allow_model_requests')]

THINKING = 'первая α\nsecond line'
FIRST, NEXT = {'role': 'user', 'content': 'first'}, {'role': 'user', 'content': 'continue'}
SendBack = Literal['auto', 'tags', 'field', False]


class Server:
    """Answers each request with `answer`, streamed when asked to, and keeps the messages it was sent."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.sent: list[list[dict[str, Any]]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.sent.append(body['messages'])
        base = {'id': 'c', 'model': 'm', 'created': 1}
        if not body.get('stream'):
            choice = {'index': 0, 'message': self.answer, 'finish_reason': 'stop'}
            return httpx2.Response(200, json={**base, 'object': 'chat.completion', 'choices': [choice]})
        chunks = [
            {**base, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': d, 'finish_reason': stop}]}
            for d, stop in ((self.answer, None), ({}, 'stop'))
        ]
        lines = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks)
        return httpx2.Response(200, content=f'{lines}data: [DONE]\n\n', headers={'content-type': 'text/event-stream'})


def chat_model(server: Server, profile: OpenAIModelProfile) -> OpenAIChatModel:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
    return OpenAIChatModel('m', provider=OpenAIProvider(api_key='k', http_client=client), profile=profile)


async def ask(model: OpenAIChatModel, messages: list[ModelMessage], stream: bool) -> ModelResponse:
    if not stream:
        return await model.request(messages, None, ModelRequestParameters())
    async with model.request_stream(messages, None, ModelRequestParameters()) as response:
        async for _ in response:
            pass
    return response.get()


async def sent_back(answer: dict[str, Any], profile: OpenAIModelProfile, stream: bool) -> list[dict[str, Any]]:
    """The messages of a second request, whose history holds the model's `answer` to the first."""
    server = Server({'role': 'assistant', **answer})
    model = chat_model(server, profile)
    first = ModelRequest.user_text_prompt('first')
    response = await ask(model, [first], stream)
    await ask(model, [first, response, ModelRequest.user_text_prompt('continue')], stream)
    return server.sent[1]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('name', ['reasoning', 'reasoning_content'])
@pytest.mark.parametrize('send_back', ['auto', 'field'])
async def test_thinking_goes_back_in_its_field_and_place(stream: bool, name: str, send_back: SendBack) -> None:
    profile = OpenAIModelProfile(openai_chat_send_back_thinking_parts=send_back)
    if send_back == 'field':
        profile['openai_chat_thinking_field'] = name
    sent = await sent_back({'content': None, name: THINKING}, profile, stream)
    assert sent == [FIRST, {'role': 'assistant', name: THINKING, 'content': ''}, NEXT]


@pytest.mark.parametrize('stream', [False, True])
async def test_thinking_that_is_not_sent_back_keeps_no_message(stream: bool) -> None:
    profile = OpenAIModelProfile(openai_chat_send_back_thinking_parts=False)
    assert await sent_back({'content': None, 'reasoning': THINKING}, profile, stream) == [FIRST, NEXT]


@pytest.mark.parametrize('stream', [False, True])
async def test_thinking_sent_as_tags_is_the_content(stream: bool) -> None:
    profile = OpenAIModelProfile(openai_chat_send_back_thinking_parts='tags')
    sent = await sent_back({'content': None, 'reasoning': THINKING}, profile, stream)
    assert sent == [FIRST, {'role': 'assistant', 'content': f'<think>\n{THINKING}\n</think>'}, NEXT]


@pytest.mark.parametrize('stream', [False, True])
async def test_thinking_beside_text_is_sent_as_before(stream: bool) -> None:
    sent = await sent_back({'content': 'ok', 'reasoning': THINKING}, OpenAIModelProfile(), stream)
    assert sent == [FIRST, {'role': 'assistant', 'reasoning': THINKING, 'content': 'ok'}, NEXT]


@pytest.mark.parametrize('parts', [[], [ThinkingPart('', id='reasoning', provider_name='openai')]])
@pytest.mark.parametrize('send_back', ['auto', 'field'])
async def test_an_empty_response_is_still_left_out(parts: list[ThinkingPart], send_back: SendBack) -> None:
    server = Server({'role': 'assistant', 'content': 'ok'})
    profile = OpenAIModelProfile(openai_chat_thinking_field='reasoning', openai_chat_send_back_thinking_parts=send_back)
    history = [
        ModelRequest.user_text_prompt('first'),
        ModelResponse(parts=parts),
        ModelRequest.user_text_prompt('continue'),
    ]
    await ask(chat_model(server, profile), history, False)
    assert server.sent == [[FIRST, NEXT]]


async def test_thinking_beside_a_tool_call_keeps_null_content() -> None:
    server = Server({'role': 'assistant', 'content': 'ok'})
    thinking = ThinkingPart(THINKING, id='reasoning', provider_name='openai')
    model = chat_model(server, OpenAIModelProfile())
    call = ModelResponse(parts=[thinking, ToolCallPart('look', {}, tool_call_id='c1')])
    await ask(model, [ModelRequest.user_text_prompt('first'), call], False)
    assistant = server.sent[0][1]
    assert (assistant['reasoning'], assistant['content']) == (THINKING, None)
    assert [c['id'] for c in assistant['tool_calls']] == ['c1']


async def test_empty_text_beside_thinking_is_sent_as_before() -> None:
    server = Server({'role': 'assistant', 'content': 'ok'})
    thinking = ThinkingPart(THINKING, id='reasoning', provider_name='openai')
    history = [
        ModelRequest.user_text_prompt('first'),
        ModelResponse(parts=[thinking, TextPart('')]),
        ModelRequest.user_text_prompt('continue'),
    ]
    await ask(chat_model(server, OpenAIModelProfile()), history, False)
    assert server.sent[0][1] == {'role': 'assistant', 'reasoning': THINKING, 'content': ''}
