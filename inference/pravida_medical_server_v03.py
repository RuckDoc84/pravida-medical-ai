import sys
import json
import inspect
import hashlib
import importlib
import threading
import textwrap
import runpy

from pathlib import Path

from reasoning_budget import ReasoningBudgetController

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "pravida_medical_server.py"
CONTROLLER = ROOT / "reasoning_budget.py"

EXPECTED_BASE = (
    "9ed0f236db1811a351e927d87c4f5bfea5ec90f0464a541d127c50f9216eb543"
)

EXPECTED_CONTROLLER = (
    "a64f8fccd71ff7ba45f71fca02db5efdd"
    "4f2729d882da3ade47b750edba3daf5"
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert sha256(BASE) == EXPECTED_BASE
assert sha256(CONTROLLER) == EXPECTED_CONTROLLER

server = importlib.import_module("mlx_lm.server")

local = threading.local()

original_validate = server.APIHandler.validate_model_parameters
original_handle = server.APIHandler.handle_completion
original_generate = server.ResponseGenerator.generate

MAX_REASONING = 4096
MAX_COMPLETION = 8192

def validate_budget(body, max_tokens):

    if "answer_budget" in body:
        raise ValueError(
            "Independent answer_budget is not supported in v0.3"
        )

    if "reasoning_budget" not in body:
        return None

    budget = body["reasoning_budget"]

    if type(budget) is not int:
        raise ValueError(
            "reasoning_budget must be an integer"
        )

    if not 0 <= budget <= MAX_REASONING:
        raise ValueError(
            "reasoning_budget must be between 0 and 4096"
        )

    if type(max_tokens) is not int:
        raise ValueError(
            "max_tokens must be an integer"
        )

    if max_tokens > MAX_COMPLETION:
        raise ValueError(
            "Controlled max_tokens cannot exceed 8192"
        )

    if max_tokens < budget + 2:
        raise ValueError(
            "max_tokens must reserve tokens after thinking closure"
        )

    template = body.get("chat_template_kwargs")

    if (
        not isinstance(template, dict)
        or template.get("enable_thinking") is not True
    ):
        raise ValueError(
            "reasoning_budget requires enable_thinking=true"
        )

    if body.get("tools"):
        raise ValueError(
            "Tools are not supported in controlled mode"
        )

    if body.get("stop"):
        raise ValueError(
            "Custom stop sequences are disabled in controlled mode"
        )

    if body.get("logprobs") or body.get("top_logprobs", -1) > 0:
        raise ValueError(
            "Logprob reporting is disabled in controlled mode"
        )

    if body.get("xtc_probability", 0):
        raise ValueError(
            "XTC is disabled in controlled mode"
        )

    messages = body.get("messages")

    if not isinstance(messages, list) or not messages:
        raise ValueError(
            "Controlled mode requires chat messages"
        )

    for message in messages:

        if not isinstance(message, dict):
            raise ValueError("Invalid message")

        if not isinstance(message.get("content"), str):
            raise ValueError(
                "Controlled mode supports text-only messages"
            )

    return budget


def patched_validate(self):

    original_validate(self)

    self.pravida_reasoning_budget = validate_budget(
        self.body,
        self.max_tokens
    )


def patched_handle(self, request, stop_words):

    previous = getattr(local, "handler", None)

    local.handler = self

    try:
        return original_handle(
            self,
            request,
            stop_words
        )
    finally:
        local.handler = previous


def patched_generate(
    self,
    request,
    generation_args,
    progress_callback=None
):

    handler = getattr(local, "handler", None)

    budget = getattr(
        handler,
        "pravida_reasoning_budget",
        None
    )

    if budget is not None:
        generation_args.pravida_reasoning_budget = budget

    return original_generate(
        self,
        request,
        generation_args,
        progress_callback=progress_callback
    )


def build_controller(args, prompt, initial_state):

    budget = getattr(
        args,
        "pravida_reasoning_budget",
        None
    )

    if budget is None:
        return None

    if initial_state != "reasoning":
        raise ValueError(
            "Controlled request did not start in reasoning state"
        )

    if not prompt:
        raise ValueError("Empty tokenized prompt")

    return ReasoningBudgetController(
        prompt_length=len(prompt),
        budget=budget
    )


def report_controller(controller):

    if controller is not None:

        print(
            "PRAVIDA_REASONING_CONTROLLER:",
            json.dumps(controller.report()),
            flush=True
        )


source = textwrap.dedent(
    inspect.getsource(
        server.ResponseGenerator._serve_single
    )
)

original_source = source

def replace_once(old, new):

    global source

    count = source.count(old)

    assert count == 1, (
        "Unexpected native source layout",
        old,
        count
    )

    source = source.replace(old, new, 1)


replace_once(
    "        stop_sm = TextStateMachine.from_stop_words(args.stop_words)",
    "        controller = _pravida_build_controller("
    "args, prompt, initial_state)\n"
    "        stop_sm = TextStateMachine.from_stop_words(args.stop_words)"
)

replace_once(
    "        logits_processors = _make_logits_processors(args)",
    "        logits_processors = _make_logits_processors(args)\n"
    "        if controller is not None:\n"
    "            logits_processors = list(logits_processors or [])\n"
    "            logits_processors.append(controller)"
)

replace_once(
    "        rest = prompt[ctx.prompt_cache_count :]",
    "        if controller is not None:\n"
    "            assert ctx.prompt_cache_count == 0\n"
    "        rest = prompt[ctx.prompt_cache_count :]"
)

replace_once(
    "        # Save the KV cache again",
    "        _pravida_report_controller(controller)\n\n"
    "        # Save the KV cache again"
)

namespace = dict(vars(server))

namespace.update({
    "_pravida_build_controller": build_controller,
    "_pravida_report_controller": report_controller
})

exec(
    compile(
        source,
        "<pravida-serve-single-v03>",
        "exec"
    ),
    namespace
)

patched_serve_single = namespace["_serve_single"]

assert inspect.signature(
    patched_serve_single
) == inspect.signature(
    server.ResponseGenerator._serve_single
)

def preflight():

    print("=" * 72)
    print("EXPERIMENT 16F.6D.2")
    print("PRAVIDA SERVER v0.3 PREFLIGHT")
    print("=" * 72)

    print("Base launcher SHA256:", sha256(BASE))
    print("Controller SHA256:", sha256(CONTROLLER))

    print(
        "Native generation source SHA256:",
        hashlib.sha256(
            original_source.encode()
        ).hexdigest()
    )

    print("Native source patch points: 4/4")
    print("Patched function compilation: PASS")
    print("Function signature preservation: PASS")

    def payload(budget):

        return {
            "reasoning_budget": budget,
            "chat_template_kwargs": {
                "enable_thinking": True
            },
            "messages": [
                {
                    "role": "user",
                    "content": "Test"
                }
            ]
        }

    assert validate_budget({}, 32) is None

    for budget in (0, 8, 256, 512, 1024, 4096):

        assert validate_budget(
            payload(budget),
            budget + 33
        ) == budget

        print("VALID BUDGET: PASS", budget)

    invalid = [
        (payload(-1), 100),
        (payload(True), 100),
        (payload(2.5), 100),
        (payload("256"), 1000),
        (payload(4097), 8192),
        (payload(256), 256),
        (payload(256), 257),
        (payload(256), 9000),
        ({"reasoning_budget": 256}, 512),
        ({**payload(256), "tools": [{}]}, 512),
        ({**payload(256), "stop": ["END"]}, 512),
        ({**payload(256), "logprobs": True}, 512),
        ({**payload(256), "answer_budget": 32}, 512),
        ({**payload(256), "xtc_probability": 0.1}, 512)
    ]

    for body, maximum in invalid:

        try:
            validate_budget(body, maximum)
        except ValueError as exc:
            print("INVALID REQUEST: PASS", str(exc))
        else:
            raise AssertionError(
                "Invalid request accepted"
            )

    from types import SimpleNamespace

    native = SimpleNamespace()

    assert build_controller(
        native,
        [101, 102],
        "normal"
    ) is None

    controlled = SimpleNamespace(
        pravida_reasoning_budget=256
    )

    controller = build_controller(
        controlled,
        [101, 156903],
        "reasoning"
    )

    assert controller is not None

    try:
        build_controller(
            controlled,
            [101, 102],
            "normal"
        )
    except ValueError:
        print("Initial reasoning-state validation: PASS")
    else:
        raise AssertionError(
            "Invalid reasoning state accepted"
        )

    print("Controller construction: PASS")
    print("Native mode preservation: PASS")
    print("Production weights loaded: NO")
    print("Production server restarted: NO")
    print("Installed packages modified: NO")
    print("FINAL STATUS: PREFLIGHT PASSED")


if "--preflight" in sys.argv:

    preflight()
    sys.exit(0)


server.APIHandler.validate_model_parameters = patched_validate
server.APIHandler.handle_completion = patched_handle
server.ResponseGenerator.generate = patched_generate
server.ResponseGenerator._serve_single = patched_serve_single

print("=" * 72)
print("PRAVIDA MEDICAL INFERENCE ENGINE v0.3")
print("Controlled reasoning: ENABLED")
print("Native inference modes: PRESERVED")
print("Independent answer budget: NOT ENABLED")
print("=" * 72)

runpy.run_path(
    str(BASE),
    run_name="__main__"
)
