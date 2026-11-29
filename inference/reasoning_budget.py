import mlx.core as mx


class ReasoningBudgetController:

    def __init__(
        self,
        prompt_length,
        budget,
        enabled=True,
        think_start_id=156903,
        think_end_id=156904,
        eos_id=156895
    ):
        if prompt_length < 1:
            raise ValueError("Invalid prompt length")

        if budget < 0:
            raise ValueError("Invalid reasoning budget")

        self.prompt_length = prompt_length
        self.budget = budget
        self.enabled = enabled

        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.eos_id = eos_id

        self.closed = not enabled
        self.forced = False
        self.natural = False
        self.forced_at = None
        self.reasoning_tokens = None
        self.calls = 0

    def __call__(self, tokens, logits):

        self.calls += 1

        if self.closed:
            return logits

        generated = len(tokens) - self.prompt_length

        if generated < 0:
            raise RuntimeError(
                "Incomplete prompt history"
            )

        if generated > 0:

            last_token = int(tokens[-1].item())

            if last_token == self.think_end_id:

                self.closed = True

                if not self.forced:
                    self.natural = True

                self.reasoning_tokens = generated - 1

                return logits

        if generated >= self.budget:

            self.forced = True
            self.forced_at = generated

            forced_logits = mx.full(
                logits.shape,
                float("-inf"),
                dtype=logits.dtype
            )

            forced_logits = forced_logits.at[
                ..., self.think_end_id
            ].add(float("inf"))

            # Construct a finite selected logit.
            # Avoid -inf + inf producing NaN.
            forced_logits = mx.where(
                mx.arange(logits.shape[-1])
                == self.think_end_id,
                mx.zeros_like(logits),
                mx.full_like(
                    logits,
                    float("-inf")
                )
            )

            return forced_logits

        # Prevent premature sequence termination
        # while reasoning remains open.
        return mx.where(
            mx.arange(logits.shape[-1])
            == self.eos_id,
            mx.full_like(
                logits,
                float("-inf")
            ),
            logits
        )

    def report(self):
        return {
            "enabled": self.enabled,
            "budget": self.budget,
            "closed": self.closed,
            "forced": self.forced,
            "natural": self.natural,
            "forced_at": self.forced_at,
            "reasoning_tokens": self.reasoning_tokens,
            "processor_calls": self.calls
        }
