"""The judge of a GRPO run: ``vllm serve`` next to the trainer, reached through a Unix socket.

verl asks for the reward of every reply on its own, while the others are still being sampled. The server gathers these
requests into batches. During the updates nobody asks, and the server gives its memory back until the next request.
"""

import os
import signal
import subprocess
import sys
import threading
import time

import httpx
from transformers import AutoTokenizer

from ocd_bench.inference.worker import THINK_MARKERS, render

from .judge import Judge
from .protocol import CONFIG

STARTUP = 600  # seconds
IDLE = 20  # seconds without a request before the server goes to sleep
AWAKE = 5  # a server that answered this client less than so many seconds ago cannot be asleep


def client(address):
    return httpx.Client(transport=httpx.HTTPTransport(uds=str(address)), base_url="http://judge", timeout=600)


class Server:
    """One model, served for the length of a ``with`` block on the GPU of this process."""

    def __init__(self, name, fraction, address, log):
        self.name, self.fraction, self.address, self.log = name, fraction, address, log

    def __enter__(self):
        command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", CONFIG["models"][self.name]]
        command += ["--served-model-name", self.name, "--uds", str(self.address), "--dtype", "bfloat16"]
        command += ["--gpu-memory-utilization", str(self.fraction), "--generation-config", "vllm"]
        command += ["--max-model-len", str(CONFIG["inference"]["max_model_len"])]
        command += ["--max-num-seqs", str(CONFIG["inference"]["max_num_seqs"])]
        command += ["--enable-sleep-mode", "--enable-server-load-tracking"]
        command += ["--disable-uvicorn-access-log", "--disable-log-stats"]
        with open(self.log, "w") as out:
            self.process = subprocess.Popen(
                command,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=os.environ | dict(VLLM_SERVER_DEV_MODE="1"),  # opens /sleep and /wake_up on the socket
            )
        deadline = time.monotonic() + STARTUP
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"The judge did not start, see {self.log}")
            try:
                with client(self.address) as http:
                    http.get("/health").raise_for_status()
                threading.Thread(target=self.rest, daemon=True).start()
                return self
            except httpx.TransportError:
                time.sleep(2)
        self.__exit__()
        raise TimeoutError(f"The judge did not start, see {self.log}")

    def rest(self):
        """Put the server to sleep whenever it has had nothing to do for IDLE seconds."""
        quiet = 0
        with client(self.address) as http:
            while self.process.poll() is None:
                time.sleep(1)
                try:
                    quiet = 0 if http.get("/load").json()["server_load"] else quiet + 1
                    if quiet == IDLE:
                        http.post("/sleep", params=dict(level=1)).raise_for_status()
                except httpx.TransportError:  # the run is over
                    return

    def __exit__(self, *_):
        os.killpg(self.process.pid, signal.SIGTERM)
        self.process.wait(timeout=60)


class Remote(Judge):
    """The same questions as in ``Judge``, sent to a server."""

    def __init__(self, name, address):
        self.name, self.plan = name, CONFIG["judges"].get(name)
        self.tok, self.http = AutoTokenizer.from_pretrained(CONFIG["models"][name]), client(address)
        self.answered = float("-inf")

    def complete(self, prompts, **params):
        """The choices of the server, one per prompt and in the same order. A prompt is a text or a list of tokens."""
        if time.monotonic() - self.answered > AWAKE and self.http.get("/is_sleeping").json()["is_sleeping"]:
            self.http.post("/wake_up").raise_for_status()
        body = dict(model=self.name, prompt=prompts, temperature=0.0, add_special_tokens=False, **params)
        answer = self.http.post("/v1/completions", json=body)
        answer.raise_for_status()
        self.answered = time.monotonic()
        return sorted(answer.json()["choices"], key=lambda c: c["index"])

    def _generate(self, rows, tokens, choices=None):
        guide = dict(structured_outputs=dict(choice=choices)) if choices else {}
        prompts = [render(self.tok, r["messages"]) for r in rows]
        out = self.complete(prompts, max_tokens=tokens, **guide) if rows else []
        return [dict(text="" if any(m in c["text"] for m in THINK_MARKERS) else c["text"].strip()) for c in out]

    def likelihoods(self, contexts, reply):
        """Mean log-likelihood per token of one tokenized reply after each context."""
        out = self.complete([c + reply for c in contexts], max_tokens=1, prompt_logprobs=0)
        return [
            sum(p[str(t)]["logprob"] for t, p in zip(reply, c["prompt_logprobs"][-len(reply) :], strict=True))
            / len(reply)
            for c in out
        ]
