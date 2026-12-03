"""DMI-Lib (ProjectDMX/DMI 1.2.0 with DMI-vLLM-Integration 0.27.1) on vLLM 0.27.1's `LLM`.

DMI captures activations into its GPU ring and persists them through a ClickHouse host engine; on
vLLM that is the only persistence (the worker builds `MonitoringEngine(host_engine=...)`, and with
no `dmx_db_host` captures are drained and dropped), and readback is integration API v1's
`make_lazy_internal` over a `CHClickhouseDriverReadOnly` (docs/vllm.md, docs/integration-api-v1.md).
So each engine starts its own ClickHouse server on localhost, from the static binary's embedded
configuration in a scratch directory, and stops it at teardown.

Capture sites are fixed when the engine loads (`worker.py`): the hook kinds and the inclusive layer
range that cover the layers a case harvests (`capture_plan`), V1 model runner only, as DMI's
layer-range attach requires. DMI's `resid_pre` at layer L is `hidden + residual` entering layer L
(dmi_vllm_integration/models/llama.py, `hook_resid_pre`), the stream after layer L-1; its
`resid_final` is the stream after the last layer, before the final norm. A case that reads nothing
(every methodology but activation_harvest) loads in DMI's null mode with no database.
"""
import os
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass

from isb.backends.base import Backend, prompts_of
from isb.jobs.session import spec_harvest_layers
from isb.jobs.worker import merge_requirements, options
from isb.runs import EngineConfig, RunConfig

WORKER = "backends.dmi-lib.worker.LayerRangeWorker"
DATABASE, TABLE = "default", "offload"          # DMI's defaults (docs/install.md)
SERVER_START_S = 60.0


def capture_plan(layers, n_layers):
    """DMI's hooks and inclusive `resid_pre` layer range for the stream after each 0-based layer in
    `layers`: after layer L < n_layers - 1 is `resid_pre` at L + 1, after the last layer is
    `resid_final`. None when nothing is read."""
    if not layers:
        return None
    pre = sorted({i + 1 for i in layers if i < n_layers - 1})
    hooks = (["resid_pre"] if pre else []) + (["resid_final"] if n_layers - 1 in layers else [])
    return {"hooks": ",".join(hooks), "layers": [pre[0], pre[-1]] if pre else None}


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def clickhouse_scratch():
    """Where the ClickHouse data directory is made: ISB_DMI_SCRATCH when set, else the job's
    writable /output mount (the disk under the run directory), else /dev/shm (a host with no
    /output, as in the tests)."""
    chosen = os.environ.get("ISB_DMI_SCRATCH")
    if chosen:
        return chosen
    return "/output" if os.path.isdir("/output") and os.access("/output", os.W_OK) else "/dev/shm"


@dataclass
class ClickHouseServer:
    """A ClickHouse server on localhost, its data in `path`."""
    process: subprocess.Popen
    path: str
    port: int

    @classmethod
    def start(cls, scratch=None):
        from clickhouse_driver import Client

        path = tempfile.mkdtemp(prefix="isb_dmi_clickhouse_", dir=scratch or clickhouse_scratch())
        port = _free_port()
        # no config.xml in the working directory: the binary runs its embedded configuration, whose
        # fixed MySQL (9004) and PostgreSQL (9005) listeners the empty ports turn off
        with open(os.path.join(path, "server.log"), "w") as log:
            process = subprocess.Popen(
                ["clickhouse", "server", "--", f"--tcp_port={port}", f"--http_port={_free_port()}",
                 "--mysql_port=", "--postgresql_port=", "--send_crash_reports.enabled=false",
                 "--listen_host=127.0.0.1", f"--logger.log={path}/clickhouse.log",
                 f"--logger.errorlog={path}/clickhouse.err.log", "--logger.level=warning"],
                cwd=path, stdout=log, stderr=subprocess.STDOUT)
        server = cls(process, path, port)
        deadline = time.monotonic() + SERVER_START_S
        while True:
            if process.poll() is not None:
                server.stop()
                raise RuntimeError(f"clickhouse server exited with {process.returncode}")
            try:
                Client("127.0.0.1", port=port).execute("SELECT 1")
                return server
            except Exception:
                if time.monotonic() > deadline:
                    server.stop()
                    raise
                time.sleep(0.2)

    def client(self):
        from clickhouse_driver import Client

        return Client("127.0.0.1", port=self.port)

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        shutil.rmtree(self.path, ignore_errors=True)


@dataclass
class DMIModel:
    llm: object                # vllm.LLM with the LayerRangeWorker
    tokenizer: object
    config: object             # the checkpoint's HF config; model identity reads its revision
    n_layers: int
    plan: dict | None          # capture_plan of the layers this engine captures
    model_id: str              # the dmx_model_id every row of this engine carries
    server: ClickHouseServer | None
    reader: object | None      # CHClickhouseDriverReadOnly
    capturing: bool
    dirty: bool = False        # rows were captured since the table was last emptied
    cleanup_tuned: bool = False    # the table's part-cleanup settings were lowered (discard_exports)


class DMILibBackend(Backend):
    name = "dmi_lib"

    def __init__(self, *, plan, ring_payload_mb=None, **engine_options):
        self.plan = plan
        self.ring_payload_mb = ring_payload_mb       # None: DMI's default ring (4096 MB a rank)
        self.engine_options = engine_options

    def load(self, repo: str):
        from transformers import AutoConfig
        from vllm import LLM

        from dmi.api.v1 import CHClickhouseDriverReadOnly

        # DMI's layer-range attach subclasses the V1 worker (docs/vllm.md); vLLM reads the runner
        # from the environment when it builds the engine config
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        model_id = f"isb-{uuid.uuid4().hex}"
        extra = {"dmx_model_id": model_id, "dmx_null_mode": self.plan is None,
                 "dmx_hook_selection": "resid_final" if self.plan is None else self.plan["hooks"],
                 "isb_dmi_layers": None if self.plan is None else self.plan["layers"],
                 # a finished request's rows leave the GPU ring within 1 ms rather than waiting
                 # for it to fill (dmx_drain_flush_timeout_us; DMILLM's example uses 100 ms). The
                 # host engine then batches inserts as DMXGPUWorker ships it: up to 16 MiB or
                 # 50 ms per ClickHouse insert, not configurable from the engine options.
                 "dmx_drain_flush_timeout_us": 1000}
        if self.ring_payload_mb is not None:
            extra["dmx_ring_payload_mb"] = extra["dmx_ring_pinned_mb"] = self.ring_payload_mb
        server = reader = None
        if self.plan is not None:
            server = ClickHouseServer.start()
            extra.update(dmx_db_host="127.0.0.1", dmx_db_port=server.port,
                         dmx_db_database=DATABASE, dmx_db_table=TABLE)
        try:
            llm = LLM(model=repo, worker_cls=WORKER, additional_config=extra, **self.engine_options)
            if server is not None:
                reader = CHClickhouseDriverReadOnly(host="127.0.0.1", port=server.port,
                                                    database=DATABASE, table=TABLE)
        except BaseException:
            if server is not None:
                server.stop()
            raise
        config = AutoConfig.from_pretrained(repo)
        return DMIModel(llm, llm.get_tokenizer(), config, config.num_hidden_layers, self.plan,
                        model_id, server, reader, capturing=self.plan is not None)

    def set_capture(self, model, enabled: bool) -> None:
        """DMI's capture switch on every worker, flipped only when it changes, so a timed call
        series pays it in its warm-up."""
        if model.plan is not None and model.capturing != enabled:
            model.llm.collective_rpc("isb_set_capture", args=(enabled,))
            model.capturing = enabled

    def generate(self, model, prompts, *, new_tokens=1):
        from vllm import SamplingParams

        return model.llm.generate(list(prompts), SamplingParams(
            max_tokens=new_tokens, min_tokens=new_tokens, temperature=0.0, top_p=1.0),
            use_tqdm=False)

    def plain(self, model, units, *, new_tokens=1):
        """The engine's own request with DMI's capture off. An engine built for a methodology DMI
        has no cell for (null mode) times nothing."""
        if model.plan is None:
            raise NotImplementedError("DMI-Lib serves activation_harvest only; this engine runs "
                                      "in null mode for a methodology it has no cell for")
        self.set_capture(model, False)
        self.generate(model, prompts_of(units), new_tokens=new_tokens)

    def collective_rpc(self, model, method, args=()):
        return model.llm.collective_rpc(method, args=args)

    def discard_exports(self, model) -> None:
        """Drop the captured rows once the harness has read back the ones it keeps: a user keeps
        captured data, so the removal is the benchmark's and stays out of the timed calls. Only
        after a call that captured. A local MergeTree keeps truncated parts on disk for
        `old_parts_lifetime` (480 s by default; TRUNCATE's SYNC does not shorten it, ClickHouse
        25.12), so the table's cleanup settings are lowered once, after DMI has created it; the
        parts then leave within a second or two."""
        if model.server is None or not model.dirty:
            return
        client = model.server.client()
        if not model.cleanup_tuned and client.execute(f"EXISTS TABLE {DATABASE}.{TABLE}")[0][0]:
            client.execute(f"ALTER TABLE {DATABASE}.{TABLE} MODIFY SETTING old_parts_lifetime = 1, "
                           "cleanup_delay_period = 1, cleanup_delay_period_random_add = 0")
            model.cleanup_tuned = True
        client.execute(f"TRUNCATE TABLE IF EXISTS {DATABASE}.{TABLE}")
        model.dirty = False

    def teardown(self, model) -> None:
        try:
            model.llm.collective_rpc("stop_monitoring")     # DMI: flush before shutdown, null mode too
            model.llm.llm_engine.engine_core.shutdown()
        finally:
            if model.reader is not None:
                model.reader.close()
            if model.server is not None:
                model.server.stop()


def create_backend(spec):
    params = merge_requirements(spec.vllm_kwargs, options())
    plan = capture_plan(spec_harvest_layers(spec), spec.n_layers)
    backend = DMILibBackend(plan=plan, **params)
    run = RunConfig(EngineConfig("vllm", mode="dmi-lib", params={
        **backend.engine_options, "capture": plan, "ring_payload_mb": backend.ring_payload_mb,
        "worker_cls": WORKER, "model_runner": "v1"}))
    return backend, run
